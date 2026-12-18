"""Harvest exact runs of rated levels with our fork of gdsolver's DP, unattended.

    python -m gdzero solveharvest [--run solver-harvest] [--tiers easy,normal,...] [--minutes 10]
    python -m gdzero solveharvest --status        one line: levels done, demos, ETA
    python -m gdzero solveharvest --stop          kill switch (also: tools/linux/harvest.sh stop / STOP icon)

Two stages run side by side:
  1. solve (thread): their GD exports the level (~30 s), our fork's leveldp solves it on Linux
     (gdsolve.solve_native: press-tick grid, click-rhythm preference), at most --minutes;
  2. import (main thread): our own GD on --port replays the plan as 4-tick decisions, repairs it where
     it dies if needed (gdimport.import_level) and records the winning run as a verified demo in
     <runs>/<run>/demos/, where the sight-reader's training finds it.
Levels come from levels/rated.json round-robin over the tiers (most liked first), skipping the held-out
levels (levels/heldout.json), every level that already has a demo in any run, and every level tried
before (<runs>/<run>/harvest.csv, so a restart resumes). Progress + ETA: <runs>/<run>/status.txt
(also shown by `gdzero progress`).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from . import gdimport, gdsolve
from . import rhythm as rhythm_mod
from .assist import Game, _safe, record
from .env import Disconnected, GameServer
from .progress import bar, hm
from .netcheck import network_up
from .search import TimingModel

TRAINER = Path(__file__).resolve().parents[1]
def network_error(e: BaseException) -> bool:
    """A failure of the connection, not of the level (DNS, refused/reset, timeouts, HTTP 429/5xx)."""
    import socket
    import urllib.error
    if isinstance(e, urllib.error.HTTPError):
        return e.code == 429 or e.code >= 500
    if isinstance(e, (urllib.error.URLError, socket.timeout, ConnectionError, TimeoutError, socket.gaierror)):
        return True
    s = str(e).lower()
    return any(k in s for k in ("name resolution", "timed out", "connection reset", "connection refused",
                                "network is unreachable"))


FIELDS = ["time", "id", "name", "tier", "solved", "solve_end", "solve_s", "imported", "how", "attempts", "repairs",
          "import_s", "decisions", "presses_per_s", "fast", "slow"]
TIERS = ["easy", "normal", "hard", "harder", "insane", "easy demon", "medium demon", "hard demon", "insane demon",
         "extreme demon"]


def demo_ids(runs: Path) -> set[int]:
    out = set()
    for f in runs.glob("*/demos/*.npz"):
        m = re.search(r"_(\d+)\.npz$", f.name)
        if m:
            out.add(int(m.group(1)))
    return out


def level_queue(runs: Path, tiers: list[str], table: Path, level_file: str = "") -> list[dict]:
    tried = {int(r["id"]) for r in csv.DictReader(open(table))} if table.exists() else set()
    if level_file:  # exactly these levels (the transfer test's teacher demos: held-out levels allowed)
        return [lv for lv in json.loads(Path(level_file).read_text())["levels"] if int(lv["id"]) not in tried]
    rated = json.loads((TRAINER / "levels" / "rated.json").read_text())["levels"]
    held = {int(lv["id"]) for lv in json.loads((TRAINER / "levels" / "heldout.json").read_text())["levels"]}
    held |= {int(lv["id"]) for lv in json.loads((TRAINER / "levels" / "reserved.json").read_text())["levels"]}
    skip = held | tried | demo_ids(runs)
    per = [[lv for lv in rated.get(t, []) if int(lv["id"]) not in skip and not lv.get("two_player")
            and not lv.get("auto")] for t in tiers]
    out = []
    for k in range(max((len(p) for p in per), default=0)):
        out += [p[k] for p in per if k < len(p)]
    return out


def proc_alive(pid: int) -> bool:
    if not pid or pid <= 0:  # os.kill(0, ...) would signal our own process group
        return False
    try:
        os.kill(pid, 0)
        return True
    except (OSError, TypeError):
        return False


def cleanup(port: int) -> None:
    """Everything a harvest may have started: the solver GD, leveldp, our GD on `port`."""
    gdsolve.stop_solver(wait=10)
    subprocess.run(["pkill", "-f", str(gdsolve.LEVELDP)], stderr=subprocess.DEVNULL)
    for pid in gdimport.gd_pids(port):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


class Harvest:
    def __init__(self, a, runs: Path):
        self.a, self.runs = a, runs
        self.folder = runs / a.run
        self.folder.mkdir(parents=True, exist_ok=True)
        self.table = self.folder / "harvest.csv"
        self.solve_root = runs / "gdsolver" / a.run
        self.todo = level_queue(runs, a.tiers.split(","), self.table, a.level_file)
        self.solved_q: queue.Queue = queue.Queue(maxsize=6)  # the solver runs ahead while a slow import replays
        self.stop = threading.Event()
        self.t0 = time.time()
        self.done = self.demos = 0
        self.per_level: list[float] = []
        self.now = ""
        rows = list(csv.DictReader(open(self.table))) if self.table.exists() else []
        self.total_done = len(rows)
        self.total_demos = sum(int(r["imported"] or 0) for r in rows)

    # ---- stage 1: solve ------------------------------------------------------------------------
    def solver(self) -> None:
        for lv in self.todo:
            if self.stop.is_set():
                break
            lid = int(lv["id"])
            root = self.solve_root / str(lid)
            self.now = f"solving {lv['name']} ({lv['tier']})"
            waited = 0
            while True:
                try:
                    res = gdsolve.solve_native(lid, root, self.a.minutes, 4, self.a.rhythm, self.a.threads,
                                               lambda el: None)
                except Exception as e:  # download failed etc.
                    if network_error(e) and not self.stop.is_set():
                        # Dec 17: the laptop woke from sleep before its network did and 3,082 levels were marked
                        # tried in 2 s. A network error says nothing about the level: wait and retry this one.
                        if waited % 600 == 0:
                            print(f"[solveharvest] network down ({str(e)[:60]}); waiting, then retrying "
                                  f"{lv['name']}", flush=True)
                        self.now = f"waiting for the network ({waited // 60} min)"
                        self.stop.wait(30)
                        waited += 30
                        continue
                    res = dict(solved=0, end=f"error: {e}"[:80], seconds=0.0)
                break
            if self.stop.is_set() and waited:
                break
            while not self.stop.is_set():
                try:
                    self.solved_q.put((lv, res, root / f"solution_lv{lid}_dp.txt"), timeout=5)
                    break
                except queue.Full:
                    continue
        self.solved_q.put(None)

    # ---- stage 2: import -----------------------------------------------------------------------
    def connect(self) -> Game:
        if not gdimport.gd_pids(self.a.port):
            gdimport.start_gd(self.a.port, 1)
        self.server = GameServer(port=self.a.port)
        self.server.wait_for_game()
        return Game(self.server)

    def reconnect(self) -> Game:
        """After a dropped connection: GD's mod connects again by itself; if it hasn't within 90 s, a fresh GD."""
        try:
            self.server._conn and self.server._conn.close()
            self.server._conn = None
            self.server._listener.settimeout(90)
            self.server.wait_for_game()
            self.server._listener.settimeout(None)
            return Game(self.server)
        except OSError:  # accept timed out
            pass
        try:
            self.server.close()
        except Exception:
            pass
        for pid in gdimport.gd_pids(self.a.port):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        time.sleep(5)
        return self.connect()

    def status(self) -> None:
        left = len(self.todo) - self.done
        each = float(np.mean(self.per_level[-20:])) if self.per_level else 120.0
        rate = self.demos / max(1e-9, (time.time() - self.t0) / 3600)
        line = (f"solver harvest '{self.a.run}': {self.total_done + self.done} levels tried, "
                f"{self.total_demos + self.demos} demos ({self.demos} this session, {rate:.1f}/h) | "
                f"{bar(self.done / max(1, len(self.todo)), 16)} {self.done}/{len(self.todo)} queued levels, "
                f"~{hm(left * each / 60)} left (finish {time.strftime('%a %H:%M', time.localtime(time.time() + left * each))})"
                f" | {self.now}")
        gdsolve_tmp = self.folder / "status.txt.tmp"
        gdsolve_tmp.write_text(line + "\n")
        os.replace(gdsolve_tmp, self.folder / "status.txt")

    def wait_item(self, game: Game):
        """The next solved level. Meanwhile GD gets an answer every second (it gives up after 15 s without
        one): it idles in its level, released, instead of dropping the connection."""
        while True:
            try:
                return self.solved_q.get(timeout=1), game
            except queue.Empty:
                pass
            self.status()
            try:
                if game.cur is None:
                    game.recv()
                game.reply(False)
            except Disconnected:
                game = self.reconnect()

    def run(self) -> None:
        print(f"[solveharvest] {len(self.todo)} levels queued ({self.total_done} tried before)", flush=True)
        threading.Thread(target=self.solver, daemon=True).start()
        game = self.connect()
        rng, timing, rh = np.random.default_rng(0), TimingModel(), rhythm_mod.Rhythm()
        last = time.time()
        while True:
            self.status()
            item, game = self.wait_item(game)
            if item is None:
                break
            lv, res, plan = item
            lid, name = int(lv["id"]), lv["name"]
            info = dict(how="", attempts=0, repairs=0)
            run, t1, stats = None, time.time(), {}
            if res["solved"]:
                self.now = f"importing {name}"
                self.status()
                for attempt in range(2):  # a lost GD connection gets one retry with a fresh GD
                    try:
                        s = game.load(lid)
                        waited = 0
                        while s is None and not network_up() and not self.stop.is_set():
                            # our GD downloads the level itself: no network is not "unavailable"
                            self.now = f"waiting for the network to import {name} ({waited // 60} min)"
                            self.stop.wait(30)
                            waited += 30
                            if network_up():
                                s = game.load(lid)
                        if s is None:
                            info["how"] = "level unavailable in our GD"
                            break
                        run, info = gdimport.import_level(game, lid, plan, rng, timing, self.a.max_attempts,
                                                          lambda k, total, inf: None, stall=self.a.import_stall)
                        if run is not None:
                            demo = record(game, gdimport.NoModel(), run, gdimport.FS, rng, timing)
                            if demo is not None and demo.verified:
                                demo.save(self.folder / "demos" / f"{_safe(name)}_{lid}.npz")
                                stats = rhythm_mod.stats(demo.actions, gdimport.DPS, rh)
                            else:
                                run, info["how"] = None, info["how"] + " (recording replay didn't win)"
                        elif len(info.get("partial", ())) > 0:
                            # The real part of the plan, for `gdzero rescue` (frontier search from there).
                            save_partial(self.folder / "partial" / f"{lid}.npz", info["partial"],
                                         info["partial_frac"], lid, name, lv["tier"], s.level.key)
                        break
                    except (Disconnected, OSError, ConnectionError, TimeoutError) as e:
                        print(f"[solveharvest] GD connection lost ({e}); restarting our GD", flush=True)
                        game = self.reconnect()
            row = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), id=lid, name=name, tier=lv["tier"],
                       solved=res["solved"], solve_end=res["end"], solve_s=res["seconds"],
                       imported=int(run is not None), how=info["how"], attempts=info["attempts"],
                       repairs=info["repairs"], import_s=round(time.time() - t1, 1),
                       decisions=len(run) if run is not None else "", presses_per_s=stats.get("cps", ""),
                       fast=stats.get("fast", ""), slow=stats.get("slow", ""))
            new = not self.table.exists()
            with open(self.table, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                w.writerow(row)
            try:  # the level is done: its solver folder is scratch now (only the plan is kept)
                gdsolve.prune_level_dir(self.solve_root / str(lid))
            except OSError as e:
                print(f"[solveharvest] prune {lid}: {e}", flush=True)
            self.done += 1
            self.demos += int(run is not None)
            self.per_level.append(time.time() - last)
            last = time.time()
            print(f"[solveharvest] {name} ({lv['tier']}): "
                  f"{'DEMO' if run is not None else 'no demo'} | solve {res['end']} {res['seconds'] / 60:.1f} min"
                  f"{', import ' + info['how'] if res['solved'] else ''}"
                  f"{', ' + str(stats['cps']) + ' presses/s' if stats else ''}", flush=True)
            self.status()
        self.now = "finished"
        self.status()


def save_partial(path: Path, actions: np.ndarray, frac: float, lid: int, name: str, tier: str, key: str) -> None:
    """A failed import's farthest real run (inputs up to its death, per 4-tick decision)."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, actions=np.asarray(actions, np.uint8), frac=frac, id=lid, name=name, tier=tier, key=key)
        os.replace(tmp, path)
    except OSError as e:
        print(f"[solveharvest] could not save the partial run of {name}: {e}", flush=True)


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gdzero solveharvest", description=__doc__.split("\n")[0])
    p.add_argument("--runs-dir", default=str(TRAINER / "runs"))
    p.add_argument("--run", default="solver-harvest")
    p.add_argument("--tiers", default=",".join(TIERS))
    p.add_argument("--level-file", default="",
                   help='JSON {"levels": [{"id", "name", "tier"}]}: solve exactly these (no held-out filter)')
    p.add_argument("--minutes", type=float, default=2.0,
                   help="export + solve time limit per level (Dec 13: solves over 1 min gave 8 demos of 33 levels)")
    p.add_argument("--rhythm", type=float, default=32.0, help="click-rhythm preference weight in the DP (0 = off)")
    p.add_argument("--threads", type=int, default=6, help="DP threads")
    p.add_argument("--max-attempts", type=int, default=150, help="replays per level in our GD, repairs included")
    p.add_argument("--import-stall", type=int, default=8,
                   help="give up a plan after this many repair replays without getting farther (0 = off)")
    p.add_argument("--port", type=int, default=27990)
    p.add_argument("--status", action="store_true")
    p.add_argument("--stop", action="store_true")
    a = p.parse_args(argv)
    runs = Path(a.runs_dir).resolve()
    folder = runs / a.run
    pid_path = folder / "harvest.pid"
    if a.status:
        st = folder / "status.txt"
        print(st.read_text().strip() if st.exists() else "no solver harvest yet")
        pid = int(pid_path.read_text()) if pid_path.exists() else 0
        print("running" if proc_alive(pid) else "not running")
        return
    if a.stop:
        pid = int(pid_path.read_text()) if pid_path.exists() else 0
        if proc_alive(pid):
            print(f"stopping the solver harvest (pid {pid})...", flush=True)
            os.kill(pid, signal.SIGTERM)
            for _ in range(60):
                if not proc_alive(pid):
                    break
                time.sleep(0.5)
            if proc_alive(pid):
                os.kill(pid, signal.SIGKILL)
        cleanup(a.port)
        print("solver harvest stopped (solver GD, DP and our GD closed); start again to resume", flush=True)
        return
    if proc_alive(int(pid_path.read_text()) if pid_path.exists() else 0):
        print("a solver harvest is already running")
        return
    folder.mkdir(parents=True, exist_ok=True)
    pid_path.write_text(str(os.getpid()))

    def on_term(signum, frame):
        cleanup(a.port)
        os._exit(0)
    signal.signal(signal.SIGTERM, on_term)
    try:
        Harvest(a, runs).run()
    finally:
        cleanup(a.port)
