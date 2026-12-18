"""Rescue the solver harvest's late failures with our own frontier search, unattended.

    python -m gdzero rescue [--harvest-run solver-harvest] [--run solver-rescue] [--port 27991]
    python -m gdzero rescue --status        one line: levels rescued / tried, current level
    python -m gdzero rescue --stop          kill switch (also: tools/linux/harvest.sh stop / STOP icon)

A gdsolver plan that dies in our GD is right up to where it dies (GD is deterministic and the
replay is exact): only the solver's physics model went wrong at one spot. When that spot is late
(the plan's real part reaches --min-pct), the run up to it is a ready-made frontier, so the
search only has to finish the last part of the level:

  1. failed imports with a real part >= --min-pct (the harvest saves it in
     <harvest-run>/partial/<id>.npz; for levels failed before that existed, the plan is replayed
     once per 4-tick phase in our GD to get it back);
  2. that run is written as the trainer's saved frontier (<run>/frontier/<level>.npz);
  3. a harvest trainer (`train --campaign ladder --harvest`) works through those levels in its own
     GD: frontier search from the saved run, and the exact run, once found, is recorded as a demo in
     <run>/demos/ (where the sight-reader's training finds it). A level that doesn't get there
     within --minutes (doubled past 80%, longer while the frontier keeps moving) is marked failed.

It waits for new failures while the harvest runs and stops when the harvest is over and nothing is
left. Progress: <run>/status.txt (shown by `gdzero progress`), trainer log <runs>/<run>.log.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import gdimport
from .progress import bar
from .search import progress_x

TRAINER = Path(__file__).resolve().parents[1]
FS = 4


def _safe(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", key).strip("_") or "level"


def proc_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def failed_pct(how: str) -> float | None:
    m = re.search(r"failed at (\d+)% of the plan", how or "")
    return float(m.group(1)) if m else None


def has_demo(runs: Path, lid: int) -> bool:
    return any(runs.glob(f"*/demos/*_{lid}.npz"))


class Rescue:
    def __init__(self, a, runs: Path):
        self.a, self.runs = a, runs
        self.folder = runs / a.run
        self.harvest = runs / a.harvest_run
        self.folder.mkdir(parents=True, exist_ok=True)
        self.rated = json.loads((TRAINER / "levels" / "rated.json").read_text())
        self.by_id = {l["id"]: (t, l) for t, ls in self.rated["levels"].items() for l in ls}
        self.trainer: subprocess.Popen | None = None
        self.now = "starting"

    # ---- which levels ----------------------------------------------------------------------
    def campaign(self) -> dict:
        try:
            return json.loads((self.folder / "campaign.json").read_text())
        except (OSError, ValueError):
            return {}

    def candidates(self) -> list[dict]:
        """Late failures of the harvest not handed to the trainer yet."""
        table = self.harvest / "harvest.csv"
        if not table.exists():
            return []
        taken = {r["id"] for r in self.campaign().get("levels", [])}
        out = []
        for r in csv.DictReader(open(table)):
            lid = int(r["id"])
            pct = failed_pct(r["how"])
            part = self.harvest / "partial" / f"{lid}.npz"
            if part.exists():
                with np.load(part) as d:
                    pct = 100.0 * float(d["frac"])
            if (r["imported"] == "1" or r["solved"] != "1" or pct is None or pct < self.a.min_pct
                    or lid in taken or lid not in self.by_id or has_demo(self.runs, lid)):
                continue
            out.append(dict(id=lid, name=r["name"], tier=r["tier"], pct=pct, part=part))
        return out

    # ---- step 1: the real part of each plan -------------------------------------------------
    def rebuild_partials(self, todo: list[dict]) -> None:
        """Levels that failed before the harvest saved partial runs: replay the plan once per phase."""
        missing = [c for c in todo if not c["part"].exists()]
        if not missing:
            return
        from .assist import Game
        from .env import GameServer
        from .search import TimingModel
        from .solveharvest import save_partial
        self.ensure_gd()
        server = GameServer(port=self.a.port)
        try:
            server.wait_for_game()
            game, rng, timing = Game(server), np.random.default_rng(0), TimingModel()
            for c in missing:
                self.now = f"replaying {c['name']}'s plan to find its real part"
                self.status()
                plan = self.runs / "gdsolver" / self.a.harvest_run / str(c["id"]) / f"solution_lv{c['id']}_dp.txt"
                s = game.load(c["id"]) if plan.exists() else None
                if s is None:
                    continue
                run, info = gdimport.import_level(game, c["id"], plan, rng, timing, gdimport.FS, lambda *x: None, stall=1)
                if run is None and len(info.get("partial", ())):
                    save_partial(c["part"], info["partial"], info["partial_frac"], c["id"], c["name"], c["tier"],
                                 s.level.key)
                    c["pct"] = 100.0 * info["partial_frac"]
                print(f"[rescue] {c['name']}: real part of the plan {c['pct']:.0f}%"
                      f"{' (it won now: ' + info['how'] + ')' if run is not None else ''}", flush=True)
        finally:
            server.close()

    # ---- step 2: seed the trainer's frontier -------------------------------------------------
    def seed(self, c: dict) -> bool:
        if not c["part"].exists():
            return False
        with np.load(c["part"]) as d:
            acts, key, frac = d["actions"].astype(np.uint8), str(d["key"]), float(d["frac"])
        if frac * 100 < self.a.min_pct or len(acts) < 50:
            return False
        path = self.folder / "frontier" / f"{_safe(key)}.npz"
        if not path.exists():  # never overwrite the trainer's own progress
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.stem + ".tmp.npz")
            np.savez(tmp, actions=acts, x=progress_x(len(acts) * FS), pct=100.0 * frac, won=False, frame_skip=FS)
            os.replace(tmp, path)
        return True

    def write_levels(self, ids: set[int]) -> Path:
        """The trainer's level list: these levels with their rated.json rows, by tier."""
        levels: dict[str, list] = {t: [] for t in self.rated["tiers"]}
        for lid in sorted(ids):
            t, row = self.by_id[lid]
            levels[t].append(row)
        path = self.folder / "levels.json"
        path.write_text(json.dumps(dict(tiers=self.rated["tiers"], levels=levels), indent=1))
        return path

    def reopen_ladder(self) -> None:
        """A finished ladder samples nothing new: open a new round so the new levels get picked."""
        path = self.folder / "campaign.json"
        data = self.campaign()
        st = data.get("ladder")
        if st and st.get("done"):
            st.update(done=False, tier=0, round=st.get("round", 0) + 1)
            tmp = path.with_name("campaign.json.tmp")
            tmp.write_text(json.dumps(data, indent=1))
            os.replace(tmp, path)

    # ---- step 3: the trainer ---------------------------------------------------------------
    def ensure_gd(self) -> None:
        if not gdimport.gd_pids(self.a.port):
            gdimport.start_gd(self.a.port, 1)

    def start_trainer(self, levels: Path) -> None:
        self.ensure_gd()
        n = len(self.rated["tiers"])
        cmd = [sys.executable, "-m", "gdzero", "train", "--run", self.a.run, "--runs-dir", str(self.runs),
               "--port", str(self.a.port), "--campaign", "ladder", "--harvest", "--ladder-file", str(levels),
               "--ladder-per-tier", "1000", "--ladder-minutes", ",".join([str(self.a.minutes)] * n),
               "--clones", "0", "--snapshots", "24", "--gpu-share", "0.1",
               "--no-practice"]  # normal mode: the saved frontier only loads there
        log = open(self.runs / f"{self.a.run}.log", "a")
        self.trainer = subprocess.Popen(cmd, cwd=TRAINER, stdout=log, stderr=subprocess.STDOUT)
        (self.folder / "trainer.pid").write_text(str(self.trainer.pid))
        print(f"[rescue] trainer started (pid {self.trainer.pid}), log {self.runs / (self.a.run + '.log')}", flush=True)

    def stop_trainer(self) -> None:
        if self.trainer is not None and self.trainer.poll() is None:
            self.trainer.terminate()
            try:
                self.trainer.wait(30)
            except subprocess.TimeoutExpired:
                self.trainer.kill()
        self.trainer = None

    def ladder_done(self) -> bool:
        data = self.campaign()
        rows = data.get("levels", [])
        return bool(data.get("ladder", {}).get("done")) or (
            bool(rows) and all(r["status"] in ("harvested", "failed", "unavailable") for r in rows))

    # ---- progress ------------------------------------------------------------------------
    def status(self) -> None:
        rows = self.campaign().get("levels", [])
        done = [r for r in rows if r["status"] in ("harvested", "failed", "unavailable")]
        won = sum(r["status"] == "harvested" for r in rows)
        cur = [r for r in rows if r["status"] in ("todo", "training", "exact")]
        try:  # every level handed to the trainer (the ladder only lists the tiers it has reached)
            total = sum(len(v) for v in json.loads((self.folder / "levels.json").read_text())["levels"].values())
        except (OSError, ValueError, KeyError):
            total = len(rows)
        line = (f"rescue '{self.a.run}': {won} rescued of {len(done)} tried | "
                f"{bar(len(done) / max(1, total), 16)} {len(done)}/{total} queued | {self.now}")
        tmp = self.folder / "status.txt.tmp"
        tmp.write_text(line + "\n")
        os.replace(tmp, self.folder / "status.txt")

    def run(self) -> None:
        harvest_pid = self.harvest / "harvest.pid"
        while True:
            todo = self.candidates()
            if todo and (self.trainer is None or self.trainer.poll() is not None):
                self.rebuild_partials(todo)
                seeded = [c for c in todo if self.seed(c)]
                ids = {int(r["id"]) for r in self.campaign().get("levels", [])} | {c["id"] for c in seeded}
                if seeded:
                    print(f"[rescue] handing {len(seeded)} levels to the search: "
                          + ", ".join(f"{c['name']} ({c['pct']:.0f}%)" for c in seeded), flush=True)
                    self.reopen_ladder()
                    self.start_trainer(self.write_levels(ids))
                    self.now = "searching"
            if self.trainer is not None and self.trainer.poll() is None:
                # GD leaks memory over hours (Dec 16: ~1.2 GB/h here); memwatch recycles it past
                # --gd-max-gb, and the trainer just waits for a GD to connect again: start one.
                self.ensure_gd()
            if self.trainer is not None:
                if self.trainer.poll() is not None:
                    print(f"[rescue] trainer exited ({self.trainer.returncode})", flush=True)
                    self.trainer = None
                elif self.ladder_done():
                    print("[rescue] every queued level tried; trainer stopped until new failures come", flush=True)
                    self.stop_trainer()
            if self.trainer is None:
                harvest_on = harvest_pid.exists() and proc_alive(int(harvest_pid.read_text() or 0))
                if not harvest_on and not self.candidates():
                    self.now = "finished"
                    self.status()
                    return
                self.now = "waiting for late failures from the harvest"
            self.status()
            time.sleep(30)


def cleanup(folder: Path, port: int) -> None:
    tp = folder / "trainer.pid"
    pid = int(tp.read_text() or 0) if tp.exists() else 0
    if proc_alive(pid):
        os.kill(pid, signal.SIGTERM)
        for _ in range(40):
            if not proc_alive(pid):
                break
            time.sleep(0.5)
        if proc_alive(pid):
            os.kill(pid, signal.SIGKILL)
    for gd in gdimport.gd_pids(port):
        try:
            os.kill(gd, signal.SIGTERM)
        except OSError:
            pass


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gdzero rescue", description=__doc__.split("\n")[0])
    p.add_argument("--runs-dir", default=str(TRAINER / "runs"))
    p.add_argument("--harvest-run", default="solver-harvest")
    p.add_argument("--run", default="solver-rescue")
    p.add_argument("--port", type=int, default=27991)
    p.add_argument("--min-pct", type=float, default=50.0, help="only plans whose real part reaches this %%")
    p.add_argument("--minutes", type=float, default=10.0,
                   help="search time per level (doubled past 80%%, longer while the frontier moves)")
    p.add_argument("--status", action="store_true")
    p.add_argument("--stop", action="store_true")
    a = p.parse_args(argv)
    runs = Path(a.runs_dir).resolve()
    folder = runs / a.run
    pid_path = folder / "harvest.pid"  # same name as the harvest's, so `gdzero progress` shows it
    if a.status:
        st = folder / "status.txt"
        print(st.read_text().strip() if st.exists() else "no rescue yet")
        pid = int(pid_path.read_text() or 0) if pid_path.exists() else 0
        print("running" if proc_alive(pid) else "not running")
        return
    if a.stop:
        pid = int(pid_path.read_text() or 0) if pid_path.exists() else 0
        if proc_alive(pid):
            os.kill(pid, signal.SIGTERM)
            for _ in range(60):
                if not proc_alive(pid):
                    break
                time.sleep(0.5)
        cleanup(folder, a.port)
        print("rescue stopped (its trainer and GD closed); start again to resume", flush=True)
        return
    if proc_alive(int(pid_path.read_text() or 0) if pid_path.exists() else 0):
        print("a rescue is already running")
        return
    folder.mkdir(parents=True, exist_ok=True)
    pid_path.write_text(str(os.getpid()))

    def on_term(signum, frame):
        cleanup(folder, a.port)
        os._exit(0)
    signal.signal(signal.SIGTERM, on_term)
    try:
        Rescue(a, runs).run()
    finally:
        cleanup(folder, a.port)
