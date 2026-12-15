"""Turn gdsolver solutions into GDZero demos: replayed and recorded in our own mod.

    python -m gdzero gdimport --tag trial9 [--run gdsolver-demos] [--port 27990]

gdsolver's plan is a list of 240 Hz button edges; our network decides every 4 ticks (60 Hz). For
each solved level (from `gdzero gdsolve`'s CSV) this builds candidate decision sequences from the
plan (each of the 4 grid phases, plus "any press in the window" so 1-3 tick taps survive), replays
them in our GD and keeps the first that wins. If none does, the farthest is repaired where it dies:
first the last second re-sampled at the other phases, then our search's timing mutations, each
change kept only if it carries the run at least 0.3 s past the old death. The winning run is
replayed once more, decision by decision, to record what the player sees (assist.record), and saved
as `<runs>/<run>/demos/<Name>_<id>.npz` (verified=True), where the sight-reader's training finds it.

Opens its own GD (tools/autopilot.sh --gd-only) on --port and closes it at the end.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

import numpy as np

from . import rhythm as rhythm_mod
from .assist import Attempt, Game, MARGIN_S, TPS, _safe, mutate, play, record
from .env import GameServer
from .progress import bar, hm
from .search import TimingModel

TRAINER = Path(__file__).resolve().parents[1]
ROOT = TRAINER.parent
FS = 4
DPS = TPS / FS
FIELDS = ["time", "tag", "id", "name", "imported", "how", "attempts", "repairs", "seconds", "decisions",
          "presses_per_s", "fast", "slow", "rhythm_cost", "plan_presses_per_s"]


class NoModel:
    """Stands in for the network after the plan runs out: releases."""

    def p_hold(self, s) -> float:
        return 0.0


def plan_buttons(path: Path, tail_s: float = 20.0) -> np.ndarray:
    """Button state per 240 Hz tick from `input=<tick>,<mask>` edges (player 1 = bit 0), with the
    final state kept `tail_s` past the last edge (the plan ends at the level's end)."""
    ed = [(int(t), int(m) & 1) for t, m in re.findall(r"input=(\d+),(\d+)", path.read_text())]
    ed.sort()
    n = (ed[-1][0] if ed else 0) + int(tail_s * TPS)
    b = np.zeros(n, np.uint8)
    for (t, v), nxt in zip(ed, ed[1:] + [(n, None)]):
        b[t:nxt[0]] = v
    return b


def candidates(b: np.ndarray) -> list[tuple[str, np.ndarray]]:
    n = len(b) // FS
    w = b[:n * FS].reshape(n, FS)
    out = [(f"phase{p}", w[:, p].copy()) for p in range(FS)]
    out.append(("any", w.max(1)))
    return out


def replay(game: Game, run: np.ndarray, rng, timing) -> tuple[bool, int]:
    """(won, decision it died at) for the run from 0%."""
    res = play(game, NoModel(), lambda d: Attempt(run), FS, int(600 * TPS), rng, timing)
    return bool(res.won), res.tick // FS


def import_level(game: Game, lid: int, plan: Path, rng, timing, max_attempts: int, show,
                 stall: int = 0) -> tuple[np.ndarray | None, dict]:
    """Replay the plan in GD at each 4-tick phase, then repair the farthest one where it dies.
    stall > 0: give up after that many repair replays without the death point moving
    (most failed imports are a physics mismatch that no small repair fixes)."""
    b = plan_buttons(plan)
    cands = candidates(b)
    info = dict(how="", attempts=0, repairs=0)
    best, best_k, best_name = None, -1, ""
    for name, run in cands:
        won, k = replay(game, run, rng, timing)
        info["attempts"] += 1
        print(f"[gdimport]   {name}: {'WON' if won else f'died at {100 * k / max(1, len(run)):.1f}% of the plan'}",
              flush=True)
        if won:
            info["how"] = name
            return run, info
        if k > best_k:
            best, best_k, best_name = run, k, name
    # Repair the farthest candidate where it dies.
    run, k = best.copy(), best_k
    tried: set = set()
    stuck_at, stuck_tries, last_gain = k, 0, info["attempts"]
    while info["attempts"] < max_attempts:
        if stall and info["attempts"] - last_gain >= stall:
            break
        show(k, len(run), info)
        lo = max(1, k - int(1.0 * DPS))
        moves: list[np.ndarray] = []
        for _, alt in cands:  # the last second at another phase
            m = run.copy()
            m[lo:k + 1] = alt[lo:k + 1]
            sig = hash(m[lo:k + int(DPS)].tobytes())
            if sig not in tried and not np.array_equal(m, run):
                tried.add(sig)
                moves.append(m)
        while len(moves) < 4:
            m = mutate(run, max(1, k - int(min(4.0, 1.0 + stuck_tries / 30) * DPS)), rng, DPS, tried)
            if m is None:
                break
            moves.append(m)
        if not moves:
            break
        progressed = False
        for m in moves:
            won, k2 = replay(game, m, rng, timing)
            info["attempts"] += 1
            if won:
                info["how"], info["repairs"] = f"{best_name}+repair", info["repairs"] + 1
                return m, info
            if k2 >= k + MARGIN_S * DPS:
                run, k = m, k2
                info["repairs"] += 1
                last_gain = info["attempts"]
                progressed = True
                break
        if not progressed:
            stuck_tries += 1
            if stuck_tries > 200:
                break
        elif k > stuck_at:
            stuck_at, stuck_tries = k, 0
    info["how"] = f"{best_name}: failed at {100 * k / max(1, len(run)):.0f}% of the plan"
    info["partial"] = run[:k].copy()  # the real part: inputs up to the decision it died at
    info["partial_frac"] = k / max(1, len(run))
    return None, info


def start_gd(port: int, level: int) -> None:
    subprocess.run(["bash", str(ROOT / "tools" / "autopilot.sh"), "--gd-only", "--run", f"gdimport-{port}",
                    "--port", str(port), "--level", str(level)], cwd=ROOT, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)


def gd_pids(port: int) -> list[int]:
    out = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                continue
            if "GeometryDash.exe" in cmd and f"gdzero-port={port}" in cmd and "proton" not in cmd:
                out.append(int(d.name))
    return out


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gdzero gdimport", description=__doc__.split("\n")[0])
    p.add_argument("--runs-dir", default=str(TRAINER / "runs"))
    p.add_argument("--tag", required=True, help="the gdsolve tag whose solutions to import")
    p.add_argument("--run", default="gdsolver-demos", help="run folder the demos go to (<run>/demos)")
    p.add_argument("--port", type=int, default=27990)
    p.add_argument("--max-attempts", type=int, default=400, help="replays per level, repairs included")
    p.add_argument("--no-gd", action="store_true", help="a GD on --port is already running")
    a = p.parse_args(argv)
    runs = Path(a.runs_dir).resolve()
    src = runs / "gdsolver" / f"{a.tag}.csv"
    rows = [r for r in csv.DictReader(open(src)) if r["solved"] == "1"]
    table = runs / "gdsolver" / f"{a.tag}-import.csv"
    done = {int(r["id"]) for r in csv.DictReader(open(table))} if table.exists() else set()
    rows = [r for r in rows if int(r["id"]) not in done]
    if not rows:
        print("[gdimport] nothing to import")
        return
    rng = np.random.default_rng(0)
    timing = TimingModel()
    rh = rhythm_mod.Rhythm()
    started_gd = False
    if not a.no_gd and not gd_pids(a.port):
        start_gd(a.port, int(rows[0]["id"]))
        started_gd = True
    server = GameServer(port=a.port)
    print(f"[gdimport] {len(rows)} solutions to import; waiting for GD on port {a.port}", flush=True)
    server.wait_for_game()
    game = Game(server)
    t_all = time.time()
    try:
        for n, r in enumerate(rows):
            lid, name = int(r["id"]), r["name"]
            t0 = time.time()
            plan = runs / "gdsolver" / a.tag / str(lid) / f"solution_lv{lid}_dp.txt"
            s = game.load(lid)
            if s is None:
                run, info = None, dict(how="level unavailable", attempts=0, repairs=0)
            else:
                def show(k, total, info, n=n, name=name):
                    if info["attempts"] % 10 == 0:
                        print(f"[gdimport]   {name}: repairing at {100 * k / max(1, total):.0f}% of the plan "
                              f"({info['attempts']} replays, {info['repairs']} repairs)", flush=True)
                run, info = import_level(game, lid, plan, rng, timing, a.max_attempts, show)
            stats = dict(cps="", fast="", slow="", cost="")
            if run is not None:
                demo = record(game, NoModel(), run, FS, rng, timing)
                if demo is not None and demo.verified:
                    demo.save(runs / a.run / "demos" / f"{_safe(name)}_{lid}.npz")
                    stats = rhythm_mod.stats(demo.actions, DPS, rh)
                else:
                    run, info["how"] = None, info["how"] + " (recording replay didn't win)"
            row = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), tag=a.tag, id=lid, name=name,
                       imported=int(run is not None), how=info["how"], attempts=info["attempts"],
                       repairs=info["repairs"], seconds=round(time.time() - t0, 1),
                       decisions=len(run) if run is not None else "", presses_per_s=stats["cps"],
                       fast=stats["fast"], slow=stats["slow"], rhythm_cost=stats["cost"],
                       plan_presses_per_s=r.get("presses_per_s", ""))
            new = not table.exists()
            with open(table, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                w.writerow(row)
            el = time.time() - t_all
            left = el / (n + 1) * (len(rows) - n - 1)
            print(f"[gdimport] {n + 1}/{len(rows)} {bar((n + 1) / len(rows), 16)} {name}: "
                  f"{'IMPORTED' if run is not None else 'not imported'} ({info['how']}, {info['attempts']} replays, "
                  f"{info['repairs']} repairs, {row['seconds'] / 60:.1f} min) | ~{hm(left / 60)} left", flush=True)
    finally:
        server.close() if hasattr(server, "close") else None
        if started_gd:
            for pid in gd_pids(a.port):
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
