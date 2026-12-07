"""Exactness check: replay every saved exact run (<run>/demos/*.npz) in the game and report
whether it still reaches 100%.

    python -m gdzero verify --run campaign --levels 1-7 --port 27942

Use it after any mod change that could touch the simulation (e.g. --geode:gdzero-fast-visuals):
GD is deterministic, so a saved 0-100% run must still win. The mod plays each run itself
(protocol v4 replay), so a whole level takes a second or two in turbo. Launch GD with the
autopilot arguments pointing at the same port and at the first level of the list.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from . import protocol as P
from .campaign import MAIN_LEVELS, parse_levels
from .distill import Demo
from .env import GameServer


def _safe(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", key).strip("_") or "level"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="gdzero verify", description=__doc__.split("\n")[0])
    p.add_argument("--run", default="campaign")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--levels", default="1-7", help='main level IDs, e.g. "1-7"')
    p.add_argument("--port", type=int, default=27942)
    p.add_argument("--repeats", type=int, default=2, help="replays per level")
    a = p.parse_args(argv)

    demos = Path(a.runs_dir) / a.run / "demos"
    todo = parse_levels(a.levels)
    results: dict[int, list[str]] = {}
    server = GameServer(port=a.port)
    server.wait_for_game()
    demo: Demo | None = None
    lid, done_here, asked = None, 0, None
    while todo or asked is not None:
        step = server.recv()
        if step.new_level and step.level:
            lid, done_here, asked = step.level.level_id, 0, None
            key = step.level.key
            path = demos / f"{_safe(key)}.npz"
            demo = Demo.load(path) if path.exists() else None
            if demo is not None and demo.frame_skip != step.level.frame_skip:
                print(f"[verify] {key}: run recorded at {demo.frame_skip} ticks/decision, game uses "
                      f"{step.level.frame_skip}; skipping", flush=True)
                demo = None
            if lid not in todo or demo is None:
                if demo is None and lid in todo:
                    print(f"[verify] {key}: no saved run", flush=True)
                    todo.remove(lid)
                nxt = todo[0] if todo else None
                if nxt is None:
                    break
                asked = nxt
                server.send(False, P.CMD_LOAD_LEVEL, nxt)
                continue
        if step.terminal:
            name = MAIN_LEVELS.get(lid, str(lid))
            r = "WON" if step.won else f"died at {step.percent:.1f}%"
            results.setdefault(lid, []).append(r)
            print(f"[verify] {name} ({lid}): {r}", flush=True)
            done_here += 1
            if done_here >= a.repeats and lid in todo:
                todo.remove(lid)
                if todo:
                    asked = todo[0]
                    server.send(False, P.CMD_LOAD_LEVEL, todo[0])
                    continue
                server.send(False)
                break
            server.send(False)
            continue
        if step.tick == 0 and demo is not None and lid in todo:
            acts = np.asarray(demo.actions, np.uint8)
            server.send(bool(acts[0]), replay=acts[1:].tobytes())
        else:
            server.send(False)  # past the end of the run: nothing left to replay
    ok = all(all(r == "WON" for r in rs) for rs in results.values()) and results
    print(f"[verify] {'ALL EXACT' if ok else 'MISMATCH'}: " +
          ", ".join(f"{MAIN_LEVELS.get(l, l)} {'/'.join(rs)}" for l, rs in results.items()), flush=True)
    server.close()


if __name__ == "__main__":
    main()
