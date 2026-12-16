"""Held-out sight-reading exam: the generalist plays each level of levels/heldout.json once,
greedily, from 0%, in GD. No search, no demos, no time input: the number that measures the goal
(superhuman sight-reading). Results append to <runs>/exams/heldout.csv with the generalist's
training steps and level count, so repeated exams form a learning curve.

    python -m gdzero exam --port 27970          # GD launched with the autopilot args on that port
    python -m gdzero exam --list                # the curve so far

The held-out levels are never harvested (campaign.Ladder excludes them), so the generalist has
never seen them.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import protocol as P
from . import sightread
from .actor import Actor
from .env import GameServer
from .model import build_model

MAX_TICKS = 240 * 600  # 10 min of game time: a looping level ends here


def heldout(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["levels"]


def show(out: Path) -> None:
    if not out.exists():
        print(f"no exams yet ({out})")
        return
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    runs: dict[str, list[dict]] = {}
    for r in rows:
        runs.setdefault(r["exam"], []).append(r)
    for exam, rs in runs.items():
        pct = [float(r["pct"]) for r in rs if r["pct"] != ""]
        print(f"{exam}  generalist {rs[0]['steps']} steps / {rs[0]['levels_trained']} levels: "
              f"mean {np.mean(pct):.1f}%, median {np.median(pct):.1f}%, {len(pct)} levels | "
              + " ".join(f"{r['tier']}:{float(r['pct']):.0f}" for r in rs if r["pct"] != ""))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="gdzero exam", description=__doc__.split("\n")[0])
    ap.add_argument("--runs-dir", default=str(sightread.default_runs_dir()))
    ap.add_argument("--model", default="", help="default: <runs>/generalist/generalist.pt")
    ap.add_argument("--levels", default=str(Path(__file__).resolve().parent.parent / "levels" / "heldout.json"))
    ap.add_argument("--port", type=int, default=27970)
    ap.add_argument("--attempts", type=int, default=1, help="greedy attempts per level (GD is deterministic: 1)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out", default="", help="results CSV (default: <runs>/exams/<levels stem>.csv)")
    a = ap.parse_args(argv)
    runs = Path(a.runs_dir)
    out = Path(a.out) if a.out else runs / "exams" / (Path(a.levels).stem + ".csv")  # heldout.csv for the real exam
    if a.list:
        show(out)
        return

    torch.set_num_threads(2)
    path = Path(a.model) if a.model else sightread.model_path(runs)
    data = torch.load(path, map_location="cpu", weights_only=False)
    net = build_model(data["config"])
    net.load_state_dict(data["model"])
    actor = Actor(data["config"], torch.device("cpu"), trace=True)
    actor.load_from(net)
    steps, n_levels = data.get("steps", 0), len(data.get("levels", []))
    exam_id = time.strftime("%Y-%m-%d %H:%M")
    print(f"[exam] {path.name}: {steps} steps, {n_levels} levels trained", flush=True)

    todo = heldout(Path(a.levels))
    results: list[dict] = []
    server = GameServer(port=a.port)
    server.wait_for_game()
    idx, done_here, asked = 0, 0, False
    while idx < len(todo):
        cur = todo[idx]
        step = server.recv()
        if step.new_level and step.level and step.level.level_id != cur["id"]:
            if asked and step.level.level_id == 1:  # GD falls back to main level 1: download failed
                print(f"[exam] {cur['name']} ({cur['id']}): unavailable", flush=True)
                results.append(dict(cur, pct=""))
                idx, done_here, asked = idx + 1, 0, False
                if idx >= len(todo):
                    server.send(False)
                    break
                cur = todo[idx]
            server.send(False, P.CMD_LOAD_LEVEL, cur["id"])
            asked = True
            continue
        if step.level is None or step.level.level_id != cur["id"]:
            server.send(False, P.CMD_LOAD_LEVEL, cur["id"])  # not on the level yet
            asked = True
            continue
        if step.terminal:
            pct = 100.0 if step.won else float(step.percent)
            done_here += 1
            print(f"[exam] {cur['tier']:13s} {cur['name']}: {pct:.1f}%", flush=True)
            results.append(dict(cur, pct=round(pct, 2)))
            if done_here >= a.attempts:
                idx, done_here, asked = idx + 1, 0, False
                if idx < len(todo):
                    server.send(False, P.CMD_LOAD_LEVEL, todo[idx]["id"])
                    asked = True
                else:
                    server.send(False)
                continue
            server.send(False)
            continue
        p_hold, _ = actor.probs_value(sightread.prep_player(step.player), step.objects, step.num_objects)
        server.send(bool(p_hold > 0.5), P.CMD_RESET if step.tick >= MAX_TICKS else P.CMD_NONE)
    server.close()

    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["exam", "model", "steps", "levels_trained", "id", "name", "tier", "pct"])
        for r in results:
            w.writerow([exam_id, f"{path.parent.name}/{path.name}", steps, n_levels, r["id"], r["name"], r["tier"], r["pct"]])
    show(out)


if __name__ == "__main__":
    main()
