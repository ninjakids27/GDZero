"""Rescue A/B (Dec 16): does the generalist make the rescue's frontier search faster than random timings?

    python -m gdzero rescueab setup         pick the levels, seed both arms' frontiers, freeze the model
    python -m gdzero rescueab run A|B       one arm: its own GD + a rescue-style harvest trainer (run as a job)
    python -m gdzero rescueab report        paired minutes to an exact run, per level -> report.md/.tex

Levels: the ones the rescue (`gdzero rescue`) harvested in 0.9-20 min (faster ones finish before the explorer
matters). Both arms start each level from the same saved partial run (the real part of gdsolver's plan) and run the
same trainer as the rescue, with a fixed 20-min limit per level (no extension). They differ only in what the
non-mutation search attempts use:
    A (random):  75% random timings, 25% per-level policy
    B (model):   25% random timings, 50% the generalist (sight-reader explorer), 25% per-level policy
Model: the best early-stopped curve generalist (runs/curve-n273s/best_fresh.pt), copied so it can't change mid-test.
Everything lives in runs/rescue-ab/ (one level deeper than runs/*/demos, so the extra demos don't enter training).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .curve import gd_pids, kill_gd
from .rescue import _safe
from .search import progress_x

TRAINER = Path(__file__).resolve().parents[1]
ROOT = TRAINER.parent
RUNS = TRAINER / "runs"
DIR = RUNS / "rescue-ab"
MODEL_SRC = RUNS / "curve-n273s" / "best_fresh.pt"
MINUTES = 20.0
FS = 4
ARMS = {"A": ["--frontier-random", "0.75", "--frontier-sight", "0"],
        "B": ["--frontier-random", "0.25", "--frontier-sight", "0.5"]}
PORTS = {"A": 27995, "B": 27996}


def say(msg: str) -> None:
    print(f"[rescueab {time.strftime('%H:%M')}] {msg}", flush=True)


def setup() -> None:
    camp = json.loads((RUNS / "solver-rescue" / "campaign.json").read_text())
    rated = json.loads((TRAINER / "levels" / "rated.json").read_text())
    by_id = {l["id"]: (t, l) for t, ls in rated["levels"].items() for l in ls}
    picked = []
    for r in camp["levels"]:
        part = RUNS / "solver-harvest" / "partial" / f"{r['id']}.npz"
        if (r.get("status") == "harvested" and 0.9 <= (r.get("exact_minutes") or 0) <= MINUTES
                and part.exists() and r["id"] in by_id):
            picked.append(dict(id=r["id"], name=r["name"], tier=r["tier"], rescue_minutes=r["exact_minutes"]))
    DIR.mkdir(parents=True, exist_ok=True)
    levels = {t: [] for t in rated["tiers"]}
    for p in picked:
        t, row = by_id[p["id"]]
        levels[t].append(row)
    (DIR / "levels.json").write_text(json.dumps(dict(tiers=rated["tiers"], levels=levels), indent=1))
    (DIR / "plan.json").write_text(json.dumps(dict(levels=picked, minutes=MINUTES, arms=ARMS,
                                                   model=str(MODEL_SRC)), indent=1))
    shutil.copy2(MODEL_SRC, DIR / "model.pt")
    for arm in ARMS:
        for p in picked:
            with np.load(RUNS / "solver-harvest" / "partial" / f"{p['id']}.npz") as d:
                acts, key, frac = d["actions"].astype(np.uint8), str(d["key"]), float(d["frac"])
            path = DIR / arm / "frontier" / f"{_safe(key)}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, actions=acts, x=progress_x(len(acts) * FS), pct=100.0 * frac, won=False, frame_skip=FS)
    say(f"{len(picked)} levels, model {MODEL_SRC} -> {DIR / 'model.pt'}; arms seeded")


def done_ids(arm: str) -> dict[int, dict]:
    try:
        camp = json.loads((DIR / arm / "campaign.json").read_text())
    except (OSError, ValueError):
        return {}
    return {r["id"]: r for r in camp.get("levels", []) if r.get("status") in ("harvested", "failed")}


def run(arm: str) -> None:
    plan = json.loads((DIR / "plan.json").read_text())
    ids = {p["id"] for p in plan["levels"]}
    port = PORTS[arm]
    kill_gd(port)
    say(f"arm {arm}: starting GD on port {port}")
    subprocess.run(["bash", str(ROOT / "tools" / "autopilot.sh"), "--gd-only", "--run", f"rescue-ab-{arm}",
                    "--port", str(port), "--level", "1"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    n = len(json.loads((DIR / "levels.json").read_text())["tiers"])
    cmd = [sys.executable, "-u", "-m", "gdzero", "train", "--run", arm, "--runs-dir", str(DIR), "--port", str(port),
           "--campaign", "ladder", "--harvest", "--ladder-file", str(DIR / "levels.json"),
           "--ladder-per-tier", "1000", "--ladder-minutes", ",".join([str(MINUTES)] * n),
           "--harvest-extend-pct", "101", "--clones", "0", "--snapshots", "24", "--gpu-share", "0.1",
           "--no-practice", "--generalist", str(DIR / "model.pt")] + ARMS[arm]
    t0 = time.time()
    with open(DIR / f"{arm}.log", "a") as log:
        p = subprocess.Popen(cmd, cwd=TRAINER, stdout=log, stderr=subprocess.STDOUT)
        try:
            while p.poll() is None:
                time.sleep(20)
                d = done_ids(arm)
                if ids <= set(d):
                    say(f"arm {arm}: all {len(ids)} levels done")
                    break
                if time.time() - t0 > (len(ids) * MINUTES + 60) * 60:
                    say(f"arm {arm}: time cap reached ({len(set(d) & ids)} of {len(ids)} done)")
                    break
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(30)
                except subprocess.TimeoutExpired:
                    p.kill()
            kill_gd(port)
    say(f"arm {arm}: finished in {(time.time() - t0) / 60:.0f} min")


def report() -> str:
    plan = json.loads((DIR / "plan.json").read_text())
    a, b = done_ids("A"), done_ids("B")

    def minutes(r):  # failed or missing = censored at the limit
        if r is None:
            return None
        return float(r["exact_minutes"]) if r.get("status") == "harvested" and r.get("exact_minutes") is not None else MINUTES

    rows, diffs, ratios = [], [], []
    for p in plan["levels"]:
        ma, mb = minutes(a.get(p["id"])), minutes(b.get(p["id"]))
        rows.append((p, ma, mb, (b.get(p["id"]) or {}).get("exact_by", "")))
        if ma is not None and mb is not None:
            diffs.append(mb - ma)
            ratios.append(np.log(max(mb, 0.05) / max(ma, 0.05)))
    lines = ["# Rescue A/B: random timings vs the generalist as the search explorer (Dec 16)", "",
             f"{len(plan['levels'])} levels the rescue harvested in 0.9-20 min; both arms start from the same partial "
             f"run; {MINUTES:.0f}-min limit (failed = {MINUTES:.0f}). A: 75% random timings / 25% policy. B: 25% random "
             f"/ 50% generalist ({Path(plan['model']).parent.name}, best fresh-set checkpoint) / 25% policy.", "",
             "| level | tier | rescue (min) | A random (min) | B model (min) | B's run found by |",
             "|---|---|---|---|---|---|"]
    f = lambda v: "-" if v is None else (f"{v:.1f}" if v < MINUTES else "failed")
    for p, ma, mb, by in rows:
        lines.append(f"| {p['name'].strip()} | {p['tier']} | {p['rescue_minutes']:.1f} | {f(ma)} | {f(mb)} | {by} |")
    if diffs:
        d = np.array(diffs)
        rng = np.random.default_rng(0)
        r = np.array(ratios)
        boot = [np.exp(rng.choice(r, len(r)).mean()) for _ in range(10000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        lines += ["", f"**Paired over {len(d)} levels:** total minutes A {sum(x[1] for x in rows if x[1] is not None and x[2] is not None):.1f} "
                  f"vs B {sum(x[2] for x in rows if x[1] is not None and x[2] is not None):.1f}; "
                  f"B faster on {(d < 0).sum()}, slower on {(d > 0).sum()}; "
                  f"time ratio B/A (geometric mean) {np.exp(r.mean()):.2f} [95% CI {lo:.2f}, {hi:.2f}] "
                  f"(< 1 = the model makes search faster)."]
    text = "\n".join(lines) + "\n"
    (DIR / "report.md").write_text(text)
    try:
        from .texreport import write_tex
        write_tex(text, DIR / "report.tex")
    except Exception as e:
        print(f"(no .tex: {e})")
    return text


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="gdzero rescueab", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["setup", "run", "report"])
    ap.add_argument("arm", nargs="?", choices=list(ARMS))
    a = ap.parse_args(argv)
    if a.what == "setup":
        setup()
    elif a.what == "run":
        if not a.arm:
            ap.error("run needs an arm: A or B")
        run(a.arm)
    else:
        print(report())


if __name__ == "__main__":
    main()
