"""Transfer test: does the generalist make *new* levels faster to learn?

    python -m gdzero transfer prepare              teacher demos for the test levels (needs the solver GD:
                                                   the main solver harvest must be stopped)
    python -m gdzero transfer run [--model PATH]   both arms side by side, then the report
    python -m gdzero transfer report               the paired comparison (also --status, --stop)
    python -m gdzero transfer auto                 unattended: prepare once the solver harvest has finished,
                                                   run once the model's training (tools/linux/retrain.sh) has

Design (Dec 15, the user's idea made paired): the 10 easiest held-out levels (levels/heldout.json,
easy..insane, never trained on by any model) are each learned twice by the legit setup (no time
input, held flag zeroed, beaten = a greedy 0-100% exam of the network alone):
  arm A: every level's network starts from the generalist (--model, default runs/gen273),
  arm B: every level's network starts random (--generalist none).
Both arms get the same teacher demo per level (a solver/rescue exact run, made by `prepare`) and the
same time limit, so the level's difficulty cancels in the difference. Transfer = A beats levels in
fewer minutes/attempts than B. A's first look (greedy % before any training on the level) is the
sight-reading score on the same levels.

Teacher demos live in runs/transfer-teachers/demos and runs/transfer-rescue/demos; held-out ids are
excluded from every training set (sightread.find_demos), so they never leak into a generalist.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import gdimport

TRAINER = Path(__file__).resolve().parents[1]
TIERS = ["easy", "normal", "hard", "harder", "insane"]
ARMS = {"A": 27992, "B": 27993}


def proc_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def pid_of(path: Path) -> int:
    try:
        return int(path.read_text().strip() or 0)
    except (OSError, ValueError):
        return 0


def test_levels() -> list[dict]:
    held = json.loads((TRAINER / "levels" / "heldout.json").read_text())["levels"]
    return [dict(id=int(l["id"]), name=l["name"], tier=l["tier"]) for l in held if l["tier"] in TIERS]


def teacher(runs: Path, lid: int) -> Path | None:
    for run in ("transfer-teachers", "transfer-rescue"):
        found = sorted((runs / run / "demos").glob(f"*_{lid}.npz"))
        if found:
            return found[0]
    return None


def py(*args: str, log: Path | None = None) -> subprocess.Popen:
    out = open(log, "a") if log else subprocess.DEVNULL
    return subprocess.Popen([sys.executable, "-u", "-m", "gdzero", *args], cwd=TRAINER, stdout=out,
                            stderr=subprocess.STDOUT)


# ---- prepare: teacher demos -------------------------------------------------------------------
def prepare(runs: Path, folder: Path) -> None:
    if proc_alive(pid_of(runs / "solver-harvest" / "harvest.pid")):
        raise SystemExit("the solver harvest is running and owns the solver GD: stop it first "
                         "(tools/linux/harvest.sh stop), then run prepare")
    levels = test_levels()
    (folder / "levels.json").write_text(json.dumps(dict(levels=levels), indent=1))
    print(f"[transfer] solving {len(levels)} test levels with the solver (10 min each at most)...", flush=True)
    p = py("solveharvest", "--run", "transfer-teachers", "--level-file", str(folder / "levels.json"),
           "--minutes", "10", "--port", "27992", log=runs / "transfer-teachers.log")
    p.wait()
    print("[transfer] rescuing plans that died part-way (frontier search, 20 min each at most)...", flush=True)
    p = py("rescue", "--harvest-run", "transfer-teachers", "--run", "transfer-rescue", "--port", "27993",
           "--min-pct", "10", "--minutes", "20", log=runs / "transfer-rescue.log")
    p.wait()
    have = [l for l in levels if teacher(runs, l["id"])]
    print(f"[transfer] teacher demos for {len(have)}/{len(levels)} levels: "
          + ", ".join(l["name"] for l in have), flush=True)


# ---- run: both arms -----------------------------------------------------------------------------
def arm_cmd(runs: Path, folder: Path, arm: str, model: str, minutes: float) -> list[str]:
    return ["train", "--run", f"transfer-{arm}", "--runs-dir", str(runs), "--port", str(ARMS[arm]),
            "--legit", "--generalist", model if arm == "A" else "none", "--no-practice",
            "--campaign", "ladder", "--ladder-file", str(folder / "ladder.json"), "--ladder-per-tier", "1000",
            "--ladder-rounds", "1", "--ladder-minutes", str(minutes), "--level-budget", "0",
            "--policy-first-look", "--no-sightread-exam", "--clones", "0", "--snapshots", "24",
            "--gpu-share", "0.5"]


def campaign(runs: Path, arm: str) -> dict:
    try:
        return json.loads((runs / f"transfer-{arm}" / "campaign.json").read_text())
    except (OSError, ValueError):
        return {}


def arm_done(runs: Path, arm: str, n: int) -> bool:
    data = campaign(runs, arm)
    rows = data.get("levels", [])
    finished = [r for r in rows if r["status"] in ("beaten", "failed", "unavailable")]
    return bool(data.get("ladder", {}).get("done")) or (len(finished) >= n > 0)


def run(runs: Path, folder: Path, model: str, minutes: float) -> None:
    levels = [l for l in test_levels() if teacher(runs, l["id"])]
    if not levels:
        raise SystemExit("no teacher demos yet: run `gdzero transfer prepare` first")
    if not Path(model).exists():
        raise SystemExit(f"no model at {model}")
    # One tier holding every test level: the ladder tries them all once, in one batch.
    (folder / "ladder.json").write_text(json.dumps(dict(tiers=["test"], levels=dict(test=[
        dict(id=l["id"], name=l["name"], length=0) for l in levels])), indent=1))
    (folder / "arms.json").write_text(json.dumps(dict(model=model, minutes=minutes, levels=levels,
                                                      started=time.strftime("%Y-%m-%d %H:%M")), indent=1))
    procs = {}
    for arm in ARMS:
        demos = runs / f"transfer-{arm}" / "demos"
        demos.mkdir(parents=True, exist_ok=True)
        for l in levels:  # the trainer looks for <safe "Name (id)">.npz = the teacher's file name
            src = teacher(runs, l["id"])
            if not (demos / src.name).exists():
                shutil.copy2(src, demos / src.name)
        if not gdimport.gd_pids(ARMS[arm]):
            gdimport.start_gd(ARMS[arm], 1)
        procs[arm] = py(*arm_cmd(runs, folder, arm, model, minutes), log=runs / f"transfer-{arm}.log")
        (folder / f"arm{arm}.pid").write_text(str(procs[arm].pid))
        print(f"[transfer] arm {arm} started (pid {procs[arm].pid}, port {ARMS[arm]}), "
              f"log runs/transfer-{arm}.log", flush=True)
    while procs:
        time.sleep(30)
        for arm in list(procs):
            if procs[arm].poll() is not None or arm_done(runs, arm, len(levels)):
                stop_arm(folder, arm)
                procs.pop(arm)
                print(f"[transfer] arm {arm} finished", flush=True)
        status(runs, folder)
    report(runs, folder)


def stop_arm(folder: Path, arm: str) -> None:
    pid = pid_of(folder / f"arm{arm}.pid")
    if proc_alive(pid):
        os.kill(pid, signal.SIGTERM)
        for _ in range(40):
            if not proc_alive(pid):
                break
            time.sleep(0.5)
        if proc_alive(pid):
            os.kill(pid, signal.SIGKILL)
    for gd in gdimport.gd_pids(ARMS[arm]):
        try:
            os.kill(gd, signal.SIGTERM)
        except OSError:
            pass


# ---- report -------------------------------------------------------------------------------------
def rows_of(runs: Path, cap: float) -> list[dict]:
    a, b = ({r["id"]: r for r in campaign(runs, arm).get("levels", [])} for arm in ("A", "B"))
    out = []
    for lid in sorted(set(a) & set(b)):
        ra, rb = a[lid], b[lid]
        if ra["status"] not in ("beaten", "failed") or rb["status"] not in ("beaten", "failed"):
            continue
        m = lambda r: float(r.get("beaten_minutes") or cap) if r["status"] == "beaten" else cap
        out.append(dict(name=ra["name"], tier=next((l["tier"] for l in test_levels() if l["id"] == lid), "?"),
                        a=m(ra), b=m(rb), a_beaten=ra["status"] == "beaten", b_beaten=rb["status"] == "beaten",
                        a_att=ra.get("beaten_attempts", ""), b_att=rb.get("beaten_attempts", ""),
                        first_look=ra.get("first_look", "")))
    return out


def report(runs: Path, folder: Path) -> None:
    meta = json.loads((folder / "arms.json").read_text()) if (folder / "arms.json").exists() else {}
    cap = 2 * float(meta.get("minutes", 30))  # a level not beaten counts as the arm's whole time limit
    rows = rows_of(runs, cap)
    lines = [f"# Transfer test ({meta.get('started', '?')})", "",
             f"Arm A starts every level from `{meta.get('model', '?')}`; arm B from a random network. Same "
             f"teacher demo, legit setup, {cap:.0f} min limit (a level not beaten counts as {cap:.0f}). "
             "Minutes = measured training until the first greedy 0-100% exam pass.", "",
             "| level | tier | A first look % | A min | B min | A attempts | B attempts |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        fmt = lambda v, ok: f"{v:.1f}" if ok else f"> {v:.0f} (not beaten)"
        lines.append(f"| {r['name']} | {r['tier']} | {r['first_look']} | {fmt(r['a'], r['a_beaten'])} | "
                     f"{fmt(r['b'], r['b_beaten'])} | {r['a_att']} | {r['b_att']} |")
    if len(rows) >= 2:
        d = np.array([r["a"] - r["b"] for r in rows])
        rng = np.random.default_rng(0)
        boot = [rng.choice(d, len(d)).mean() for _ in range(10000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        faster = sum(x < 0 for x in d)
        lines += ["", f"**A - B: {d.mean():+.1f} min per level** (95% bootstrap CI [{lo:+.1f}, {hi:+.1f}]); "
                      f"A faster on {faster}/{len(d)} levels. Negative = the generalist transfers. "
                      f"{'The interval excludes 0.' if hi < 0 or lo > 0 else 'The interval includes 0: not conclusive.'}"]
    text = "\n".join(lines) + "\n"
    (folder / "report.md").write_text(text)
    try:  # LaTeX version (the user reads .tex, Dec 16); never let it break the report
        from .texreport import write_tex
        write_tex(text, folder / "report.md")
    except Exception as e:
        print(f"[report] .tex not written: {e}", flush=True)
    print(text, flush=True)


def status(runs: Path, folder: Path) -> None:
    parts = []
    for arm in ARMS:
        rows = campaign(runs, arm).get("levels", [])
        won = sum(r["status"] == "beaten" for r in rows)
        done = sum(r["status"] in ("beaten", "failed") for r in rows)
        cur = next((r["name"] for r in rows if r["status"] in ("todo", "training", "exact")), "-")
        parts.append(f"arm {arm}: {won} beaten / {done} done, now {cur}")
    line = "transfer test | " + " | ".join(parts)
    (folder / "status.txt").write_text(line + "\n")


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gdzero transfer", description=__doc__.split("\n")[0])
    p.add_argument("cmd", nargs="?", default="report", choices=["prepare", "run", "report", "auto"])
    p.add_argument("--runs-dir", default=str(TRAINER / "runs"))
    p.add_argument("--model", default="", help="arm A's generalist (default runs/gen273/generalist.pt)")
    p.add_argument("--minutes", type=float, default=30.0, help="ladder time per level (beaten within twice that)")
    p.add_argument("--status", action="store_true")
    p.add_argument("--stop", action="store_true")
    a = p.parse_args(argv)
    runs = Path(a.runs_dir).resolve()
    folder = runs / "transfer"
    folder.mkdir(parents=True, exist_ok=True)
    if a.status:
        print((folder / "status.txt").read_text().strip() if (folder / "status.txt").exists() else "not started")
        return
    if a.stop:
        main_pid = pid_of(folder / "transfer.pid")
        if proc_alive(main_pid):
            os.kill(main_pid, signal.SIGTERM)
        for arm in ARMS:
            stop_arm(folder, arm)
        if proc_alive(pid_of(runs / "transfer-teachers" / "harvest.pid")):  # its cleanup stops the solver GD
            subprocess.run([sys.executable, "-m", "gdzero", "solveharvest", "--run", "transfer-teachers", "--port",
                            "27992", "--stop"], cwd=TRAINER, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run([sys.executable, "-m", "gdzero", "rescue", "--run", "transfer-rescue", "--port", "27993",
                        "--stop"], cwd=TRAINER, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("transfer test stopped")
        return
    if a.cmd == "report":
        report(runs, folder)
        return
    (folder / "transfer.pid").write_text(str(os.getpid()))
    if a.cmd == "auto":  # unattended: wait for the solver harvest to finish, prepare, wait for the model, run
        model = a.model or str(runs / "gen273" / "generalist.pt")
        say = lambda m: print(f"[transfer {time.strftime('%H:%M')}] {m}", flush=True)
        say("waiting for the solver harvest to finish (it owns the solver GD)")
        while "finished" not in ((runs / "solver-harvest" / "status.txt").read_text()
                                 if (runs / "solver-harvest" / "status.txt").exists() else ""):
            time.sleep(60)
        prepare(runs, folder)
        say("waiting for the generalist's training to finish")
        log = runs / Path(model).parent.name / "train.log"
        while "finished at" not in (log.read_text() if log.exists() else ""):
            time.sleep(60)
        run(runs, folder, model, a.minutes)
    elif a.cmd == "prepare":
        prepare(runs, folder)
    else:
        run(runs, folder, a.model or str(runs / "gen273" / "generalist.pt"), a.minutes)
