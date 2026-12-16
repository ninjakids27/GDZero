"""First-try curve: does a generalist trained on more levels play unseen levels better on its first try?

    python -m gdzero curve            run (or resume) unattended; log runs/curve/curve.log
    python -m gdzero curve --status   progress
    python -m gdzero curve --report   results so far (also runs/curve/report.md)
    python -m gdzero curve --stop

Models (nested training sets, picked from gen273's frozen 273 levels by sightread.subset, seed 0, so
the 10 are inside the 50, the 50 inside the 100, the 100 inside the 273):

    n0    random init (the floor)
    n10   10 levels, 20,000 steps     steps = max(20k, 700 per level): the same passes over the data
    n50   50 levels, 35,000 steps     for 50 and 100 as gen273 had (190k / 273 ~ 700 per level), so
    n100  100 levels, 70,000 steps    more data doesn't come with less training per level (the flaw of
    n273  runs/gen273 (190,000 steps) study gen1, which trained every size for 20k steps)

Each model plays the 20 held-out levels (levels/heldout.json, never trained on) once, greedily, from
0% (exam.py) in its own GD on --port, started for the exam and closed after it. Training runs one model
at a time on the GPU, after gen273 has finished; exams run as soon as a model is ready.
Results: runs/curve/exams.csv. Measure: % reached per level, compared level by level (paired).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

TRAINER = Path(__file__).resolve().parents[1]
ROOT = TRAINER.parent
RUNS = TRAINER / "runs"
DIR = RUNS / "curve"
LOG = DIR / "curve.log"
EXAMS = DIR / "exams.csv"
HELDOUT = TRAINER / "levels" / "heldout.json"
BASE = RUNS / "gen273"
SIZES = [10, 50, 100]
FULL_STEPS = 190_000


def steps_for(n: int) -> int:
    return max(20_000, 700 * n)


def model_dir(n: int) -> Path:
    return BASE if n == 273 else RUNS / f"curve-n{n}"


MODELS = [0] + SIZES + [273]


def say(msg: str) -> None:
    line = f"[curve {time.strftime('%H:%M')}] {msg}"
    print(line, flush=True)


def saved_steps(path: Path) -> int:
    if not path.exists():
        return -1
    import torch
    try:
        return int(torch.load(path, map_location="cpu", weights_only=False).get("steps", 0))
    except Exception:
        return -1


def prepare() -> None:
    from . import sightread
    from .model import build_model
    keys = json.loads((BASE / "levels.json").read_text())
    for n in SIZES:
        d = model_dir(n)
        d.mkdir(parents=True, exist_ok=True)
        f = d / "levels.json"
        if not f.exists():
            f.write_text(json.dumps(sorted(sightread.subset({k: k for k in keys}, n, 0)), indent=1))
    prev = set()
    for n in SIZES:  # nested, as the design says
        cur = set(json.loads((model_dir(n) / "levels.json").read_text()))
        assert prev <= cur and len(cur) == n, n
        prev = cur
    rnd = model_dir(0) / "generalist.pt"
    if not rnd.exists():
        import torch
        torch.manual_seed(0)
        sightread.save(build_model(sightread.CONFIG), rnd, [], 0, meta={"note": "random init (curve floor)"})


def exams_done() -> set[str]:
    if not EXAMS.exists():
        return set()
    rows = list(csv.DictReader(open(EXAMS, encoding="utf-8")))
    n = len(json.loads(HELDOUT.read_text())["levels"])
    by: dict[str, int] = {}
    for r in rows:
        by[r["model"]] = by.get(r["model"], 0) + 1
    return {m.split("/")[0] for m, c in by.items() if c >= n}


def model_ready(n: int) -> bool:
    target = FULL_STEPS if n == 273 else (0 if n == 0 else steps_for(n))
    return saved_steps(model_dir(n) / "generalist.pt") >= target


def gd_pids(port: int) -> list[int]:
    from .study import gd_pids as g
    return g(port)


def kill_gd(port: int) -> None:
    for pid in gd_pids(port):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def run_exam(n: int, port: int, py: str) -> bool:
    model = model_dir(n) / "generalist.pt"
    say(f"exam n{n}: starting GD on port {port}")
    kill_gd(port)
    subprocess.run(["bash", str(ROOT / "tools" / "autopilot.sh"), "--gd-only", "--run", "curve-exam", "--port", str(port),
                    "--level", "1"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(DIR / f"exam-n{n}.log", "a") as log:
        p = subprocess.Popen([py, "-u", "-m", "gdzero", "exam", "--runs-dir", str(RUNS), "--model", str(model),
                              "--port", str(port), "--out", str(EXAMS)], cwd=TRAINER, stdout=log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while p.poll() is None:
            if time.time() - t0 > 60 * 60:  # 20 levels take ~15 min
                p.kill()
            time.sleep(5)
    kill_gd(port)
    ok = model_dir(n).name in exams_done()
    say(f"exam n{n}: {'done' if ok else f'FAILED (rc {p.returncode}, see runs/curve/exam-n{n}.log)'}")
    return ok


def train(n: int) -> bool:
    out = model_dir(n).name
    say(f"training n{n}: {n} levels, {steps_for(n):,} steps (log runs/{out}/train.log)")
    with open(model_dir(n) / "train.log", "a") as log:
        p = subprocess.Popen(["bash", str(ROOT / "tools" / "linux" / "retrain.sh"), "run", out, str(steps_for(n))],
                             cwd=TRAINER, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        p.wait()
    ok = model_ready(n)
    say(f"training n{n}: {'done' if ok else 'FAILED'}")
    return ok


def gen273_done() -> bool:
    try:
        return f"finished at {FULL_STEPS}" in (BASE / "train.log").read_text() or model_ready(273)
    except OSError:
        return False


def run(a: argparse.Namespace) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / "curve.pid").write_text(str(os.getpid()))
    prepare()
    py = sys.executable

    def trainer_loop():
        while not gen273_done():
            time.sleep(60)
        for n in SIZES:
            if not model_ready(n):
                train(n)

    t = threading.Thread(target=trainer_loop, daemon=True)
    t.start()
    tries: dict[int, int] = {}
    while True:
        done = exams_done()
        todo = [n for n in MODELS if model_dir(n).name not in done and tries.get(n, 0) < 2]
        if not todo:
            break
        ready = [n for n in todo if model_ready(n)]
        if ready:
            n = ready[0]
            tries[n] = tries.get(n, 0) + 1
            run_exam(n, a.port, py)
        elif not t.is_alive() and gen273_done():
            break  # the remaining models failed to train
        else:
            time.sleep(60)
    write_report()
    say("finished: runs/curve/report.md")


def rows_by_model() -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    if not EXAMS.exists():
        return out
    for r in csv.DictReader(open(EXAMS, encoding="utf-8")):
        if r["pct"] != "":
            out.setdefault(r["model"].split("/")[0], {})[int(r["id"])] = float(r["pct"])
    return out


def write_report() -> str:
    res = rows_by_model()
    names = {model_dir(n).name: n for n in MODELS}
    lines = ["# First-try curve (held-out levels, one greedy attempt each)", "",
             "| model | levels | steps | mean % | median % | levels >= 5% | levels >= 20% | best |", "|---|---|---|---|---|---|---|---|"]
    for n in MODELS:
        r = res.get(model_dir(n).name)
        if not r:
            lines.append(f"| n{n} | {n} | {'random' if n == 0 else steps_for(n) if n != 273 else FULL_STEPS} | ... | | | | |")
            continue
        v = np.array(list(r.values()))
        lines.append(f"| n{n} | {n} | {0 if n == 0 else steps_for(n) if n != 273 else FULL_STEPS:,} | {v.mean():.1f} | "
                     f"{np.median(v):.1f} | {(v >= 5).sum()}/{len(v)} | {(v >= 20).sum()}/{len(v)} | {v.max():.1f} |")
    lines += ["", "Paired differences (same levels; 95% bootstrap CI of the mean difference, 10,000 resamples):", "",
              "| comparison | levels | mean diff (pp) | 95% CI | better / worse / same |", "|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for a, b in ((0, 10), (10, 50), (50, 100), (100, 273), (10, 273), (0, 273)):
        ra, rb = res.get(model_dir(a).name), res.get(model_dir(b).name)
        if not ra or not rb:
            continue
        ids = sorted(set(ra) & set(rb))
        d = np.array([rb[i] - ra[i] for i in ids])
        boots = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        lines.append(f"| n{b} vs n{a} | {len(ids)} | {d.mean():+.1f} | [{lo:+.1f}, {hi:+.1f}] | "
                     f"{(d > 0.5).sum()} / {(d < -0.5).sum()} / {(abs(d) <= 0.5).sum()} |")
    lines += ["", "A CI that excludes 0 in favour of the bigger set is evidence that more training levels transfer to "
              "unseen levels. One greedy attempt per level (GD is deterministic); one training seed per size.", ""]
    text = "\n".join(lines)
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / "report.md").write_text(text)
    return text


def status() -> str:
    done = exams_done()
    parts = []
    for n in MODELS:
        d = model_dir(n)
        if d.name in done:
            parts.append(f"n{n}: examined")
        elif model_ready(n):
            parts.append(f"n{n}: trained, exam pending")
        elif n in SIZES and (d / "train.log").exists():
            tail = [l for l in (d / "train.log").read_text().splitlines() if "step " in l][-1:]
            parts.append(f"n{n}: training {tail[0].strip() if tail else ''}")
        elif n == 273:
            tail = [l for l in (BASE / "train.log").read_text().splitlines() if "step " in l][-1:]
            parts.append(f"n273: gen273 {saved_steps(BASE / 'generalist.pt'):,} saved, {tail[0].strip() if tail else ''}")
        else:
            parts.append(f"n{n}: waiting")
    pid = DIR / "curve.pid"
    alive = pid.exists() and Path(f"/proc/{pid.read_text().strip()}").exists()
    return ("running" if alive else "not running") + "\n  " + "\n  ".join(parts)


def stop(port: int) -> None:
    pid = DIR / "curve.pid"
    if pid.exists():
        try:
            os.kill(int(pid.read_text()), signal.SIGTERM)
        except (OSError, ValueError):
            pass
    for n in SIZES:
        subprocess.run(["bash", str(ROOT / "tools" / "linux" / "retrain.sh"), "stop", model_dir(n).name], cwd=TRAINER)
    subprocess.run(["pkill", "-f", f"gdzero exam .*--port {port}"])
    kill_gd(port)
    print("stopped (finished models and exams are kept; `gdzero curve` resumes)")


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gdzero curve", description=__doc__.split("\n")[0])
    p.add_argument("--port", type=int, default=27994)
    p.add_argument("--status", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--stop", action="store_true")
    a = p.parse_args(argv)
    if a.status:
        print(status())
    elif a.report:
        print(write_report())
    elif a.stop:
        stop(a.port)
    else:
        run(a)
