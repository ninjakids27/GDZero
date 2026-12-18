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
    say("finished: runs/curve/report.tex (and .md)")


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
    for set_ in SETS:
        for part in (offline_table(set_), steps_table(set_)):
            if part:
                lines += ["", part]
    text = "\n".join(lines)
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / "report.md").write_text(text)
    try:  # LaTeX version (the user reads .tex, Dec 16); never let it break the report
        from .texreport import write_tex
        write_tex(text, DIR / "report.md")
    except Exception as e:
        print(f"[report] .tex not written: {e}", flush=True)
    return text


SETS = ("heldout", "fresh")


def csv_path(kind: str, set_: str) -> Path:
    """kind 'offline' (finished models) or 'steps' (checkpoints during training); set_ 'heldout' or 'fresh'."""
    if kind == "offline":
        return DIR / ("offline.csv" if set_ == "heldout" else f"offline_{set_}.csv")
    return DIR / f"{set_}_vs_steps.csv"


def heldout_demos() -> dict[str, Path]:
    """Exact runs of held-out levels (the transfer test's teacher demos). No model trains on these levels
    (sightread.training_demos excludes every levels/heldout.json id)."""
    held = {int(l["id"]) for l in json.loads(HELDOUT.read_text())["levels"]}
    out: dict[str, Path] = {}
    for run in ("transfer-teachers", "transfer-rescue"):
        for f in sorted((RUNS / run / "demos").glob("*.npz")):
            try:
                lid = int(f.stem.rsplit("_", 1)[1])
            except (IndexError, ValueError):
                continue
            if lid in held and str(lid) not in out:
                out[str(lid)] = f
    return out


def fresh_demos() -> dict[str, Path]:
    """Every level with an exact run that no curve model trained on: gen273 froze its 273 levels on Dec 15
    17:13 and n10/n50/n100 are subsets of them, so everything harvested since is unseen by all of them. Frozen
    now on first use (runs/curve/fresh.json), so later harvests don't change the set mid-experiment."""
    from . import sightread
    f = DIR / "fresh.json"
    if f.exists():
        keep = set(json.loads(f.read_text()))
        return {k: v for k, v in sightread.training_demos(RUNS, include_test=True).items() if k in keep}
    froze = json.loads((BASE / "levels.json").read_text())
    ids = {sightread.level_id_of(k) for k in froze}
    out = {k: v for k, v in sightread.training_demos(RUNS, include_test=True).items()
           if k not in froze and sightread.level_id_of(k) not in ids}
    DIR.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(sorted(out), indent=1))
    return out


def demo_set(set_: str):
    import torch
    from . import sightread
    demos = heldout_demos() if set_ == "heldout" else fresh_demos()
    # memory-mapped (the fresh set is ~170 levels: ~7 GB of objects in RAM otherwise)
    return sightread.DemoSet(demos, torch.device("cpu"), mmap_dir=sightread.demo_cache_dir(RUNS))


def offline(device: str = "cpu", set_: str = "heldout") -> str:
    """Score every finished model on a set of unseen levels' exact runs, offline (archbench's metrics, greedy
    per-decision predictions vs the run's inputs; no GD). Finer-grained than the one-attempt exam: the exam
    mostly ends in the first 1-3%, this scores every decision of every run. Raw labels and cleaned labels
    (clean.py: provably no-op presses dropped). Paired over the same levels."""
    import torch
    torch.set_num_threads(4)
    ds = demo_set(set_)
    if not len(ds):
        return f"no {set_} demos yet"
    rows = []
    for n in MODELS:
        path = model_dir(n) / "generalist.pt"
        if not path.exists() or not model_ready(n):  # a periodic checkpoint of a run still training: not the model
            continue
        rows += score_file(path, f"n{n}", ds, device)
    with open(csv_path("offline", set_), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return offline_table(set_)


def score_file(path: Path, name: str, ds, device: str = "cpu") -> list[dict]:
    """One model file scored on every run of a demo set (raw and clean labels)."""
    import torch
    from . import archbench
    from .model import build_model
    data = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(dict(data["config"])).to(device)
    model.load_state_dict(data["model"])
    ds.history = list(data["config"].get("history", []))
    rows = []
    for lvl, d in zip(ds.names, ds.data):
        pred = archbench.predict_level(model, d, ds)  # once per run, scored against both label sets
        for labels in ("actions", "clean_actions"):
            s = archbench.score_pred(pred, d[labels].cpu().numpy())
            rows.append(dict(model=name, steps=data.get("steps", 0), level=lvl, labels=labels,
                             states=len(d["actions"]), **{k: round(v, 4) for k, v in s.items()}))
    return rows


# Extra models the tracker scores (not part of the exam curve). n273s (Dec 16): gen273's 273 levels from a random
# init for 35k steps, n50's budget: at equal steps, do more levels still help on unseen levels? (n50 at 20k steps
# scored 0.633 on the fresh set, gen273 at 190k 0.635.)
TRACK_EXTRA = {"n273s": RUNS / "curve-n273s"}


def keep_best(name: str, folder: Path, scored: Path, rows: list) -> None:
    """Early stopping: keep the checkpoint with the best fresh-set balanced accuracy (raw labels) as
    <folder>/best_fresh.pt (+ .json with its steps and score). Note the selection uses the fresh set: report the
    kept model on the held-out runs / GD exam, not on fresh."""
    import shutil
    score = float(np.mean([r["bal_acc"] for r in rows if r["labels"] == "actions"]))
    meta = folder / "best_fresh.json"
    try:
        best = json.loads(meta.read_text())["bal_acc"] if meta.exists() else -1.0
    except (OSError, ValueError, KeyError):
        best = -1.0
    if score <= best:
        return
    tmp = folder / "best_fresh.pt.tmp"
    shutil.copy2(scored, tmp)
    os.replace(tmp, folder / "best_fresh.pt")
    mtmp = meta.with_suffix(".json.tmp")
    mtmp.write_text(json.dumps({"steps": rows[0]["steps"], "bal_acc": round(score, 4)}) + "\n")
    os.replace(mtmp, meta)
    say(f"track: {name} best on fresh so far ({score:.3f} at {rows[0]['steps']:,} steps) -> {folder.name}/best_fresh.pt")


def track(every_min: float, device: str) -> None:
    """Unseen-level skill against training steps: every `every_min` minutes, each curve model with a new step
    count (training or finished) is scored on both sets; rows go to <set>_vs_steps.csv.
    Question (Dec 16): n50 after 2,108 steps scored like gen273 after 190,000 on unseen levels. Does that skill
    come early and then stay flat (or fall) while the training levels are memorised?"""
    import shutil
    sets = {s: demo_set(s) for s in SETS}
    seen = {s: set() for s in SETS}
    for s in SETS:
        if csv_path("steps", s).exists():
            seen[s] = {(r["model"], int(r["steps"])) for r in csv.DictReader(open(csv_path("steps", s)))}
    while True:
        todo = [(f"n{n}", model_dir(n)) for n in MODELS] + list(TRACK_EXTRA.items())
        for name, folder in todo:
            path = folder / "generalist.pt"
            st = saved_steps(path)
            if st < 0 or all((name, st) in seen[s] for s in SETS):
                continue
            tmp = DIR / f".track-{name}.pt"
            try:
                shutil.copy2(path, tmp)  # a stable copy: the trainer may replace the file meanwhile
            except OSError as e:
                say(f"track: {name} not copied ({e})")
                continue
            for s, ds in sets.items():
                if (name, st) in seen[s]:
                    continue
                try:
                    rows = score_file(tmp, name, ds, device)
                except Exception as e:
                    say(f"track: {name} not scored on {s} ({e})")
                    continue
                seen[s].add((name, rows[0]["steps"]))
                out = csv_path("steps", s)
                new = not out.exists()
                with open(out, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    if new:
                        w.writeheader()
                    w.writerows(rows)
                if s == "fresh":
                    keep_best(name, folder, tmp, rows)
                c = [r for r in rows if r["labels"] == "clean_actions"]
                say(f"track: {name} at {rows[0]['steps']:,} steps on {s} ({len(c)} levels): bal-acc "
                    f"{np.mean([r['bal_acc'] for r in c]):.3f}, mistakes/10s {np.mean([r['mistakes_10s'] for r in c]):.1f}")
        time.sleep(every_min * 60)


def steps_table(set_: str = "heldout") -> str:
    path = csv_path("steps", set_)
    if not path.exists():
        return ""
    rows = [r for r in csv.DictReader(open(path)) if r["labels"] == "clean_actions"]
    by: dict[tuple, list] = {}
    for r in rows:
        by.setdefault((r["model"], int(r["steps"])), []).append(r)
    nlev = len({r["level"] for r in rows})
    lines = [f"## Unseen-level skill against training steps: {set_} set ({nlev} levels, clean labels)", "",
             "| model | steps | bal. acc | onset F1 | mistakes/10s |", "|---|---|---|---|---|"]
    for (m, st), rs in sorted(by.items(), key=lambda kv: (int("".join(c for c in kv[0][0] if c.isdigit()) or 0), kv[0][0], kv[0][1])):
        lines.append(f"| {m} | {st:,} | {np.mean([float(r['bal_acc']) for r in rs]):.3f} | "
                     f"{np.mean([float(r['onset_f1']) for r in rs]):.3f} | {np.mean([float(r['mistakes_10s']) for r in rs]):.1f} |")
    return "\n".join(lines) + "\n"


def offline_table(set_: str = "heldout") -> str:
    path = csv_path("offline", set_)
    if not path.exists():
        return ""
    rows = list(csv.DictReader(open(path)))
    names = [f"n{n}" for n in MODELS if any(r["model"] == f"n{n}" for r in rows)]
    what = ("the held-out exam levels' exact runs" if set_ == "heldout" else
            "levels harvested after gen273's levels were frozen (no curve model trained on them)")
    lines = [f"## Offline, {set_} set: {what} ({len({r['level'] for r in rows})} levels, no GD)", "",
             "Greedy per-decision predictions of each model vs the run's inputs. Mistakes per 10 s: missed or extra "
             "press starts (+-2 decisions); lower is better. Balanced accuracy: mean of hold and release recall "
             "(0.5 = chance). Clean labels: provably no-op presses removed (clean.py).", "",
             "| model | steps | mistakes/10s (raw) | mistakes/10s (clean) | onset F1 (clean) | bal. acc (clean) |",
             "|---|---|---|---|---|---|"]
    get = lambda m, lab, k: np.array([float(r[k]) for r in rows if r["model"] == m and r["labels"] == lab])
    for m in names:
        st = next(r["steps"] for r in rows if r["model"] == m)
        lines.append(f"| {m} | {int(st):,} | {get(m, 'actions', 'mistakes_10s').mean():.1f} | "
                     f"{get(m, 'clean_actions', 'mistakes_10s').mean():.1f} | {get(m, 'clean_actions', 'onset_f1').mean():.3f} | "
                     f"{get(m, 'clean_actions', 'bal_acc').mean():.3f} |")
    lines += ["", "Paired (same levels, clean labels; 95% bootstrap CI of the mean difference; negative mistakes = better):", "",
              "| comparison | mistakes/10s diff | 95% CI | bal. acc diff | 95% CI | levels better / worse |",
              "|---|---|---|---|---|---|"]
    rng = np.random.default_rng(0)

    def ci(d):
        b = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
        return np.percentile(b, [2.5, 97.5])

    idx = {(r["model"], r["level"]): r for r in rows if r["labels"] == "clean_actions"}
    for a, b in ((0, 10), (10, 50), (50, 100), (100, 273), (0, 273), (10, 273)):
        ma, mb = f"n{a}", f"n{b}"
        if ma not in names or mb not in names:
            continue
        lv = sorted({l for (m, l) in idx if m == ma} & {l for (m, l) in idx if m == mb})
        pick = lambda m, k: np.array([float(idx[(m, l)][k]) for l in lv])
        dm = pick(mb, "mistakes_10s") - pick(ma, "mistakes_10s")
        db = pick(mb, "bal_acc") - pick(ma, "bal_acc")
        (l1, h1), (l2, h2) = ci(dm), ci(db)
        lines.append(f"| {mb} vs {ma} | {dm.mean():+.1f} | [{l1:+.1f}, {h1:+.1f}] | {db.mean():+.3f} | [{l2:+.3f}, {h2:+.3f}] | "
                     f"{(db > 0.005).sum()} / {(db < -0.005).sum()} |")
    return "\n".join(lines) + "\n"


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
    p.add_argument("--track", type=float, default=0, help="every N minutes, score each curve model's newest "
                   "checkpoint on the held-out runs (runs/curve/heldout_vs_steps.csv); runs until stopped")
    p.add_argument("--device", default="cuda", help="--track / --offline scoring device")
    p.add_argument("--offline", action="store_true", help="score every finished model on the held-out levels' exact "
                   "runs, offline (no GD), then rewrite the report")
    a = p.parse_args(argv)
    if a.status:
        print(status())
    elif a.report:
        print(write_report())
    elif a.track:
        track(a.track, a.device)
    elif a.offline:
        for set_ in SETS:
            print(offline(a.device, set_))
        write_report()
    elif a.stop:
        stop(a.port)
    else:
        run(a)
