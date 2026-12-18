"""Retrain the generalist as the harvest adds levels (Dec 16; user: "we get the levels and train the model as well
for essentially free").

    python -m gdzero autotrain            loop; run it as a job:
                                          tools/linux/job.sh start train-generalist 15G $PY -u -m gdzero autotrain
    python -m gdzero autotrain --status   rounds so far and the round in progress

A round starts when the trainable levels (sightread.training_demos: never a test, validation, held-out or reserved
level) have grown by --new-levels since the last round (the first round starts at once). It trains a fresh
transformer (sightread.CONFIG) on all of them and scores it on the 40 validation levels (levels/testset.json, split
"val") every --eval-every steps; after --patience evaluations without a gain (or --max-steps) the round ends with
its best checkpoint (Dec 16: skill on unseen levels peaks early, 2k-15k steps, then memorisation sets in).
The best checkpoint is published to runs/generalist/generalist.pt only if it beats the published model on the
validation levels (runs/generalist/val.json); the rescue's search reloads that file at every level start, so a
better model reaches the harvest by itself. Each round's score on the 132 test levels (report only: never used for a
decision) goes to runs/autotrain/rounds.csv (+ report.md/.tex).
Resumable: the round in progress is checkpointed (model + optimizer) at every evaluation. The heat governor
(memwatch) may freeze this job while the GPU is hot; it resumes where it was.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import archbench, sightread
from .model import build_model

TRAINER = Path(__file__).resolve().parents[1]
RUNS = TRAINER / "runs"
DIR = RUNS / "autotrain"
STATE = DIR / "state.json"
ROUNDS = DIR / "rounds.csv"
PUBLISHED = RUNS / "generalist" / "generalist.pt"
PUBLISHED_VAL = RUNS / "generalist" / "val.json"


def say(msg: str) -> None:
    print(f"[autotrain {time.strftime('%H:%M')}] {msg}", flush=True)


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def scoring_set(split: str) -> sightread.DemoSet:
    ids = sightread.testset_ids(split)
    demos = {k: v for k, v in sightread.training_demos(RUNS, include_test=True).items()
             if sightread.level_id_of(k) in ids}
    return sightread.DemoSet(demos, torch.device("cpu"), mmap_dir=sightread.demo_cache_dir(RUNS))


def score(model, ds: sightread.DemoSet) -> float:
    """Mean balanced accuracy (raw labels) over the set's levels, greedy per decision (as curve/tracker)."""
    vals = []
    with torch.no_grad():
        for d in ds.data:
            pred = archbench.predict_level(model, d, ds)
            vals.append(archbench.score_pred(pred, d["actions"].cpu().numpy())["bal_acc"])
    return float(np.mean(vals)) if vals else 0.0


def score_file(path: Path, ds: sightread.DemoSet, device) -> float:
    data = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(dict(data["config"])).to(device)
    model.load_state_dict(data["model"])
    return score(model, ds)


def published_val(val: sightread.DemoSet, device) -> float:
    try:
        return float(json.loads(PUBLISHED_VAL.read_text())["val"])
    except (OSError, ValueError, KeyError):
        pass
    if not PUBLISHED.exists():
        return 0.0
    try:  # the model published before this job existed: score it once on the same validation levels
        v = score_file(PUBLISHED, val, device)
    except Exception as e:
        say(f"could not score the published model ({e}); treating it as 0")
        return 0.0
    write_json(PUBLISHED_VAL, dict(val=round(v, 4), source="published before autotrain", scored=time.strftime("%F %T")))
    return v


def run_round(a, state: dict, val: sightread.DemoSet, device) -> None:
    rnd = state["round"]
    names = state["levels"]
    demos = {k: v for k, v in sightread.training_demos(RUNS).items() if k in set(names)}
    ds = sightread.DemoSet(demos, torch.device("cpu"), mmap_dir=sightread.demo_cache_dir(RUNS))
    model, opt = sightread.new_model(device, sightread.CONFIG, a.lr)
    cur, best = DIR / "current.pt", DIR / "best.pt"
    if state.get("steps", 0) and cur.exists():
        data = torch.load(cur, map_location=device, weights_only=False)
        model.load_state_dict(data["model"])
        opt.load_state_dict(data["opt"])
        say(f"round {rnd}: resuming at {state['steps']:,} steps (best val {state['best_val']:.4f} at {state['best_steps']:,})")
    else:
        say(f"round {rnd}: {len(ds)} levels ({sum(len(d['actions']) for d in ds.data):,} states), fresh network")
    meta = dict(source="autotrain", round=rnd, batch=a.batch, lr=a.lr)
    while state["steps"] < a.max_steps and state["since_best"] < a.patience:
        chunk = a.first_eval if state["steps"] == 0 else a.eval_every
        t0 = time.time()
        loss = sightread.train(model, opt, ds, chunk, None, a.batch, a.seed + rnd * 1_000_003 + state["steps"],
                               duty=a.duty, amp=True)
        state["steps"] += chunk
        v = score(model, val)
        sps = chunk / max(1e-9, time.time() - t0)
        if v > state["best_val"]:
            state.update(best_val=v, best_steps=state["steps"], since_best=0)
            sightread.save(model, best, ds.names, state["steps"], sightread.CONFIG, dict(meta, val=round(v, 4)))
        else:
            state["since_best"] += 1
        sightread.save(model, cur, ds.names, state["steps"], sightread.CONFIG, meta, opt=opt)
        write_json(STATE, state)
        say(f"round {rnd}: {state['steps']:,} steps, loss {loss:.4f}, val {v:.4f} (best {state['best_val']:.4f} at "
            f"{state['best_steps']:,}; {state['since_best']}/{a.patience} without gain) | {sps:.1f} steps/s")
    # the round is over: test score (report only) and maybe publish
    test = scoring_set("test")
    t = score_file(best, test, device)
    pub = published_val(val, device)
    published = state["best_val"] > pub
    if published:
        tmp = PUBLISHED.with_name(PUBLISHED.name + ".tmp")
        PUBLISHED.parent.mkdir(parents=True, exist_ok=True)
        if PUBLISHED.exists():
            shutil.copy2(PUBLISHED, PUBLISHED.with_name(f"generalist.before-round{rnd}.pt"))  # keep the old one
        shutil.copy2(best, tmp)
        os.replace(tmp, PUBLISHED)
        write_json(PUBLISHED_VAL, dict(val=round(state["best_val"], 4), test=round(t, 4), round=rnd,
                                       steps=state["best_steps"], levels=len(names), published=time.strftime("%F %T")))
    shutil.copy2(best, DIR / f"round{rnd}.pt")
    row = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), round=rnd, levels=len(names), best_steps=state["best_steps"],
               total_steps=state["steps"], val=round(state["best_val"], 4), test=round(t, 4),
               previous_val=round(pub, 4), published=int(published))
    new = not ROUNDS.exists()
    with open(ROUNDS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    say(f"round {rnd} done: {len(names)} levels, best at {state['best_steps']:,} steps, val {state['best_val']:.4f}, "
        f"test {t:.4f}; {f'PUBLISHED to {PUBLISHED}' if published else f'not published (published val {pub:.4f})'}")
    state.update(done=True)
    write_json(STATE, state)
    cur.unlink(missing_ok=True)
    report()


def report() -> str:
    rows = list(csv.DictReader(open(ROUNDS))) if ROUNDS.exists() else []
    lines = ["# Generalist retrain rounds (autotrain)", "",
             "Each round: a fresh network on every trainable level, early-stopped on the 40 validation levels; the test "
             "score (132 levels, never used for a decision) is the honest measure. Balanced accuracy, greedy per "
             "decision, raw labels; 0.5 = chance.", "",
             "| round | time | levels | best at (steps) | validation | test | published |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['round']} | {r['time'][:16]} | {r['levels']} | {int(r['best_steps']):,} | {r['val']} | "
                     f"{r['test']} | {'yes' if r['published'] == '1' else 'no (val ' + r['previous_val'] + ' already)'} |")
    text = "\n".join(lines) + "\n"
    (DIR / "report.md").write_text(text)
    try:
        from .texreport import write_tex
        write_tex(text, DIR / "report.tex")
    except Exception as e:
        say(f"no .tex ({e})")
    return text


def loop(a) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    val = scoring_set("val")
    say(f"validation: {len(val)} levels; device {device}")
    while True:
        state = json.loads(STATE.read_text()) if STATE.exists() else None
        if state and not state.get("done"):
            run_round(a, state, val, device)
            continue
        names = sorted(sightread.training_demos(RUNS))
        last = len(state["levels"]) if state else 0
        if state is None or len(names) - last >= a.new_levels:
            state = dict(round=(state["round"] + 1) if state else 1, levels=names, steps=0, best_val=0.0,
                         best_steps=0, since_best=0, done=False, started=time.strftime("%F %T"))
            write_json(STATE, state)
            continue
        if a.once:
            return
        time.sleep(600)


def status() -> None:
    if STATE.exists():
        s = json.loads(STATE.read_text())
        print(f"round {s['round']} {'done' if s.get('done') else 'in progress'}: {len(s['levels'])} levels, "
              f"{s['steps']:,} steps, best val {s['best_val']:.4f} at {s['best_steps']:,} "
              f"({s['since_best']} evals without gain)")
    n = len(sightread.training_demos(RUNS))
    print(f"trainable levels now: {n}")
    if ROUNDS.exists():
        print(report())


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gdzero autotrain", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--new-levels", type=int, default=50, help="new trainable levels that start the next round")
    p.add_argument("--first-eval", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--patience", type=int, default=6, help="evaluations without a validation gain that end a round")
    p.add_argument("--max-steps", type=int, default=40000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--duty", type=float, default=1.0, help="GPU duty cycle (<1 leaves the GPU idle part of the time)")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--once", action="store_true", help="stop when no round is due (tests)")
    p.add_argument("--status", action="store_true")
    a = p.parse_args(argv)
    status() if a.status else loop(a)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
