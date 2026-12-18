"""Architecture benchmark: one standard, repeatable test of how well a network sight-reads.

    python -m gdzero archbench                          default lineup (transformer, mlp)
    python -m gdzero archbench --arch transformer --seeds 3
    python -m gdzero archbench --arch '{"arch": "transformer", "d_model": 192, "layers": 4}'
    python -m gdzero archbench --list                   the leaderboard so far

Protocol (fixed, so numbers from different days compare):
  - data: the newest exact run of every level in runs/*/demos (sightread.find_demos), with the
    sight-reader's inputs (no time input, "held" flag zeroed)
  - k-fold by *level* (default 5 folds, fixed split seed): each level is tested once by a
    network that never saw it, so every score is a sight-reading score
  - same budget for every architecture: --steps gradient steps of --batch states, AdamW 3e-4,
    bf16 mixed precision, levels weighted equally (sightread.train)

Scores on the held-out levels (mean over levels, then over seeds; higher is better):
  bal_acc    balanced accuracy of hold/release per decision (0.5 = coin flip)
  onset_f1   press timing: a press start counts as right if the model also starts one within
             +-2 decisions (+-33 ms at 4 ticks/decision); F1 of recall and precision
  reach      fraction of the run played before the first timing mistake (a missed press start
             or a press start the run doesn't have). The closest offline stand-in for
             "how far would a sight-read attempt get". It is a proxy: runs found by random
             search contain presses that didn't matter, so a "mistake" isn't always a death.
  mistakes_10s  timing mistakes (missed or extra press starts) per 10 s of play; LOWER is
             better. Steadier than reach, which one early mistake sets to ~0.
  ms/act     batch-1 inference time (the live player must answer in about 1 ms)

The real test stays the ladder's sight-read exam in GD (first attempt, % reached). Use this
benchmark to pick architectures before spending GD time on them. Results are appended to
runs/archbench/results.csv with the data size, so a score is always read with how many
levels it was trained on.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import protocol as P
from . import sightread
from .model import build_model, fast_bf16
from .progress import bar

LINEUP = {
    "transformer": dict(sightread.CONFIG),
    "mlp": dict(arch="mlp", slots=32, hidden=512, player_dim=P.PLAYER_FEATURES),
    "transformer+fourier": dict(sightread.CONFIG, fourier=6),
    "transformer+film": dict(sightread.CONFIG, film=True),
    "transformer+fourier+film": dict(sightread.CONFIG, fourier=6, film=True),
    "transformer+history": dict(sightread.CONFIG, history=[1, 2, 4, 8, 16]),
    "transformer+fourier+history": dict(sightread.CONFIG, fourier=6, history=[1, 2, 4, 8, 16]),
    "raster": dict(arch="raster", cell=15.0, channels=32, hidden=256, player_dim=P.PLAYER_FEATURES),
}
TOL = 2  # decisions of slack for a press start to count as on time
DECISIONS_PER_10S = 600  # 240 ticks/s at 4 ticks per decision


def onsets(a: np.ndarray) -> np.ndarray:
    """Decisions where a press starts (release -> hold)."""
    prev = np.concatenate([[0], a[:-1]])
    return np.flatnonzero((a == 1) & (prev == 0))


def timing_scores(pred: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """(onset F1, reach, mistakes per 10 s) for one level's greedy predictions vs the run's inputs."""
    t, p = onsets(y), onsets(pred)
    if len(t) == 0 and len(p) == 0:
        return 1.0, 1.0, 0.0
    hit_t = np.array([np.any(np.abs(p - i) <= TOL) for i in t], bool) if len(p) else np.zeros(len(t), bool)
    hit_p = np.array([np.any(np.abs(t - i) <= TOL) for i in p], bool) if len(t) else np.zeros(len(p), bool)
    rec = hit_t.mean() if len(t) else 1.0
    prec = hit_p.mean() if len(p) else 1.0
    f1 = 0.0 if rec + prec == 0 else 2 * rec * prec / (rec + prec)
    # First mistake: a missed press start counts once its window has passed.
    errors = [i + TOL for i in t[~hit_t]] + list(p[~hit_p])
    first = min(errors) if errors else len(y)
    per10s = len(errors) / max(1, len(y)) * DECISIONS_PER_10S
    return float(f1), float(min(first, len(y)) / len(y)), float(per10s)


@torch.no_grad()
def score_level(model, d: dict, labels: str = "actions", ds=None) -> dict:
    return score_pred(predict_level(model, d, ds), d[labels].cpu().numpy())


def score_pred(pred: np.ndarray, y: np.ndarray) -> dict:
    """Greedy predictions of one run vs its labels: balanced accuracy, onset F1, reach, mistakes per 10 s."""
    hold_r = (pred[y == 1] == 1).mean() if (y == 1).any() else 1.0
    rel_r = (pred[y == 0] == 0).mean() if (y == 0).any() else 1.0
    f1, reach, per10s = timing_scores(pred, y)
    return dict(bal_acc=float((hold_r + rel_r) / 2), onset_f1=f1, reach=reach, mistakes_10s=per10s)


@torch.no_grad()
def predict_level(model, d: dict, ds=None) -> np.ndarray:
    """The model's greedy action on every state of one run."""
    model.eval()
    dev = next(model.parameters()).device
    preds = []
    for s in range(0, len(d["actions"]), 512):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda" and fast_bf16()):
            j = torch.arange(s, min(s + 512, len(d["actions"])))
            rows = ds.rows(d, j) if ds is not None else d["player"][j]
            # .clone(): never hand a memory-mapped slice to the GPU directly (sightread.evaluate)
            logits, _ = model(rows.to(dev), d["objects"][s:s + 512].clone().to(dev).float(),
                              d["n"][s:s + 512].to(dev))
        preds.append(logits.argmax(-1))
    model.train()
    return torch.cat(preds).cpu().numpy()


@torch.no_grad()
def latency_ms(model, device) -> float:
    model.eval()
    player = torch.zeros(1, P.PLAYER_FEATURES, device=device)
    objects = torch.zeros(1, P.MAX_OBJECTS, P.OBJ_FEATURES, device=device)
    n = torch.full((1,), 40, dtype=torch.long, device=device)
    for _ in range(20):
        model(player, objects, n)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        model(player, objects, n)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / 200 * 1000


def folds(n: int, k: int, seed: int) -> list[list[int]]:
    order = np.random.default_rng(seed).permutation(n).tolist()
    return [order[i::k] for i in range(k)]


def run_arch(name: str, cfg: dict, ds: sightread.DemoSet, a, device) -> dict:
    ds.history = list(cfg.get("history", []) or [])
    per_seed = []
    t0 = time.time()
    for seed in range(a.seeds):
        level_scores = []
        for fi, test in enumerate(folds(len(ds), a.folds, a.split_seed)):
            train_lv = [i for i in range(len(ds)) if i not in test]
            torch.manual_seed(1000 * seed + fi)
            model = build_model(cfg).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
            sightread.train(model, opt, ds, a.steps, train_lv, a.batch, seed=1000 * seed + fi, amp=True)
            level_scores += [score_level(model, ds.data[i], "clean_actions" if a.score_clean else "actions", ds)
                             for i in test]
            done = seed * a.folds + fi + 1
            per = (time.time() - t0) / done
            print(f"  {name} seed {seed} fold {fi + 1}/{a.folds}: "
                  f"reach {np.mean([s['reach'] for s in level_scores[-len(test):]]):.3f} "
                  f"{bar(done / (a.seeds * a.folds), 16)} ~{per * (a.seeds * a.folds - done) / 60:.0f} min left "
                  f"for {name}", flush=True)
        per_seed.append({k: float(np.mean([s[k] for s in level_scores])) for k in level_scores[0]})
    res = {k: float(np.mean([s[k] for s in per_seed])) for k in per_seed[0]}
    res.update({k + "_sd": float(np.std([s[k] for s in per_seed])) for k in per_seed[0]})
    res["params_m"] = sum(p.numel() for p in model.parameters()) / 1e6
    res["ms_per_act"] = latency_ms(model, device)
    res["minutes"] = (time.time() - t0) / 60
    return res


def git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent).stdout.strip()
    except Exception:
        return ""


COLS = ["time", "name", "levels", "folds", "steps", "batch", "seeds", "bal_acc", "onset_f1", "reach",
        "reach_sd", "mistakes_10s", "params_m", "ms_per_act", "minutes", "git", "config"]


def show(path: Path) -> None:
    if not path.exists():
        print("no results yet")
        return
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"{'name':<22} {'levels':>6} {'steps':>6} {'bal_acc':>8} {'onset_f1':>8} {'mistakes/10s':>12} "
          f"{'reach':>12} {'params':>7} {'ms/act':>7}  time")
    for r in sorted(rows, key=lambda r: float(r.get("mistakes_10s") or 1e9)):
        print(f"{r['name']:<22} {r['levels']:>6} {r['steps']:>6} {float(r['bal_acc']):8.3f} "
              f"{float(r['onset_f1']):8.3f} {float(r.get('mistakes_10s') or 'nan'):12.2f} "
              f"{float(r['reach']):6.3f}+-{float(r['reach_sd']):.3f} "
              f"{float(r['params_m']):6.2f}M {float(r['ms_per_act']):7.2f}  {r['time']}")


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gdzero archbench")
    p.add_argument("--arch", action="append", default=[],
                   help=f"a lineup name ({', '.join(LINEUP)}) or a JSON model config; repeatable")
    p.add_argument("--name", default="", help="label for a JSON config in the results")
    p.add_argument("--runs-dir", default=str(sightread.default_runs_dir()))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--split-seed", type=int, default=0, help="keep fixed: it defines the test")
    p.add_argument("--seeds", type=int, default=1, help="training seeds per architecture (spread = noise)")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out", default="", help="results file (default <runs>/archbench/results.csv)")
    p.add_argument("--clean", action="store_true",
                   help="train on cleaned labels (no-op presses dropped, clean.py); name gets +clean")
    p.add_argument("--score-clean", action="store_true",
                   help="score against cleaned labels (only presses that can matter); name gets @clean. "
                        "Compare only rows scored the same way")
    p.add_argument("--list", action="store_true", help="print the leaderboard and exit")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--gpu-mem", type=float, default=0.0,
                   help="cap this process's GPU memory (GB), e.g. 3 next to a running harvest")
    a = p.parse_args(argv)
    out = Path(a.out) if a.out else Path(a.runs_dir) / "archbench" / "results.csv"
    if a.list:
        show(out)
        return
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    # The GDs and trainers need the CPU more: few threads (torch's default spins one per core,
    # Dec 11 that took ~5 cores from the harvest) and below-normal priority.
    torch.set_num_threads(2)
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass
    if a.gpu_mem > 0 and device.type == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_mem / total))
    # The demos stay in RAM (~2 GB of objects); only batches go to the GPU.
    ds = sightread.DemoSet(sightread.find_demos(Path(a.runs_dir)), torch.device("cpu"), clean=a.clean)
    print(f"{len(ds)} levels, {a.folds}-fold by level, {a.steps} steps x {a.batch}, {a.seeds} seed(s)", flush=True)
    archs = a.arch or list(LINEUP)
    print(f"lineup of {len(archs)} architectures: {', '.join(archs)}", flush=True)
    for spec in archs:
        if spec in LINEUP:
            name, cfg = spec, LINEUP[spec]
        else:
            cfg = json.loads(spec)
            name = a.name or cfg.get("arch", "transformer") + "*"
        cfg = dict(cfg, player_dim=P.PLAYER_FEATURES)
        name += ("+clean" if a.clean else "") + ("@clean" if a.score_clean else "")
        res = run_arch(name, cfg, ds, a, device)
        print(f"{name}: mistakes/10s {res['mistakes_10s']:.2f} | reach {res['reach']:.3f} (+-{res['reach_sd']:.3f}) | onset F1 {res['onset_f1']:.3f} | "
              f"bal-acc {res['bal_acc']:.3f} | {res['params_m']:.2f}M params, {res['ms_per_act']:.2f} ms/act, "
              f"{res['minutes']:.1f} min", flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        new = not out.exists()
        with open(out, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(COLS)
            w.writerow([time.strftime("%Y-%m-%d %H:%M"), name, len(ds), a.folds, a.steps, a.batch, a.seeds,
                        round(res["bal_acc"], 4), round(res["onset_f1"], 4), round(res["reach"], 4),
                        round(res["reach_sd"], 4), round(res["mistakes_10s"], 3), round(res["params_m"], 3), round(res["ms_per_act"], 3),
                        round(res["minutes"], 2), git_rev(), json.dumps(cfg)])
    show(out)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
