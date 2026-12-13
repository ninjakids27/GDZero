"""The sight-reading model: one network for every level, trained on all recorded exact runs.

The level-beating models are memorisers by design (time input = "press at 12.3 s", one level
at a time, MLP). This one is the opposite:

  - transformer over the nearby objects (set input, the architecture meant to generalise)
  - no time input; the "button held last step" feature is zeroed, so cloning can't learn
    the copycat shortcut "do what you did a moment ago"
  - every level weighted equally (a batch samples levels first, then states)

python -m gdzero sightread                       train on every demo, save, exit
python -m gdzero sightread --watch               keep training; retrain when new demos appear
                                                 (run next to the ladder: each new exact run
                                                 becomes training data)
python -m gdzero sightread --curve 5,10,15,20    learning curve: train on N levels, test on
                                                 held-out levels it never saw

The trainer gives every new ladder level a sight-reading exam with this model (one greedy
attempt from 0% before any search) and records the % reached. That number over the ladder
is the real measure of sight-reading; the held-out accuracy here is only a cheap proxy.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import protocol as P
from .model import build_model, history_features

HOLD_FEATURE = 15  # player[15]: button currently held (see Observation.cpp)
CONFIG = dict(arch="transformer", d_model=128, layers=3, heads=4, hidden=256, player_dim=P.PLAYER_FEATURES)


def prep_player(player: np.ndarray) -> np.ndarray:
    """Raw player features as the sight-reading model sees them (works on [P] and [N, P])."""
    p = np.array(player[..., :P.PLAYER_FEATURES], np.float32, copy=True)
    p[..., HOLD_FEATURE] = 0.0
    return p


def default_runs_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "runs"


def model_path(runs_dir: Path) -> Path:
    return runs_dir / "generalist" / "generalist.pt"


def find_demos(runs_dir: Path) -> dict[str, Path]:
    """Newest demo per level name across every run (verified exact runs preferred)."""
    found: dict[str, tuple[int, float, Path]] = {}
    for f in glob.glob(str(runs_dir / "*" / "demos" / "*.npz")):
        path = Path(f)
        try:
            with np.load(path) as d:
                verified = int(bool(d["verified"])) if "verified" in d else 0
                if len(d["actions"]) < 50:
                    continue
        except Exception:
            continue
        key = path.stem
        cand = (verified, path.stat().st_mtime, path)
        if key not in found or cand[:2] > found[key][:2]:
            found[key] = cand
    return {k: v[2] for k, v in sorted(found.items())}


class DemoSet:
    def __init__(self, demos: dict[str, Path], device: torch.device, clean: bool = False):
        """clean: train on labels without no-op presses (clean.py); "clean_actions" is always kept."""
        from .clean import clean_actions
        self.names, self.data = [], []
        for name, path in demos.items():
            with np.load(path) as d:
                player = torch.as_tensor(prep_player(d["player"]), device=device)
                cleaned = clean_actions(d["player"], d["actions"]).astype(np.int64)
                self.data.append(dict(
                    player=player,
                    objects=torch.as_tensor(d["objects"], dtype=torch.float16, device=device),
                    n=torch.as_tensor(d["num_objects"].astype(np.int64), device=device),
                    actions=torch.as_tensor(cleaned if clean else d["actions"].astype(np.int64), device=device),
                    clean_actions=torch.as_tensor(cleaned, device=device)))
            self.names.append(name)
        self.history: list[int] = []  # set per model (config "history")

    def rows(self, d: dict, j: torch.Tensor) -> torch.Tensor:
        """Player input rows at indices j of one run, with frame history if self.history."""
        if not self.history:
            return d["player"][j]
        return history_features(d["player"], j, self.history)

    def __len__(self) -> int:
        return len(self.data)

    def batch(self, size: int, gen: torch.Generator, levels: list[int] | None = None):
        levels = levels if levels is not None else list(range(len(self.data)))
        pick = torch.randint(0, len(levels), (size,), generator=gen)
        ps, os_, ns, acts = [], [], [], []
        for li in pick.unique().tolist():
            d = self.data[levels[li]]
            k = int((pick == li).sum())
            j = torch.randint(0, len(d["actions"]), (k,), generator=gen).to(d["actions"].device)
            ps.append(self.rows(d, j)); os_.append(d["objects"][j]); ns.append(d["n"][j]); acts.append(d["actions"][j])
        return torch.cat(ps), torch.cat(os_), torch.cat(ns), torch.cat(acts)  # objects fp16


@torch.no_grad()
def evaluate(model, ds: DemoSet, levels: list[int]) -> dict:
    """Accuracy and balanced accuracy (mean of hold / release recall) over whole runs."""
    model.eval()
    tp = fn = tn = fp = 0
    for li in levels:
        d = ds.data[li]
        for s in range(0, len(d["actions"]), 2048):
            j = torch.arange(s, min(s + 2048, len(d["actions"])), device=d["actions"].device)
            dev = next(model.parameters()).device  # demos may live in RAM
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits, _ = model(ds.rows(d, j).to(dev), d["objects"][s:s + 2048].to(dev).float(),
                                  d["n"][s:s + 2048].to(dev))
            pred, y = logits.argmax(-1).cpu(), d["actions"][s:s + 2048].cpu()
            tp += int(((pred == 1) & (y == 1)).sum()); fn += int(((pred == 0) & (y == 1)).sum())
            tn += int(((pred == 0) & (y == 0)).sum()); fp += int(((pred == 1) & (y == 0)).sum())
    model.train()
    total = max(1, tp + fn + tn + fp)
    hold_r, rel_r = tp / max(1, tp + fn), tn / max(1, tn + fp)
    return dict(acc=(tp + tn) / total, bal=(hold_r + rel_r) / 2, hold=hold_r, release=rel_r)


def train(model, opt, ds: DemoSet, steps: int, levels: list[int] | None, batch: int, seed: int,
          duty: float = 1.0, log_every: int = 0, amp: bool = False) -> float:
    gen = torch.Generator().manual_seed(seed)
    dev = next(model.parameters()).device  # the demos may live in RAM (archbench)
    loss_v = 0.0
    model.train()
    for i in range(steps):
        t0 = time.perf_counter()
        player, objects, n, y = (t.to(dev, non_blocking=True) for t in ds.batch(batch, gen, levels))
        objects = objects.float()  # fp16 -> fp32 on the GPU, not the CPU
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and player.is_cuda):
            logits, _ = model(player, objects, n)
        loss = F.cross_entropy(logits.float(), y, label_smoothing=0.05)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lv = loss.item()
        loss_v = 0.98 * loss_v + 0.02 * lv if i else lv
        if log_every and (i + 1) % log_every == 0:
            print(f"  step {i + 1}: loss {loss_v:.4f}", flush=True)
        if duty < 1.0:  # leave the GPU to the trainer most of the time
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            time.sleep((time.perf_counter() - t0) * (1.0 / max(0.05, duty) - 1.0))
    return loss_v


def new_model(device):
    model = build_model(CONFIG).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    return model, opt


def save(model, path: Path, names: list[str], steps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"model": model.state_dict(), "config": CONFIG, "levels": names, "steps": steps,
                "prep": "raw24-hold0"}, tmp)
    for i in range(20):  # a reader (the trainer) may hold the file for a moment
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)


def curve(ds: DemoSet, sizes: list[int], steps: int, batch: int, holdout: int, device, seed: int) -> None:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ds)).tolist()
    test, pool = order[:holdout], order[holdout:]
    print(f"held-out levels: {', '.join(ds.names[i] for i in test)}")
    for n in sizes:
        if n > len(pool):
            break
        model, opt = new_model(device)
        train(model, opt, ds, steps, pool[:n], batch, seed)
        tr, te = evaluate(model, ds, pool[:n]), evaluate(model, ds, test)
        print(f"train on {n:3d} levels: train bal-acc {tr['bal']:.3f} | unseen levels: acc {te['acc']:.3f} "
              f"bal-acc {te['bal']:.3f} (hold {te['hold']:.3f}, release {te['release']:.3f})", flush=True)


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gdzero sightread")
    p.add_argument("--runs-dir", default=str(default_runs_dir()))
    p.add_argument("--steps", type=int, default=4000, help="training steps per (re)train")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--watch", action="store_true", help="retrain whenever new demos appear")
    p.add_argument("--duty", type=float, default=0.3, help="--watch: GPU duty cycle (share with the trainer)")
    p.add_argument("--curve", default="", help="learning curve, e.g. 5,10,15,20")
    p.add_argument("--holdout", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--clean", action="store_true", help="train on cleaned labels (clean.py: no-op presses dropped)")
    a = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    torch.set_num_threads(2)  # torch's default spins a thread per core; the GDs need the CPU
    runs = Path(a.runs_dir)
    out = model_path(runs)

    if a.curve:
        ds = DemoSet(find_demos(runs), device, clean=a.clean)
        print(f"{len(ds)} levels with exact runs")
        curve(ds, [int(x) for x in a.curve.split(",")], a.steps, a.batch, a.holdout, device, a.seed)
        return

    model, opt = new_model(device)
    total_steps = 0
    if out.exists():
        data = torch.load(out, map_location=device, weights_only=False)
        model.load_state_dict(data["model"])
        total_steps = data.get("steps", 0)
        print(f"continuing {out} ({total_steps} steps, {len(data.get('levels', []))} levels)")
    log = out.with_name("log.csv")
    seen: tuple = ()
    while True:
        demos = find_demos(runs)
        sig = tuple((k, v.stat().st_mtime_ns) for k, v in demos.items())
        if sig != seen:
            seen = sig
            # Demos in RAM, bf16 on the GPU: with 50 levels the demos took ~2 GB of GPU memory and,
            # next to 4 harvest GDs (Dec 12), pushed the card to 11.7/12 GB, where everything stalls.
            ds = DemoSet(demos, torch.device("cpu"), clean=a.clean)
            t0 = time.time()
            loss = train(model, opt, ds, a.steps, None, a.batch, a.seed + total_steps,
                         duty=a.duty if a.watch else 1.0, amp=True)
            total_steps += a.steps
            ev = evaluate(model, ds, list(range(len(ds))))
            save(model, out, ds.names, total_steps)
            print(f"[sightread] {len(ds)} levels, {total_steps} steps ({time.time() - t0:.0f}s): loss {loss:.4f}, "
                  f"train bal-acc {ev['bal']:.3f} -> {out}", flush=True)
            new = not log.exists()
            with open(log, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["time", "levels", "steps", "loss", "train_bal_acc"])
                w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), len(ds), total_steps, round(loss, 4), round(ev["bal"], 4)])
        if not a.watch:
            return
        time.sleep(30)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
