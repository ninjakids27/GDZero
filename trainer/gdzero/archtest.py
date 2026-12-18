"""Architecture test on the frozen split (Dec 17): which network design sight-reads best?

Each variant is trained exactly like an autotrain round: a fresh network on every trainable level, scored on the
40 validation levels (levels/testset.json "val") after 500 steps and then every 1,000, stopped after 6 scores without
a gain; its best checkpoint is then scored once on the 132 test levels (never used for a decision). Same data, same
budget rule, so the test scores compare directly with autotrain's (round 1: 0.689 on 324 levels).

Variants:
  base          the sight-reader as it is (sightread.CONFIG, 0.84M parameters, sees one moment, held flag zeroed)
  held+history  also sees whether the button is held and 5 past frames (1/2/4/8/16 decisions back: y, y velocity,
                on ground, touching an orb, upside down). Copycat guard: the held input is flipped at random in 25%
                of training samples, and every score feeds it the model's OWN previous greedy press (never the
                recorded run's), so copying the label can't inflate the score.
  big           base with d_model 256, 4 layers, 8 heads, hidden 512 (~4x the parameters)

    python -m gdzero archtest [--only NAME]      job: tools/linux/job.sh start train-archtest 12G ...
    python -m gdzero archtest --status           results so far (runs/archtest/results.csv, report.md/.tex)

Score = balanced accuracy, greedy per decision vs the recorded winning run (mean over levels; 0.5 = coin flip; two
different winning runs of the same level agree at ~0.80 on average, so ~0.80 is a practical ceiling).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import archbench, sightread
from .model import amp_dtype, build_model

TRAINER = Path(__file__).resolve().parents[1]
RUNS = TRAINER / "runs"
DIR = RUNS / "archtest"
RESULTS = DIR / "results.csv"
HIST = [1, 2, 4, 8, 16]
VARIANTS = {
    "base": dict(config=dict(sightread.CONFIG), held=False),
    "held+history": dict(config=dict(sightread.CONFIG, history=HIST), held=True),
    "big": dict(config=dict(sightread.CONFIG, d_model=256, layers=4, heads=8, hidden=512), held=False),
}
FLIP = 0.25
H = sightread.HOLD_FEATURE


def say(msg: str) -> None:
    print(f"[archtest {time.strftime('%H:%M')}] {msg}", flush=True)


def demo_set(names: dict) -> sightread.DemoSet:
    return sightread.DemoSet(names, torch.device("cpu"), mmap_dir=sightread.demo_cache_dir(RUNS))


def batch(ds, size: int, gen: torch.Generator, held: bool):
    pick = torch.randint(0, len(ds.data), (size,), generator=gen)
    ps, os_, ns, ys = [], [], [], []
    for li in pick.unique().tolist():
        d = ds.data[li]
        k = int((pick == li).sum())
        j = torch.randint(0, len(d["actions"]), (k,), generator=gen)
        rows = ds.rows(d, j).clone()
        if held:
            h = d["held"][j].clone()
            flip = torch.rand(k, generator=gen) < FLIP
            h[flip] = 1.0 - h[flip]
            rows[:, H] = h
        ps.append(rows); os_.append(d["objects"][j]); ns.append(d["n"][j]); ys.append(d["actions"][j])
    return torch.cat(ps), torch.cat(os_), torch.cat(ns), torch.cat(ys)


def train(model, opt, ds, steps: int, held: bool, seed: int) -> float:
    gen = torch.Generator().manual_seed(seed)
    dev = next(model.parameters()).device
    dtype = amp_dtype()
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)
    model.train()
    loss_v = 0.0
    for i in range(steps):
        p, o, n, y = (t.to(dev, non_blocking=True) for t in batch(ds, 512, gen, held))
        with torch.autocast("cuda", dtype=dtype, enabled=use_amp):
            logits, _ = model(p, o.float(), n)
        loss = F.cross_entropy(logits.float(), y, label_smoothing=0.05)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        loss_v = 0.98 * loss_v + 0.02 * loss.item() if i else loss.item()
    return loss_v


@torch.no_grad()
def predict_own_held(model, ds, group: int = 48) -> list[np.ndarray]:
    """Greedy actions on every state of every run, the held input = the model's own previous greedy action
    (as when it plays). Levels go through in groups, one decision of each level per forward pass."""
    model.eval()
    dev = next(model.parameters()).device
    out: list[np.ndarray] = [None] * len(ds.data)
    order = sorted(range(len(ds.data)), key=lambda i: len(ds.data[i]["actions"]))
    for g in range(0, len(order), group):
        idx = order[g:g + group]
        rows = [ds.rows(ds.data[i], torch.arange(len(ds.data[i]["actions"]))).to(dev) for i in idx]
        objs = [ds.data[i]["objects"][:].clone().to(dev) for i in idx]  # fp16
        nums = [ds.data[i]["n"].to(dev) for i in idx]
        lens = [len(r) for r in rows]
        preds = [torch.zeros(L, dtype=torch.long, device=dev) for L in lens]
        prev = torch.zeros(len(idx), device=dev)
        for t in range(max(lens)):
            act = [k for k in range(len(idx)) if t < lens[k]]
            p = torch.stack([rows[k][t] for k in act])
            p[:, H] = prev[act]
            o = torch.stack([objs[k][t] for k in act]).float()
            n = torch.stack([nums[k][t] for k in act])
            with torch.autocast("cuda", dtype=amp_dtype(), enabled=dev.type == "cuda"):
                logits, _ = model(p, o, n)
            a = logits.argmax(-1)
            for m, k in enumerate(act):
                preds[k][t] = a[m]
            prev[act] = a.float()
        for m, i in enumerate(idx):
            out[i] = preds[m].cpu().numpy()
        del rows, objs, nums
    model.train()
    return out


def score(model, ds, held: bool) -> float:
    if held:
        preds = predict_own_held(model, ds)
    else:
        with torch.no_grad():
            preds = [archbench.predict_level(model, d, ds) for d in ds.data]
    return float(np.mean([archbench.score_pred(p, d["actions"].cpu().numpy())["bal_acc"]
                          for p, d in zip(preds, ds.data)]))


def scoring_set(split: str, history: list[int]):
    ids = sightread.testset_ids(split)
    ds = demo_set({k: v for k, v in sightread.training_demos(RUNS, include_test=True).items()
                   if sightread.level_id_of(k) in ids})
    ds.history = list(history)
    return ds


def run_variant(name: str, a, device) -> dict:
    v = VARIANTS[name]
    cfg, held = dict(v["config"]), v["held"]
    hist = list(cfg.get("history", []) or [])
    names = sightread.training_demos(RUNS)
    ds = demo_set(names)
    ds.history = hist
    val = scoring_set("val", hist)
    torch.manual_seed(a.seed)
    model = build_model(dict(cfg)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    params = sum(p.numel() for p in model.parameters())
    say(f"{name}: {len(ds)} levels, {params / 1e6:.2f}M parameters, validation {len(val)} levels")
    best_path = DIR / f"{name}.pt"
    steps, best, best_steps, since, curve = 0, 0.0, 0, 0, []
    t_start = time.time()
    while steps < a.max_steps and since < a.patience:
        chunk = 500 if steps == 0 else 1000
        t0 = time.time()
        loss = train(model, opt, ds, chunk, held, a.seed * 1_000_003 + steps)
        steps += chunk
        t1 = time.time()
        s = score(model, val, held)
        curve.append((steps, round(s, 4)))
        if s > best:
            best, best_steps, since = s, steps, 0
            sightread.save(model, best_path, ds.names, steps, cfg, dict(source="archtest", variant=name, held=held))
        else:
            since += 1
        say(f"{name}: {steps:,} steps, loss {loss:.4f}, val {s:.4f} (best {best:.4f} at {best_steps:,}; "
            f"{since}/{a.patience}) | {chunk / (t1 - t0):.1f} steps/s, scoring {time.time() - t1:.0f} s")
    data = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(data["model"])
    test = scoring_set("test", hist)
    t = score(model, test, held)
    row = dict(time=time.strftime("%F %T"), variant=name, levels=len(ds), params=params, best_steps=best_steps,
               total_steps=steps, val=round(best, 4), test=round(t, 4), minutes=round((time.time() - t_start) / 60, 1),
               curve=json.dumps(curve))
    new = not RESULTS.exists()
    with open(RESULTS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    say(f"{name} DONE: val {best:.4f} at {best_steps:,} steps, TEST {t:.4f} ({row['minutes']} min)")
    return row


def report() -> str:
    rows = list(csv.DictReader(open(RESULTS))) if RESULTS.exists() else []
    lines = ["# Architecture test (frozen split)", "",
             "Each design trained like an autotrain round (fresh network, all trainable levels, early stopping on the 40 "
             "validation levels), then scored once on the 132 test levels. Balanced accuracy, greedy per decision vs "
             "the recorded winning run: 0.5 = coin flip, ~0.80 = two different winning runs of the same level agree "
             "this much (practical ceiling). The held+history design is scored with its own previous press as the "
             "held input. One training seed per design: differences under ~0.01 are noise.", "",
             "| design | levels | parameters | best at (steps) | validation | test | minutes |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['variant']} | {r['levels']} | {int(r['params']) / 1e6:.2f}M | {int(r['best_steps']):,} | "
                     f"{r['val']} | {r['test']} | {r['minutes']} |")
    text = "\n".join(lines) + "\n"
    (DIR / "report.md").write_text(text)
    try:
        from .texreport import write_tex
        write_tex(text, DIR / "report.tex")
    except Exception as e:
        say(f"no .tex ({e})")
    return text


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gdzero archtest", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", default="", help="comma-separated variants (default: all not done yet)")
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--max-steps", type=int, default=40000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--status", action="store_true")
    a = p.parse_args(argv)
    DIR.mkdir(parents=True, exist_ok=True)
    if a.status:
        print(report())
        return
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    done = {r["variant"] for r in csv.DictReader(open(RESULTS))} if RESULTS.exists() else set()
    todo = a.only.split(",") if a.only else [v for v in VARIANTS if v not in done]
    for name in todo:
        run_variant(name, a, device)
        report()
    say("all done")
    print(report())


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
