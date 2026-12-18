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
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import protocol as P
from .model import build_model, amp_dtype, history_features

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


def find_demos(runs_dir: Path, include_test: bool = False) -> dict[str, Path]:
    """Newest demo per level id across every run (verified exact runs preferred), never a reserved
    goal level (levels/reserved.json, e.g. Cataclysm), a held-out exam level or a test/validation level
    (levels/testset.json): no model trains on them. include_test=True only for scoring on the test set."""
    found: dict[str, tuple[int, float, Path]] = {}
    # Held-out exam levels too: the transfer test makes demos of them (runs/transfer-*/demos).
    reserved = heldout_ids(RESERVED) | heldout_ids(HELDOUT)
    if not include_test:
        reserved |= heldout_ids(TESTSET)
    for f in glob.glob(str(runs_dir / "*" / "demos" / "*.npz")):
        path = Path(f)
        if level_id_of(path.stem) in reserved:
            continue
        try:
            with np.load(path) as d:
                verified = int(bool(d["verified"])) if "verified" in d else 0
                if len(d["actions"]) < 50:
                    continue
        except Exception:
            continue
        # One demo per level *id* (the same level can be saved under two names, e.g. 2_2 and
        # Back_On_Track_2: it would count as two levels and get double weight). Prefer verified,
        # then a named file (keys stay stable for frozen level lists), then the newest.
        lid = level_id_of(path.stem)
        key = str(lid) if lid is not None else path.stem
        named = int(not path.stem.split("_", 1)[0].isdigit())
        cand = (verified, named, path.stat().st_mtime, path)
        if key not in found or cand[:3] > found[key][:3]:
            found[key] = cand
    return {v[3].stem: v[3] for _, v in sorted(found.items(), key=lambda kv: kv[1][3].stem)}


def find_corrections(runs_dir: Path, runs: list[str] | None = None) -> dict[str, list[Path]]:
    """Assisted runs (assist.py --collect: the model's own states, fixed by search where it went
    wrong) per level name, across every run's corrections/ folder (or only `runs`' folders)."""
    found: dict[str, list[Path]] = {}
    dirs = [runs_dir / r / "corrections" for r in runs] if runs else [Path(p) for p in glob.glob(str(runs_dir / "*" / "corrections"))]
    files = sorted(f for d in dirs for f in glob.glob(str(d / "*.npz")))
    for f in files:
        path = Path(f)
        if path.name.endswith(".tmp.npz"):
            continue
        found.setdefault(path.stem, []).append(path)
    return found


def with_corrections(demos: dict[str, Path], corrections: dict[str, list[Path]]) -> dict[str, list[Path]]:
    """Each training level's demo plus its corrections (levels without a demo are skipped, so the
    level set stays the demos' and the held-out levels can never enter through corrections)."""
    return {k: [p] + corrections.get(k, []) for k, p in demos.items()}


def subset(demos: dict, n: int, seed: int) -> dict:
    """n levels picked by a fixed permutation: subsets of one seed are nested (8 in 16 in 32...)."""
    keys = sorted(demos)
    if n <= 0 or n >= len(keys):
        return dict(demos)
    order = np.random.default_rng(seed).permutation(len(keys))
    return {keys[i]: demos[keys[i]] for i in sorted(order[:n].tolist())}


def demo_cache_dir(runs_dir: Path) -> Path:
    return runs_dir / ".demo-cache"


def _mapped_objects(name: str, paths: list[Path], cache: Path) -> torch.Tensor | None:
    """One level's object arrays ([N, 96, 46] fp16, the parts concatenated) as an uncompressed .npy
    under `cache`, memory-mapped. Why (Dec 16): gen273's 1.26M states held ~11.3 GB of objects in
    anonymous RAM; next to the solver harvest the laptop (38 GB, no swap) ran out and the OOM kill
    took VS Code with it. Mapped pages live in the page cache: the kernel drops them under pressure
    and reads them back, instead of killing a process. The key is the files' paths, sizes and
    mtimes, so a changed demo gets a new file; older versions of the level are deleted."""
    import hashlib
    try:
        sig = "|".join(f"{p}:{p.stat().st_size}:{p.stat().st_mtime_ns}" for p in paths)
    except OSError:
        return None
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)[:80]
    f = cache / f"{safe}-{hashlib.sha1(sig.encode()).hexdigest()[:12]}.npy"
    if not f.exists():
        cache.mkdir(parents=True, exist_ok=True)
        sizes, shape = [], None
        for p in paths:
            with np.load(p) as d:
                if len(d["actions"]) == 0:
                    continue
                sizes.append((p, len(d["actions"])))
                shape = d["objects"].shape[1:]
        if not sizes:
            return None
        tmp = cache / f".{f.name}.{os.getpid()}.tmp"
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(sum(n for _, n in sizes),) + shape)
        at = 0
        for p, n in sizes:  # one part at a time: never more than one run's objects in RAM
            with np.load(p) as d:
                out[at:at + n] = d["objects"].astype(np.float16)
            at += n
        out.flush()
        del out
        os.replace(tmp, f)
        for old in cache.glob(f"{safe}-*.npy"):  # stale versions of this level
            if old != f:
                old.unlink(missing_ok=True)
    # "c" = copy-on-write: writable for torch (no warning), reads share the page cache, never written back
    return torch.from_numpy(np.load(f, mmap_mode="c"))


class DemoSet:
    def __init__(self, demos: dict[str, Path | list[Path]], device: torch.device, clean: bool = False,
                 mmap_dir: Path | None = None):
        """clean: train on labels without no-op presses (clean.py); "clean_actions" is always kept.
        A level can have several runs (its demo + assisted runs): they are concatenated, so the
        level keeps one level's weight in a batch.
        mmap_dir (CPU only): keep the object arrays memory-mapped from .npy files there (_mapped_objects)
        instead of in RAM; only player features, counts and labels (~2% of the bytes) stay in RAM."""
        from .clean import clean_actions
        mmap = mmap_dir is not None and device.type == "cpu"
        self.names, self.data = [], []
        for name, paths in demos.items():
            paths = paths if isinstance(paths, list) else [paths]
            parts = []
            for path in paths:
                try:
                    with np.load(path) as d:
                        if len(d["actions"]) == 0:
                            continue
                        cleaned = clean_actions(d["player"], d["actions"]).astype(np.int64)
                        part = dict(
                            player=torch.as_tensor(prep_player(d["player"])),
                            n=torch.as_tensor(d["num_objects"].astype(np.int64)),
                            actions=torch.as_tensor(cleaned if clean else d["actions"].astype(np.int64)),
                            clean_actions=torch.as_tensor(cleaned),
                            held=torch.as_tensor(np.asarray(d["player"][:, HOLD_FEATURE], np.float32)))
                        if not mmap:
                            part["objects"] = torch.as_tensor(d["objects"], dtype=torch.float16)
                        parts.append(part)
                except Exception as e:  # half-written file: skip it this time
                    print(f"[sightread] skipping {path} ({e})", flush=True)
            if not parts:
                continue
            # (frame history, if used, may look across the seam between two runs: rare, harmless)
            entry = {k: torch.cat([p[k] for p in parts]).to(device) for k in parts[0]}
            if mmap:
                try:
                    objs = _mapped_objects(name, paths, mmap_dir)
                except Exception as e:
                    print(f"[sightread] skipping {name} (cache: {e})", flush=True)
                    continue
                if objs is None or len(objs) != len(entry["actions"]):
                    print(f"[sightread] skipping {name} (cache doesn't match the demo)", flush=True)
                    continue
                entry["objects"] = objs
            self.data.append(entry)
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
            with torch.autocast("cuda", dtype=amp_dtype(), enabled=dev.type == "cuda"):
                # .clone(): a slice of a memory-mapped array handed to the GPU straight away gets its pages
                # pinned, which turns the copy-on-write mapping into private RAM (Dec 16: 7 GB on 172 levels)
                logits, _ = model(ds.rows(d, j).to(dev), d["objects"][s:s + 2048].clone().to(dev).float(),
                                  d["n"][s:s + 2048].to(dev))
            pred, y = logits.argmax(-1).cpu(), d["actions"][s:s + 2048].cpu()
            tp += int(((pred == 1) & (y == 1)).sum()); fn += int(((pred == 0) & (y == 1)).sum())
            tn += int(((pred == 0) & (y == 0)).sum()); fp += int(((pred == 1) & (y == 0)).sum())
    model.train()
    total = max(1, tp + fn + tn + fp)
    hold_r, rel_r = tp / max(1, tp + fn), tn / max(1, tn + fp)
    return dict(acc=(tp + tn) / total, bal=(hold_r + rel_r) / 2, hold=hold_r, release=rel_r)


def train(model, opt, ds: DemoSet, steps: int, levels: list[int] | None, batch: int, seed: int,
          duty: float = 1.0, log_every: int = 0, amp: bool = False, on_step=None) -> float:
    """on_step(steps_done, loss): called after every step (periodic checkpoints)."""
    gen = torch.Generator().manual_seed(seed)
    dev = next(model.parameters()).device  # the demos may live in RAM (archbench)
    use_amp = amp and dev.type == "cuda"
    dtype = amp_dtype()
    # fp16 needs loss scaling (small gradients underflow); bf16 doesn't
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)
    loss_v = 0.0
    model.train()
    t_start = time.perf_counter()
    for i in range(steps):
        t0 = time.perf_counter()
        player, objects, n, y = (t.to(dev, non_blocking=True) for t in ds.batch(batch, gen, levels))
        objects = objects.float()  # fp16 -> fp32 on the GPU, not the CPU
        with torch.autocast("cuda", dtype=dtype, enabled=use_amp):
            logits, _ = model(player, objects, n)
        loss = F.cross_entropy(logits.float(), y, label_smoothing=0.05)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        lv = loss.item()
        loss_v = 0.98 * loss_v + 0.02 * lv if i else lv
        if log_every and (i + 1) % log_every == 0:
            el = time.perf_counter() - t_start
            left = el / (i + 1) * (steps - i - 1)
            print(f"  step {i + 1}/{steps}: loss {loss_v:.4f} | {(i + 1) / el:.1f} steps/s, "
                  f"done in ~{left / 60:.1f} min", flush=True)
        if on_step is not None:
            on_step(i + 1, loss_v)
        if duty < 1.0:  # leave the GPU to the trainer most of the time
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            time.sleep((time.perf_counter() - t0) * (1.0 / max(0.05, duty) - 1.0))
    return loss_v


def new_model(device, config: dict | None = None, lr: float = 3e-4):
    model = build_model(dict(config or CONFIG)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    return model, opt


def save(model, path: Path, names: list[str], steps: int, config: dict | None = None, meta: dict | None = None,
         opt=None) -> None:
    """Atomic (tmp + replace, fsynced): a kill mid-save leaves the previous file whole. `opt`: the
    optimizer's state too, so a resumed run continues exactly instead of restarting Adam."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    data = {"model": model.state_dict(), "config": dict(config or CONFIG), "levels": names, "steps": steps,
            "prep": "raw24-hold0", "meta": meta or {}}
    if opt is not None:
        data["opt"] = opt.state_dict()
    with open(tmp, "wb") as fh:
        torch.save(data, fh)
        fh.flush()
        os.fsync(fh.fileno())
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


HELDOUT = Path(__file__).resolve().parents[1] / "levels" / "heldout.json"
RESERVED = Path(__file__).resolve().parents[1] / "levels" / "reserved.json"
# Frozen Dec 16: the 172 "fresh" levels (harvested after gen273's list froze, unseen by every curve model), split
# seeded into "test" (report only) and "val" (early stopping). Never trained on (find_demos excludes them).
TESTSET = Path(__file__).resolve().parents[1] / "levels" / "testset.json"


def testset_ids(split: str | None = None) -> set[int]:
    try:
        with open(TESTSET, encoding="utf-8") as f:
            return {int(lv["id"]) for lv in json.load(f)["levels"] if split is None or lv["split"] == split}
    except (OSError, ValueError, KeyError):
        return set()


def heldout_ids(path: Path = HELDOUT) -> set[int]:
    try:
        with open(path, encoding="utf-8") as f:
            return {int(lv["id"]) for lv in json.load(f)["levels"]}
    except (OSError, ValueError, KeyError):
        return set()


def level_id_of(key: str) -> int | None:
    """Demo file stems end in _<level id> (e.g. Stereo_Madness_1, Fingerdash_21, Awe_62865428)."""
    tail = key.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else None


def training_demos(runs: Path, corrections: bool = False, levels_n: int = 0, levels_seed: int = 0,
                   level_list: list[str] | None = None, corrections_runs: list[str] | None = None,
                   include_test: bool = False) -> dict:
    """Every level with an exact run, never a held-out one (the exam's levels; a safety net: the
    harvest already excludes them), optionally only `level_list` (frozen for an experiment while
    the harvest adds levels), then optionally a nested subset, optionally with corrections."""
    held = heldout_ids()
    demos = {k: v for k, v in find_demos(runs, include_test).items() if level_id_of(k) not in held}
    if level_list is not None:
        missing = sorted(set(level_list) - set(demos))
        if missing:
            print(f"[sightread] warning: {len(missing)} listed levels have no demo: {', '.join(missing[:5])}", flush=True)
        demos = {k: v for k, v in demos.items() if k in set(level_list)}
    demos = subset(demos, levels_n, levels_seed)
    if corrections:
        corr = find_corrections(runs, corrections_runs)
        return with_corrections(demos, {k: v for k, v in corr.items() if level_id_of(k) not in held})
    return demos


def arch_config(spec: str) -> tuple[str, dict]:
    """'' -> the sight-reader's transformer; a lineup name (archbench.LINEUP); or a JSON config."""
    if not spec:
        return "transformer", dict(CONFIG)
    from .archbench import LINEUP
    if spec in LINEUP:
        return spec, dict(LINEUP[spec])
    return "custom", json.loads(spec)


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
    p.add_argument("--out", default="generalist", help="model folder under --runs-dir (the file is generalist.pt)")
    p.add_argument("--arch", default="", help="architecture: an archbench lineup name or a JSON config "
                   "(default: the transformer, sightread.CONFIG)")
    p.add_argument("--levels-n", type=int, default=0, help="train on only N levels (nested subsets per --levels-seed)")
    p.add_argument("--levels-seed", type=int, default=0)
    p.add_argument("--level-list", default="", help="JSON file with a list of level names (demo stems): "
                   "train only on those (an experiment's frozen level set)")
    p.add_argument("--corrections", action="store_true",
                   help="also train on assisted runs (assist.py --collect): the model's own states")
    p.add_argument("--corrections-runs", default="", help="with --corrections: only these runs' corrections "
                   "folders, comma-separated (default: every run's)")
    p.add_argument("--fresh", action="store_true", help="start from a random network even if the file exists")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--checkpoint-min", type=float, default=10.0, help="also save every N minutes during a run "
                   "(model + optimizer, atomic), so a crash loses at most that much; 0 = only at the end")
    p.add_argument("--in-ram", action="store_true", help="keep the object arrays in RAM instead of memory-mapping "
                   "them from runs/.demo-cache (the pre-Dec 16 behaviour; needs ~9 KB of RAM per state)")
    a = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    torch.set_num_threads(2)  # torch's default spins a thread per core; the GDs need the CPU
    torch.manual_seed(a.seed)
    runs = Path(a.runs_dir)
    out = runs / a.out / "generalist.pt"

    if a.curve:
        ds = DemoSet(training_demos(runs), device, clean=a.clean)
        print(f"{len(ds)} levels with exact runs")
        curve(ds, [int(x) for x in a.curve.split(",")], a.steps, a.batch, a.holdout, device, a.seed)
        return

    arch, config = arch_config(a.arch)
    model, opt = new_model(device, config, a.lr)
    total_steps = 0
    if out.exists() and not a.fresh:
        data = torch.load(out, map_location=device, weights_only=False)
        if data.get("config") != config and a.arch:
            raise SystemExit(f"{out} holds another architecture ({data.get('config')}); use --fresh or another --out")
        config = data.get("config", config)
        model, opt = new_model(device, config, a.lr)
        model.load_state_dict(data["model"])
        if "opt" in data:
            try:
                opt.load_state_dict(data["opt"])
            except (ValueError, KeyError) as e:
                print(f"optimizer state not loaded ({e}): fresh AdamW", flush=True)
        total_steps = data.get("steps", 0)
        print(f"continuing {out} ({total_steps} steps, {len(data.get('levels', []))} levels)")
    level_list = json.loads(Path(a.level_list).read_text()) if a.level_list else None
    meta = dict(arch=arch, corrections_runs=a.corrections_runs or None, level_list=a.level_list or None, levels_n=a.levels_n, levels_seed=a.levels_seed, corrections=a.corrections,
                clean=a.clean, seed=a.seed, batch=a.batch, lr=a.lr)
    log = out.with_name("log.csv")
    seen: tuple = ()
    while True:
        demos = training_demos(runs, a.corrections, a.levels_n, a.levels_seed, level_list,
                               [r for r in a.corrections_runs.split(",") if r] or None)
        sig = tuple((k, tuple(q.stat().st_mtime_ns for q in (v if isinstance(v, list) else [v])))
                    for k, v in demos.items())
        if sig != seen:
            seen = sig
            # Demos in RAM, bf16 on the GPU: with 50 levels the demos took ~2 GB of GPU memory and,
            # next to 4 harvest GDs (Dec 12), pushed the card to 11.7/12 GB, where everything stalls.
            ds = DemoSet(demos, torch.device("cpu"), clean=a.clean,
                         mmap_dir=None if a.in_ram else demo_cache_dir(runs))
            n_states = sum(len(d["actions"]) for d in ds.data)
            print(f"[sightread] {arch} -> {out}: {len(ds)} levels ({n_states:,} states"
                  f"{', with corrections' if a.corrections else ''}), {a.steps} steps", flush=True)
            t0 = time.time()
            last_ck = [time.time()]

            def checkpoint(done: int, loss_now: float, base=total_steps, names=ds.names, n_st=n_states) -> None:
                # Periodic save (Dec 16): a run used to save only at its end, so a kill lost up to an hour.
                if a.checkpoint_min > 0 and done < a.steps and time.time() - last_ck[0] >= a.checkpoint_min * 60:
                    last_ck[0] = time.time()
                    try:
                        save(model, out, names, base + done, config, dict(meta, states=n_st, partial=True), opt=opt)
                        print(f"  [checkpoint] {base + done} steps saved", flush=True)
                    except Exception as e:  # never let a failed save end the run
                        print(f"  [checkpoint] save failed: {e}", flush=True)

            loss = train(model, opt, ds, a.steps, None, a.batch, a.seed + total_steps,
                         duty=a.duty if a.watch else 1.0, amp=True, log_every=max(1, a.steps // 10),
                         on_step=checkpoint)
            total_steps += a.steps
            ev = evaluate(model, ds, list(range(len(ds))))
            save(model, out, ds.names, total_steps, config, dict(meta, states=n_states), opt=opt)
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
