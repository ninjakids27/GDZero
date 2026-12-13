"""Demo label cleaning: drop presses that cannot have mattered.

Runs found by random search contain many presses that change nothing (a cube pressing in mid-air).
As behaviour-cloning labels they are noise: the network is asked to predict presses that no
observation explains. A hold segment (consecutive decisions with action 1) is set to 0 when, from
one decision before it to two decisions after it, every observation shows:

  * a cube or ball (a press only acts on the ground or on an orb; robot excluded: holding extends
    its jump in the air; spider: teleports; ship/UFO/wave/swing: every press acts),
  * airborne, no orb touched, no second player (dual mode), gravity unchanged,
  * and pure free fall over the window: y velocity monotone and changing by no more than gravity
    does, y continuous. Observations come before a decision's ticks, so a landing or an orb fired
    *inside* a held decision shows up only in the velocity: the first rule without the monotone
    check broke 44 of 49 runs in `verify`; without the size check, a drop orb broke Destiny's.

GD is deterministic and a no-op press changes no state, so the cleaned run must still win:
`python -m gdzero clean --export <run>` writes cleaned copies to <runs>/<run>/demos for
`python -m gdzero verify --run <run> --levels <ids>` (the exam of this rule).

    python -m gdzero clean                   # stats over every saved demo
    python -m gdzero clean --export cleancheck
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# raw player features (src/Observation.cpp)
Y_VEL, SHIP, BALL, UFO, WAVE, ROBOT, SPIDER, SWING, UPSIDE = 1, 3, 4, 5, 6, 7, 8, 9, 10
ON_GROUND, ORB, DUAL = 14, 16, 19
EPS = 1e-3  # y velocity is stored /15 in fp16
MAX_DV = 0.09  # gravity changes y velocity by ~0.034 (ball) / 0.057 (cube) per decision; more = impulse
MAX_DY = 0.04  # y (/600) moves <= ~0.025 per decision at terminal velocity; more = teleport
BEFORE, AFTER = 1, 2  # window margin in decisions


def noop_window_ok(player: np.ndarray) -> np.ndarray:
    """Per decision: True when a press there cannot act (see module doc)."""
    p = player[:, :24].astype(np.float32)
    acting_mode = (p[:, [SHIP, UFO, WAVE, ROBOT, SPIDER, SWING]] > 0.5).any(1)
    return (~acting_mode) & (p[:, ON_GROUND] < 0.5) & (p[:, ORB] < 0.5) & (p[:, DUAL] < 0.5)


def free_fall(window: np.ndarray) -> bool:
    """Gravity unchanged and y velocity monotone (no landing, jump, pad or orb impulse)."""
    up = window[:, UPSIDE].astype(np.float32)
    if (up != up[0]).any():
        return False
    dv = np.diff(window[:, Y_VEL].astype(np.float32))
    dy = np.diff(window[:, 0].astype(np.float32))
    if (np.abs(dv) > MAX_DV).any() or (np.abs(dy) > MAX_DY).any():
        return False  # an impulse along gravity (drop orb: Destiny's run broke on one) or a teleport
    return bool((dv <= EPS).all() or (dv >= -EPS).all())


def clean_actions(player: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Copy of `actions` with every no-op hold segment set to 0."""
    acts = np.asarray(actions).astype(np.uint8).copy()
    ok = noop_window_ok(player)
    n = len(acts)
    t = 0
    while t < n:
        if acts[t] != 1:
            t += 1
            continue
        t1 = t
        while t1 + 1 < n and acts[t1 + 1] == 1:
            t1 += 1
        lo, hi = max(0, t - BEFORE), min(n, t1 + AFTER + 1)
        if hi - lo == (t1 + AFTER + 1) - (t - BEFORE) and ok[lo:hi].all() and free_fall(player[lo:hi]):
            acts[t:t1 + 1] = 0
        t = t1 + 1
    return acts


def press_starts(acts: np.ndarray) -> int:
    a = np.asarray(acts).astype(np.int8)
    return int(((a[1:] == 1) & (a[:-1] == 0)).sum() + (a[:1] == 1).sum())


def main(argv=None) -> None:
    from .sightread import find_demos

    ap = argparse.ArgumentParser(prog="gdzero clean", description=__doc__.split("\n")[0])
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--export", default="", help="write cleaned copies into <runs>/<this run>/demos")
    a = ap.parse_args(argv)
    runs = Path(a.runs_dir)
    demos = find_demos(runs)
    out = runs / a.export / "demos" if a.export else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    tot0 = tot1 = 0
    ids = []
    for name, path in demos.items():
        with np.load(path) as d:
            data = {k: d[k] for k in d.files}
        acts = data["actions"]
        new = clean_actions(data["player"], acts)
        s0, s1 = press_starts(acts), press_starts(new)
        tot0, tot1 = tot0 + s0, tot1 + s1
        print(f"{name:40s} {s0:5d} -> {s1:5d} press starts ({100 * (s0 - s1) / max(s0, 1):4.1f}% dropped)")
        if out:
            data["actions"] = new
            data["verified"] = np.bool_(False)
            np.savez_compressed(out / path.name, **data)
            tail = name.rsplit("_", 1)[-1]
            ids.append(tail if tail.isdigit() else name)
    print(f"total {tot0} -> {tot1} press starts ({100 * (tot0 - tot1) / max(tot0, 1):.1f}% dropped), {len(demos)} demos")
    if out:
        print(f"exported to {out}; level ids: {','.join(ids)}")


if __name__ == "__main__":
    main()
