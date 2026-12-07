"""Extra policy inputs computed by the trainer.

Time since the attempt started (`--time-input`). GD is deterministic, so in a run from 0%
the time alone pins down where the player is. Encoded as sin/cos at periods from 0.05 s to
~100 s (a Fourier-feature code, as in NeRF / "Fourier Features Let Networks Learn High
Frequency Functions"), so a small MLP can tell decisions 1/60 s apart and memorise an exact
run, the way a player builds muscle memory for a level. This is *level-specific*: it helps
beat a level from 0%, not sightread new ones (leave it off for that).
"""

from __future__ import annotations

import numpy as np

from . import protocol as P

TICKS_PER_SECOND = 240.0
PERIODS = 0.05 * 2.0 ** np.arange(12)    # 0.05 s ... 102 s
TIME_FEATURES = 2 * len(PERIODS) + 1


def time_features(tick: int | np.ndarray) -> np.ndarray:
    t = np.asarray(tick, np.float64)[..., None] / TICKS_PER_SECOND
    ang = 2 * np.pi * t / PERIODS
    return np.concatenate([np.sin(ang), np.cos(ang), t / 100.0], -1).astype(np.float32)


def augment(player: np.ndarray, tick: int) -> np.ndarray:
    """[PLAYER_FEATURES] -> [PLAYER_FEATURES + TIME_FEATURES]"""
    return np.concatenate([player.astype(np.float32), time_features(tick)])


def augment_demo(player: np.ndarray, frame_skip: int) -> np.ndarray:
    """A demo recorded from tick 0, one row per decision: add the time features."""
    ticks = np.arange(len(player)) * frame_skip
    return np.concatenate([player[:, :P.PLAYER_FEATURES].astype(np.float32), time_features(ticks)], 1)
