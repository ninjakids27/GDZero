"""A soft preference for human click rhythm, used by the search and by the policy's reward.

Runs found by random search click like no human would (Dec 13, the 62 study levels: 21% of all
seconds hold 11+ presses, 30% only 1-2; mean 5.8/s). Such "cursed" runs teach the sight-reader
habits no level asks for. Nothing here forbids a rate: every press is scored by how far its
instantaneous rate (1 / seconds since the previous press started) is from a target, on a bell
curve, and the score only *weights* choices:

  * the random explorer draws a few candidate timings and picks one with probability
    proportional to exp(weight * logprior) (sampling from base timing x rhythm prior);
  * timing mutations draw a few candidates and prefer those whose rhythm cost is lower;
  * the policy's reward loses `reward * penalty` on each press start (too fast or after a long gap).

Default target 4.5 presses/s, sigma 2.5: 11/s costs 3.4 (in z^2/2), 8/s 1.0, 2/s 0.5, 0.5/s 1.3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Rhythm:
    target: float = 4.5    # presses per second the search leans toward
    sigma: float = 2.5     # width of the bell curve (presses per second)
    weight: float = 1.0    # strength in the explorer's and the mutations' choices (0 = off)
    reward: float = 0.01   # policy reward lost per unit of penalty on each press start (0 = off)
    k: int = 4             # candidates per choice

    def penalty(self, interval_s: float) -> float:
        """Cost of a press that comes `interval_s` after the previous press start (0 at the target
        rate, growing quadratically in rate; capped so one press can never dominate)."""
        if interval_s <= 0:
            return 8.0
        z = (1.0 / interval_s - self.target) / self.sigma
        return min(8.0, 0.5 * z * z)

    def choose(self, costs: list[float], rng: np.random.Generator) -> int:
        """Index of a candidate, softly preferring low cost (uniform when weight is 0)."""
        if len(costs) == 1 or self.weight <= 0:
            return int(rng.integers(len(costs)))
        c = np.asarray(costs, np.float64)
        w = np.exp(-self.weight * (c - c.min()))
        return int(rng.choice(len(c), p=w / w.sum()))

    def cost(self, actions: np.ndarray, dps: float) -> float:
        """Mean press penalty over a stretch of decisions (0 when it has fewer than two presses)."""
        starts = press_starts(actions)
        if len(starts) < 2:
            return 0.0
        return float(np.mean([self.penalty(d / dps) for d in np.diff(starts)]))


def press_starts(actions: np.ndarray) -> np.ndarray:
    a = np.asarray(actions).astype(np.int8)
    return np.flatnonzero(np.diff(np.concatenate([[0], a])) == 1)


def since_last_press(actions, dps: float) -> float | None:
    """Seconds since the last press started (None if there was none)."""
    starts = press_starts(np.asarray(actions)) if len(actions) else np.array([])
    if len(starts) == 0:
        return None
    return (len(actions) - starts[-1]) / dps


def stats(actions: np.ndarray, dps: float, rhythm: Rhythm | None = None) -> dict:
    """Click-rate summary of a run: presses per second overall, share of 1-s windows with 11+
    presses and with 0-2, and the rhythm cost."""
    a = np.asarray(actions)
    starts = press_starts(a)
    per = max(1, int(round(dps)))
    n = len(a) // per
    if n == 0:
        return dict(cps=0.0, fast=0.0, slow=0.0, cost=0.0)
    counts = np.bincount(starts // per, minlength=n)[:n]
    r = rhythm or Rhythm()
    return dict(cps=round(float(len(starts) / (len(a) / dps)), 2), fast=round(float(np.mean(counts >= 11)), 3),
                slow=round(float(np.mean(counts <= 2)), 3), cost=round(r.cost(a, dps), 3))


def add_args(p) -> None:
    p.add_argument("--rhythm-target", type=float, default=4.5,
                   help="presses per second the search and the policy are nudged toward (soft)")
    p.add_argument("--rhythm-sigma", type=float, default=2.5, help="width of that preference (presses/s)")
    p.add_argument("--rhythm-weight", type=float, default=1.0,
                   help="strength of the preference in the explorer's and mutations' choices (0 = off)")
    p.add_argument("--rhythm-reward", type=float, default=0.01,
                   help="policy reward lost per unit of rhythm penalty at each press start (0 = off)")


def from_args(a) -> Rhythm:
    return Rhythm(target=a.rhythm_target, sigma=a.rhythm_sigma, weight=a.rhythm_weight, reward=a.rhythm_reward)


# Explorer timing: candidates from the empirical timing model, chosen by rhythm

def sample_timing(timing, mode: int, hold: bool, rng: np.random.Generator, rhythm: Rhythm | None,
                  since_press_s: float | None) -> float:
    """A hold or release duration (seconds) from `timing` (search.TimingModel), nudged toward the
    rhythm: for a hold the next press comes after hold + a typical release; for a release it comes
    after the time already since the last press + the release."""
    if rhythm is None or rhythm.weight <= 0 or rhythm.k <= 1:
        return timing.sample(mode, hold, rng)
    cands = [timing.sample(mode, hold, rng) for _ in range(rhythm.k)]
    hold_mean, wait_mean = timing.means()
    if hold:
        intervals = [c + wait_mean[mode] for c in cands]
    else:
        base = since_press_s if since_press_s is not None else hold_mean[mode]
        intervals = [base + c for c in cands]
    return cands[rhythm.choose([rhythm.penalty(i) for i in intervals], rng)]


def since_press_list(actions: list[int] | None, dps: float, max_back: int = 600) -> float | None:
    """Seconds since the last press started, from the end of a growing action list (walks back at
    most `max_back` decisions: cheap enough for every decision)."""
    if not actions:
        return None
    i = len(actions) - 1
    lo = max(0, len(actions) - max_back)
    while i >= lo and actions[i] == 0:  # back over the current release
        i -= 1
    if i < lo:
        return None
    while i > 0 and i > lo and actions[i - 1] == 1:  # back to the start of that hold
        i -= 1
    return (len(actions) - i) / dps


def nudge(p_press: float, since_s: float | None, rhythm: Rhythm | None) -> float:
    """Press probability at a released decision, nudged toward the rhythm: lower when pressing now
    would be faster than the target rate, higher when the last press is longer ago than it."""
    if rhythm is None or rhythm.weight <= 0 or since_s is None:
        return p_press
    pen = rhythm.penalty(since_s)
    sign = 1.0 if 1.0 / since_s > rhythm.target else -1.0
    p = min(max(p_press, 1e-6), 1 - 1e-6)
    odds = p / (1 - p) * math.exp(-sign * min(4.0, rhythm.weight * pen))
    return odds / (1 + odds)
