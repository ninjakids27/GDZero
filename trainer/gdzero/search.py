"""Frontier search: finding a real 0-100% run in normal mode (go-explore, see CLAUDE.md).

GD is deterministic, so a list of inputs from 0% always replays to the same place. The
frontier is the input list of the furthest real run so far. Each search attempt replays
a prefix of it (the mod plays the prefix itself, without asking the trainer each step,
protocol v4) and then explores. Two ways to build the prefix:

  rewind   the frontier up to a random 0.2-8 s before its death; the policy or the random
           explorer plays from there
  mutate   the whole frontier with one input edge in the last few seconds moved by 1-3
           decisions (or a short tap/gap added); most GD deaths are a jump slightly too
           early or late, so this hits far more often than random play

The frontier is saved to <run>/frontier/<level>.npz after every improvement, so a restart
or a skipped level resumes where the search was.

TimingModel: the random explorer's hold/release durations, sampled per game mode from the
exact runs already found (ship holds look nothing like cube taps).
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .curriculum import TICKS_PER_SECOND

# Progress is measured in time survived, not in x: GD levels (not platformer) run on a fixed,
# music-synced timeline, so a run that lives longer is always further into the level, even
# where 2.2 levels send the player sideways, to the left or back through teleports (x stalled
# there and the search could never keep a longer run: Dash, Dec 6). One tick at normal speed
# moves the player 311.58/240 units, which keeps rewards and block-based windows on their
# old scale. Trainer "x" values (frontier, explorer, rewards) are in these units.
UNITS_PER_TICK = 311.58 / 240.0


def progress_x(tick: int) -> float:
    return tick * UNITS_PER_TICK


MODES = ["cube", "ship", "ball", "ufo", "wave", "robot", "spider", "swing"]


def game_mode(player: np.ndarray) -> int:
    """Index into MODES from the player features (2 = cube ... 9 = swing)."""
    special = player[3:10]
    return int(np.argmax(special)) + 1 if special.max() > 0.5 else 0


class TimingModel:
    """Empirical hold/release durations (seconds) per game mode, from exact runs."""

    def __init__(self):
        self.hold: dict[int, list[float]] = defaultdict(list)
        self.release: dict[int, list[float]] = defaultdict(list)
        self.demos = 0

    def add_actions(self, player: np.ndarray, actions: np.ndarray, frame_skip: int) -> None:
        if len(actions) < 2:
            return
        dt = frame_skip / TICKS_PER_SECOND
        modes = np.argmax(np.concatenate([np.zeros((len(player), 1)), player[:, 3:10] > 0.5], 1), 1)
        # Runs found by a stochastic policy flicker (presses in mid-air that change nothing):
        # merge holds/releases shorter than ~0.1 s into the previous one before measuring.
        min_len = max(2, int(round(0.1 / dt)))
        runs: list[list[int]] = []  # [value, start, length]
        start = 0
        for i in range(1, len(actions) + 1):
            if i == len(actions) or actions[i] != actions[start]:
                runs.append([int(actions[start]), start, i - start])
                start = i
        merged: list[list[int]] = []
        for r in runs:
            if merged and (r[2] < min_len or r[0] == merged[-1][0]):
                merged[-1][2] += r[2]
            else:
                merged.append(r)
        for v, s, n in merged[1:-1]:  # skip runs cut by the ends
            (self.hold if v else self.release)[int(modes[s])].append(n * dt)
        self.demos += 1

    def load_dir(self, folder: Path) -> None:
        for f in sorted(folder.glob("*.npz")):
            try:
                with np.load(f) as d:
                    self.add_actions(d["player"].astype(np.float32), d["actions"], int(d["frame_skip"]))
            except Exception:
                pass  # half-written or old file: ignore

    def sample(self, mode: int, hold: bool, rng: np.random.Generator) -> float:
        samples = (self.hold if hold else self.release).get(mode, [])
        # Mostly what real runs did in this game mode, some plain random timings for variety.
        if len(samples) >= 20 and rng.random() < 0.7:
            return float(samples[rng.integers(len(samples))]) * float(rng.uniform(0.8, 1.25))
        return float(rng.exponential(0.12 if hold else 0.45))

    def means(self) -> tuple[list[float], list[float]]:
        """Mean hold / release seconds per game mode (for the mod's clones)."""
        hold, wait = [], []
        for m in range(len(MODES)):
            h, r = self.hold.get(m, []), self.release.get(m, [])
            hold.append(float(np.mean(h)) if len(h) >= 20 else 0.12)
            wait.append(float(np.mean(r)) if len(r) >= 20 else 0.45)
        return hold, wait

    def summary(self) -> str:
        parts = []
        for m in sorted(set(self.hold) | set(self.release)):
            h, r = self.hold.get(m, []), self.release.get(m, [])
            if len(h) + len(r) >= 20:
                parts.append(f"{MODES[m]} hold {np.median(h) if h else 0:.2f}s/wait {np.median(r) if r else 0:.2f}s")
        return ", ".join(parts) or "no runs yet"


def replace_retry(tmp: Path, path: Path, tries: int = 20) -> None:
    """os.replace, retried: on Windows a virus scanner or the search indexer can hold a file
    that was just written for a moment ("Access is denied")."""
    for i in range(tries):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.05)


class Frontier:
    """The furthest real run from 0% on one level, saved to disk.

    Several processes can search the same level (the trainer plus search workers, each with
    its own GD): the file is the shared state. `refresh()` adopts a farther run another
    process saved, and `save()` never overwrites a farther run on disk.
    """

    def __init__(self, path: Path | None, frame_skip: int):
        self.path = path
        self.frame_skip = frame_skip
        self.actions: np.ndarray | None = None
        self.x = 0.0
        self.pct = 0.0
        self.won = False
        self.fails = 0
        self.tried: set[int] = set()
        self._mtime = 0

    def _read(self) -> tuple[np.ndarray, float, float, bool] | None:
        try:
            self._mtime = self.path.stat().st_mtime_ns
            with np.load(self.path) as d:
                if int(d["frame_skip"]) != self.frame_skip:
                    return None  # recorded at another decision rate: inputs don't line up
                acts = d["actions"].astype(np.uint8)
                # x from the run's length (files saved before time-based progress held real x)
                return acts, progress_x(len(acts) * self.frame_skip), float(d["pct"]), bool(d["won"])
        except Exception:
            return None

    def _better(self, x: float, won: bool) -> bool:
        return (won and not self.won) or (not self.won and x > self.x + 1.0)

    def load(self) -> bool:
        if self.path is None or not self.path.exists():
            return False
        r = self._read()
        if r is None or len(r[0]) == 0:
            return False
        self.actions, self.x, self.pct, self.won = r
        return True

    def refresh(self) -> bool:
        """Adopts the saved run if another process saved a farther one. True if it did."""
        if self.path is None or not self.path.exists():
            return False
        try:
            if self.path.stat().st_mtime_ns == self._mtime:
                return False
        except OSError:
            return False
        r = self._read()
        if r is None or len(r[0]) == 0 or not self._better(r[1], r[3]):
            return False
        self.actions, self.x, self.pct, self.won = r
        self.fails = 0
        self.tried.clear()
        return True

    def save(self) -> None:
        if self.path is None or self.actions is None:
            return
        if self.path.exists():
            r = self._read()
            if r is not None and (r[3] and not self.won or not self.won and r[1] > self.x + 1.0):
                self.actions, self.x, self.pct, self.won = r  # another process got farther
                return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp.npz")
            np.savez(tmp, actions=self.actions, x=self.x, pct=self.pct, won=self.won, frame_skip=self.frame_skip)
            replace_retry(tmp, self.path)
            self._mtime = self.path.stat().st_mtime_ns
        except OSError as e:  # never stop training over a save; the next improvement saves again
            print(f"[gdzero] warning: could not save the frontier ({e})", flush=True)

    def repair(self, actions: np.ndarray, x: float, pct: float) -> None:
        """The saved run didn't reproduce: replace it by the part that does (saved even though
        the file on disk claims a farther run)."""
        self.actions, self.x, self.pct, self.won = actions, x, pct, False
        self.fails = 0
        self.tried.clear()
        if self.path is not None and self.path.exists():
            try:  # keep the old run: if the level itself was off (not the run), it can be restored
                backup = self.path.with_name(f"{self.path.stem}.unreplayable-{int(time.time())}.npz")
                replace_retry(self.path, backup)
            except OSError:
                pass
        self.save()

    def offer(self, actions: list[int] | np.ndarray, x: float, pct: float, won: bool) -> bool:
        """A run from 0% ended. Returns True if it is the new frontier."""
        if won or x > self.x + 1.0:
            self.actions = np.asarray(actions, np.uint8)
            self.x, self.pct, self.won = x, (100.0 if won else pct), won
            self.fails = 0
            self.tried.clear()
            self.save()
            return True
        self.fails += 1
        return False

    def rewind(self, rng: np.random.Generator, dps: float) -> np.ndarray:
        """The frontier up to a random point before its death; further back the longer it's stuck."""
        max_back = min(8.0, 1.0 + self.fails / 40.0)
        back = int(rng.uniform(0.2, max_back) * dps)
        return self.actions[:max(0, len(self.actions) - back)]

    def mutate(self, rng: np.random.Generator, dps: float, tries: int = 20, rhythm=None) -> np.ndarray | None:
        """The whole frontier with one timing change shortly before its death (None if every
        change tried recently was already used). With a rhythm (rhythm.py), a few new candidates
        are drawn and the one with the more human click rhythm is preferred (softly)."""
        a = self.actions
        n = len(a)
        if n < 4:
            return None
        window = int(min(8.0, 2.0 + self.fails / 150.0) * dps)
        lo = max(1, n - window)
        edges = np.nonzero(a[lo:] != a[lo - 1:n - 1])[0] + lo  # i where a[i] != a[i-1]
        want = rhythm.k if rhythm is not None and rhythm.weight > 0 else 1
        cands: list[tuple[int, np.ndarray]] = []
        for _ in range(tries):
            b = a.copy()
            if len(edges) == 0 or rng.random() < 0.25:
                # Add a short tap (or a short gap in a hold).
                i = int(rng.integers(lo, n))
                k = int(rng.integers(1, max(2, int(0.2 * dps) + 1)))
                b[i:i + k] = 1 - a[i]
            else:
                # Move an input edge; the most recent edges are the likeliest culprits.
                w = 0.75 ** np.arange(len(edges))[::-1]
                i = int(edges[rng.choice(len(edges), p=w / w.sum())])
                d = int(rng.choice([-3, -2, -1, 1, 2, 3]))
                if d > 0:
                    b[i:i + d] = a[i - 1]   # later
                else:
                    b[max(0, i + d):i] = a[i]  # earlier
            sig = hash(b[lo:].tobytes())
            if sig not in self.tried and all(sig != c[0] for c in cands):
                cands.append((sig, b))
                if len(cands) >= want:
                    break
        if not cands:
            return None
        i = 0
        if len(cands) > 1:
            ctx = max(0, lo - int(dps))  # the second before the window counts for the rhythm too
            i = rhythm.choose([rhythm.cost(b[ctx:], dps) for _, b in cands], rng)
        self.tried.add(cands[i][0])
        return cands[i][1]
