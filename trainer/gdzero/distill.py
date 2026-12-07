"""Stitching practice runs into a full 0-100% run, then distilling it into normal mode.

How GD players do it: practice with checkpoints until every section is consistent, then
play the whole level from 0%. We do the same with data.

Why stitching works: GD is deterministic, and every practice checkpoint is placed during
an attempt that started from the previous checkpoint's exact saved state. So the inputs
that led from checkpoint to checkpoint chain together into one continuous run:

    0% --seg 1--> cp1 --seg 2--> cp2 ... cpN --final attempt--> 100%

A segment is the stretch of an attempt between respawning (or the previous checkpoint
placed in the same life) and the moment the next checkpoint appeared. When a checkpoint is
removed (doomed / trap), its segment goes with it, so the stack always matches the game.

Phases per level:
  practice -> after `after_wins` practice completions (each pass starts fresh from 0%, so
              the latest one comes from the most-trained policy), the latest stitched run
              becomes the demo and is saved to <run>/demos/.
  verify   -> switch the game to normal mode and replay the demo's inputs from 0%. If it
              wins, the stitched run is confirmed. If GD's checkpoint restore wasn't exact,
              it drifts and dies; the data is still a good demonstration.
  normal   -> keep training from 0% with PPO, plus a behaviour-cloning loss that pulls the
              policy towards the demo's inputs. Its weight fades as the policy starts
              beating the level from 0% on its own.

Caveat (found on Stereo Madness): real GD's practice checkpoint restore isn't bit-exact,
so a stitched run can drift (it died at 2% there). Such a run is kept as *unverified*
and only used for behaviour cloning. Exact demos come from normal mode instead: the
trainer's frontier search (train.py) records a real 0-100% run, and `Backplay` below
teaches it to the policy backwards from the end.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import protocol as P
from .env import Step


@dataclass
class Demo:
    player: np.ndarray    # [T, PLAYER_FEATURES] float16
    objects: np.ndarray   # [T, MAX_OBJECTS, OBJ_FEATURES] float16
    num_objects: np.ndarray  # [T] int16
    actions: np.ndarray   # [T] uint8
    frame_skip: int
    verified: bool = False

    def __len__(self) -> int:
        return len(self.actions)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(tmp, player=self.player, objects=self.objects, num_objects=self.num_objects,
                            actions=self.actions, frame_skip=self.frame_skip, verified=self.verified)
        from .search import replace_retry
        replace_retry(tmp, path)

    @staticmethod
    def load(path: Path) -> "Demo":
        with np.load(path) as d:  # closes the file (an open npz blocks replacing it on Windows)
            return Demo(d["player"], d["objects"], d["num_objects"], d["actions"],
                        int(d["frame_skip"]), bool(d["verified"]))


class Tape:
    """Observations and actions of the decisions in one stretch of play."""

    def __init__(self):
        self.player: list[np.ndarray] = []
        self.objects: list[np.ndarray] = []
        self.n: list[int] = []
        self.actions: list[int] = []

    def __len__(self) -> int:
        return len(self.actions)

    def append(self, step: Step, action: int) -> None:
        self.player.append(step.player.astype(np.float16))
        self.objects.append(step.objects.astype(np.float16))
        self.n.append(step.num_objects)
        self.actions.append(action)

    def slice(self, start: int) -> "Tape":
        t = Tape()
        t.player, t.objects = self.player[start:], self.objects[start:]
        t.n, t.actions = self.n[start:], self.actions[start:]
        return t


def stitch(segments: list[Tape], frame_skip: int) -> Demo:
    player = [p for s in segments for p in s.player]
    objects = [o for s in segments for o in s.objects]
    n = [k for s in segments for k in s.n]
    actions = [a for s in segments for a in s.actions]
    return Demo(np.stack(player), np.stack(objects), np.asarray(n, np.int16),
                np.asarray(actions, np.uint8), frame_skip)


class Distiller:
    def __init__(self, run_dir: Path, enabled: bool, after_wins: int = 3):
        self.dir = run_dir / "demos"
        self.enabled = enabled and after_wins > 0
        self.after_wins = after_wins
        self.reset_level(None, None)

    # ---- level lifecycle ------------------------------------------------------------
    def reset_level(self, key: str | None, level_id: int | None) -> None:
        self.key = key
        self.stack: list[Tape] = []
        self.tape = Tape()
        self.cut = 0
        self.episode = None
        self.practice_wins = 0
        self.phase = "practice"
        self.replay_episode = None
        self.replay_index = 0
        self.demo: Demo | None = None
        self.path: Path | None = None
        if key is not None:
            safe = re.sub(r"[^A-Za-z0-9_-]+", "_", key).strip("_") or "level"
            self.path = self.dir / f"{safe}.npz"

    def load_existing(self) -> str | None:
        """Loads a saved demo for this level (used by normal mode)."""
        if self.path is not None and self.path.exists():
            try:
                self.demo = Demo.load(self.path)
                self.phase = "normal"
                return (f"loaded stitched run for this level ({len(self.demo)} inputs, "
                        f"{'verified' if self.demo.verified else 'unverified'})")
            except Exception as e:  # corrupt file: ignore it
                return f"could not load saved stitched run ({e})"
        return None

    # ---- practice recording -----------------------------------------------------------
    def observe(self, step: Step) -> None:
        """Call for every step before acting: keeps the segment stack in sync with the game."""
        if not self.enabled or self.phase != "practice" or not step.practice:
            return
        if step.episode != self.episode:
            self.episode = step.episode
            self.tape = Tape()
            self.cut = 0
        # A checkpoint appeared since the last step: the inputs since the last cut led to it.
        while len(self.stack) < step.checkpoints:
            self.stack.append(self.tape.slice(self.cut))
            self.cut = len(self.tape)
        while len(self.stack) > step.checkpoints:
            self.stack.pop()

    def record(self, step: Step, action: int) -> None:
        if self.enabled and self.phase == "practice" and step.practice and not step.terminal:
            self.tape.append(step, action)

    def on_practice_win(self, frame_skip: int) -> str | None:
        """Stitches the full run. Returns a message; switches to verify when refined enough."""
        if not self.enabled or self.phase != "practice":
            return None
        segments = self.stack + [self.tape.slice(self.cut)]
        if sum(len(s) for s in segments) == 0:
            return None
        demo = stitch(segments, frame_skip)
        self.practice_wins += 1
        self.stack, self.tape, self.cut, self.episode = [], Tape(), 0, None
        msg = (f"practice pass {self.practice_wins}/{self.after_wins} complete: stitched a 0-100% run "
               f"from {len(segments)} segments ({len(demo)} inputs)")
        if self.practice_wins >= self.after_wins:
            self.demo = demo
            self.phase = "verify"
            if self.path:
                demo.save(self.path)
            msg += "\n[gdzero] stitched run is refined: switching to NORMAL MODE and replaying it from 0% to verify"
        return msg

    # ---- verification replay ------------------------------------------------------------
    def replay_action(self, step: Step) -> int | None:
        """During verification, the demo's input for this step (None = let the policy act)."""
        if self.phase != "verify" or self.demo is None or step.practice:
            return None
        if self.replay_episode is None:
            if step.tick != 0:
                return None  # wait for a fresh attempt from 0%
            self.replay_episode, self.replay_index = step.episode, 0
        if step.episode != self.replay_episode or self.replay_index >= len(self.demo):
            return None
        a = int(self.demo.actions[self.replay_index])
        self.replay_index += 1
        return a

    def on_attempt_end(self, step: Step) -> str | None:
        if self.phase != "verify" or self.replay_episode is None or step.episode != self.replay_episode:
            return None
        self.phase = "normal"
        if step.won:
            self.demo.verified = True
            if self.path:
                self.demo.save(self.path)
            return "replay VERIFIED: the stitched inputs beat the level from 0%. Now distilling it into the model"
        return (f"replay drifted and died at {step.percent:.1f}% (GD's checkpoint restore isn't exact "
                "here); still learning from the stitched run")

    @property
    def replaying(self) -> bool:
        return self.phase == "verify"


class Backplay:
    """Learning a whole run backwards from its end ("Learning Montezuma's Revenge from a
    single demonstration", Salimans & Chen 2018).

    Each normal-mode attempt replays the stitched run's inputs up to decision `k`, then the
    policy takes over (GD is deterministic, so it takes over in exactly the demo's state).
    Once the policy beats the level from `k` often enough, `k` moves back. At k = 0 the
    policy plays the whole level from 0% by itself.
    """

    def __init__(self, demo_len: int, decisions_per_s: float, start_s: float = 2.0, step_s: float = 1.0,
                 window: int = 8, need: float = 0.5):
        self.step = max(1, int(step_s * decisions_per_s))
        self.k = max(0, demo_len - int(start_s * decisions_per_s))
        self.demo_len = demo_len
        self.window, self.need = window, need
        self.results: list[bool] = []
        self.attempts_here = 0

    @property
    def done(self) -> bool:
        return self.k == 0

    def percent(self) -> float:
        return 100.0 * self.k / max(1, self.demo_len)

    def on_result(self, won: bool) -> str | None:
        self.attempts_here += 1
        self.results = (self.results + [won])[-self.window:]
        if self.k > 0 and len(self.results) >= self.window and sum(self.results) >= self.need * self.window:
            self.k = max(0, self.k - self.step)
            n, self.attempts_here, self.results = self.attempts_here, 0, []
            if self.k == 0:
                return f"backplay: the model now plays the whole level itself (from 0%) after {n} attempts"
            return f"backplay: model takes over from {self.percent():.1f}% of the run now (mastered the later part in {n} attempts)"
        return None
