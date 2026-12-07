"""Practice-mode curriculum.

An agent that always restarts from 0% would spend almost all its time on the first few
seconds of a long level. Like a human in practice mode, we place checkpoints as the agent
survives, so it gets lots of attempts at the part it's actually stuck on.

Bad checkpoints are the risk: one saved a moment before an unavoidable death (e.g. a cube
mid-jump heading into spikes) makes every attempt from it hopeless. So each new checkpoint
starts *unverified*:

- It becomes verified as soon as any attempt survives `verify_s` seconds past it, which
  proves it isn't a trap. Verified checkpoints are never removed for deaths: a hard
  section is not a bad checkpoint.
- If the agent dies within `safety_s` of placing it (same life), it's removed at once.
- If `doom_attempts` attempts in a row die within `verify_s` of respawning at it, *all at
  the same spot* (within 1.5 blocks), it's removed and the agent goes back to the previous
  checkpoint. Same-spot deaths regardless of what the agent tries are the signature of a
  doomed state; deaths scattered around just mean the agent is still bad at the section.

The mod reports how many checkpoints actually exist (it may delay or skip a request when
the player is mid-air or next to a spike), so this bookkeeping follows the real game.

This is training-only. Sightreading (`play`) always runs from 0% with no checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import protocol as P
from .env import Step

TICKS_PER_SECOND = 240


@dataclass
class Checkpoint:
    placed_episode: int
    placed_tick: int
    verified: bool = False
    removing: bool = False
    death_xs: list = None  # x of recent quick deaths from this checkpoint


class PracticeCurriculum:
    def __init__(self, enabled: bool, checkpoint_every_s: float = 2.0, verify_s: float = 1.5,
                 doom_attempts: int = 20, safety_s: float = 1.0, same_spot: float = 45.0):
        self.enabled = enabled
        self.checkpoint_every = int(checkpoint_every_s * TICKS_PER_SECOND)
        self.verify = int(verify_s * TICKS_PER_SECOND)
        self.doom_attempts = doom_attempts
        self.safety = int(safety_s * TICKS_PER_SECOND)
        self.same_spot = same_spot
        self.removed = 0
        self.removed_safety = 0
        self.removed_doom = 0
        self._queue: list[int] = []
        self._stack: list[Checkpoint] = []
        self._last_request_tick = 0
        self._last_episode = -1

    def on_new_level(self) -> None:
        self._queue.clear()
        self._queue.append(P.CMD_PRACTICE_ON if self.enabled else P.CMD_PRACTICE_OFF)
        self._stack.clear()

    def command(self, step: Step) -> int:
        """The command to attach to the reply for this step."""
        if step.episode != self._last_episode:
            self._last_episode = step.episode
            self._last_request_tick = 0

        if self.enabled:
            if step.practice != self.enabled and P.CMD_PRACTICE_ON not in self._queue:
                self._queue.append(P.CMD_PRACTICE_ON)
            elif step.practice:
                self._sync(step)
                self._update(step)
        elif step.practice and P.CMD_PRACTICE_OFF not in self._queue:
            self._queue.append(P.CMD_PRACTICE_OFF)

        return self._queue.pop(0) if self._queue else P.CMD_NONE

    # ---- internals ------------------------------------------------------------------
    def _sync(self, step: Step) -> None:
        """Match our checkpoint stack to the number the game reports."""
        while len(self._stack) < step.checkpoints:
            self._stack.append(Checkpoint(step.episode, step.tick))
        while len(self._stack) > step.checkpoints:
            self._stack.pop()

    def _since(self, cp: Checkpoint, step: Step) -> int:
        """Ticks since the player was last at this checkpoint (placed it or respawned there)."""
        return step.tick - cp.placed_tick if step.episode == cp.placed_episode else step.tick

    def _remove(self, cp: Checkpoint) -> None:
        cp.removing = True
        self.removed += 1
        self._queue.append(P.CMD_REMOVE_CHECKPOINT)

    def _update(self, step: Step) -> None:
        if step.won:
            # Reached the end in practice: start a fresh pass from 0% with the improved policy.
            self._queue.append(P.CMD_CLEAR_CHECKPOINTS)
            return

        top = self._stack[-1] if self._stack else None
        if top is not None and not top.verified and not top.removing:
            t = self._since(top, step)
            if t >= self.verify:
                top.verified = True  # an attempt got well past it: not a trap
            elif step.dead:
                placed_this_life = step.episode == top.placed_episode
                if placed_this_life and t < self.safety:
                    self._remove(top)
                    self.removed_safety += 1
                else:
                    xs = top.death_xs = (top.death_xs or []) + [step.x]
                    xs = top.death_xs = xs[-self.doom_attempts:]
                    if len(xs) >= self.doom_attempts and max(xs) - min(xs) <= self.same_spot:
                        self._remove(top)
                        self.removed_doom += 1
                return

        if step.dead:
            return
        if step.tick - self._last_request_tick >= self.checkpoint_every and \
                (top is None or top.verified):
            self._queue.append(P.CMD_MARK_CHECKPOINT)
            self._last_request_tick = step.tick
