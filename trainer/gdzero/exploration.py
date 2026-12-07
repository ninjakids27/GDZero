"""Breaking out of "die at the same spot forever" loops.

Three mechanisms, all keyed by the player's x position on a level (1 block = 30 units):

1. Diminishing progress reward ("novelty"): every attempt that passes through a block
   makes that block worth less next time, down to a floor. Ground the agent has covered
   hundreds of times barely pays; new ground pays full price. Repeating the same run
   therefore earns less and less, and pushing past the usual death spot is what pays.

2. Stagnation penalty: the longer the agent goes without beating its best on a level,
   the more each death costs. It's the same for every death, so the agent can't dodge it
   by dying somewhere new; it simply makes "keep doing what fails" increasingly costly.

3. Sticky exploration near death walls: per-decision coin flips at 60 Hz almost never
   produce "wait a moment longer" or "hold a bit longer", which is exactly what fixes most
   GD deaths. Shortly before a spot where the agent keeps dying, it repeats its previous
   action with some probability, producing those longer holds and waits. The probability
   of the action actually taken is recorded, so PPO's importance ratio stays correct.

4. Distance records: every block beyond the furthest the agent has ever reached on the
   level earns a large bonus, so each attempt is pushed to beat the last record (24-35%
   the first time, then 60-80%, ...). In normal mode (runs from 0%), an attempt that ends
   short of its recent best (the furthest of the last 20 attempts) is penalized in
   proportion to how short it fell.

Counts decay over time, so once the agent gets past a wall, the pressure fades.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field

BIN = 30.0  # one block


@dataclass
class LevelMemory:
    visits: defaultdict = field(default_factory=lambda: defaultdict(float))  # bin -> decayed attempts through it
    deaths: defaultdict = field(default_factory=lambda: defaultdict(float))  # bin -> decayed deaths in it
    death_percent: dict = field(default_factory=dict)                         # bin -> % (for messages)
    best_x: float = 0.0
    attempts_since_best: int = 0
    hot: list = field(default_factory=list)                                   # [(bin, deaths)] over threshold
    recent_runs: deque = field(default_factory=lambda: deque(maxlen=20))      # distances of recent runs from 0%
    announced: set = field(default_factory=set)


class Explorer:
    def __init__(self, enabled: bool = True, novelty_scale: float = 20.0, novelty_floor: float = 0.25,
                 stagnation_coef: float = 0.5, stagnation_cap: float = 3.0, stuck_deaths: float = 15.0,
                 sticky_max: float = 0.5, window_s: float = 1.5, decay: float = 0.997,
                 record_bonus: float = 0.3, shortfall_penalty: float = 1.0):
        self.enabled = enabled
        self.novelty_scale = novelty_scale
        self.novelty_floor = novelty_floor
        self.stagnation_coef = stagnation_coef
        self.stagnation_cap = stagnation_cap
        self.stuck_deaths = stuck_deaths
        self.sticky_max = sticky_max
        self.window_s = window_s
        self.decay = decay
        self.record_bonus = record_bonus
        self.shortfall_penalty = shortfall_penalty
        self.levels: dict[str, LevelMemory] = defaultdict(LevelMemory)

    # ---- rewards --------------------------------------------------------------------
    def progress_multiplier(self, key: str, x: float) -> float:
        if not self.enabled:
            return 1.0
        v = self.levels[key].visits.get(int(x // BIN), 0.0)
        return max(self.novelty_floor, 1.0 / math.sqrt(1.0 + v / self.novelty_scale))

    def record_reward(self, key: str, x0: float, x1: float) -> float:
        """Bonus for the part of [x0, x1] beyond the level's distance record."""
        if not self.enabled or self.record_bonus <= 0:
            return 0.0
        best = self.levels[key].best_x
        new_ground = max(0.0, x1 - max(x0, best))
        return new_ground / BIN * self.record_bonus

    def shortfall(self, key: str, x: float, from_start: bool) -> float:
        """Penalty (positive) for a run from 0% that ends short of its recent best."""
        if not self.enabled or not from_start or self.shortfall_penalty <= 0:
            return 0.0
        runs = self.levels[key].recent_runs
        if len(runs) < 3:
            return 0.0
        target = max(runs)
        if target <= 0 or x >= target:
            return 0.0
        return self.shortfall_penalty * (target - x) / target

    def stagnation_penalty(self, key: str) -> float:
        """Extra (positive) amount to subtract from the reward on death."""
        if not self.enabled:
            return 0.0
        n = self.levels[key].attempts_since_best
        return self.stagnation_coef * min(self.stagnation_cap, math.log1p(n / 10.0))

    # ---- exploration ----------------------------------------------------------------
    def sticky_prob(self, key: str, x: float, speed: float) -> float:
        """Probability of repeating the previous action at position x."""
        if not self.enabled or self.sticky_max <= 0:
            return 0.0
        mem = self.levels[key]
        if not mem.hot:
            return 0.0
        lo, hi = int(x // BIN), int((x + max(speed, 100.0) * self.window_s) // BIN) + 1
        worst = 0.0
        for b, d in mem.hot:
            if lo <= b <= hi:
                worst = max(worst, d)
        if worst <= 0:
            return 0.0
        return self.sticky_max * min(1.0, (worst - self.stuck_deaths) / self.stuck_deaths + 0.25)

    # ---- bookkeeping ----------------------------------------------------------------
    def end_attempt(self, key: str, start_x: float, end_x: float, died: bool, percent: float,
                    from_start: bool = False) -> str | None:
        """Call once per attempt. Returns a message when a new death wall is detected."""
        if not self.enabled:
            return None
        mem = self.levels[key]
        if from_start:
            mem.recent_runs.append(end_x)
        d = self.decay
        for table in (mem.visits, mem.deaths):
            for b in list(table):
                table[b] *= d
                if table[b] < 0.05:
                    del table[b]

        b0, b1 = int(start_x // BIN), int(end_x // BIN)
        for b in range(b0, b1 + 1):
            mem.visits[b] += 1.0

        if end_x > mem.best_x + BIN:
            mem.best_x = end_x
            mem.attempts_since_best = 0
        else:
            mem.attempts_since_best += 1

        # Getting past a wall makes it fade quickly, so exploration pressure moves on with
        # the agent instead of lingering over solved sections.
        for b in list(mem.deaths):
            if b0 <= b < b1 - 1:
                mem.deaths[b] *= 0.7

        message = None
        if died:
            mem.deaths[b1] += 1.0
            mem.death_percent[b1] = percent
        # A wall is a block where (with its neighbours) the agent keeps dying.
        hot = []
        for b in mem.deaths:
            total = mem.deaths.get(b - 1, 0) + mem.deaths[b] + mem.deaths.get(b + 1, 0)
            if total >= self.stuck_deaths and mem.deaths[b] >= mem.deaths.get(b - 1, 0) \
                    and mem.deaths[b] >= mem.deaths.get(b + 1, 0):
                hot.append((b, total))
        mem.hot = hot
        for b, total in hot:
            if not any(abs(b - a) <= 2 for a in mem.announced):
                mem.announced.add(b)
                message = (f"stuck at ~{mem.death_percent.get(b, percent):.1f}% "
                           f"({total:.0f} recent deaths): exploring harder before it")
        mem.announced = {a for a in mem.announced if any(abs(a - b) <= 2 for b, _ in hot)}
        return message
