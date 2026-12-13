"""Campaign: beat the main levels one after another.

When the model beats the current level from 0% by itself (a passed exam, see train.py),
the trainer asks the mod to open the next level (CMD_LOAD_LEVEL). Progress is kept in
<run>/campaign.json, which the in-game panel reads to draw the level grid:

  todo      not started
  training  being learned (frontier search / backplay)
  exact     an exact 0-100% input sequence exists (replay beats it), the model can't yet
  beaten    the model beat it from 0% on its own

The same network is trained on every level, so later levels start from everything the
earlier ones taught it (and the earlier levels' demos stay on disk).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

# Official main levels (GD 2.2), by level ID. Labels only: the game supplies the levels.
MAIN_LEVELS = {
    1: "Stereo Madness", 2: "Back On Track", 3: "Polargeist", 4: "Dry Out",
    5: "Base After Base", 6: "Cant Let Go", 7: "Jumper", 8: "Time Machine", 9: "Cycles",
    10: "xStep", 11: "Clutterfunk", 12: "Theory of Everything", 13: "Electroman Adventures",
    14: "Clubstep", 15: "Electrodynamix", 16: "Hexagon Force", 17: "Blast Processing",
    18: "Theory of Everything 2", 19: "Geometrical Dominator", 20: "Deadlocked",
    21: "Fingerdash", 22: "Dash",
}

ORDER = {"todo": 0, "training": 1, "exact": 2, "beaten": 3,
         "failed": 4, "unavailable": 4, "harvested": 4}  # ladder: final, never overwritten by update()


def parse_levels(spec: str) -> list[int]:
    """"main" = 1-22, or a list like "1-5,8"."""
    if spec == "main":
        return list(MAIN_LEVELS)
    ids: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            ids += list(range(int(a), int(b) + 1))
        elif part.strip():
            ids.append(int(part))
    return ids


class Campaign:
    def __init__(self, run_dir: Path, level_ids: list[int]):
        self.path = run_dir / "campaign.json"
        self.levels: dict[int, dict] = {
            i: dict(id=i, name=MAIN_LEVELS.get(i, f"Level {i}"), status="todo", best=0.0,
                    model_best=0.0, attempts=0, frontier=0.0, takeover=100.0, backplay_k=None,
                    seconds=0.0)
            for i in level_ids}
        self.current = level_ids[0]
        self._last_save = 0.0
        self._last_tick: tuple[int, float] | None = None
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text())
                for row in data.get("levels", []):
                    if row.get("id") in self.levels:
                        self.levels[row["id"]].update(row)
                if data.get("current") in self.levels:
                    self.current = data["current"]
            except Exception as e:  # damaged file: start the bookkeeping over
                print(f"[gdzero] could not read {self.path.name} ({e}); starting a new campaign file", flush=True)

    def __contains__(self, level_id: int) -> bool:
        return level_id in self.levels

    @property
    def beaten(self) -> int:
        return sum(1 for r in self.levels.values() if r["status"] == "beaten")

    @property
    def total(self) -> int:
        return len(self.levels)

    def tick(self, level_id: int) -> None:
        """Adds the wall time since the previous tick to the level's training time (gaps over
        a minute, e.g. the trainer or GD being down, don't count)."""
        now = time.time()
        if self._last_tick and self._last_tick[0] == level_id and level_id in self.levels:
            gap = now - self._last_tick[1]
            if gap < 60:
                row = self.levels[level_id]
                row["seconds"] = row.get("seconds", 0.0) + gap
        self._last_tick = (level_id, now)

    def minutes(self, level_id: int) -> float:
        return self.levels.get(level_id, {}).get("seconds", 0.0) / 60.0

    def update(self, level_id: int, **values) -> None:
        row = self.levels.get(level_id)
        if row is None:
            return
        status = values.pop("status", None)
        if status and ORDER[status] > ORDER[row["status"]]:
            row["status"] = status
        for k, v in values.items():
            if k in ("best", "model_best", "frontier"):
                row[k] = max(row[k], v)
            else:
                row[k] = v

    def log(self, level_id: int | None, event: str, **data) -> None:
        """Appends one milestone to <run>/journal.jsonl (read by `python -m gdzero report`, which
        builds the tables for docs/architecture.tex). Never raises: it is only bookkeeping."""
        try:
            row = self.levels.get(level_id, {})
            rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), level=level_id, name=row.get("name", ""),
                       event=event, minutes=round(self.minutes(level_id), 2) if level_id else 0.0, **data)
            with open(self.path.with_name("journal.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=float) + "\n")
        except Exception:
            pass

    def next_level(self) -> int | None:
        """The first level after the current one (wrapping) that isn't beaten yet."""
        ids = list(self.levels)
        start = ids.index(self.current)
        for i in ids[start + 1:] + ids[:start + 1]:
            if self.levels[i]["status"] != "beaten":
                return i
        return None

    def save(self, force: bool = False) -> None:
        now = time.time()
        if not force and now - self._last_save < 2.0:
            return
        self._last_save = now
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps({"current": self.current, "beaten": self.beaten, "total": self.total,
                                   "levels": list(self.levels.values())}, indent=1))
        try:
            # Retried (a reader or the indexer can hold the file for a moment); a failed save
            # must never stop training (Dec 7: it killed a benchmark trainer).
            from .search import replace_retry
            replace_retry(tmp, self.path)
        except OSError as e:
            print(f"[gdzero] could not save {self.path.name} ({e}); will retry", flush=True)


class Ladder(Campaign):
    """Rated online levels, easiest tier first (levels.py makes the list).

    Each tier samples `per_tier` levels at random from the list. A level counts as beaten
    when the AI passes its exam from 0%, and as failed when no full run is found within the
    tier's time (or it isn't beaten within twice that). Once every sampled level of the tier
    is beaten or failed: at least `pass_frac` beaten -> next tier; otherwise another batch of
    the same tier, up to `rounds` batches, then the ladder ends ("how far it gets").
    Levels GD can't open (download failed) are replaced by another sample.

    State lives in campaign.json ("ladder": tier, round, history) next to the level rows.
    """

    def __init__(self, run_dir: Path, level_file: Path, per_tier: int = 5, pass_frac: float = 0.6,
                 rounds: int = 2, minutes: list[float] | None = None, seed: int = 0, start: str = "",
                 shard: str = "", harvest: bool = False, harvest_max_tier: str = ""):
        data = json.loads(Path(level_file).read_text())
        self.tiers: list[str] = data["tiers"]
        # Harvest rounds may stop below the hardest tier (Dec 12: easy/normal gave 16/16 levels at
        # ~3 min each, insane 0/8 in 330 min): more levels per hour for a sight-reader that can't
        # play easy levels yet.
        cap = harvest_max_tier.replace("-", " ").replace("_", " ").strip().lower()
        if cap and cap not in self.tiers:
            raise SystemExit(f"--harvest-max-tier: unknown tier {cap!r} (tiers: {', '.join(self.tiers)})")
        self.max_tier = self.tiers.index(cap) if cap else len(self.tiers) - 1
        self.pool: dict[str, list[dict]] = data["levels"]
        # Harvest (--harvest): collect one exact run per level as training data for the
        # sight-reader; every tier in turn, forever, never a held-out test level.
        self.harvest = harvest
        held = Path(level_file).with_name("heldout.json")
        if held.exists():
            out = {l["id"] for l in json.loads(held.read_text())["levels"]}
            self.pool = {t: [l for l in ls if l["id"] not in out] for t, ls in self.pool.items()}
        if shard:
            # Parallel GD instances ("2/4" = the 3rd of 4): each takes every n-th level by id,
            # so no two instances ever train on the same level.
            k, n = (int(v) for v in shard.split("/"))
            self.pool = {t: [l for l in ls if l["id"] % n == k] for t, ls in self.pool.items()}
        self.per_tier, self.pass_frac, self.rounds, self.seed = per_tier, pass_frac, rounds, seed
        self.tier_minutes = minutes or [20, 20, 30, 30, 40, 60, 60, 90, 90, 120]
        self.path = run_dir / "campaign.json"
        self.levels: dict[int, dict] = {}
        # A new ladder may start above the easiest tier ("easy-demon" = "easy demon").
        start = start.replace("-", " ").replace("_", " ").strip().lower()
        if start and start not in self.tiers:
            raise SystemExit(f"--ladder-start: unknown tier {start!r} (tiers: {', '.join(self.tiers)})")
        self.state = dict(tier=self.tiers.index(start) if start else 0, round=0, done=False, history=[])
        self.current = 0
        self._last_save = 0.0
        self._last_tick = None
        if self.path.exists():
            try:
                saved = json.loads(self.path.read_text())
                for row in saved.get("levels", []):
                    self.levels[row["id"]] = row
                self.state.update(saved.get("ladder", {}))
                self.current = saved.get("current", 0)
            except Exception as e:
                print(f"[gdzero] could not read {self.path.name} ({e}); starting a new ladder", flush=True)
                self.levels = {}
        # Levels picked from an older list that the current list leaves out (e.g. two-player
        # levels, filtered since Dec 7) are dropped unless finished, and replaced.
        allowed = {l["id"] for tier in self.pool.values() for l in tier}
        for r in list(self._batch()):
            if r["status"] in ("todo", "training") and r["id"] not in allowed:
                del self.levels[r["id"]]
                print(f"[gdzero] ladder: dropping {r['name']} ({r['id']}): no longer in the level list", flush=True)
                self._sample(1)
        if not self._batch():
            self._sample()
        if self.current not in self.levels or self.levels[self.current]["status"] in ("beaten", "failed", "unavailable"):
            nxt = self.next_level()
            self.current = nxt if nxt is not None else self.current

    # ---- bookkeeping --------------------------------------------------------------
    @property
    def pool_total(self) -> int:
        """Levels in this ladder's list (after the shard and held-out filters)."""
        return sum(len(v) for v in self.pool.values())

    @property
    def beaten(self) -> int:
        # Harvest: a level is done when its run is recorded (shown as "levels X/Y" in GD).
        status = "harvested" if self.harvest else "beaten"
        return sum(1 for r in self.levels.values() if r["status"] == status)

    @property
    def total(self) -> int:
        return self.pool_total if self.harvest else len(self.levels)

    @property
    def tier_name(self) -> str:
        return self.tiers[min(self.state["tier"], len(self.tiers) - 1)]

    def _batch(self) -> list[dict]:
        return [r for r in self.levels.values()
                if r.get("tier") == self.tier_name and r.get("round") == self.state["round"]]

    def _sample(self, n: int | None = None) -> int:
        import random
        rng = random.Random(f"{self.seed}-{self.state['tier']}-{self.state['round']}-{len(self.levels)}")
        pool = [l for l in self.pool.get(self.tier_name, []) if l["id"] not in self.levels]
        picks = rng.sample(pool, min(len(pool), n if n is not None else self.per_tier))
        for l in picks:
            self.levels[l["id"]] = dict(
                id=l["id"], name=l["name"], tier=self.tier_name, round=self.state["round"], stars=l.get("stars"),
                length=LENGTH_NAMES[l.get("length", 0)] if 0 <= l.get("length", 0) < 6 else "?",
                version=l.get("version"), status="todo", best=0.0, model_best=0.0, attempts=0, frontier=0.0,
                takeover=100.0, backplay_k=None, seconds=0.0)
        return len(picks)

    def skip_minutes(self, level_id: int) -> float:
        tier = self.levels.get(level_id, {}).get("tier", self.tier_name)
        i = self.tiers.index(tier) if tier in self.tiers else 0
        return float(self.tier_minutes[min(i, len(self.tier_minutes) - 1)])

    def fail(self, level_id: int, status: str = "failed") -> None:
        row = self.levels.get(level_id)
        if row is not None and row["status"] != "beaten":
            row["status"] = status
            if status == "unavailable":
                self._sample(1)  # keep the batch size
            self.log(level_id, status, frontier=round(row.get("frontier", 0.0), 1))

    def next_level(self) -> int | None:
        """Next unfinished level of this tier's batch; closes the tier when the batch is done."""
        if self.harvest and self.state["tier"] > self.max_tier and not self.state["done"]:
            self.state["tier"], self.state["round"] = 0, self.state["round"] + 1  # above the cap: new round
            self._sample()
            self.save(force=True)
        while not self.state["done"]:
            for r in self._batch():
                if r["status"] in ("todo", "training", "exact") and r["id"] != self.current:
                    return r["id"]
            cur = self.levels.get(self.current)
            if cur is not None and cur in self._batch() and cur["status"] in ("todo", "training", "exact"):
                return self.current
            if self.harvest:
                # Next tier whatever happened; after the last one, a new round from the easiest.
                done = [r for r in self._batch() if r["status"] in ("harvested", "failed")]
                self.log(None, "harvest_batch", tier=self.tier_name, round=self.state["round"],
                         harvested=sum(r["status"] == "harvested" for r in done), of=len(done))
                for _ in range(len(self.tiers)):
                    self.state["tier"] += 1
                    if self.state["tier"] > self.max_tier:
                        self.state["tier"], self.state["round"] = 0, self.state["round"] + 1
                    if self._sample():
                        break
                else:
                    self.state["done"] = True  # every level of every tier tried
                    return None
                self.save(force=True)
                continue
            batch = [r for r in self._batch() if r["status"] in ("beaten", "failed")]
            beaten = sum(r["status"] == "beaten" for r in batch)
            passed = bool(batch) and beaten >= self.pass_frac * len(batch) - 1e-9
            result = dict(tier=self.tier_name, round=self.state["round"], beaten=beaten, of=len(batch),
                          passed=passed, minutes=round(sum(r.get("seconds", 0.0) for r in batch) / 60.0, 1))
            self.state["history"].append(result)
            self.log(None, "tier_passed" if passed else "tier_failed", **result)
            print(f"[gdzero] ladder: {self.tier_name} round {self.state['round'] + 1}: {beaten}/{len(batch)} beaten -> "
                  f"{'next tier' if passed else 'not passed'}", flush=True)
            if passed:
                self.state["tier"] += 1
                self.state["round"] = 0
            else:
                self.state["round"] += 1
            if self.state["tier"] >= len(self.tiers) or self.state["round"] >= self.rounds:
                self.state["done"] = True
                reached = "every tier passed" if self.state["tier"] >= len(self.tiers) else f"stopped at {self.tier_name}"
                self.log(None, "ladder_end", reached=reached, history=self.state["history"])
                print(f"[gdzero] ladder finished: {reached}", flush=True)
                self.save(force=True)
                return None
            if self._sample() == 0:  # tier list exhausted
                self.state["done"] = True
                return None
            self.save(force=True)
        return None

    def save(self, force: bool = False) -> None:
        now = time.time()
        if not force and now - self._last_save < 2.0:
            return
        self._last_save = now
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps({"current": self.current, "beaten": self.beaten, "total": self.total,
                                   "pool_total": self.pool_total,
                                   "tier_minutes": {t: self.tier_minutes[min(i, len(self.tier_minutes) - 1)]
                                                    for i, t in enumerate(self.tiers)},
                                   "ladder": dict(self.state, tier_name=self.tier_name),
                                   "levels": list(self.levels.values())}, indent=1))
        try:
            # Retried (a reader or the indexer can hold the file for a moment); a failed save
            # must never stop training (Dec 7: it killed a benchmark trainer).
            from .search import replace_retry
            replace_retry(tmp, self.path)
        except OSError as e:
            print(f"[gdzero] could not save {self.path.name} ({e}); will retry", flush=True)


LENGTH_NAMES = ["tiny", "short", "medium", "long", "XL", "platformer"]
