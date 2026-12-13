"""Assisted runs: how many times must the sight-reader be helped to get through a level?

The model plays a level greedily from 0%. At each death a short search (the frontier search's
moves: shift one input edge, add a tap, or re-play the last moments with random timings or with
the model sampled) looks for the *smallest* change to the inputs so far that gets the player at
least MARGIN_S past the spot where it died; then the model plays on, greedily, from there. Each
such fix is one **intervention**: one mistake the model made.

    interventions per minute = interventions / minutes of level covered

is a closed-loop error rate over the *whole* level, where the plain first-look exam (exam.py)
only sees the first mistake (most first looks die in the first 1-3%). 0 interventions = the
level was sight-read in one attempt. GD is deterministic, so the same model gives the same count.

Two uses:
  eval     (default) held-out levels (levels/heldout.json): the generalisation measure. Nothing
           is kept for training. Results: <runs>/assist/<tag>.csv (one row per level) and
           <runs>/assist/<tag>.jsonl (every intervention).
  collect  (--collect RUN) training levels: the assisted run (the model's own states, its own
           greedy inputs, and the fixes where it went wrong) is recorded and saved to
           <runs>/RUN/corrections/<level>.npz: on-policy training data (DAgger, Ross et al.
           2011), labelled by GD itself. sightread.py trains on it with --corrections.

    python -m gdzero assist --port 27970 [--model PATH] [--tag NAME] [--max-seconds 60]
    python -m gdzero assist --collect corrections --levels levels/trainset.json --port 27971
    python -m gdzero assist --list                       the results so far

GD must be running with the autopilot arguments on --port (tools/autopilot.sh --gd-only).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch

from . import protocol as P
from . import sightread
from .actor import Actor
from .distill import Demo, Tape, stitch
from .env import GameServer, Step
from .model import build_model
from .progress import hm
from .search import TimingModel, game_mode

TPS = 240
MARGIN_S = 0.3          # a fix must carry the player this far past the old death
LEVEL_TIME_CAP = 600.0  # game seconds: a looping level ends here (as in exam.py)


def _safe(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", key).strip("_") or "level"


class Game:
    """The GD connection as whole attempts. `cur` is the observation waiting for our reply."""

    def __init__(self, server: GameServer):
        self.server = server
        self.cur: Step | None = None
        self.status: bytes | None = None
        self._last_status = 0.0

    def recv(self) -> Step:
        self.cur = self.server.recv()
        return self.cur

    def reply(self, hold: bool, cmd: int = P.CMD_NONE, arg: int = 0, replay: bytes | None = None) -> None:
        status = None
        if self.status is not None and time.time() - self._last_status > 0.25:
            status, self._last_status = self.status, time.time()
        self.server.send(bool(hold), cmd, arg, status, replay)
        self.cur = None

    def begin(self, restore: int | None = None) -> Step:
        """First observation of the next attempt. After a death, `restore` asks GD to start it
        from that snapshot slot (protocol v8; GD starts at 0% if it has none); a running
        attempt is reset."""
        started = False
        while True:
            s = self.cur if self.cur is not None else self.recv()
            if s.terminal:
                self.reply(False, P.CMD_RESTORE if restore is not None else P.CMD_NONE, restore or 0)
                restore, started = None, True
                continue
            if started or s.tick == 0:
                return s
            self.reply(False, P.CMD_RESET)  # mid-attempt leftover: end it
            started = True

    def load(self, level_id: int, timeout: float = 120.0) -> Step | None:
        """Opens a level (online id or 1-22). None if GD couldn't (it falls back to main level 1)."""
        t0 = time.time()
        asked = False
        while time.time() - t0 < timeout:
            s = self.cur if self.cur is not None else self.recv()
            if s.level is not None and s.level.level_id == level_id and (s.new_level or asked):
                return s
            if asked and s.new_level and s.level is not None and s.level.level_id == 1 and level_id != 1:
                return None  # download failed
            if s.level is not None and s.level.level_id == level_id and not asked:
                return s  # already there
            self.reply(False, P.CMD_LOAD_LEVEL, level_id)
            asked = True
        return None


class Player:
    """The model under test, frozen (one network per level, so the count belongs to it)."""

    def __init__(self, path: Path):
        data = torch.load(path, map_location="cpu", weights_only=False)
        self.config = data["config"]
        if self.config.get("history"):
            raise SystemExit(f"{path}: models with frame history can't act yet (model.history_features)")
        net = build_model(self.config)
        net.load_state_dict(data["model"])
        self.actor = Actor(self.config, torch.device("cpu"), trace=True)
        self.actor.load_from(net)
        self.steps = int(data.get("steps", 0))
        self.levels = list(data.get("levels", []))
        self.path = path

    def p_hold(self, s: Step) -> float:
        p, _ = self.actor.probs_value(sightread.prep_player(s.player), s.objects, s.num_objects)
        return p


class Attempt:
    """How one attempt is played, once its start is known (0%, or a restored snapshot at decision
    `d`): `prefix` = inputs from 0% (GD replays the part after `d` itself, protocol v4), then
    `explore_len` decisions of `explore` ("random" timings, or "sample"d from the model), then the
    model greedily. prefix[:d] must be the inputs that led to the snapshot."""

    def __init__(self, prefix, explore: str = "", explore_len: int = 0):
        self.prefix = np.asarray(prefix, np.uint8)
        self.explore, self.explore_len = explore, explore_len


class Result:
    def __init__(self):
        self.actions = np.zeros(0, np.uint8)  # every input from 0% that this attempt ran on
        self.tick = 0          # where it ended (death, win or the cap)
        self.won = False
        self.capped = False    # reached the stop tick (eval cap or a looping level) alive
        self.pct = 0.0
        self.start = 0         # decision it started at (> 0: restored from a snapshot)
        self.ok = True         # False: GD reset by itself mid-attempt (nothing to learn from it)


def play(game: Game, model: Player, make, fs: int, stop_tick: int, rng: np.random.Generator,
         timing: TimingModel, restore: int | None = None, snapshot: int = 0, tape: Tape | None = None) -> Result:
    """One attempt. `make(d)` returns its Attempt once the start decision d is known. `restore`:
    start from that snapshot slot if GD has one (else 0%). `snapshot`: CMD_SNAPSHOT argument sent
    with the prefix replay. The terminal observation is left unanswered in game.cur, so the
    next attempt can choose to restore."""
    res = Result()
    s = game.begin(restore)
    if s.tick % fs or (tape is not None and s.tick > 0):
        game.reply(False, P.CMD_RESET)  # not a decision boundary (shouldn't happen): start over
        s = game.begin(None)
    res.start = start = s.tick // fs
    att = make(start)
    if start > len(att.prefix):
        game.reply(False, P.CMD_RESET)
        s = game.begin(None)
        res.start = start = 0
        att = make(0)
    pre = att.prefix
    base = pre[:start]
    rest = pre[start:]
    replayed = 0
    if len(rest) > 0 and tape is None:
        game.reply(bool(rest[0]), P.CMD_SNAPSHOT if snapshot else P.CMD_NONE, snapshot,
                   replay=rest[1:].tobytes() if len(rest) > 1 else None)
        s = game.recv()
        replayed = len(rest)
    ours: list[int] = []
    explored, rand_left, rand_hold = 0, 0, bool(rng.random() < 0.5)
    looped = False
    while not s.terminal:
        if s.tick >= stop_tick or looped:
            res.capped, res.tick, res.pct = True, s.tick, float(s.percent)
            res.actions = np.concatenate([base, rest[:replayed], np.asarray(ours, np.uint8)]).astype(np.uint8)
            game.reply(False, P.CMD_RESET)
            return res
        dec = s.tick // fs
        if tape is not None and dec < len(pre):
            a = int(pre[dec])          # recording: every decision of the prefix, observed
        elif att.explore and explored < att.explore_len:
            if att.explore == "random":
                if rand_left <= 0:
                    rand_hold = not rand_hold
                    secs = timing.sample(game_mode(s.player), rand_hold, rng)
                    rand_left = max(1, int(round(secs * TPS / fs)))
                rand_left -= 1
                a = int(rand_hold)
            else:  # "sample": the model's own probabilities
                a = int(rng.random() < model.p_hold(s))
            explored += 1
        else:
            a = int(model.p_hold(s) > 0.5)
        if tape is not None:
            tape.append(s, a)
        ours.append(a)
        game.reply(bool(a))
        s = game.recv()
        if not s.terminal and s.tick == 0:  # GD started a new attempt by itself: doesn't count
            res.ok, res.tick = False, 0
            return res
        looped = s.tick >= LEVEL_TIME_CAP * TPS  # a looping level: cap it at the next decision
    res.won = bool(s.won)
    res.tick = s.tick
    res.pct = 100.0 if s.won else float(s.percent)
    if replayed and not ours:  # died inside the replayed part
        used = min(replayed, max(1, math.ceil(s.tick / fs) - start))
        res.actions = np.concatenate([base, rest[:used]]).astype(np.uint8)
    else:
        res.actions = np.concatenate([base, rest[:replayed], np.asarray(ours, np.uint8)]).astype(np.uint8)
    return res


def mutate(run: np.ndarray, lo: int, rng: np.random.Generator, dps: float, tried: set) -> np.ndarray | None:
    """The run with one timing change at or after decision `lo` (the frontier search's move: shift
    one input edge by 1-3 decisions, or add a short tap or gap). None if nothing new is left."""
    n = len(run)
    if n - lo < 2:
        return None
    lo = max(lo, 1)
    edges = np.nonzero(run[lo:] != run[lo - 1:n - 1])[0] + lo
    for _ in range(20):
        b = run.copy()
        if len(edges) == 0 or rng.random() < 0.25:
            i = int(rng.integers(lo, n))
            k = int(rng.integers(1, max(2, int(0.2 * dps) + 1)))
            b[i:i + k] = 1 - run[i]
        else:
            w = 0.75 ** np.arange(len(edges))[::-1]  # the latest edges are the likeliest culprits
            i = int(edges[rng.choice(len(edges), p=w / w.sum())])
            d = int(rng.choice([-3, -2, -1, 1, 2, 3]))
            if d > 0:
                b[i:i + d] = run[i - 1]
            else:
                b[max(lo, i + d):i] = run[i]
        sig = hash(b[lo:].tobytes())
        if sig not in tried and not np.array_equal(b, run):
            tried.add(sig)
            return b
    return None


def assist_level(game: Game, model: Player, fs: int, rng: np.random.Generator, timing: TimingModel,
                 cap_s: float, fix_attempts: int, level_minutes: float, log, show,
                 snapshots: bool = True) -> tuple[dict, np.ndarray | None, list]:
    """Assisted run of the level GD has open. Returns (result row, inputs of the assisted run,
    fix spans [(start, end) in decisions])."""
    dps = TPS / fs
    stop_tick = int(cap_s * TPS) if cap_s > 0 else int(LEVEL_TIME_CAP * TPS) + TPS
    t0 = time.time()
    first = play(game, model, lambda d: Attempt(np.zeros(0, np.uint8)), fs, stop_tick, rng, timing)
    attempts = 1
    run = first.actions
    reach_tick, won, capped = first.tick, first.won, first.capped
    first_pct = reach_pct = first.pct
    fixes: list[tuple[int, int]] = []
    stuck = False
    kinds: dict[str, int] = {}
    counts = dict(restored=0, verified=0, mismatch=0)
    snaps_on = snapshots
    show(reach_tick, len(fixes), attempts, reach_pct)
    while not (won or capped):
        if time.time() - t0 > level_minutes * 60:
            stuck = True
            break
        death = len(run)
        target = reach_tick + int(MARGIN_S * TPS)
        tried: set = set()
        found = None
        have_snaps = False
        k = 0
        cost = 0.0  # in full-replay attempts: a restored one counts a quarter
        while cost < fix_attempts and time.time() - t0 <= level_minutes * 60:
            window = min(8.0, 1.0 + cost / 25.0)  # seconds before the death, wider as attempts fail
            restore = None
            snapshot = 0
            # Mostly restart from a saved state near the death (cheap on heavy online levels, where
            # GD replays only ~300 decisions/s), the rest from 0%, more of them the longer the fix
            # takes: a restored attempt can only change inputs after its state, and states are only
            # saved on the ground (Dec 12, Awe: 25% from 0% still spent 94% of GD's time replaying).
            p_restore = 0.9 if cost < 50 else 0.75 if cost < 150 else 0.5
            if snaps_on and have_snaps and rng.random() < p_restore:
                restore = int(rng.integers(0, 1 << 16))
            r = rng.random()
            kind = "mutate" if r < 0.5 else "random" if r < 0.8 else "sample"
            plan = {}

            def make(d: int, kind=kind, window=window, plan=plan) -> Attempt:
                if kind == "mutate":
                    lo = max(d, death - int(window * dps))
                    m = mutate(run, lo, rng, dps, tried)
                    if m is not None:
                        plan["kind"] = "mutate"
                        return Attempt(m)
                if d > 0:  # restored: explore from the snapshot to past the old death
                    plan["kind"] = kind if kind != "mutate" else "random"
                    return Attempt(run[:d], plan["kind"], death - d + int(rng.uniform(0.0, 0.5) * dps))
                back = int(rng.uniform(0.1, window) * dps)
                cut = max(0, death - back)
                plan["kind"] = kind if kind != "mutate" else "random"
                return Attempt(run[:cut], plan["kind"], back + int(rng.uniform(0.0, 0.5) * dps))

            if restore is None and snaps_on and kind != "mutate":
                # A plain rewind from 0%: let GD keep up to 8 states over the window before the
                # cut, so the next attempts restart there instead of replaying the level.
                snapshot = (8 << 16) | min(int(window * dps), 0xFFFF)
                have_snaps = True
            res = play(game, model, make, fs, stop_tick, rng, timing, restore=restore, snapshot=snapshot)
            attempts += 1
            k += 1
            cost += 0.25 if res.start > 0 else 1.0
            if res.start > 0:
                counts["restored"] += 1
            elif restore is not None:
                have_snaps = False  # GD had none to restore (e.g. no grounded moment in the window)
            if res.ok and (res.won or res.capped or res.tick >= target):
                if res.start > 0:
                    # Found from a restored state: it counts only if it replays the same from 0%
                    # (restores were bit-exact in the probe, Dec 7; this keeps the count honest).
                    ver = play(game, model, lambda d, acts=res.actions: Attempt(acts), fs, stop_tick, rng, timing)
                    attempts += 1
                    if ver.ok and (ver.won or ver.capped or ver.tick >= target):
                        counts["verified"] += 1
                        res = ver
                    else:
                        counts["mismatch"] += 1
                        log(dict(event="mismatch", restored_tick=int(res.tick), replay_tick=int(ver.tick)))
                        if counts["mismatch"] >= 2:
                            snaps_on = False
                        continue
                found = (res, plan.get("kind", kind), k)
                break
            if k % 20 == 0:
                show(reach_tick, len(fixes), attempts, reach_pct)
        if found is None:
            stuck = True
            break
        res, kind, n_att = found
        n = min(len(res.actions), len(run))
        diff = np.nonzero(res.actions[:n] != run[:n])[0]
        start = int(diff[0]) if len(diff) else n
        fixes.append((start, death))
        kinds[kind] = kinds.get(kind, 0) + 1
        log(dict(event="fix", death_tick=int(reach_tick), new_tick=int(res.tick), start=start, death=death,
                 kind=kind, attempts=n_att, won=bool(res.won), capped=bool(res.capped)))
        run, reach_tick, won, capped, reach_pct = res.actions, res.tick, res.won, res.capped, res.pct
        show(reach_tick, len(fixes), attempts, reach_pct)
    covered_s = reach_tick / TPS
    row = dict(first_look_pct=round(first_pct, 2), interventions=len(fixes), covered_s=round(covered_s, 2),
               per_min=round(len(fixes) / max(covered_s / 60, 1e-9), 3), won=int(won), capped=int(capped),
               stuck=int(stuck), attempts=attempts, wall_s=round(time.time() - t0, 1),
               kinds=" ".join(f"{k}:{v}" for k, v in sorted(kinds.items()))
               + f" | restored {counts['restored']} verified {counts['verified']} mismatch {counts['mismatch']}")
    return row, run, fixes


def record(game: Game, model: Player, run: np.ndarray, fs: int, rng, timing) -> Demo | None:
    """Replays the assisted run decision by decision to record what the model saw on it."""
    tape = Tape()
    res = play(game, model, lambda d: Attempt(run), fs, int(LEVEL_TIME_CAP * TPS) + TPS, rng, timing, tape=tape)
    n = min(len(tape), len(run))
    if n == 0:
        return None
    t = tape.slice(0)
    t.player, t.objects, t.n, t.actions = t.player[:n], t.objects[:n], t.n[:n], t.actions[:n]
    demo = stitch([t], fs)
    demo.verified = bool(res.won)
    return demo


def load_levels(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["levels"] if isinstance(data, dict) else data


def show_results(folder: Path) -> None:
    files = sorted(folder.glob("*.csv"))
    if not files:
        print(f"no assisted runs yet ({folder})")
        return
    print(f"{'tag':<28} {'model':<34} levels  int/min  median  sight-read  first-look  covered")
    for f in files:
        rows = [r for r in csv.DictReader(open(f, encoding="utf-8")) if r.get("per_min", "") != ""]
        if not rows:
            continue
        pm = np.array([float(r["per_min"]) for r in rows])
        fl = np.array([float(r["first_look_pct"]) for r in rows])
        zero = sum(int(r["interventions"]) == 0 and (r["won"] == "1" or r["capped"] == "1") for r in rows)
        cov = np.mean([float(r["covered_s"]) for r in rows])
        m = rows[0]
        print(f"{f.stem:<28} {m['model'][:22] + ' ' + m['model_steps'] + 's/' + m['model_levels'] + 'L':<34} "
              f"{len(rows):>6}  {pm.mean():7.1f}  {np.median(pm):6.1f}  {zero:>10}  {fl.mean():9.1f}%  {cov:6.0f}s")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="gdzero assist", description=__doc__.split("\n")[0])
    ap.add_argument("--runs-dir", default=str(sightread.default_runs_dir()))
    ap.add_argument("--model", default="", help="default: <runs>/generalist/generalist.pt")
    ap.add_argument("--levels", default=str(Path(__file__).resolve().parent.parent / "levels" / "heldout.json"))
    ap.add_argument("--port", type=int, default=27970)
    ap.add_argument("--tag", default="", help="results file name (default: model name + date)")
    ap.add_argument("--max-seconds", type=float, default=60.0,
                    help="eval: play each level's first N seconds (0 = whole level)")
    ap.add_argument("--fix-attempts", type=int, default=400, help="search budget per fix before giving up, in attempts from 0%% (a restored attempt counts 1/4)")
    ap.add_argument("--level-minutes", type=float, default=20.0, help="wall-clock budget per level")
    ap.add_argument("--collect", default="", help="save the assisted runs to <runs>/COLLECT/corrections")
    ap.add_argument("--limit", type=int, default=0, help="only the first N levels of the list")
    ap.add_argument("--skip-done", action="store_true", help="collect: skip levels with a correction file")
    ap.add_argument("--shard", default="", help="k/N: only every N-th level of the list, starting at k "
                    "(split a collection across N GDs)")
    ap.add_argument("--resume", action="store_true", help="skip levels this tag's results file already has")
    ap.add_argument("--no-snapshots", action="store_true",
                    help="replay from 0%% every attempt instead of restoring GD states near the death (slower)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    runs = Path(a.runs_dir)
    out_dir = runs / "assist"
    if a.list:
        show_results(out_dir)
        return
    torch.set_num_threads(2)
    model_path = Path(a.model) if a.model else sightread.model_path(runs)
    model = Player(model_path)
    levels = load_levels(Path(a.levels))
    if a.limit:
        levels = levels[:a.limit]
    held = {lv["id"] for lv in load_levels(Path(__file__).resolve().parent.parent / "levels" / "heldout.json")}
    if a.collect and any(lv["id"] in held for lv in levels):
        raise SystemExit("refusing to collect training data on held-out levels (levels/heldout.json)")
    corr_dir = runs / a.collect / "corrections" if a.collect else None
    if corr_dir is not None and a.skip_done:
        levels = [lv for lv in levels if not list(corr_dir.glob(f"*_{lv['id']}.npz"))]
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/"))
        levels = levels[k::n]
    tag = a.tag or f"{model_path.parent.name}-{time.strftime('%Y%m%d-%H%M')}"
    if a.collect and not a.tag:
        tag = f"collect-{a.collect}-{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, jsonl_path = out_dir / f"{tag}.csv", out_dir / f"{tag}.jsonl"
    status_path = out_dir / f"status-{tag}.json"
    if a.resume and csv_path.exists():
        done = {int(r["id"]) for r in csv.DictReader(open(csv_path, encoding="utf-8"))}
        before = len(levels)
        levels = [lv for lv in levels if int(lv["id"]) not in done]
        print(f"[assist] resuming {tag}: {before - len(levels)} levels already done", flush=True)
    timing = TimingModel()
    for d in runs.glob("*/demos"):
        timing.load_dir(d)
    rng = np.random.default_rng(a.seed)
    print(f"[assist] {model_path} ({model.steps} steps, {len(model.levels)} levels); {len(levels)} levels, "
          + (f"collect -> {corr_dir}, whole levels; " if corr_dir else
             f"eval, first {a.max_seconds:g} s of each; " if a.max_seconds > 0 else "eval, whole levels; ")
          + f"results {csv_path}", flush=True)

    server = GameServer(port=a.port)
    server.wait_for_game()
    game = Game(server)
    t_start = time.time()
    walls: list[float] = []
    for li, lv in enumerate(levels):
        def eta() -> str:
            if not walls:
                return "?"
            return hm((len(levels) - li) * float(np.mean(walls)) / 60)

        s = game.load(int(lv["id"]))
        if s is None:
            print(f"[assist] {lv['name']} ({lv['id']}): unavailable", flush=True)
            row = dict(first_look_pct="", interventions="", covered_s="", per_min="", won="", capped="",
                       stuck="", attempts=0, wall_s=0, kinds="unavailable")
            run = None
        else:
            fs = s.level.frame_skip
            name = lv.get("name") or s.level.name
            t_lv = time.time()
            first_look = [-1.0]  # the HUD's green bar: how far the model got alone

            def show(tick: int, fixes: int, attempts: int, pct: float) -> None:
                secs = tick / TPS
                cap = a.max_seconds if a.max_seconds > 0 else 0
                line = (f"assist {li + 1}/{len(levels)} {name[:16]} | {secs:.0f}s"
                        + (f"/{cap:g}s" if cap else "") + f" | fixes {fixes} | {attempts} att | ETA {eta()}")
                if first_look[0] < 0:  # the first call comes right after the model's first look
                    first_look[0] = pct
                game.status = GameServer.status(P.PHASE_WATCHING, pct, pct, 0.0, first_look[0],
                                                attempts, li, len(levels), line)
                status = dict(tag=tag, model=str(model_path), level=li + 1, levels=len(levels), name=name,
                              covered_s=round(secs, 1), reach_pct=round(pct, 1), fixes=fixes, attempts=attempts,
                              level_minutes=round((time.time() - t_lv) / 60, 1),
                              eta_min=round((len(levels) - li) * float(np.mean(walls)) / 60, 1) if walls else None,
                              started=t_start, updated=time.time(), collect=a.collect or None)
                try:
                    tmp = status_path.with_name("status.json.tmp")
                    tmp.write_text(json.dumps(status))
                    tmp.replace(status_path)
                except OSError:
                    pass

            def log(ev: dict) -> None:
                ev.update(level_id=lv["id"], name=name, tag=tag, time=time.strftime("%Y-%m-%d %H:%M:%S"))
                with open(jsonl_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(ev) + "\n")

            row, run, fixes = assist_level(game, model, fs, rng, timing, a.max_seconds if not a.collect else 0.0,
                                           a.fix_attempts, a.level_minutes, log, show,
                                           snapshots=not a.no_snapshots)
            if corr_dir is not None and run is not None and len(run) > 0:
                demo = record(game, model, run, fs, rng, timing)
                if demo is not None:
                    path = corr_dir / f"{_safe(s.level.key)}.npz"
                    demo.save(path)
                    spans = np.asarray(fixes, np.int64).reshape(-1, 2)
                    np.save(path.with_suffix(".fixes.npy"), spans)
                    row["saved"] = len(demo)
            walls.append(row["wall_s"])
            print(f"[assist] {li + 1}/{len(levels)} {lv.get('tier', ''):13s} {name}: first look "
                  f"{row['first_look_pct']}%, {row['interventions']} fixes in {row['covered_s']} s "
                  f"({row['per_min']}/min){' WON' if row['won'] else ''}{' STUCK' if row['stuck'] else ''}, "
                  f"{row['attempts']} attempts, {row['wall_s'] / 60:.1f} min | ETA {eta()}", flush=True)
        new = not csv_path.exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            cols = ["time", "tag", "model", "model_steps", "model_levels", "mode", "cap_s", "id", "name", "tier",
                    "first_look_pct", "interventions", "covered_s", "per_min", "won", "capped", "stuck",
                    "attempts", "wall_s", "kinds"]
            if new:
                w.writerow(cols)
            meta = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), tag=tag, model=model_path.parent.name + "/" + model_path.name,
                        model_steps=model.steps, model_levels=len(model.levels),
                        mode="collect" if a.collect else "eval", cap_s=0 if a.collect else a.max_seconds,
                        id=lv["id"], name=lv.get("name", ""), tier=lv.get("tier", ""))
            meta.update(row)
            w.writerow([meta.get(c, "") for c in cols])
    if game.cur is not None:
        game.reply(False)
    server.close()
    try:
        status_path.unlink()
    except OSError:
        pass
    print(f"[assist] done in {hm((time.time() - t_start) / 60)}", flush=True)
    show_results(out_dir)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
