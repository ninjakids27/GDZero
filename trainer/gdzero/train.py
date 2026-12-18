"""PPO training and evaluation against a live game (the GD mod or the fake game).

Normal mode, step by step (see CLAUDE.md "How a level gets beaten from 0%"):
  frontier  attempts replay the furthest real run so far to shortly before its death, then
            the policy explores; the first win is an exact 0-100% demo (GD is deterministic)
  backplay  the policy is cloned on the demo and takes over from later and later points
  exams     greedy runs from 0%; a pass saves beaten.pt
The acting loop must never block on the learner thread: GD waits for every reply on its
game thread and Windows kills it if it stops responding.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import protocol as P
from .actor import Actor
from .campaign import Campaign, Ladder, parse_levels
from .curriculum import TICKS_PER_SECOND, PracticeCurriculum
from .distill import Backplay, Demo, Distiller, Tape, stitch
from .exploration import Explorer
from .features import TIME_FEATURES, augment, augment_demo
from .env import Disconnected, GameServer, ShutdownRequested, Step
from .model import GDPolicy, build_model
from . import sightread
from . import rhythm as rhythm_mod
from .search import Frontier, TimingModel, game_mode, progress_x, replace_retry


# --------------------------------------------------------------------------------------
# Rollout storage
# --------------------------------------------------------------------------------------
@dataclass
class Pending:
    """An action we've taken whose reward we learn when the next observation arrives."""
    episode: int
    x: float
    player: np.ndarray
    objects: np.ndarray
    num_objects: int
    action: int
    logp: float      # log-probability under the behaviour (possibly sticky) policy
    value: float
    logp_pi: float = 0.0  # log-probability under the policy itself
    rhythm_pen: float = 0.0  # reward lost for a press far from the rhythm (rhythm.py)


class Rollout:
    def __init__(self, size: int, player_dim: int = P.PLAYER_FEATURES):
        cap = size + 256
        self.size = size
        self.player = np.zeros((cap, player_dim), np.float32)
        self.objects = np.zeros((cap, P.MAX_OBJECTS, P.OBJ_FEATURES), np.float32)
        self.num_objects = np.zeros(cap, np.int64)
        self.actions = np.zeros(cap, np.int64)
        self.logp = np.zeros(cap, np.float32)
        self.logp_pi = np.zeros(cap, np.float32)
        self.values = np.zeros(cap, np.float32)
        self.rewards = np.zeros(cap, np.float32)
        self.dones = np.zeros(cap, np.float32)
        self.n = 0

    def add(self, p: Pending, reward: float, done: bool) -> None:
        i = self.n
        if i >= len(self.rewards):
            return  # shouldn't happen; drop rather than crash
        self.player[i], self.objects[i], self.num_objects[i] = p.player, p.objects, p.num_objects
        self.actions[i], self.logp[i], self.values[i] = p.action, p.logp, p.value
        self.logp_pi[i] = p.logp_pi
        self.rewards[i], self.dones[i] = reward, float(done)
        self.n += 1

    def full(self) -> bool:
        return self.n >= self.size


# --------------------------------------------------------------------------------------
# Stats
# --------------------------------------------------------------------------------------
class LevelStats:
    def __init__(self):
        self.attempts = 0
        self.wins = 0
        self.best = 0.0
        self.recent = deque(maxlen=50)

    def end(self, percent: float, won: bool) -> bool:
        self.attempts += 1
        self.wins += int(won)
        self.recent.append(100.0 if won else percent)
        new_best = percent > self.best + 1e-3
        self.best = max(self.best, 100.0 if won else percent)
        return new_best


# --------------------------------------------------------------------------------------
# Trainer
# --------------------------------------------------------------------------------------
class Trainer:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        self.run_dir = Path(args.runs_dir) / args.run
        self.run_dir.mkdir(parents=True, exist_ok=True)

        if args.legit:
            # The model that counts (CLAUDE.md "legit"): the sight-reader's architecture and
            # inputs (no time input, held flag zeroed), started from the generalist's weights.
            args.time_input = False
        pd = P.PLAYER_FEATURES + (TIME_FEATURES if args.time_input else 0)
        if args.legit:
            self.model = build_model(dict(sightread.CONFIG)).to(self.device)
        elif args.arch == "mlp":
            self.model = build_model(dict(arch="mlp", player_dim=pd)).to(self.device)
        else:
            self.model = GDPolicy(args.d_model, args.layers, args.heads, player_dim=pd).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=args.lr, eps=1e-5)
        self.global_step = 0
        self.updates = 0
        self.stats: dict[str, LevelStats] = defaultdict(LevelStats)

        if args.resume:
            self.load(Path(args.resume))
        elif not args.fresh:
            self._load_latest()
        if args.legit and self.updates == 0 and not args.resume:
            self.model = self._new_network()
            self.opt = torch.optim.Adam(self.model.parameters(), lr=args.lr, eps=1e-5)
        if args.legit and args.level_budget == 20.0:
            args.level_budget = 60.0  # no time input: learning a level takes longer than cloning it
        # A resumed model keeps the inputs it was trained with.
        self.time_input = self.model.config.get("player_dim", P.PLAYER_FEATURES) > P.PLAYER_FEATURES

        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"[gdzero] model: {n_params / 1e6:.2f}M params on {self.device}"
              + (f" ({torch.cuda.get_device_name(0)})" if self.device.type == "cuda" else ""), flush=True)

        # Acting uses its own copy of the network (CUDA graph on its own stream) so the game
        # keeps playing while the learner trains in a background thread.
        self.actor = Actor(self.model.config, self._actor_device(self.model.config))
        self.actor.load_from(self.model)
        pd = self.model.config.get("player_dim", P.PLAYER_FEATURES)
        self.rollout = Rollout(args.rollout, pd)
        self._spare_rollout = Rollout(args.rollout, pd)
        self._learner: threading.Thread | None = None
        self._learn_stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        self._weights_ready = False
        self._save_lock = threading.Lock()
        self._act_time = 0.0
        self._act_count = 0
        self._sticky_steps = 0
        # Entropy bonus adapts to keep the policy from collapsing into always doing the
        # same thing (it can't explore once it's deterministic).
        self.ent_coef = args.ent_coef
        self.rng = np.random.default_rng()
        self.explorer = Explorer(
            enabled=args.explore and not args.eval,
            novelty_scale=args.novelty_scale, novelty_floor=args.novelty_floor,
            stagnation_coef=args.stagnation_penalty, stuck_deaths=args.stuck_deaths,
            sticky_max=args.sticky_max, window_s=args.explore_window,
            record_bonus=args.record_bonus, shortfall_penalty=args.shortfall_penalty)
        sys.setswitchinterval(0.0005)  # don't let the learner thread starve the acting loop
        self.curriculum = PracticeCurriculum(
            enabled=args.practice and not args.eval,
            checkpoint_every_s=args.checkpoint_every,
            verify_s=args.checkpoint_verify,
            doom_attempts=args.checkpoint_doom_attempts)
        # Practice runs -> stitched 0-100% run -> distilled into normal mode (distill.py)
        self.distiller = Distiller(self.run_dir, enabled=args.practice and not args.eval,
                                   after_wins=args.distill_after)
        self._demo: dict | None = None      # demo tensors on the GPU, read by the learner
        self._bc_weight = 0.0
        self._bc_loss = 0.0
        self.normal_wins: dict[str, int] = defaultdict(int)
        self._bc_pretrained = False
        # "Exams": every few normal-mode attempts the policy plays from 0% taking only its
        # likeliest action. A passed exam means the model itself beats the level.
        self._exam_due = False
        self._exam_episode: int | None = None
        self._attempts_since_exam = 0
        self.exams_passed: dict[str, int] = defaultdict(int)
        self._exams_taken: dict[str, int] = defaultdict(int)
        self.backplay: Backplay | None = None
        self._pretrain_pending: str | None = None
        self._fresh_pending = False
        # Sight-reading exam (sightread.py): one greedy attempt from 0% with the all-levels
        # model when a ladder level is first opened, before any search.
        self.sight_actor: Actor | None = None
        self._sight_mtime = 0
        self._sight_due = False
        self._sight_policy = False
        self._frontier_gain_t = time.time()  # last frontier improvement (harvest: keep going while it moves)  # the pending first look is by the policy (--policy-first-look)
        self._sight_episode: int | None = None
        self._sight_explore_ep: int | None = None  # frontier attempt explored by the sight-reader
        # Search snapshots (protocol v7, --snapshots N): a frontier cut is saved in the game
        # and the next N attempts restart there instead of replaying it from 0%.
        self._snap: dict | None = None      # prefix (inputs before it), attempts left, frontier x
        self._snap_cmd = 0                  # CMD_SNAPSHOT arg to send with the next prefix (0 = none)
        self._snaps_off: str | None = None  # level where snapshot runs didn't replay: plain search
        self._restore_sent = False          # the last terminal reply asked for a restore
        self._restored_ep: int | None = None
        # Campaign over several levels (campaign.py) and what the in-game HUD shows.
        if args.campaign == "ladder" and not args.eval:
            self.campaign = Ladder(self.run_dir, Path(args.ladder_file), per_tier=args.ladder_per_tier,
                                   pass_frac=args.ladder_pass, rounds=args.ladder_rounds,
                                   minutes=[float(m) for m in args.ladder_minutes.split(",")], seed=args.ladder_seed,
                                   start=args.ladder_start, shard=args.ladder_shard, harvest=args.harvest,
                                   harvest_max_tier=args.harvest_max_tier)
            print(f"[gdzero] ladder: tier {self.campaign.tier_name}, level {self.campaign.current}", flush=True)
        else:
            self.campaign = Campaign(self.run_dir, parse_levels(args.campaign)) if args.campaign and not args.eval else None
        self._requested: int | None = None        # level last asked for with CMD_LOAD_LEVEL
        from .netcheck import NetMonitor
        self._net = NetMonitor()                   # cached "is the internet up" (a failed download isn't the level's fault)
        self._net_said = 0.0
        self._load_level: int | None = None       # level to ask the mod to open next
        self.model_best: dict[str, float] = defaultdict(float)  # best greedy run from 0%
        # Best-exam weights (--exam-restore): PPO updates swung legit exams 75% -> 10% and back
        # (Dec 12, Stereo Madness); keep the weights of the best exam and go back to them when
        # exams stay far below it. key -> (pct, CPU state_dict of the network that scored it).
        self._best_exam: dict[str, tuple[float, dict]] = {}
        self._exam_regress: dict[str, int] = defaultdict(int)
        self._restore_pending: str | None = None
        self.frontier_pct = 0.0
        self._last_status = 0.0
        self._last_progress = 0.0
        self.retries: dict[str, int] = defaultdict(int)
        self._random_ep: int | None = None
        self._random_left = 0
        self._random_hold = False
        self._level_t0 = time.time()
        self._level_key: str | None = None
        self._level_id: int | None = None          # campaign level being trained (journal)
        self._bp_episode: int | None = None
        self._bp_index = 0
        self._bp_k = 0
        self._bp_actions: np.ndarray | None = None
        # Frontier ("go-explore" in normal mode, search.py): the furthest real run from 0%
        # so far. Attempts replay a prefix of it (the mod plays it without asking), then
        # explore. Normal-mode inputs always replay exactly, so a winning attempt is exact.
        self._ep_tape: Tape | None = None
        self._ep_actions: list[int] | None = None   # inputs of this attempt, from 0%
        self.frontier: Frontier | None = None
        self._record: np.ndarray | None = None      # a won run whose observations we still need
        self._record_ep: int | None = None
        self._prefix: np.ndarray | None = None      # sent to the mod at this attempt's first step
        self._mutated = False
        self._prefix_done = False
        self.search_counts: dict[str, int] = defaultdict(int)
        # Clones (protocol v5): extra cubes in the same level that branch off the prefix
        self._branch: bytes | None = None
        self._branch_prefix: np.ndarray | None = None
        self._candidate: np.ndarray | None = None
        self._candidate_x = 0.0
        self._candidate_pct = 0.0
        self._verifying: int | None = None
        self._prefix_deaths = 0  # replays of a plain frontier cut that died before its end, in a row
        self._branch_ep: int | None = None  # attempt in which clones ran next to player 1
        self.rhythm = rhythm_mod.from_args(args)
        self.timing = TimingModel()
        self.timing.load_dir(self.run_dir / "demos")
        if self.timing.demos:
            print(f"[gdzero] random explorer timings from {self.timing.demos} runs: {self.timing.summary()}",
                  flush=True)
        self.log_path = self.run_dir / "log.csv"
        self.ep_return = 0.0
        self.t_last = time.time()
        self.steps_at_last = 0

    # ---- persistence ----------------------------------------------------------------
    def save(self, name: str = "latest.pt") -> None:
        with self._save_lock:
            self._save(name)

    def _save(self, name: str) -> None:
        # Write to a temp file and swap it in, so a kill mid-save (GD closing, Stop timing
        # out) can never leave a truncated checkpoint behind.
        path = self.run_dir / name
        tmp = path.with_name(path.name + ".tmp")
        torch.save({
            "model": self.model.state_dict(),
            "optimizer": self.opt.state_dict(),
            "config": self.model.config,
            "global_step": self.global_step,
            "updates": self.updates,
            "stats": {k: (v.attempts, v.wins, v.best) for k, v in list(self.stats.items())},
        }, tmp)
        os.replace(tmp, path)

    def _load_latest(self) -> None:
        """Loads latest.pt, falling back to the newest snapshot if it's damaged."""
        latest = self.run_dir / "latest.pt"
        snapshots = sorted(self.run_dir.glob("update_*.pt"),
                           key=lambda p: int(re.findall(r"\d+", p.stem)[0]), reverse=True)
        candidates = ([latest] if latest.exists() else []) + snapshots
        for path in candidates:
            try:
                self.load(path)
                return
            except Exception as e:  # truncated/corrupt file
                print(f"[gdzero] WARNING: could not load {path.name} ({type(e).__name__}: {e})", flush=True)
                if path == latest:
                    bad = latest.with_name("latest.corrupt.pt")
                    os.replace(latest, bad)
                    print(f"[gdzero] moved it to {bad.name}; trying older snapshots", flush=True)
        if candidates:
            print("[gdzero] WARNING: no usable checkpoint, starting a new model", flush=True)

    def load(self, path: Path) -> None:
        data = torch.load(path, map_location=self.device, weights_only=False)
        cfg = data.get("config", {})
        if cfg and cfg != self.model.config:
            self.model = build_model(cfg).to(self.device)
            self.opt = torch.optim.Adam(self.model.parameters(), lr=self.args.lr, eps=1e-5)
        self.model.load_state_dict(data["model"])
        if "optimizer" in data and not self.args.eval:
            self.opt.load_state_dict(data["optimizer"])
        self.global_step = data.get("global_step", 0)
        self.updates = data.get("updates", 0)
        for k, (attempts, wins, best) in data.get("stats", {}).items():
            s = self.stats[k]
            s.attempts, s.wins, s.best = attempts, wins, best
        print(f"[gdzero] resumed from {path} (step {self.global_step:,}, update {self.updates})", flush=True)

    # ---- acting ---------------------------------------------------------------------
    def act(self, step: Step, key: str, prev_action: int | None,
            explore: bool = True, since_press: float | None = None) -> tuple[int, float, float, float]:
        """Returns (action, log-prob under the behaviour policy, value, log-prob under the policy)."""
        t = time.perf_counter()
        p_hold, value = self.actor.probs_value(step.player, step.objects, step.num_objects)
        self._act_time += time.perf_counter() - t
        self._act_count += 1

        if self.args.eval:
            if not self.args.stochastic:
                return int(p_hold > 0.5), 0.0, value, 0.0
            return int(self.rng.random() < p_hold), 0.0, value, 0.0

        # Near a spot where the agent keeps dying, sometimes repeat the previous action so
        # it tries holding/waiting longer. mu is the probability of holding under this mixed
        # behaviour; PPO's ratio uses it, so the forced actions are accounted for correctly.
        mu = p_hold
        if prev_action is not None and explore:
            rho = self.explorer.sticky_prob(key, step.x, float(step.player[13]) * 600.0)
            if rho > 0:
                mu = rho * prev_action + (1.0 - rho) * p_hold
                self._sticky_steps += 1
        if prev_action == 0:
            # Soft click rhythm: a press far faster (or much later) than a human's is made less
            # (more) likely. It changes mu only, so PPO's ratio accounts for it like sticky moves.
            mu = rhythm_mod.nudge(mu, since_press, self.rhythm)
        mu = min(max(mu, 1e-6), 1 - 1e-6)
        action = int(self.rng.random() < mu)
        p = min(max(p_hold, 1e-6), 1 - 1e-6)
        return action, math.log(mu if action else 1.0 - mu), value, math.log(p if action else 1.0 - p)

    # ---- background learning --------------------------------------------------------
    def _start_update(self, last_value: float, gamma: float, lam: float) -> None:
        self.wait_for_learner()
        rollout, self.rollout = self.rollout, self._spare_rollout
        self._learner = threading.Thread(
            target=self._learn, args=(rollout, last_value, gamma, lam), daemon=True)
        self._learner.start()

    def _learn(self, rollout: Rollout, last_value: float, gamma: float, lam: float) -> None:
        try:
            if self._learn_stream is not None:
                with torch.cuda.stream(self._learn_stream):
                    self.update(rollout, last_value, gamma, lam)
                self._learn_stream.synchronize()
            else:
                self.update(rollout, last_value, gamma, lam)
            self._weights_ready = True
        finally:
            rollout.n = 0
            self._spare_rollout = rollout

    def wait_for_learner(self) -> None:
        if self._learner is not None:
            self._learner.join()
            self._learner = None
        self._sync_actor()

    def _sync_actor(self) -> None:
        if self._weights_ready:
            self.actor.load_from(self.model)
            self._weights_ready = False

    def _use_demo(self, demo: Demo | None, key: str) -> None:
        if demo is None or len(demo) == 0:
            self._demo = None
            self.backplay = None
            return
        self.backplay = None
        if self.args.backplay and not self.args.eval and demo.verified:
            self.backplay = Backplay(len(demo), TICKS_PER_SECOND / max(1, demo.frame_skip),
                                     start_s=self.args.backplay_start, step_s=self.args.backplay_step)
        dev = self.device
        player = demo.player
        if self.time_input and player.shape[1] == P.PLAYER_FEATURES:
            player = augment_demo(player, demo.frame_skip)  # demo recorded before time inputs
        elif not self.time_input:
            player = player[:, :P.PLAYER_FEATURES]
        if self.args.legit:
            player = sightread.prep_player(player)
        self._demo = {
            "player": torch.as_tensor(np.asarray(player, np.float16), device=dev),
            "objects": torch.as_tensor(demo.objects, device=dev),
            "n": torch.as_tensor(demo.num_objects.astype(np.int64), device=dev),
            "actions": torch.as_tensor(demo.actions.astype(np.int64), device=dev),
        }
        self._update_bc_weight(key)

    def _update_bc_weight(self, key: str) -> None:
        if self._demo is None:
            self._bc_weight = 0.0
            return
        fade = max(0.0, 1.0 - self.normal_wins[key] / max(1, self.args.bc_fade_wins))
        self._bc_weight = self.args.bc_coef * fade

    def _throttle(self, t0: float) -> None:
        """Keeps the learner's GPU duty cycle at about --gpu-share (sleeps between batches)."""
        share = self.args.gpu_share
        if share >= 1.0:
            return
        if self._learn_stream is not None:
            self._learn_stream.synchronize()
        busy = time.perf_counter() - t0
        time.sleep(busy * (1.0 / max(0.02, share) - 1.0))

    def _bc_step(self, demo: dict, batch: int) -> float:
        j = torch.randint(0, len(demo["actions"]), (batch,), device=self.device)
        logits, _ = self.model(demo["player"][j].float(), demo["objects"][j].float(), demo["n"][j])
        loss = F.cross_entropy(logits, demo["actions"][j])
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
        self.opt.step()
        return loss.item()

    @torch.no_grad()
    def _demo_accuracy(self, demo: dict) -> float:
        correct, total = 0, len(demo["actions"])
        for s in range(0, total, 512):
            logits, _ = self.model(demo["player"][s:s + 512].float(), demo["objects"][s:s + 512].float(),
                                   demo["n"][s:s + 512])
            correct += (logits.argmax(-1) == demo["actions"][s:s + 512]).sum().item()
        return correct / max(1, total)

    _pretrain_running = False

    def _pretrain(self, demo: dict, key: str) -> None:
        """Clones the stitched run until the policy's likeliest action matches every input.

        GD is deterministic: a policy whose argmax reproduces the demo's inputs replays the
        demo exactly, so it beats the level from 0%.
        """
        self.model.train()
        t_start = time.time()
        acc, steps, loss = 0.0, 0, 0.0
        best_acc, best_at = 0.0, 0
        for steps in range(1, self.args.bc_pretrain_steps + 1):
            t0 = time.perf_counter()
            loss = self._bc_step(demo, self.args.bc_batch)
            self._throttle(t0)
            if steps % 100 == 0:
                self.model.eval()
                acc = self._demo_accuracy(demo)
                self.model.train()
                if acc >= 1.0:  # every input reproduced: a greedy run replays the demo exactly
                    break
                if acc > best_acc + 0.001:
                    best_acc, best_at = acc, steps
                elif self.args.legit and steps - best_at >= 3000:
                    break  # no clock: 100% is out of reach, stop once accuracy plateaus
        self.model.eval()
        acc = self._demo_accuracy(demo)
        self._bc_loss = loss
        print(f"[gdzero] {key}: cloned the stitched run in {steps} steps ({time.time() - t_start:.0f}s): "
              f"model matches {acc:.1%} of its inputs. Taking an exam from 0% next", flush=True)
        self._journal("cloned", steps=steps, seconds=round(time.time() - t_start, 1), match=round(float(acc), 4),
                      inputs=len(demo["actions"]))
        self.save()
        self._exam_due = True

    def _start_pretrain(self, key: str) -> None:
        if self._demo is None or self.args.eval or self.args.bc_pretrain_steps <= 0:
            return
        if self._learner is not None and self._learner.is_alive():
            self._pretrain_pending = key  # started from the main loop once the learner is free
            return
        self._pretrain_pending = None
        self.wait_for_learner()
        demo = self._demo

        def job():
            self._pretrain_running = True
            try:
                run()
            finally:
                self._pretrain_running = False

        def run():
            if self._learn_stream is not None:
                with torch.cuda.stream(self._learn_stream):
                    self._pretrain(demo, key)
                self._learn_stream.synchronize()
            else:
                self._pretrain(demo, key)
            self._weights_ready = True

        self._learner = threading.Thread(target=job, daemon=True)
        self._learner.start()

    # ---- HUD / campaign ---------------------------------------------------------------
    def _status(self, step: Step, key: str) -> bytes | None:
        """Progress for the in-game HUD, at most 4 times a second."""
        now = time.time()
        if now - self._last_status < 0.25:
            return None
        self._last_status = now
        stats = self.stats[key]
        takeover = self.backplay.percent() if self.backplay is not None else 100.0
        frontier = 100.0 if (self.backplay is not None or self.distiller.demo is not None and
                             self.distiller.demo.verified) else self.frontier_pct
        model = self.model_best[key]
        if self.args.eval:
            phase, line = P.PHASE_WATCHING, ("replaying the best run" if self.args.replay
                                             else "the AI is playing on its own")
        elif self.exams_passed[key] > 0:
            phase, line = P.PHASE_BEATEN, f"beaten from 0% by the AI ({self.exams_passed[key]}x)"
        elif step.practice:
            phase, line = P.PHASE_PRACTICE, "practice mode: learning section by section"
        elif self._learner is not None and self._learner.is_alive() and self._pretrain_running:
            phase, line = P.PHASE_CLONING, "studying the full run"
        elif self.backplay is not None:
            phase = P.PHASE_BACKPLAY
            line = (f"learning the run backwards: AI plays from {takeover:.0f}% to the end"
                    if not self.backplay.done else "AI plays the whole run: waiting for a clean exam")
        else:
            phase, line = P.PHASE_FRONTIER, f"searching for a full run: real run reaches {frontier:.0f}%"
        ladder = self.campaign if isinstance(self.campaign, Ladder) else None
        if ladder is not None and ladder.harvest and not self.args.eval:
            line = self._harvest_line(ladder, frontier)
        beaten, total = (self.campaign.beaten, self.campaign.total) if self.campaign else (0, 0)
        return GameServer.status(phase, stats.best, frontier, takeover, model, stats.attempts,
                                 beaten, total, line)

    def _harvest_line(self, ladder: Ladder, frontier: float) -> str:
        """One ASCII line for GD's HUD and the log: harvest progress + this level's search."""
        from .progress import bar
        done = sum(r["status"] in ("harvested", "failed") for r in ladder.levels.values())
        lid = ladder.current
        mins, lim = ladder.minutes(lid), ladder.skip_minutes(lid)
        return (f"harvest {bar(done / max(1, ladder.pool_total), 10)} {ladder.beaten}/{ladder.pool_total} | "
                f"{ladder.tier_name} {bar(mins / max(1e-9, lim), 6)} {mins:.0f}/{lim:g} min | run {frontier:.0f}%")[:95]

    def _journal(self, event: str, **data) -> None:
        """A milestone for <run>/journal.jsonl (campaign only): `python -m gdzero report` turns
        the journal into the tables of docs/architecture.tex without anyone watching the log."""
        if self.campaign is not None and self._level_id in self.campaign:
            self.campaign.log(self._level_id, event, **data)

    # ---- best-exam weights (--exam-restore) -------------------------------------------
    def _best_exam_path(self, key: str) -> Path:
        return self.run_dir / f"best_exam_{self._safe(key)}.pt"

    def _exam_result(self, key: str, pct: float) -> None:
        """After a failed exam: keep the scoring weights if they are the level's best; after
        --exam-restore exams in a row below half the best, schedule going back to them."""
        if self.args.exam_restore <= 0:
            return
        if key not in self._best_exam:
            path = self._best_exam_path(key)
            if path.exists():  # from before a restart
                try:
                    data = torch.load(path, map_location="cpu", weights_only=False)
                    if data.get("config") == self.model.config:
                        self._best_exam[key] = (float(data["pct"]), data["model"])
                except Exception as e:
                    print(f"[gdzero] {key}: could not read {path.name} ({e})", flush=True)
        best = self._best_exam.get(key, (0.0, None))[0]
        if pct > best + 0.05:
            # The actor is frozen during exams, so its weights are exactly the ones that scored.
            state = {k: v.detach().to("cpu", copy=True) for k, v in self.actor.model.state_dict().items()}
            self._best_exam[key] = (pct, state)
            self._exam_regress[key] = 0
            path = self._best_exam_path(key)
            tmp = path.with_name(path.name + ".tmp")
            try:
                torch.save({"model": state, "pct": pct, "config": self.model.config}, tmp)
                replace_retry(tmp, path)
            except Exception as e:  # never let a save stop the acting loop
                print(f"[gdzero] {key}: could not save {path.name} ({e})", flush=True)
            return
        if pct < 0.5 * best:
            self._exam_regress[key] += 1
            if self._exam_regress[key] >= self.args.exam_restore:
                self._exam_regress[key] = 0
                self._restore_pending = key
        else:
            self._exam_regress[key] = 0

    def _restore_best_exam(self, key: str) -> None:
        """Puts the best exam's weights back (learner idle: called from the main loop only)."""
        self._restore_pending = None
        if key not in self._best_exam or key != self._level_key:
            return
        pct, state = self._best_exam[key]
        self._learner = None
        self._weights_ready = False
        self.model.load_state_dict(state)
        # Adam's moments and the collected rollout belong to the discarded weights.
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.args.lr, eps=1e-5)
        self.rollout.n = 0
        self.actor.load_from(self.model)
        print(f"[gdzero] {key}: {self.args.exam_restore} exams far below the best: back to the weights "
              f"of the best exam ({pct:.1f}%)", flush=True)
        self._journal("exam_restore", best=round(pct, 1))

    @staticmethod
    def _safe(key: str) -> str:
        return re.sub(r"[^A-Za-z0-9_-]+", "_", key).strip("_") or "level"

    def _level_beaten(self, step: Step, key: str) -> None:
        """The model beat this level from 0%: move the campaign on."""
        self.save("beaten.pt")
        self.save(f"beaten_{self._safe(key)}.pt")  # Watch AI loads this for the level
        if self.campaign is None or step.level is None or step.level.level_id not in self.campaign:
            return
        lid = step.level.level_id
        self.campaign.tick(lid)
        mins = self.campaign.minutes(lid)
        self.campaign.update(lid, status="beaten", model_best=100.0, beaten_minutes=round(mins, 1),
                             beaten_attempts=self.stats[key].attempts, exams=self._exams_taken[key],
                             retries=self.retries[key])
        self._journal("beaten", attempts=self.stats[key].attempts, exams=self._exams_taken[key],
                      retries=self.retries[key])
        print(f"[gdzero] {key}: beaten from 0% after {mins:.1f} min of training on this level", flush=True)
        nxt = self.campaign.next_level()
        if nxt is not None and nxt != lid:
            self.campaign.current = nxt
            self._load_level = nxt
            print(f"[gdzero] campaign: {key} beaten ({self.campaign.beaten}/{self.campaign.total}); "
                  f"moving on to {self.campaign.levels[nxt]['name']} ({nxt})", flush=True)
        elif nxt is None and isinstance(self.campaign, Ladder):
            print(f"[gdzero] ladder finished (see campaign.json / journal.jsonl)", flush=True)
        elif nxt is None:
            print(f"[gdzero] campaign: every level beaten ({self.campaign.total}/{self.campaign.total})!", flush=True)
        self.campaign.save(force=True)

    def _skip_minutes(self, level_id: int | None) -> float:
        """--level-skip, or a per-level override from --level-skip-for ("14=150")."""
        for part in (self.args.level_skip_for or "").split(","):
            if "=" in part:
                lid, mins = part.split("=", 1)
                if level_id is not None and lid.strip() == str(level_id):
                    return float(mins)
        return self.args.level_skip

    def _generalist_path(self) -> Path | None:
        """--generalist: another model file, or "none" (random init, no sight-reader); default
        runs/generalist/generalist.pt."""
        g = (self.args.generalist or "").strip()
        if g.lower() == "none":
            return None
        return Path(g) if g else sightread.model_path(Path(self.args.runs_dir))

    def _load_sight_model(self) -> bool:
        """(Re)loads the sight-reading model if its file changed. True if one is loaded."""
        path = self._generalist_path()
        if path is None:
            return False
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            return self.sight_actor is not None
        if mtime != self._sight_mtime:
            try:
                data = torch.load(path, map_location=self.device, weights_only=False)
                net = build_model(data["config"]).to(self.device)
                net.load_state_dict(data["model"])
                if self.sight_actor is None:
                    self.sight_actor = Actor(data["config"], self._actor_device(data["config"]), trace=True)
                self.sight_actor.load_from(net)
                self._sight_mtime = mtime
                print(f"[gdzero] sight-reading model: {len(data.get('levels', []))} levels, "
                      f"{data.get('steps', 0)} steps", flush=True)
            except Exception as e:  # half-written file: try again next level
                print(f"[gdzero] could not load the sight-reading model ({e})", flush=True)
        return self.sight_actor is not None

    def _actor_device(self, config: dict) -> torch.device:
        """Where the acting network runs. GD waits on every decision, so latency is speed.
        The small MLP answers in ~0.3 ms on one CPU core, steadily; on a busy GPU (learners,
        sight-reader, benchmarks) a batch-1 call took 0.8 ms median and 11 ms at p99 (Dec 11).
        The transformer too (Dec 12): during harvest the GPU answered a batch-1 transformer call
        in 12.7 ms median (37 ms p99) vs 2.4 ms on 2 CPU threads with the objects trimmed; 86% of
        a harvest trainer's main thread was waiting on the GPU. An idle GPU would be ~1.5 ms, but
        during training it is never idle. --actor-device cuda brings the CUDA graph back."""
        choice = self.args.actor_device
        if choice == "auto":
            choice = "cpu"
        if choice == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 2))
        return torch.device(choice if choice == "cpu" else self.device)

    def _new_network(self) -> torch.nn.Module:
        """A new network for a level. --legit: a copy of the generalist (the per-level
        adapter starts as the sight-reader and is fine-tuned on this level), else random."""
        cfg = self.model.config
        net = build_model(cfg).to(self.device)
        if self.args.legit and self._generalist_path() is None:
            print("[gdzero] --generalist none: random init", flush=True)
        elif self.args.legit:
            path = self._generalist_path()
            try:
                data = torch.load(path, map_location=self.device, weights_only=False)
                if build_model(data.get("config", {})).config == cfg:
                    net.load_state_dict(data["model"])
                    print(f"[gdzero] level network starts from the generalist "
                          f"({len(data.get('levels', []))} levels)", flush=True)
                else:
                    print("[gdzero] generalist has another architecture: random init", flush=True)
            except FileNotFoundError:
                print("[gdzero] no generalist yet: random init", flush=True)
            except Exception as e:  # half-written by sightread --watch: random this time
                print(f"[gdzero] could not load the generalist ({e}): random init", flush=True)
        return net

    def _fresh_network(self) -> None:
        """A new campaign level starts from a new network: with time input each level is
        memorised on its own, and the previous level's weights only bring its muscle memory
        (on Dash they collapsed the policy to 'never press' for ~2 min). Cloning a fresh
        network on a found run takes seconds; beaten_<level>.pt files are kept. Deferred while
        the learner thread runs (never join it from here: GD waits on this loop)."""
        if self._learner is not None and self._learner.is_alive():
            self._fresh_pending = True
            return
        self._fresh_pending = False
        self._learner = None
        self._weights_ready = False
        self.model = self._new_network()
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.args.lr, eps=1e-5)
        self.actor.load_from(self.model)
        self.rollout.n = 0
        self.ent_coef = self.args.ent_coef

    def _scrap(self, key: str) -> None:
        """Level budget ran out: start over with a fresh network (the exact run is kept)."""
        self.model = self._new_network()
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.args.lr, eps=1e-5)
        self.actor.load_from(self.model)
        self.rollout.n = 0
        self.ent_coef = self.args.ent_coef
        self.model_best[key] = 0.0
        if self.distiller.demo is not None:
            self._use_demo(self.distiller.demo, key)
            self._start_pretrain(key)
        self.retries[key] += 1
        self._level_t0 = time.time()

    def discounts(self, frame_skip: int) -> tuple[float, float]:
        # gamma and GAE lambda are defined in seconds of game time, so changing the mod's
        # ticks-per-decision setting doesn't change how far ahead the agent plans.
        dt = frame_skip / TICKS_PER_SECOND
        return math.exp(-dt / self.args.horizon), math.exp(-dt / self.args.gae_horizon)

    # ---- main loop ------------------------------------------------------------------
    def run(self) -> None:
        server = GameServer(self.args.host, self.args.port)
        try:
            while True:
                server.wait_for_game()
                try:
                    self._session(server)
                except Disconnected as e:
                    print(f"[gdzero] game disconnected ({e}); saving and waiting for it to come back", flush=True)
                    if not self.args.eval:
                        self.wait_for_learner()
                        self.save()
        except KeyboardInterrupt:
            print("\n[gdzero] stopping", flush=True)
        except ShutdownRequested:
            print("[gdzero] stop requested from the game", flush=True)
        finally:
            if not self.args.eval:
                self.wait_for_learner()
                self.save()
                print(f"[gdzero] saved {self.run_dir / 'latest.pt'}", flush=True)
            server.close()

    def _session(self, server: GameServer) -> None:
        a = self.args
        pending: Pending | None = None
        max_ticks = int(a.max_episode_seconds * TICKS_PER_SECOND)
        frame_skip = 2
        # Current attempt: where it started (for the novelty counts) and the last action
        # taken (for sticky exploration).
        ep_id, ep_key, ep_start_x, ep_last_x = None, "unknown", 0.0, 0.0
        prev_action: int | None = None
        explore_attempt = True
        step: Step | None = None
        key = "unknown"

        def reply(hold: bool, command: int = P.CMD_NONE, replay: bytes | None = None,
                  branch: bytes | None = None, arg: int = 0) -> None:
            """Sends the action, plus a pending level change, HUD status, inputs to replay and clones."""
            if self._load_level is not None and command == P.CMD_NONE:
                command, arg, self._load_level = P.CMD_LOAD_LEVEL, self._load_level, None
                self._requested = arg
                replay = branch = None  # leaving the level
            server.send(hold, command, arg, self._status(step, key), replay, branch)

        while True:
            step = server.recv()
            if (self._weights_ready and (self._learner is None or not self._learner.is_alive())
                    and self._exam_episode is None and not self._sight_policy):
                # new weights: swap them into the actor (never during an exam: its score must
                # belong to one network, the one --exam-restore may keep)
                self.wait_for_learner()
            if self._restore_pending is not None and (self._learner is None or not self._learner.is_alive()):
                self._restore_best_exam(self._restore_pending)
            if self._fresh_pending and (self._learner is None or not self._learner.is_alive()):
                self._fresh_network()
            if self._pretrain_pending is not None and (self._learner is None or not self._learner.is_alive()):
                self._start_pretrain(self._pretrain_pending)
            if step.level:
                frame_skip = step.level.frame_skip
            key = step.level.key if step.level else "unknown"
            # Progress = time survived (search.py: x stalls in sideways/leftward 2.2 sections).
            # Practice checkpoints (curriculum) keep using it too: only comparisons matter.
            step.x = progress_x(step.tick)
            raw_player = step.player  # without time features (the sight-reading model's input)
            if self.args.legit:
                step.player[sightread.HOLD_FEATURE] = 0.0  # no copycat shortcut (sightread.py)
            if self.time_input:
                step.player = augment(step.player, step.tick)
            if step.new_level:
                self.curriculum.enabled = a.practice and not a.eval
                self.curriculum.on_new_level()
                self.distiller.reset_level(key, step.level.level_id if step.level else None)
                self._demo, self._bc_weight, self.backplay = None, 0.0, None
                self.frontier_pct = 0.0
                self._record = self._record_ep = None
                self._candidate = self._branch_prefix = self._branch = None
                self._verifying = None
                self.frontier = Frontier(self.run_dir / "frontier" / f"{self._safe(key)}.npz", frame_skip)
                if not a.eval and not a.practice and self.frontier.load():
                    self.frontier_pct = self.frontier.pct
                    print(f"[gdzero] {key}: resuming the search from the saved frontier "
                          f"({self.frontier.pct:.1f}%, {len(self.frontier.actions)} inputs)", flush=True)
                    if self.frontier.won and not (self.distiller.path and self.distiller.path.exists()):
                        self._record = self.frontier.actions  # won before a restart, not yet recorded
                if key != self._level_key:  # a different level (not just a reconnect)
                    lid0 = step.level.level_id if step.level else None
                    if (a.fresh_net_per_level and self.campaign is not None and not a.eval
                            and lid0 in self.campaign and (self._level_key is not None
                                                           or self.campaign.levels[lid0]["status"] == "todo")):
                        self._fresh_network()
                        print(f"[gdzero] {key}: new level, starting from a fresh network", flush=True)
                    self._level_key, self._level_t0 = key, time.time()
                    self._frontier_gain_t = time.time()
                    self.search_counts = defaultdict(int)  # per level (journal, 500-attempt summary)
                    self._level_id = step.level.level_id if step.level else None
                    self._journal("level_start", frontier=round(self.frontier_pct, 1),
                                  attempts=self.stats[key].attempts)
                    if a.frontier_sight > 0 and not a.eval:
                        self._load_sight_model()  # newest retrain (sightread --watch) for the search
                if a.eval and not a.replay:
                    beaten = self.run_dir / f"beaten_{self._safe(key)}.pt"
                    if beaten.exists():
                        self.load(beaten)
                        self.actor = Actor(self.model.config, self._actor_device(self.model.config))
                        self.actor.load_from(self.model)
                        self.time_input = self.model.config.get("player_dim", P.PLAYER_FEATURES) > P.PLAYER_FEATURES
                        print(f"[gdzero] {key}: using the model that beat this level ({beaten.name})", flush=True)
                lid = step.level.level_id if step.level else None
                ladder = self.campaign if isinstance(self.campaign, Ladder) else None
                if ladder is not None and lid != ladder.current:
                    # The mod opens main level 1 when a download fails: the level we asked for
                    # is unavailable (deleted, server error); take another one. Any other level
                    # was opened by hand (Dec 7: that dropped a playable level): ask again.
                    if self._requested == ladder.current and lid == 1 and not self._net.ok:
                        # no internet (e.g. just woke from sleep): not the level's fault; ask again later
                        if time.time() - self._net_said > 300:
                            self._net_said = time.time()
                            print(f"[gdzero] ladder: GD couldn't open level {ladder.current} and the network is "
                                  f"down; asking again until it is back", flush=True)
                    elif self._requested == ladder.current and lid == 1:
                        print(f"[gdzero] ladder: GD couldn't open level {ladder.current} "
                              f"({ladder.levels[ladder.current]['name']}); replacing it", flush=True)
                        ladder.fail(ladder.current, "unavailable")
                        nxt = ladder.next_level()
                        if nxt is not None:
                            ladder.current = nxt
                        ladder.save(force=True)
                    if not ladder.state["done"]:
                        self._load_level = ladder.current
                        print(f"[gdzero] ladder: asking the game to open "
                              f"{ladder.levels[ladder.current]['name']} ({ladder.current}, "
                              f"{ladder.levels[ladder.current]['tier']})", flush=True)
                elif self.campaign is not None and lid in self.campaign and lid != self.campaign.current:
                    # GD opened another level (e.g. autopilot starts at level 1): go to ours.
                    self._load_level = self.campaign.current
                    print(f"[gdzero] campaign: asking the game to open "
                          f"{self.campaign.levels[self.campaign.current]['name']}", flush=True)
                elif self.campaign is not None and lid in self.campaign:
                    if (a.sightread_exam and ladder is not None and "sightread" not in self.campaign.levels[lid]
                            and self._load_sight_model()):
                        self._sight_due = True
                    elif a.policy_first_look and "first_look" not in self.campaign.levels[lid]:
                        self._sight_due, self._sight_policy = True, True
                    self.campaign.update(lid, status="training")
                    self.campaign.save(force=True)
                if a.eval and a.replay:
                    msg = self.distiller.load_existing()
                    print(f"[gdzero] {key}: {msg or 'no saved run for this level yet'}", flush=True)
                elif not a.practice and not a.eval:
                    msg = self.distiller.load_existing()
                    if msg:
                        print(f"[gdzero] {key}: {msg}", flush=True)
                        self._use_demo(self.distiller.demo, key)
                        row = self.campaign.levels.get(lid) if self.campaign is not None else None
                        if self.backplay is not None and row and row.get("backplay_k") is not None and not a.fresh:
                            self.backplay.k = min(self.backplay.k, int(row["backplay_k"]))
                            print(f"[gdzero] {key}: resuming backplay from {self.backplay.percent():.1f}% of the run",
                                  flush=True)
                        self._start_pretrain(key)
            self.distiller.observe(step)

            # 0) A new attempt began without the previous one ending in death/win
            #    (manual reset, level change, time limit): close the old one.
            if ep_id is not None and (step.new_level or step.episode != ep_id):
                self.explorer.end_attempt(ep_key, ep_start_x, ep_last_x, False, step.percent)
                ep_id = None
            # Budget: a level with an exact run the model can't learn gets a fresh network
            # (resetting the network doesn't help a search that hasn't found a run yet).
            if (ep_id is None and not a.eval and a.level_budget > 0 and self.exams_passed[key] == 0
                    and self.distiller.demo is not None and self.distiller.demo.verified
                    and time.time() - self._level_t0 > a.level_budget * 60
                    and (self._learner is None or not self._learner.is_alive())):
                print(f"[gdzero] {key}: not beaten within {a.level_budget:g} min: scrapping the network and "
                      f"trying again (retry {self.retries[key] + 1}; the exact run is kept)", flush=True)
                self._journal("network_reset", retry=self.retries[key] + 1, model_best=round(self.model_best[key], 1))
                self._scrap(key)
            # A level whose run isn't found in time is skipped; its frontier is saved and the
            # campaign comes back to it after the other levels.
            ladder = self.campaign if isinstance(self.campaign, Ladder) else None
            if (ep_id is None and ladder is not None and step.level and step.level.level_id == ladder.current
                    and self._load_level is None and not ladder.state["done"]):
                lid = step.level.level_id
                lim, mins = ladder.skip_minutes(lid), ladder.minutes(lid)
                no_run = self._record is None and self.distiller.demo is None
                if ladder.harvest and no_run and self.frontier_pct >= a.harvest_extend_pct:
                    base, lim = lim, lim * 2  # nearly there: twice the time beats throwing the search
                    # away (Dec 11: Vitality ii failed at 95.6% after 20 min). Dec 12, five levels failed
                    # at 90-95% after the doubled time: past it, go on while the frontier still moves.
                    if (time.time() - self._frontier_gain_t) / 60 < a.harvest_stall and mins < 4 * base:
                        lim = max(lim, mins + 0.5)
                if (no_run and mins > lim) or mins > 2 * lim:
                    print(f"[gdzero] ladder: {key} failed ({'no full run' if no_run else 'not beaten'} after "
                          f"{mins:.0f} min, frontier {self.frontier_pct:.1f}%)", flush=True)
                    self._journal("skipped", frontier=round(self.frontier_pct, 1),
                                  attempts=self.stats[key].attempts, search=dict(self.search_counts))
                    ladder.fail(lid)
                    nxt = ladder.next_level()
                    if nxt is not None:
                        ladder.current = nxt
                        self._load_level = nxt
                    ladder.save(force=True)
            skip_min = self._skip_minutes(step.level.level_id if step.level else None)
            if (ep_id is None and self.campaign is not None and ladder is None and skip_min > 0 and self._record is None
                    and step.level and step.level.level_id in self.campaign and self.distiller.demo is None
                    and self._load_level is None and time.time() - self._level_t0 > skip_min * 60):
                lid = step.level.level_id
                nxt = self.campaign.next_level()
                if nxt is not None and nxt != lid:
                    print(f"[gdzero] campaign: no full run of {key} after {skip_min:g} min "
                          f"(frontier {self.frontier_pct:.1f}%); skipping to "
                          f"{self.campaign.levels[nxt]['name']} ({nxt}), will come back", flush=True)
                    self._journal("skipped", frontier=round(self.frontier_pct, 1),
                                  attempts=self.stats[key].attempts, search=dict(self.search_counts))
                    self.campaign.current = nxt
                    self._load_level = nxt
                    self.campaign.save(force=True)
                self._level_t0 = time.time()
            if ep_id is None:
                if isinstance(self.campaign, Ladder) and self.campaign.harvest and time.time() - self._last_progress > 60:
                    self._last_progress = time.time()
                    print(f"[progress] {self._harvest_line(self.campaign, self.frontier_pct)}", flush=True)
                ep_id, ep_key, ep_start_x, prev_action = step.episode, key, step.x, None
                # Only some attempts explore; the rest stay on-policy so PPO gets clean data.
                explore_attempt = self.rng.random() < a.explore_attempts
                if (not a.eval and not step.practice and step.tick == 0 and self._sight_due
                        and not self.distiller.replaying and self._record is None):
                    self._sight_due, self._sight_episode = False, step.episode
                elif (not a.eval and not step.practice and step.tick == 0 and not self.distiller.replaying
                        and (self.backplay is not None or self._exam_due)  # nothing to test before a run exists
                        and (self._exam_due or (a.exam_every > 0 and self._attempts_since_exam >= a.exam_every))
                        and (self._learner is None or not self._learner.is_alive())):
                    self._exam_episode, self._exam_due, self._attempts_since_exam = step.episode, False, 0
                self._ep_tape = self._ep_actions = self._prefix = None
                self._mutated, self._prefix_done = False, True
                restored = (self._restore_sent and self._snap is not None and step.tick > 0
                            and step.tick % frame_skip == 0
                            and step.tick // frame_skip <= len(self._snap["prefix"]))
                if self._restore_sent and not restored:
                    if step.tick > 0:  # restored somewhere else: play it, but it can't count
                        self.search_counts["restore_wrong_tick"] += 1
                    self._snap = None  # the game had no snapshot (e.g. died in the replay): start over
                self._restore_sent = False
                if restored:
                    # Restarted from the snapshot: the attempt's inputs from 0% are the snapshot's
                    # prefix plus what is played now. Like a clone's run, a farther result only
                    # counts after a replay from 0% (restores were bit-exact in the probe; this
                    # keeps the frontier real even if some level isn't).
                    self._restored_ep = self._branch_ep = step.episode
                    # (search attempts are tracked through the replay fields; nothing to replay here)
                    self._bp_episode, self._bp_index, self._bp_k, self._bp_actions = step.episode, 0, 0, None
                    self._ep_actions = [int(v) for v in self._snap["prefix"][:step.tick // frame_skip]]
                    self.search_counts["restored"] += 1
                    r = self.rng.random()
                    if r < a.frontier_random:
                        self._random_ep, self._random_left = step.episode, 0
                        self._random_hold = bool(self.rng.random() < 0.5)
                    elif r < a.frontier_random + a.frontier_sight and self.sight_actor is not None:
                        self._sight_explore_ep = step.episode
                if (not a.eval and not step.practice and step.tick == 0
                        and self._exam_episode != step.episode and not self.distiller.replaying
                        and self._sight_episode != step.episode):
                    self._bp_episode, self._bp_index, self._bp_k, self._bp_actions = step.episode, 0, 0, None
                    dps = TICKS_PER_SECOND / max(1, frame_skip)
                    if self._record is not None:
                        # Replay a won run step by step to record what the model sees on it.
                        self._ep_tape = Tape()
                        self._bp_actions, self._bp_k, self._record_ep = self._record, len(self._record), step.episode
                    elif self.backplay is not None and not self.backplay.done:
                        self._prefix = self.distiller.demo.actions[:self.backplay.k]
                    elif self.backplay is None and a.backplay:
                        self._ep_actions = []
                        self._branch = None
                        if self._candidate is not None:
                            # A clone got farther than the frontier: replay its inputs as player 1
                            # (clones are a simulation inside GD; only a real run counts).
                            self._prefix, self._candidate = self._candidate, None
                            self._verifying = step.episode
                            self.search_counts["verify"] += 1
                        elif self.frontier is not None and self.frontier.actions is not None:
                            m = self.frontier.mutate(self.rng, dps, rhythm=self.rhythm) if self.rng.random() < a.frontier_mutate else None
                            self._mutated = m is not None
                            self._prefix = m if m is not None else self.frontier.rewind(self.rng, dps)
                            self.search_counts["mutate" if self._mutated else "rewind"] += 1
                            if (a.snapshots > 0 and not self._mutated and a.clones == 0
                                    and self._snaps_off != key and len(self.frontier.actions) > 2):
                                # Snapshot search (v8): replay almost to the death and let the game
                                # save up to N states over the window a rewind would pick from; the
                                # next attempts restart from a random one of them.
                                fa = np.asarray(self.frontier.actions, np.uint8)
                                n = max(1, len(fa) - int(self.rng.uniform(0.2, 0.5) * dps))
                                window = int(min(8.0, 1.0 + self.frontier.fails / 40.0) * dps)
                                self._prefix = fa[:n]
                                self._snap_cmd = ((a.snapshot_slots << 16) | min(window, 0xFFFF))
                                self._snap = dict(prefix=fa[:n].copy(), left=a.snapshots, fx=self.frontier.x)
                            if a.clones > 0 and len(self._prefix) > 0:
                                hold, wait = self.timing.means()
                                self._branch = GameServer.branch(a.clones, int(self.rng.integers(1 << 31)),
                                                                 hold, wait, a.clone_seconds)
                                self._branch_prefix = self._prefix
                        # Frontier attempts: sometimes explore with random hold/wait timings
                        # instead of the policy (always after a mutation: the policy is what
                        # died there).
                        # Or with the sight-reading model (trained on every level beaten so far):
                        # the part of the search that gets better from level to level.
                        r = self.rng.random()
                        if self._mutated or r < a.frontier_random:
                            self._random_ep, self._random_left = step.episode, 0
                            self._random_hold = bool(self.rng.random() < 0.5)
                        elif r < a.frontier_random + a.frontier_sight and self.sight_actor is not None:
                            self._sight_explore_ep = step.episode
            ep_last_x = step.x

            # 1) The previous action's outcome
            if pending is not None:
                if pending.episode != step.episode or step.new_level:
                    self.rollout.add(pending, 0.0, done=True)
                    self.ep_return = 0.0
                else:
                    dx = float(np.clip(step.x - pending.x, 0.0, a.max_progress_per_step))
                    # Ground covered many times before pays less (diminishing returns).
                    reward = dx / 30.0 * a.progress_reward * self.explorer.progress_multiplier(key, step.x)
                    # Big bonus for every block past the level's distance record.
                    reward += self.explorer.record_reward(key, pending.x, pending.x + dx)
                    if step.dead:
                        # The longer without a new best, the more each death costs; a run
                        # from 0% that falls short of its recent best costs extra.
                        reward += a.death_penalty - self.explorer.stagnation_penalty(key)
                        reward -= self.explorer.shortfall(
                            key, step.x, from_start=not step.practice and self._bp_episode != step.episode)
                    if step.won:
                        reward += a.win_bonus
                    reward -= pending.rhythm_pen
                    self.ep_return += reward
                    self.rollout.add(pending, reward, done=step.terminal)
                pending = None

            # 2) Terminal observations just get acknowledged
            if step.terminal:
                stats = self.stats[key]
                new_best = stats.end(step.percent, step.won)
                if step.won:
                    print(f"[gdzero] *** {key}: COMPLETED ({'practice' if step.practice else 'normal mode'}) "
                          f"after {stats.attempts} attempts ***", flush=True)
                elif new_best or a.eval:
                    print(f"[gdzero] {key}: {'new best ' if new_best else ''}{step.percent:.1f}%"
                          f"{' (practice)' if step.practice else ''}  attempt {stats.attempts}", flush=True)
                was_replay = self.distiller.replaying and self.distiller.replay_episode == step.episode
                was_exam = self._exam_episode == step.episode
                if self._sight_episode == step.episode and self._sight_policy:
                    self._sight_episode, self._sight_policy = None, False
                    pct = 100.0 if step.won else step.percent
                    print(f"[gdzero] {key}: FIRST LOOK (shared policy, before training here, greedy): {pct:.1f}%",
                          flush=True)
                    self._journal("first_look", pct=round(pct, 1), won=bool(step.won))
                    if self.campaign is not None and step.level and step.level.level_id in self.campaign:
                        self.campaign.update(step.level.level_id, first_look=round(pct, 1))
                        self.campaign.save(force=True)
                elif self._sight_episode == step.episode:
                    self._sight_episode = None
                    pct = 100.0 if step.won else step.percent
                    print(f"[gdzero] {key}: SIGHT-READ (all-levels model, first look, greedy): {pct:.1f}%", flush=True)
                    self._journal("sightread", pct=round(pct, 1), won=bool(step.won))
                    if self.campaign is not None and step.level and step.level.level_id in self.campaign:
                        self.campaign.update(step.level.level_id, sightread=round(pct, 1))
                        self.campaign.save(force=True)
                if was_exam:
                    self._exam_episode = None
                    self._exams_taken[key] += 1
                    self._journal("exam", passed=bool(step.won), pct=round(step.percent, 1),
                                  attempts=stats.attempts, takeover=round(self.backplay.percent(), 1) if self.backplay is not None else None)
                    if step.won:
                        self.exams_passed[key] += 1
                        self.model_best[key] = 100.0
                        print(f"[gdzero] *** {key}: EXAM PASSED: the model beat the level from 0% on its own "
                              f"(greedy, {self.exams_passed[key]} passed) ***", flush=True)
                        self._level_beaten(step, key)
                    else:
                        self.model_best[key] = max(self.model_best[key], step.percent)
                        print(f"[gdzero] {key}: exam (greedy from 0%): {step.percent:.1f}%", flush=True)
                        self._exam_result(key, step.percent)
                elif not step.practice:
                    self._attempts_since_exam += 1
                was_backplay = self._bp_episode == step.episode and self._bp_index > 0
                was_random = self._random_ep == step.episode
                was_sight = self._sight_explore_ep == step.episode
                if self._bp_episode == step.episode:
                    self._bp_episode = None
                    if self.backplay is not None and self._bp_actions is not None and self._bp_index >= self._bp_k:
                        msg = self.backplay.on_result(step.won)
                        if msg:
                            print(f"[gdzero] {key}: {msg}", flush=True)
                            self._exam_due = True
                            if self.campaign is not None and step.level and step.level.level_id in self.campaign:
                                self.campaign.update(step.level.level_id, takeover=self.backplay.percent(),
                                                     backplay_k=self.backplay.k)
                            self._journal("backplay", takeover=round(self.backplay.percent(), 1),
                                          attempts=stats.attempts)
                    tape, self._ep_tape = self._ep_tape, None
                    acts, self._ep_actions = self._ep_actions, None
                    in_campaign = self.campaign is not None and step.level and step.level.level_id in self.campaign
                    if self._record_ep == step.episode:
                        self._record_ep = None
                        if step.won and tape is not None and len(tape) > 0:
                            self._record = None
                            demo = stitch([tape], frame_skip)
                            demo.verified = True
                            self.distiller.demo, self.distiller.phase = demo, "normal"
                            if self.distiller.path:
                                demo.save(self.distiller.path)
                            self.timing.add_actions(demo.player.astype(np.float32), demo.actions, frame_skip)
                            ladder = self.campaign if isinstance(self.campaign, Ladder) else None
                            if a.harvest and ladder is not None and step.level and step.level.level_id in ladder:
                                # Harvest: the run is the product (sight-reader data); next level.
                                lid = step.level.level_id
                                ladder.tick(lid)
                                ladder.update(lid, status="harvested", inputs=len(demo))
                                self._journal("harvested", inputs=len(demo), attempts=self.stats[key].attempts,
                                              minutes=round(ladder.minutes(lid), 1))
                                print(f"[gdzero] harvest: {key} recorded ({len(demo)} inputs, "
                                      f"{ladder.minutes(lid):.1f} min)", flush=True)
                                nxt = ladder.next_level()
                                if nxt is not None:
                                    ladder.current = nxt
                                    self._load_level = nxt
                                ladder.save(force=True)
                            else:
                                print(f"[gdzero] {key}: recorded the run ({len(demo)} inputs). Teaching it to the "
                                      f"model, backwards from the end", flush=True)
                                self._use_demo(demo, key)
                                self._start_pretrain(key)
                        else:
                            # Shouldn't happen (normal mode is deterministic): search on.
                            print(f"[gdzero] {key}: WARNING: replaying the won run died at {step.percent:.1f}%; "
                                  f"searching again", flush=True)
                            self._record = None
                            if self.frontier is not None:
                                self.frontier.won, self.frontier.x, self.frontier.pct = False, step.x, step.percent
                                self.frontier.actions = self.frontier.actions[:max(0, len(self.frontier.actions) - 1)]
                    elif (acts is not None and len(acts) > 0 and self.frontier is not None
                          and not self._prefix_done and not self._mutated and self._verifying != step.episode
                          and self._bp_actions is not None and not self.frontier.won
                          and step.x < self.frontier.x - 1.0):
                        # Player 1 died while replaying a plain cut of the frontier: the saved run
                        # doesn't reproduce. Three times in a row -> keep only the part that is real
                        # (the old run is kept as a backup file).
                        self._prefix_deaths += 1
                        self.search_counts["prefix_deaths"] += 1
                        print(f"[gdzero] {key}: replaying the frontier ({self.frontier.pct:.1f}%) died at "
                              f"{step.percent:.1f}% ({self._prefix_deaths}/3)", flush=True)
                        if self._prefix_deaths >= 3:
                            self._prefix_deaths = 0
                            n = min(len(acts), step.tick // max(1, frame_skip) + 1)
                            old = self.frontier.pct
                            self.frontier.repair(np.asarray(acts[:n], np.uint8), step.x, step.percent)
                            self.frontier_pct = self.frontier.pct
                            self.search_counts["repaired"] += 1
                            self._journal("frontier_repaired", saved=round(old, 1), real=round(step.percent, 1))
                            print(f"[gdzero] {key}: the saved frontier run doesn't replay past {step.percent:.1f}% "
                                  f"(saved as {old:.1f}%); searching on from the real part", flush=True)
                    elif acts is not None and len(acts) > 0 and self.frontier is not None and self._branch_ep == step.episode:
                        # Clones were in the level: they can change it (toggle orbs, touch
                        # triggers), so player 1's run only counts after a replay on its own.
                        if (self._candidate is None or step.x > self._candidate_x) and (
                                step.won or (not self.frontier.won and step.x > self.frontier.x + 1.0)):
                            self._candidate = np.asarray(acts, np.uint8)
                            self._candidate_x, self._candidate_pct = step.x, step.percent
                            self.search_counts["p1_candidates"] += 1
                    elif acts is not None and len(acts) > 0 and self.frontier is not None:
                        if self.frontier.offer(acts, step.x, step.percent, step.won):
                            self.frontier_pct = self.frontier.pct
                            self._frontier_gain_t = time.time()
                            if in_campaign:
                                self.campaign.update(step.level.level_id, frontier=self.frontier.pct)
                            how = ("verified branch" if self._verifying == step.episode
                                   else "timing change" if self._mutated else "random timings" if was_random
                                   else "sight-reader" if was_sight else "policy")
                            self._journal("frontier", pct=round(100.0 if step.won else step.percent, 2), by=how,
                                          attempts=stats.attempts)
                            if step.won:
                                self._record = self.frontier.actions
                                # --level-budget is for learning the run, not for finding it
                                self._level_t0 = time.time()
                                print(f"[gdzero] *** {key}: found an exact 0-100% run in normal mode "
                                      f"({len(acts)} inputs, by {how}). Replaying it once to record it ***",
                                      flush=True)
                                if in_campaign:
                                    self.campaign.update(step.level.level_id, status="exact", frontier=100.0,
                                                         exact_minutes=round(self.campaign.minutes(step.level.level_id), 1),
                                                         exact_attempts=stats.attempts, exact_inputs=len(acts), exact_by=how)
                                    print(f"[gdzero] {key}: full run found after "
                                          f"{self.campaign.minutes(step.level.level_id):.1f} min on this level", flush=True)
                                rh = rhythm_mod.stats(np.asarray(acts), TICKS_PER_SECOND / max(1, frame_skip), self.rhythm)
                                print(f"[gdzero] {key}: click rhythm {rh['cps']} presses/s, "
                                      f"{rh['fast'] * 100:.0f}% of seconds with 11+, {rh['slow'] * 100:.0f}% with 0-2",
                                      flush=True)
                                self._journal("exact", attempts=stats.attempts, inputs=len(acts), by=how,
                                              search=dict(self.search_counts), rhythm=rh,
                                              rhythm_args=dict(target=self.rhythm.target, sigma=self.rhythm.sigma,
                                                               weight=self.rhythm.weight, reward=self.rhythm.reward))
                            elif step.percent >= 5:
                                print(f"[gdzero] {key}: frontier (real run from 0%) now reaches {step.percent:.1f}% "
                                      f"({how})", flush=True)
                if stats.attempts % 500 == 0 and a.frontier_sight > 0 and not a.eval:
                    self._load_sight_model()
                if stats.attempts % 500 == 0 and self.search_counts:
                    print(f"[gdzero] {key}: search so far: " +
                          ", ".join(f"{k} {v}" for k, v in sorted(self.search_counts.items())), flush=True)
                if self._verifying == step.episode:
                    self._verifying = None
                    ok = step.won or step.percent >= self._candidate_pct - 0.5
                    self.search_counts["verified" if ok else "mismatch"] += 1
                    if not ok:
                        print(f"[gdzero] {key}: a clone's or restored run didn't replay the same from 0% "
                              f"(clone {self._candidate_pct:.1f}%, replay {step.percent:.1f}%)", flush=True)
                if step.clones and self.backplay is None and self.frontier is not None and self._branch_prefix is not None:
                    # Best clone of this attempt; if it beats the frontier, verify it next attempt.
                    best = max(step.clones, key=lambda c: (c[2], c[0]))
                    self.search_counts["clone_runs"] += len(step.clones)
                    x, pct, won, cacts = best
                    if len(cacts) > 0 and (self._candidate is None or x > self._candidate_x) and (
                            won or (not self.frontier.won and x > self.frontier.x + 1.0)):
                        self._candidate = np.concatenate([np.asarray(self._branch_prefix, np.uint8), cacts])
                        self._candidate_x, self._candidate_pct = x, pct
                        self.search_counts["candidates"] += 1
                        if pct >= 5:
                            print(f"[gdzero] {key}: a clone reached {pct:.1f}% (frontier {self.frontier.pct:.1f}%); "
                                  f"replaying its run to check it", flush=True)
                    self._branch_prefix = None
                if step.won and step.practice:
                    msg = self.distiller.on_practice_win(frame_skip)
                    if msg:
                        print(f"[gdzero] {key}: {msg}", flush=True)
                    if self.distiller.replaying:
                        self.curriculum.enabled = False  # -> practice off, attempts from 0%
                msg = self.distiller.on_attempt_end(step)
                if msg:
                    print(f"[gdzero] {key}: {msg}", flush=True)
                    self._use_demo(self.distiller.demo, key)
                    self._start_pretrain(key)
                if step.won and not step.practice and not was_replay and not was_exam and not was_backplay:
                    self.normal_wins[key] += 1
                    self._update_bc_weight(key)
                message = self.explorer.end_attempt(key, ep_start_x, step.x, step.dead, step.percent,
                                                    from_start=not step.practice and not was_backplay
                                                    and self._restored_ep != step.episode)
                if message:
                    print(f"[gdzero] {key}: {message}", flush=True)
                if self.campaign is not None and step.level and step.level.level_id in self.campaign:
                    self.campaign.tick(step.level.level_id)
                    self.campaign.update(step.level.level_id, best=stats.best, attempts=stats.attempts,
                                         model_best=self.model_best[key])
                    self.campaign.save()
                ep_id = None
                self.ep_return = 0.0
                command = self.curriculum.command(step)
                if self._snap is not None:
                    fr = self.frontier
                    if (fr is None or fr.won or fr.x != self._snap["fx"] or self._snap["left"] <= 0
                            or self.backplay is not None or step.practice or a.eval):
                        self._snap = None  # the frontier moved on (or the search is over)
                    elif (command == P.CMD_NONE and self._candidate is None and self._record is None
                          and not self._exam_due and not self._sight_due and self._load_level is None):
                        self._snap["left"] -= 1
                        self._restore_sent = True
                        command = P.CMD_RESTORE
                        restore_arg = int(self.rng.integers(0, 1 << 16))
                    sc = self.search_counts
                    if sc["verify"] >= 10 and sc["mismatch"] > 0.3 * sc["verify"] and self._snaps_off != key:
                        self._snaps_off, self._snap = key, None
                        print(f"[gdzero] {key}: {sc['mismatch']} of {sc['verify']} snapshot runs didn't replay "
                              f"from 0%; snapshots off for this level", flush=True)
                reply(False, command, arg=restore_arg if command == P.CMD_RESTORE else 0)
                continue

            # 3) Rollout full: train on it in the background while the game keeps playing
            #    (only waits if the previous update is somehow still running).
            #    Never block on a busy learner (e.g. cloning a demo): the game would hang
            #    waiting for our reply. Extra steps past the rollout's capacity are dropped.
            if not a.eval and self.rollout.full() and (self._learner is None or not self._learner.is_alive()):
                _, last_value = self.actor.probs_value(step.player, step.objects, step.num_objects)
                self._start_update(last_value, *self.discounts(frame_skip))

            # 4) Act (or, while verifying a stitched run, replay its inputs without learning)
            replay = self.distiller.replay_action(step)
            if replay is not None:
                reply(bool(replay))
                prev_action = replay
                continue
            if self._prefix is not None:
                # A known prefix: the mod plays it itself (protocol v4) and sends the next
                # observation where it ends.
                pfx, self._prefix = self._prefix, None
                if len(pfx) > 0:
                    if self._ep_actions is not None:
                        self._ep_actions.extend(int(v) for v in pfx)
                    self._bp_actions, self._bp_index, self._bp_k = pfx, len(pfx), len(pfx)
                    self._prefix_done = False
                    prev_action = int(pfx[-1])
                    server_replay = np.asarray(pfx[1:], np.uint8).tobytes()
                    branch, self._branch = self._branch, None
                    if branch:
                        self.search_counts["branches"] += 1
                        self._branch_ep = step.episode
                    snap_arg, self._snap_cmd = self._snap_cmd, 0
                    reply(bool(pfx[0]), P.CMD_SNAPSHOT if snap_arg else P.CMD_NONE,
                          replay=server_replay, branch=branch, arg=int(snap_arg))
                    continue
            if not self._prefix_done and self._bp_episode == step.episode:
                self._prefix_done = True
                if not self._mutated:
                    self._prefix_deaths = 0  # the frontier replayed fine
                ep_start_x = step.x  # the policy's part of the attempt starts where the prefix ends
            if (self._bp_episode == step.episode and self._bp_actions is not None
                    and self._bp_index < self._bp_k):
                prev_action = int(self._bp_actions[self._bp_index])
                self._bp_index += 1
                if self._ep_tape is not None:
                    self._ep_tape.append(step, prev_action)
                ep_start_x = step.x  # the policy's part of the attempt starts where the replay ends
                reply(bool(prev_action))
                continue
            if a.eval and a.replay and self.distiller.demo is not None:
                i = step.tick // max(1, frame_skip)
                demo_actions = self.distiller.demo.actions
                prev_action = int(demo_actions[i]) if i < len(demo_actions) else 0
                reply(bool(prev_action))
                continue
            if self._sight_episode == step.episode:
                if self._sight_policy:  # the shared policy sees what it sees in exams
                    p_hold, _ = self.actor.probs_value(step.player, step.objects, step.num_objects)
                else:
                    p_hold, _ = self.sight_actor.probs_value(sightread.prep_player(raw_player), step.objects,
                                                             step.num_objects)
                prev_action = int(p_hold > 0.5)
                reply(bool(prev_action), P.CMD_RESET if step.tick >= max_ticks else P.CMD_NONE)
                continue
            if self._sight_explore_ep == step.episode:
                # Frontier exploration by the all-levels model: sample its press probability.
                p_hold, _ = self.sight_actor.probs_value(sightread.prep_player(raw_player), step.objects,
                                                         step.num_objects)
                if prev_action == 0:
                    p_hold = rhythm_mod.nudge(p_hold, rhythm_mod.since_press_list(
                        self._ep_actions, TICKS_PER_SECOND / max(1, frame_skip)), self.rhythm)
                prev_action = int(self.rng.random() < p_hold)
                if self._ep_tape is not None:
                    self._ep_tape.append(step, prev_action)
                if self._ep_actions is not None:
                    self._ep_actions.append(prev_action)
                reply(bool(prev_action), P.CMD_RESET if step.tick >= max_ticks else P.CMD_NONE)
                continue
            if self._random_ep == step.episode:
                if self._random_left <= 0:
                    dps = TICKS_PER_SECOND / max(1, frame_skip)
                    self._random_hold = not self._random_hold
                    secs = rhythm_mod.sample_timing(self.timing, game_mode(step.player), self._random_hold, self.rng,
                                                    self.rhythm, rhythm_mod.since_press_list(self._ep_actions, dps))
                    self._random_left = max(1, int(round(secs * dps)))
                self._random_left -= 1
                prev_action = int(self._random_hold)
                if self._ep_tape is not None:
                    self._ep_tape.append(step, prev_action)
                if self._ep_actions is not None:
                    self._ep_actions.append(prev_action)
                reply(bool(prev_action), P.CMD_RESET if step.tick >= max_ticks else P.CMD_NONE)
                continue
            if self._exam_episode == step.episode:
                p_hold, _ = self.actor.probs_value(step.player, step.objects, step.num_objects)
                prev_action = int(p_hold > 0.5)
                command = P.CMD_RESET if step.tick >= max_ticks else P.CMD_NONE
                reply(bool(prev_action), command)
                continue
            since = rhythm_mod.since_press_list(self._ep_actions, TICKS_PER_SECOND / max(1, frame_skip))
            action, logp, value, logp_pi = self.act(step, key, prev_action, explore_attempt, since)
            press_pen = (self.rhythm.reward * self.rhythm.penalty(since)
                         if action == 1 and prev_action == 0 and since is not None and self.rhythm.reward > 0 else 0.0)
            prev_action = action
            if self._ep_tape is not None:
                self._ep_tape.append(step, action)
            if self._ep_actions is not None:
                self._ep_actions.append(action)
            self.distiller.record(step, action)
            if not a.eval:
                pending = Pending(step.episode, step.x, step.player, step.objects, step.num_objects,
                                  action, logp, value, logp_pi, press_pen)
                self.global_step += 1

            command = self.curriculum.command(step)
            if command == P.CMD_NONE and step.tick >= max_ticks:
                command = P.CMD_RESET  # e.g. stuck in a loop or a platformer level
            reply(bool(action), command)

    # ---- PPO ------------------------------------------------------------------------
    def update(self, r: Rollout, last_value: float, gamma: float, lam: float) -> None:
        a, dev = self.args, self.device
        n = r.n

        # GAE
        adv = np.zeros(n, np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            next_value = last_value if t == n - 1 else r.values[t + 1]
            nonterminal = 1.0 - r.dones[t]
            delta = r.rewards[t] + gamma * next_value * nonterminal - r.values[t]
            last_gae = delta + gamma * lam * nonterminal * last_gae
            adv[t] = last_gae
        ret = adv + r.values[:n]

        t = lambda x: torch.as_tensor(x[:n], device=dev)
        b_player, b_obj, b_n = t(r.player), t(r.objects), t(r.num_objects)
        b_act, b_logp, b_val = t(r.actions), t(r.logp_pi), t(r.values)
        # Exploration made some actions with a mixed behaviour policy mu instead of pi_old.
        # PPO's ratio is taken against pi_old (so clipping still means "don't move pi too
        # far"), and the off-policy samples get a truncated importance weight pi_old/mu.
        b_w = torch.exp(t(r.logp_pi) - t(r.logp)).clamp(max=1.0)
        b_adv, b_ret = torch.as_tensor(adv, device=dev), torch.as_tensor(ret, device=dev)

        self.model.train()
        clip_fracs, kls = [], []
        pg_l = v_l = ent_l = 0.0
        for epoch in range(a.epochs):
            perm = torch.randperm(n, device=dev)
            for start in range(0, n, a.minibatch):
                t0 = time.perf_counter()
                idx = perm[start:start + a.minibatch]
                logits, values = self.model(b_player[idx], b_obj[idx], b_n[idx])
                logp_all = F.log_softmax(logits, -1)
                logp = logp_all.gather(1, b_act[idx, None]).squeeze(1)
                entropy = -(logp_all.exp() * logp_all).sum(-1).mean()

                log_ratio = logp - b_logp[idx]
                ratio = log_ratio.exp()
                mb_adv = b_adv[idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss = (torch.max(-mb_adv * ratio, -mb_adv * ratio.clamp(1 - a.clip, 1 + a.clip))
                           * b_w[idx]).mean()

                v_clipped = b_val[idx] + (values - b_val[idx]).clamp(-a.clip_value, a.clip_value)
                v_loss = 0.5 * torch.max((values - b_ret[idx]) ** 2, (v_clipped - b_ret[idx]) ** 2).mean()

                loss = pg_loss + a.vf_coef * v_loss - self.ent_coef * entropy

                # Distillation: also imitate the stitched practice run (fades as the
                # policy starts beating the level from 0% by itself).
                demo, bc_w = self._demo, self._bc_weight
                if demo is not None and bc_w > 0:
                    j = torch.randint(0, len(demo["actions"]), (a.bc_batch,), device=dev)
                    demo_logits, _ = self.model(demo["player"][j].float(), demo["objects"][j].float(),
                                                demo["n"][j])
                    bc_loss = F.cross_entropy(demo_logits, demo["actions"][j])
                    loss = loss + bc_w * bc_loss
                    self._bc_loss = bc_loss.item()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), a.max_grad_norm)
                self.opt.step()
                self._throttle(t0)

                with torch.no_grad():
                    kls.append(((ratio - 1) - log_ratio).mean().item())
                    clip_fracs.append(((ratio - 1).abs() > a.clip).float().mean().item())
                pg_l, v_l, ent_l = pg_loss.item(), v_loss.item(), entropy.item()
            if a.target_kl and np.mean(kls[-max(1, n // a.minibatch):]) > a.target_kl:
                break
        self.model.eval()

        if a.target_entropy > 0:
            if ent_l < a.target_entropy:
                self.ent_coef = min(a.ent_coef * 20, self.ent_coef * 1.25)
            else:
                self.ent_coef = max(a.ent_coef, self.ent_coef / 1.1)

        self.updates += 1
        now = time.time()
        sps = (self.global_step - self.steps_at_last) / max(1e-6, now - self.t_last)
        self.t_last, self.steps_at_last = now, self.global_step

        hold_rate = float(r.actions[:n].mean())
        act_ms = 1e3 * self._act_time / max(1, self._act_count)
        sticky = self._sticky_steps / max(1, self._act_count)
        self._act_time, self._act_count, self._sticky_steps = 0.0, 0, 0
        level_summary = " | ".join(
            f"{k}: best {s.best:.1f}% avg {np.mean(s.recent) if s.recent else 0:.1f}% ({s.attempts} att, {s.wins} wins)"
            for k, s in list(self.stats.items()))
        print(f"[update {self.updates}] steps {self.global_step:,} | {sps:.0f} steps/s | inference {act_ms:.2f} ms | "
              f"pi {pg_l:.3f} v {v_l:.3f} ent {ent_l:.3f} kl {np.mean(kls):.4f} "
              f"clip {np.mean(clip_fracs):.2f} ent_coef {self.ent_coef:.3f} hold {hold_rate:.2f} explore {sticky:.0%} bad-checkpoints-removed {self.curriculum.removed} (trap {self.curriculum.removed_safety}, doomed {self.curriculum.removed_doom})"
              + (f" demo-weight {self._bc_weight:.2f} demo-loss {self._bc_loss:.3f}" if self._demo is not None else "")
              + f"\n    {level_summary}", flush=True)

        new_file = not self.log_path.exists()
        with self.log_path.open("a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["time", "update", "step", "sps", "pi_loss", "v_loss", "entropy", "kl",
                            "hold_rate", "mean_reward", "level", "best", "recent_avg", "attempts", "wins"])
            for k, s in list(self.stats.items()):
                w.writerow([f"{now:.0f}", self.updates, self.global_step, f"{sps:.1f}", f"{pg_l:.4f}",
                            f"{v_l:.4f}", f"{ent_l:.4f}", f"{np.mean(kls):.5f}", f"{hold_rate:.3f}",
                            f"{r.rewards[:n].mean():.4f}", k, f"{s.best:.2f}",
                            f"{np.mean(s.recent) if s.recent else 0:.2f}", s.attempts, s.wins])

        self.save()
        if self.updates % a.snapshot_every == 0:
            self.save(f"update_{self.updates:05d}.pt")


def add_args(p: argparse.ArgumentParser, eval_mode: bool) -> None:
    p.add_argument("--run", default="default", help="run name (folder under --runs-dir)")
    rhythm_mod.add_args(p)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--resume", default=None, help="checkpoint to load (default: <run>/latest.pt if present)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=27940)
    p.add_argument("--cpu", action="store_true", help="don't use the GPU")
    # model
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--fresh", action="store_true", help="start a new network even if the run has a checkpoint")
    p.add_argument("--no-time-input", dest="time_input", action="store_false",
                   help="don't give a new network the time since the attempt started (features.py); "
                        "time input lets it memorise exact runs, turn it off for sightreading")
    p.add_argument("--ladder-file", default=str(Path(__file__).resolve().parents[1] / "levels" / "rated.json"),
                   help="--campaign ladder: rated levels by tier (python -m gdzero levels)")
    p.add_argument("--ladder-per-tier", type=int, default=5, help="levels sampled per tier and round")
    p.add_argument("--ladder-pass", type=float, default=0.6, help="fraction beaten to move up a tier")
    p.add_argument("--ladder-rounds", type=int, default=2, help="batches per tier before the ladder ends")
    p.add_argument("--ladder-minutes", default="20,20,30,30,40,60,60,90,90,120",
                   help="per tier: minutes to find a full run (twice that to beat it) before a level fails")
    p.add_argument("--ladder-seed", type=int, default=0)
    p.add_argument("--ladder-shard", default="",
                   help='parallel instances: "k/n" = this instance only takes levels with id %% n == k')
    p.add_argument("--harvest", action="store_true",
                   help="ladder: keep each level's exact run as sight-reader data and move on (no cloning "
                        "or exams); cycles through every tier; skips levels/heldout.json")
    p.add_argument("--harvest-extend-pct", type=float, default=80.0,
                   help="harvest: a level whose best real run reaches this %% gets twice its tier's time")
    p.add_argument("--ladder-start", default="",
                   help='tier a new ladder starts at, e.g. "easy-demon" (with --ladder-per-tier 50: '
                        "a 50-demon run; ignored when the run already has a campaign.json)")
    p.add_argument("--sightread-exam", action=argparse.BooleanOptionalAction, default=True,
                   help="ladder: one greedy attempt with runs/generalist/generalist.pt on each new level")
    p.add_argument("--exam-restore", type=int, default=3,
                   help="after this many exams in a row below half the level's best exam, go back to the "
                        "weights of the best exam (kept in <run>/best_exam_<level>.pt); 0 = off")
    p.add_argument("--harvest-max-tier", default="",
                   help='harvest: hardest tier of a round, e.g. "harder" (then a new round from easy); '
                        'empty = all tiers')
    p.add_argument("--harvest-stall", type=float, default=10.0,
                   help="harvest, past --harvest-extend-pct: keep searching while the frontier improved within "
                        "this many minutes (up to 4x the tier's time)")
    p.add_argument("--policy-first-look", action="store_true",
                   help="campaign: the first attempt on each new level is a greedy run of the current policy, "
                        "before it trains there (journal first_look): the transfer measure of a shared network "
                        "(--legit --no-fresh-net-per-level --level-budget 0)")
    p.add_argument("--actor-device", choices=["auto", "cpu", "cuda"], default="auto",
                   help="where the acting networks (policy and sight-reader explorer) run: auto = CPU "
                        "(lower, steadier latency than a GPU shared with learners)")
    p.add_argument("--legit", action="store_true",
                   help="train the model that counts: sight-reader architecture, no time input, "
                        "held flag zeroed, each level starts from runs/generalist/generalist.pt "
                        "(CLAUDE.md: search only teaches; beaten = network alone 0-100%%)")
    p.add_argument("--generalist", default="",
                   help='the generalist model file (--legit start, sight-reader explorer, first looks); "none" = '
                        "random init and no sight-reader (the transfer test's control arm); default "
                        "runs/generalist/generalist.pt")
    p.add_argument("--fresh-net-per-level", action=argparse.BooleanOptionalAction, default=True,
                   help="campaign: start each new level from a fresh network (default on)")
    p.add_argument("--level-budget", type=float, default=20.0,
                   help="minutes to beat a level from 0%% before scrapping the network and retrying (0 = never)")
    p.add_argument("--arch", choices=["transformer", "mlp"], default="mlp",
                   help="network for a new run (a resumed run keeps its own); mlp learned levels "
                        "faster in the experiments (CLAUDE.md research log)")
    # episode / reward
    p.add_argument("--max-episode-seconds", type=float, default=600.0)
    p.add_argument("--progress-reward", type=float, default=0.1, help="reward per block of forward progress")
    p.add_argument("--max-progress-per-step", type=float, default=60.0, help="clip per-step progress (teleports)")
    p.add_argument("--death-penalty", type=float, default=-2.0)
    p.add_argument("--win-bonus", type=float, default=10.0)
    # curriculum
    p.add_argument("--no-practice", dest="practice", action="store_false",
                   help="train from 0%% every attempt instead of using practice checkpoints")
    p.add_argument("--checkpoint-every", type=float, default=2.0, help="seconds between practice checkpoints")
    p.add_argument("--checkpoint-verify", type=float, default=1.5,
                   help="a new checkpoint is trusted once an attempt survives this many seconds past it")
    p.add_argument("--checkpoint-doom-attempts", type=int, default=20,
                   help="remove an untrusted checkpoint after this many quick deaths in a row from it")
    # anti-repetition (see exploration.py)
    p.add_argument("--no-explore", dest="explore", action="store_false",
                   help="disable diminishing rewards, stagnation penalty and sticky exploration")
    p.add_argument("--novelty-scale", type=float, default=20.0,
                   help="attempts through a block before its progress reward drops to ~70%%")
    p.add_argument("--novelty-floor", type=float, default=0.25, help="minimum progress reward multiplier")
    p.add_argument("--stagnation-penalty", type=float, default=0.5,
                   help="extra death penalty per log-step of attempts without a new best (capped)")
    p.add_argument("--stuck-deaths", type=float, default=15.0, help="recent deaths at a spot that make it a wall")
    p.add_argument("--sticky-max", type=float, default=0.5, help="max chance to repeat the previous action near a wall")
    p.add_argument("--explore-window", type=float, default=0.75, help="seconds before a wall to explore in")
    p.add_argument("--explore-attempts", type=float, default=0.5,
                   help="fraction of attempts that use sticky exploration near walls")
    p.add_argument("--distill-after", type=int, default=3,
                   help="practice completions before the stitched run is used for normal mode (0 = off)")
    p.add_argument("--bc-coef", type=float, default=1.0, help="weight of imitating the stitched run")
    p.add_argument("--bc-fade-wins", type=int, default=10,
                   help="normal-mode completions over which the imitation weight fades to 0")
    p.add_argument("--bc-batch", type=int, default=256)
    p.add_argument("--bc-pretrain-steps", type=int, default=20000,
                   help="max imitation steps on the stitched run before normal-mode PPO resumes (0 = off)")
    p.add_argument("--campaign", default="",
                   help='levels to beat one after another: "main" (1-22) or e.g. "1-5"; empty = stay on the open level')
    p.add_argument("--no-backplay", dest="backplay", action="store_false",
                   help="don't learn the stitched run backwards from its end in normal mode")
    p.add_argument("--backplay-start", type=float, default=2.0,
                   help="seconds before the end of the stitched run where the model first takes over")
    p.add_argument("--backplay-step", type=float, default=1.0,
                   help="seconds the take-over point moves back each time the model masters it")
    p.add_argument("--frontier-mutate", type=float, default=0.15,
                   help="share of frontier attempts that replay the whole frontier with one input timing "
                        "changed shortly before its death (then explore with random timings)")
    p.add_argument("--level-skip", type=float, default=45.0,
                   help="campaign: minutes without a full run before moving on to the next level "
                        "(the search resumes when the campaign comes back; 0 = never)")
    p.add_argument("--level-skip-for", default="14=150",
                   help='per-level --level-skip overrides, e.g. "14=150" (Clubstep, the first demon, '
                        "gets 2.5 h)")
    p.add_argument("--clones", type=int, default=16,
                   help="frontier search: extra cubes per attempt that branch off where the replayed "
                        "prefix ends, each with its own random timings (one GD, protocol v5; 0 = off)")
    p.add_argument("--clone-seconds", type=float, default=4.0,
                   help="how long clones may keep playing after player 1 died")
    p.add_argument("--frontier-random", type=float, default=0.5,
                   help="share of frontier attempts that explore with random hold/wait timings")
    p.add_argument("--snapshots", type=int, default=0,
                   help="frontier search: attempts restarted from a saved state at each cut instead of "
                        "replaying it from 0%% (protocol v7; 0 = off)")
    p.add_argument("--snapshot-slots", type=int, default=8,
                   help="snapshot search: states saved per replay, spread over the rewind window")
    p.add_argument("--frontier-sight", type=float, default=0.25,
                   help="share of frontier attempts explored by the sight-reading model "
                        "(runs/generalist/generalist.pt, if present; taken from the policy's share)")
    p.add_argument("--exam-every", type=int, default=25,
                   help="normal-mode attempts between greedy runs from 0%% (0 = only after cloning)")
    p.add_argument("--gpu-share", type=float, default=1.0,
                   help="fraction of time the learner may keep the GPU busy (e.g. 0.3 to stay in the background)")
    p.add_argument("--record-bonus", type=float, default=0.3,
                   help="extra reward per block beyond the level's distance record")
    p.add_argument("--shortfall-penalty", type=float, default=1.0,
                   help="max penalty for a run from 0%% that ends short of its recent best")
    # PPO
    p.add_argument("--rollout", type=int, default=2048)
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--horizon", type=float, default=1.5, help="discount horizon in seconds of game time")
    p.add_argument("--gae-horizon", type=float, default=0.5,
                   help="GAE lambda as a time constant in seconds (credit assignment window)")
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--clip-value", type=float, default=1.0)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.01, help="minimum entropy bonus")
    p.add_argument("--target-entropy", type=float, default=0.2,
                   help="raise the entropy bonus while policy entropy is below this (nats; max 0.69); 0 = off")
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--snapshot-every", type=int, default=25)
    if eval_mode:
        p.add_argument("--stochastic", action="store_true",
                       help="sample actions like during training instead of always taking the likeliest")
        p.add_argument("--replay", action="store_true",
                       help="replay the saved best run for the level instead of letting the model play")
    p.set_defaults(eval=eval_mode, stochastic=False, replay=False)
