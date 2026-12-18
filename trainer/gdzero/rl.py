"""Closed-loop RL across many levels: the stage after pretraining (cloning) of the generalist.

Pretraining copies exact runs one decision at a time; in GD one wrong press ends the attempt, so a
cloned model that is right ~69% of the time on unseen levels (autotrain round 1) still dies in the
first 2-3%. Here ONE shared network (started from the published generalist) plays the training levels
itself, in GD, and learns from what kills it (PPO; Schulman et al. 2017):

  * Visits: the worker opens a training level (one with an exact run) and stays --visit-minutes on it
    (downloads cost ~10-40 s), then the next level, least visited first.
  * First look: every visit starts with one greedy attempt from 0% (logged: the in-game number).
  * Segments: each training attempt starts at a random point of the level's exact run (backplay,
    Salimans & Chen 2018: GD replays the run up to there itself, protocol v4) or at 0%, and the model
    plays --segment-s seconds of game time, sampling its own presses. Reward: +alive per decision,
    -1 on death, +1 on a win; a segment that survives is cut and bootstrapped from the value.
    Starts are spread over the whole level, so the start of a level never degrades (the backplay
    problem of the legit runs).
  * Cheap starts: a fresh replay asks GD to save up to 16 grounded states along the way (protocol v8
    snapshots); most attempts then restart from one of those instead of replaying from 0%.
  * Anchor: every PPO minibatch also carries a cloning loss on the exact runs of all training levels
    (DQfD-style, Hester et al. 2018), so RL refines the pretrained skill instead of overwriting it.
  * Exam: every --exam-every minutes the model plays the 20 held-out levels (levels/heldout.json,
    never trained on) greedily from 0% once each: runs/rl/exams.csv. **That is the measure.**

Never blocks GD: the learner is a thread (GPU), the acting network a CPU copy refreshed between
attempts. The learner pauses while the GPU is hot (memwatch's runs/thermal.json); the job itself must
not be a gdzero-train-* unit (memwatch freezes those, and a frozen GD-connected trainer misses GD's
15 s reply limit).

    python -m gdzero rl --gd                      start GD on --port and train (job: tools/linux/job.sh)
    python -m gdzero rl --status                  progress: updates, visits, exams
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import protocol as P
from . import sightread
from .actor import Actor
from .assist import Game
from .env import Disconnected, GameServer
from .model import build_model

TPS = 240
LEVEL_TIME_CAP_S = 600.0
RUNS = sightread.default_runs_dir()
ROOT = Path(__file__).resolve().parents[2]
TRAINER = ROOT / "trainer"


def say(msg: str) -> None:
    print(f"[rl {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def append_csv(path: Path, header: list[str], row: list) -> None:
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


def gpu_temp(path: Path) -> float | None:
    try:
        return float(json.loads(path.read_text()).get("gpu"))
    except (OSError, ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------------------------
class Pool:
    """Training levels with an exact run (never test/validation/held-out ones: training_demos)."""

    def __init__(self, demos: dict[str, Path], state: dict, rng: np.random.Generator):
        self.levels = []
        for key, path in demos.items():
            lid = sightread.level_id_of(key)
            if lid is not None:
                self.levels.append(dict(key=key, id=lid, path=path))
        self.state = state.setdefault("levels", {})
        self.rng = rng

    def pick(self) -> dict:
        ok = [l for l in self.levels if not self.state.get(l["key"], {}).get("broken")]
        if not ok:
            raise SystemExit("every training level was dropped (see the log)")
        visits = np.array([self.state.get(l["key"], {}).get("visits", 0) for l in ok], float)
        low = np.flatnonzero(visits == visits.min())
        return ok[int(self.rng.choice(low))]

    def stats(self, key: str) -> dict:
        return self.state.setdefault(key, dict(visits=0, first_looks=[], attempts=0, broken=False))


# ---------------------------------------------------------------------------------------------
class Learner:
    """PPO + cloning anchor on the GPU, in its own thread. submit() never blocks."""

    def __init__(self, a, config: dict, weights: dict, opt_state: dict | None, bc, device: torch.device,
                 out: Path, meta: dict):
        self.a, self.config, self.device, self.out, self.meta = a, config, device, out, meta
        self.model = build_model(dict(config)).to(device)
        self.model.load_state_dict(weights)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=a.lr, weight_decay=0.0)
        if opt_state is not None:
            try:
                self.opt.load_state_dict(opt_state)
                for g in self.opt.param_groups:
                    g["lr"] = a.lr
            except Exception as e:
                say(f"optimizer state not loaded ({e}): fresh AdamW")
        self.bc = bc
        self.gen = torch.Generator().manual_seed(int(time.time()))
        self.q: queue.Queue = queue.Queue(maxsize=1)
        self.busy = False
        self.version = 0
        self.published = None  # (version, cpu state dict)
        self.lock = threading.Lock()
        self.error: BaseException | None = None
        self.last_line = ""
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, batch: dict) -> bool:
        if self.busy:
            return False
        try:
            self.busy = True
            self.q.put_nowait(batch)
            return True
        except queue.Full:
            return False

    def take(self):
        with self.lock:
            p, self.published = self.published, None
        return p

    def _run(self) -> None:
        while True:
            batch = self.q.get()
            try:
                self._cool_down()
                self._update(batch)
            except BaseException as e:  # reported by the acting loop
                self.error = e
                return
            finally:
                self.busy = False

    def _cool_down(self) -> None:
        t = gpu_temp(RUNS / "thermal.json")
        if t is None or t < self.a.gpu_hot:
            return
        say(f"GPU {t:.0f} C: learner pauses until <= {self.a.gpu_ok:.0f} C (acting goes on)")
        while True:
            time.sleep(10)
            t = gpu_temp(RUNS / "thermal.json")
            if t is None or t <= self.a.gpu_ok:
                return

    def _update(self, b: dict) -> None:
        a, dev = self.a, self.device
        n = len(b["actions"])
        T = lambda x, dt=None: torch.as_tensor(x, device=dev, dtype=dt)
        player, objects, num = T(b["player"]), T(b["objects"]), T(b["n"], torch.long)
        acts, old_logp = T(b["actions"], torch.long), T(b["logp"])
        adv, ret, old_v = T(b["adv"]), T(b["ret"]), T(b["values"])
        warm = self.meta["updates"] < a.value_warmup  # the cloned model's value head was never trained
        good = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        good_opt = self.opt.state_dict()
        good_opt = {"state": {i: {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}
                              for i, st in good_opt["state"].items()}, "param_groups": good_opt["param_groups"]}
        skipped = 0
        self.model.train()
        t0 = time.time()
        kls, clips, pg_l, v_l, ent_l, bc_l = [], [], 0.0, 0.0, 0.0, 0.0
        for epoch in range(a.epochs):
            perm = torch.randperm(n, device=dev)
            for s in range(0, n, a.minibatch):
                ts = time.perf_counter()
                idx = perm[s:s + a.minibatch]
                if len(idx) < 64:  # a 1-sample tail made the advantage std NaN (Dec 17: the NaN updates)
                    continue
                logits, values = self.model(player[idx], objects[idx].float(), num[idx])
                logp_all = F.log_softmax(logits.float(), -1)
                logp = logp_all.gather(1, acts[idx, None]).squeeze(1)
                entropy = -(logp_all.exp() * logp_all).sum(-1).mean()
                log_ratio = logp - old_logp[idx]
                ratio = log_ratio.exp()
                mb = adv[idx]
                mb = (mb - mb.mean()) / (mb.std() + 1e-8)
                pg = torch.max(-mb * ratio, -mb * ratio.clamp(1 - a.clip, 1 + a.clip)).mean()
                v_clip = old_v[idx] + (values.float() - old_v[idx]).clamp(-a.clip_value, a.clip_value)
                vl = 0.5 * torch.max((values.float() - ret[idx]) ** 2, (v_clip - ret[idx]) ** 2).mean()
                loss = a.vf_coef * vl
                if not warm:
                    loss = loss + pg - a.ent_coef * entropy
                    if self.bc is not None and a.bc_weight > 0:
                        bp, bo, bn, by = (t.to(dev, non_blocking=True) for t in self.bc.batch(a.bc_batch, self.gen))
                        bl, _ = self.model(bp, bo.float(), bn)
                        bcl = F.cross_entropy(bl.float(), by, label_smoothing=0.05)
                        loss = loss + a.bc_weight * bcl
                        bc_l = bcl.item()
                self.opt.zero_grad(set_to_none=True)
                if not torch.isfinite(loss):
                    if not skipped:
                        say(f"non-finite loss: pg {pg.item()} v {vl.item()} ent {entropy.item()} "
                            f"ratio max {ratio.max().item():.3g} logits max {logits.abs().max().item():.3g} "
                            f"values max {values.abs().max().item():.3g} adv max {adv[idx].abs().max().item():.3g}")
                    skipped += 1
                    continue
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                if not torch.isfinite(gn):
                    skipped += 1
                    self.opt.zero_grad(set_to_none=True)
                    continue
                self.opt.step()
                with torch.no_grad():
                    kls.append(((ratio - 1) - log_ratio).mean().item())
                    clips.append(((ratio - 1).abs() > a.clip).float().mean().item())
                pg_l, v_l, ent_l = pg.item(), vl.item(), entropy.item()
                if a.duty < 1.0:
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    time.sleep((time.perf_counter() - ts) * (1.0 / max(0.05, a.duty) - 1.0))
            if not warm and np.mean(kls[-max(1, n // a.minibatch):]) > a.target_kl:
                break
        self.model.eval()
        if not all(torch.isfinite(v).all() for v in self.model.state_dict().values() if v.is_floating_point()):
            self.model.load_state_dict(good)
            self.opt.load_state_dict(good_opt)
            say(f"update rejected: non-finite weights afterwards ({skipped} minibatches skipped); rolled back")
            self.meta["rejected"] = self.meta.get("rejected", 0) + 1
            return
        if skipped:
            say(f"{skipped} minibatches skipped (non-finite loss or gradient)")
        self.meta["updates"] += 1
        self.meta["decisions"] += n
        u = self.meta["updates"]
        sd = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        with self.lock:
            self.version += 1
            self.published = (self.version, sd)
        self.last_line = (f"update {u}{' (value warm-up)' if warm else ''}: {n} decisions, pi {pg_l:.3f} "
                          f"v {v_l:.3f} ent {ent_l:.3f} kl {np.mean(kls):.4f} clip {np.mean(clips):.2f} "
                          f"bc {bc_l:.3f} | {time.time() - t0:.1f} s")
        say(self.last_line)
        append_csv(self.out / "updates.csv",
                   ["time", "update", "decisions", "n", "pi", "v", "ent", "kl", "clip", "bc", "seconds",
                    "mean_return", "segment_survival"],
                   [time.strftime("%F %T"), u, self.meta["decisions"], n, f"{pg_l:.4f}", f"{v_l:.4f}",
                    f"{ent_l:.4f}", f"{np.mean(kls):.5f}", f"{np.mean(clips):.3f}", f"{bc_l:.4f}",
                    f"{time.time() - t0:.1f}", f"{b['mean_return']:.3f}", f"{b['survival']:.3f}"])
        if u % self.a.save_every == 0:
            self.save("latest.pt")
        if u % self.a.snapshot_every == 0:
            self.save(f"update_{u:05d}.pt")

    def save(self, name: str) -> None:
        data = dict(model={k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                    opt=self.opt.state_dict(), config=self.config, steps=self.meta.get("bc_steps", 0),
                    levels=self.meta.get("levels", []), rl=dict(self.meta))
        tmp = self.out / (name + ".tmp")
        torch.save(data, tmp)
        os.replace(tmp, self.out / name)


# ---------------------------------------------------------------------------------------------
class Worker:
    """The acting loop on one GD: visits, first looks, segments, exams."""

    def __init__(self, a, game: Game, actor: Actor, learner: Learner, pool: Pool, state: dict, out: Path):
        self.a, self.game, self.actor, self.learner, self.pool = a, game, actor, learner, pool
        self.state, self.out = state, out
        self.rng = np.random.default_rng()
        self.cpu_net = build_model(dict(learner.config))
        self.buf: list[dict] = []   # finished attempts (each: arrays + advantages)
        self.buf_n = 0
        self.ret_log: list[float] = []
        self.surv_log: list[float] = []
        self.fs = 4

    # ---- weights ---------------------------------------------------------------------------
    def refresh(self) -> None:
        if self.learner.error is not None:
            raise RuntimeError(f"learner thread failed: {self.learner.error!r}") from self.learner.error
        p = self.learner.take()
        if p is not None:
            self.cpu_net.load_state_dict(p[1])
            self.actor.load_from(self.cpu_net)

    def p_v(self, s) -> tuple[float, float]:
        return self.actor.probs_value(sightread.prep_player(s.player), s.objects, s.num_objects)

    # ---- one attempt -----------------------------------------------------------------------
    def attempt(self, demo: np.ndarray | None, k: int, restore: int | None, snapshot: int,
                cap_dec: int, greedy: bool) -> dict:
        """Starts from 0% (replaying demo[:k] first if k > 0) or from a restored snapshot; the model
        plays up to cap_dec decisions. Returns the record (obs, actions, logp, values, rewards...)."""
        g, fs = self.game, self.fs
        s = g.begin(restore)
        if s.tick % fs:
            g.reply(False, P.CMD_RESET)
            s = g.begin(None)
        start = s.tick // fs
        r = dict(start=start, prefix_died=False, won=False, dead=False, truncated=False, pct=0.0, ok=True)
        if start == 0 and demo is not None and k > 0:
            pre = demo[:k]
            g.reply(bool(pre[0]), P.CMD_SNAPSHOT if snapshot else P.CMD_NONE, snapshot,
                    replay=pre[1:].tobytes() if len(pre) > 1 else None)
            s = g.recv()
            if s.terminal:
                r.update(prefix_died=True, pct=100.0 if s.won else float(s.percent))
                return r
            start = s.tick // fs
            r["start"] = start
        player, objects, num, acts, logps, vals, rews = [], [], [], [], [], [], []
        cap_tick = int(LEVEL_TIME_CAP_S * TPS)
        while True:
            if s.terminal:
                r["won"], r["dead"] = bool(s.won), not s.won
                r["pct"] = 100.0 if s.won else float(s.percent)
                if rews:
                    rews[-1] += self.a.win_reward if s.won else -1.0
                break
            if len(acts) >= cap_dec or s.tick >= cap_tick:
                _, v_last = self.p_v(s)
                r.update(truncated=True, pct=float(s.percent), bootstrap=v_last)
                g.reply(False, P.CMD_RESET)
                break
            pp = sightread.prep_player(s.player)
            p, v = self.actor.probs_value(pp, s.objects, s.num_objects)
            p = min(max(p, 1e-6), 1 - 1e-6)
            act = int(p > 0.5) if greedy else int(self.rng.random() < p)
            if not greedy:
                player.append(pp); objects.append(s.objects.astype(np.float16)); num.append(s.num_objects)
                acts.append(act); logps.append(float(np.log(p if act else 1 - p))); vals.append(v)
                rews.append(self.a.alive_reward)
            else:
                acts.append(act)
            g.reply(bool(act))
            s = g.recv()
            if not s.terminal and s.tick == 0:  # GD restarted by itself: nothing to learn from it
                r["ok"] = False
                return r
        r["ours"] = len(acts)
        if not greedy and acts:
            r.update(player=np.stack(player), objects=np.stack(objects), n=np.asarray(num, np.int64),
                     actions=np.asarray(acts, np.int64), logp=np.asarray(logps, np.float32),
                     values=np.asarray(vals, np.float32), rewards=np.asarray(rews, np.float32))
        return r

    def gae(self, r: dict) -> None:
        a = self.a
        v, rw = r["values"], r["rewards"]
        n = len(rw)
        nxt = r.get("bootstrap", 0.0) if r["truncated"] else 0.0
        adv = np.zeros(n, np.float32)
        last = 0.0
        for t in reversed(range(n)):
            nv = nxt if t == n - 1 else v[t + 1]
            delta = rw[t] + a.gamma * nv - v[t]
            last = delta + a.gamma * a.lam * last
            adv[t] = last
        r["adv"], r["ret"] = adv, adv + v

    def add(self, r: dict) -> None:
        self.gae(r)
        self.buf.append(r)
        self.buf_n += len(r["actions"])
        self.ret_log.append(float(r["rewards"].sum()))
        self.surv_log.append(1.0 if (r["truncated"] or r["won"]) else 0.0)
        if self.buf_n >= self.a.rollout:
            keys = ["player", "objects", "n", "actions", "logp", "values", "adv", "ret"]
            batch = {k: np.concatenate([x[k] for x in self.buf]) for k in keys}
            batch["mean_return"] = float(np.mean(self.ret_log)) if self.ret_log else 0.0
            batch["survival"] = float(np.mean(self.surv_log)) if self.surv_log else 0.0
            if self.learner.submit(batch):
                self.buf, self.buf_n, self.ret_log, self.surv_log = [], 0, [], []
            elif self.buf_n > 3 * self.a.rollout:  # learner still busy (or paused for heat): keep the newest
                while self.buf_n > 2 * self.a.rollout:
                    self.buf_n -= len(self.buf.pop(0)["actions"])

    # ---- greedy from 0% --------------------------------------------------------------------
    def greedy_pct(self) -> float:
        r = self.attempt(None, 0, None, 0, int(LEVEL_TIME_CAP_S * TPS), greedy=True)
        return r["pct"] if r["ok"] else -1.0

    def load(self, lid: int):
        s = self.game.load(lid)
        if s is not None and s.level is not None:
            self.fs = s.level.frame_skip
        return s

    # ---- a visit ---------------------------------------------------------------------------
    def visit(self) -> None:
        a = self.a
        lvl = self.pool.pick()
        st = self.pool.stats(lvl["key"])
        try:
            with np.load(lvl["path"]) as d:
                demo, dfs = d["actions"].astype(np.uint8), int(d["frame_skip"])
        except Exception as e:
            say(f"{lvl['key']}: demo unreadable ({e}): skipped")
            st["broken"] = True
            return
        t_load = time.time()
        if self.load(lvl["id"]) is None:
            say(f"{lvl['key']}: GD couldn't open it: skipped")
            st["broken"] = True
            return
        if dfs != self.fs:
            say(f"{lvl['key']}: demo frame skip {dfs} != GD {self.fs}: skipped")
            st["broken"] = True
            return
        load_s = time.time() - t_load
        self.refresh()
        first = self.greedy_pct()
        st["visits"] += 1
        st["first_looks"] = (st.get("first_looks", []) + [round(first, 2)])[-20:]
        dps = TPS / self.fs
        cap_dec = int(a.segment_s * dps)
        L = len(demo)
        t0 = time.time()
        n_att = surv = prefix_fail = restores = 0
        game_s = 0.0
        have_snaps = False
        while time.time() - t0 < a.visit_minutes * 60:
            self.refresh()
            restore = None
            k, snap = 0, 0
            after_death = self.game.cur is not None and self.game.cur.terminal  # GD restores only then
            if have_snaps and after_death and self.rng.random() < a.restore_share:
                restore = int(self.rng.integers(0, 1 << 16))
            elif self.rng.random() >= a.zero_share and L > 2:
                k = int(self.rng.integers(1, max(2, L - 1)))
                snap = (16 << 16) | min(k, 0xFFFF)
                have_snaps = True
            r = self.attempt(demo, k, restore, snap, cap_dec, greedy=False)
            n_att += 1
            if not r["ok"]:
                continue
            if r["prefix_died"]:
                prefix_fail += 1
                if prefix_fail >= 3 and prefix_fail > n_att // 2:
                    say(f"{lvl['key']}: its exact run doesn't replay here (died at {r['pct']:.1f}%): level dropped")
                    st["broken"] = True
                    break
                continue
            restores += int(restore is not None and r["start"] > 0)
            if "actions" in r:
                self.add(r)
                game_s += len(r["actions"]) / dps
            surv += int(r["truncated"] or r["won"])
        st["attempts"] = st.get("attempts", 0) + n_att
        mins = (time.time() - t0) / 60
        say(f"{lvl['key']}: first look {first:.1f}% (load {load_s:.0f} s) | {n_att} segments in {mins:.1f} min "
            f"({restores} restored), survived {surv}/{max(1, n_att - prefix_fail)}, {game_s:.0f} s of play")
        append_csv(self.out / "visits.csv",
                   ["time", "update", "level", "id", "visit", "first_look", "segments", "survived", "restored",
                    "prefix_fail", "play_s", "minutes", "load_s"],
                   [time.strftime("%F %T"), self.learner.meta["updates"], lvl["key"], lvl["id"], st["visits"],
                    f"{first:.2f}", n_att, surv, restores, prefix_fail, f"{game_s:.0f}", f"{mins:.2f}",
                    f"{load_s:.1f}"])

    # ---- held-out exam ---------------------------------------------------------------------
    def exam(self, levels: list[dict]) -> None:
        self.refresh()
        u = self.learner.meta["updates"]
        say(f"exam: {len(levels)} held-out levels, greedy from 0% (update {u})")
        pcts = []
        for lv in levels:
            if self.load(int(lv["id"])) is None:
                say(f"exam {lv.get('name', lv['id'])}: unavailable")
                continue
            pct = self.greedy_pct()
            if pct < 0:
                continue
            pcts.append(pct)
            append_csv(self.out / "exams.csv", ["time", "update", "decisions", "id", "name", "tier", "pct"],
                       [time.strftime("%F %T"), u, self.learner.meta["decisions"], lv["id"],
                        lv.get("name", ""), lv.get("tier", ""), f"{pct:.2f}"])
        if pcts:
            say(f"EXAM update {u}: mean {np.mean(pcts):.2f}%, median {np.median(pcts):.2f}%, "
                f"best {max(pcts):.1f}% over {len(pcts)} levels")
        self.state["last_exam"] = time.time()


# ---------------------------------------------------------------------------------------------
def start_gd(port: int) -> None:
    from .curve import kill_gd
    kill_gd(port)
    say(f"starting GD on port {port}")
    subprocess.run(["bash", str(ROOT / "tools" / "autopilot.sh"), "--gd-only", "--run", "rl", "--port", str(port),
                    "--level", "1"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def gd_rss(port: int) -> int:
    """Resident bytes of our GD on `port` (0 if none)."""
    tag = f"gdzero-port={port}".encode()
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            cmd = (p / "cmdline").read_bytes()
            if b"GeometryDash.exe" in cmd and tag in cmd:
                for line in open(p / "status"):
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            continue
    return 0


def status(out: Path) -> None:
    try:
        st = json.loads((out / "state.json").read_text())
    except (OSError, ValueError):
        print(f"no RL run in {out}")
        return
    lv = st.get("levels", {})
    print(f"RL run {out}: {st.get('updates', 0)} updates, {st.get('decisions', 0):,} decisions trained, "
          f"{sum(v.get('visits', 0) for v in lv.values())} visits to {sum(1 for v in lv.values() if v.get('visits'))} "
          f"levels ({sum(1 for v in lv.values() if v.get('broken'))} dropped), since {st.get('started', '?')}")
    ex = out / "exams.csv"
    if ex.exists():
        rows = list(csv.DictReader(open(ex)))
        by: dict[str, list[float]] = {}
        for r in rows:
            by.setdefault(r["update"], []).append(float(r["pct"]))
        for u, p in by.items():
            print(f"  exam at update {u}: mean {np.mean(p):.2f}%, median {np.median(p):.2f}%, best {max(p):.1f}% ({len(p)} levels)")
    vis = out / "visits.csv"
    if vis.exists():
        rows = list(csv.DictReader(open(vis)))[-8:]
        for r in rows:
            print(f"  {r['time']} {r['level']}: first look {float(r['first_look']):.1f}%, "
                  f"survived {r['survived']}/{r['segments']}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="gdzero rl", description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=str(RUNS / "rl"))
    ap.add_argument("--port", type=int, default=27997)
    ap.add_argument("--gd", action="store_true", help="start (and at the end stop) a GD on --port")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--gd-max-gb", type=float, default=3.0, help="restart our GD between visits above this")
    ap.add_argument("--start-model", default=str(RUNS / "generalist" / "generalist.pt"))
    ap.add_argument("--demos-dir", default="", help="pool = the .npz in this folder (tests); default: every training level")
    ap.add_argument("--exam-levels", default=str(sightread.HELDOUT))
    ap.add_argument("--exam-every", type=float, default=120.0, help="minutes between held-out exams (0 = never)")
    ap.add_argument("--no-first-exam", action="store_true")
    ap.add_argument("--visit-minutes", type=float, default=6.0)
    ap.add_argument("--segment-s", type=float, default=4.0)
    ap.add_argument("--zero-share", type=float, default=0.15, help="segments that start at 0%%")
    ap.add_argument("--restore-share", type=float, default=0.85, help="segments that restart from a saved state")
    ap.add_argument("--alive-reward", type=float, default=0.02)
    ap.add_argument("--win-reward", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--rollout", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--clip-value", type=float, default=0.5)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.003)
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--bc-weight", type=float, default=0.5)
    ap.add_argument("--bc-batch", type=int, default=256)
    ap.add_argument("--value-warmup", type=int, default=3, help="first updates train only the value head")
    ap.add_argument("--duty", type=float, default=0.5, help="learner GPU duty cycle")
    ap.add_argument("--gpu-hot", type=float, default=92.0)
    ap.add_argument("--gpu-ok", type=float, default=85.0)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--snapshot-every", type=int, default=50)
    ap.add_argument("--cpu", action="store_true", help="learner on the CPU (tests)")
    a = ap.parse_args(argv)
    out = Path(a.dir)
    if a.status:
        status(out)
        return
    out.mkdir(parents=True, exist_ok=True)
    import faulthandler, signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)  # kill -USR1 <pid>: every thread's stack to the log

    def _term(*_):  # job.sh stop: run the finally block (save, close our GD)
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, _term)
    torch.set_num_threads(2)
    state_path = out / "state.json"
    try:
        state = json.loads(state_path.read_text())
    except (OSError, ValueError):
        state = dict(started=time.strftime("%F %T"), updates=0, decisions=0)

    src = out / "latest.pt" if (out / "latest.pt").exists() else Path(a.start_model)
    data = torch.load(src, map_location="cpu", weights_only=False)
    config = dict(data["config"])
    if config.get("history"):
        raise SystemExit("models with frame history can't act yet")
    rl_meta = dict(data.get("rl", {})) if src.name == "latest.pt" else {}
    meta = dict(updates=int(rl_meta.get("updates", state.get("updates", 0))),
                decisions=int(rl_meta.get("decisions", state.get("decisions", 0))),
                bc_steps=int(data.get("steps", 0)), levels=list(data.get("levels", [])),
                start_model=rl_meta.get("start_model", str(src)))
    say(f"model {src} (update {meta['updates']}, cloned {meta['bc_steps']:,} steps)")

    if a.demos_dir:
        demos = {Path(f).stem: Path(f) for f in sorted(Path(a.demos_dir).glob("*.npz"))}
        bc = sightread.DemoSet(demos, torch.device("cpu")) if demos else None
    else:
        demos = sightread.training_demos(RUNS)
        bc = sightread.DemoSet(demos, torch.device("cpu"), mmap_dir=sightread.demo_cache_dir(RUNS))
    if bc is not None and len(bc) == 0:
        bc = None
    rng = np.random.default_rng()
    pool = Pool(demos, state, rng)
    if not pool.levels:
        raise SystemExit("no training levels with an exact run")
    say(f"{len(pool.levels)} training levels, cloning anchor on {len(bc) if bc else 0}")
    exam_levels = json.loads(Path(a.exam_levels).read_text())["levels"] if a.exam_every > 0 else []

    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    learner = Learner(a, config, data["model"], data.get("opt") if src.name == "latest.pt" else None,
                      bc, device, out, meta)
    actor = Actor(config, torch.device("cpu"), trace=True)
    cpu_net = build_model(dict(config))
    cpu_net.load_state_dict(data["model"])
    actor.load_from(cpu_net)

    if a.gd:
        start_gd(a.port)
    server = GameServer(port=a.port)
    w = None
    try:
        while True:
            server.wait_for_game()
            server._conn.settimeout(180)  # a hung GD (crash dialog) -> Disconnected, not a silent wait forever
            game = Game(server)
            if w is None:
                w = Worker(a, game, actor, learner, pool, state, out)
            w.game = game
            try:
                if exam_levels and not a.no_first_exam and "last_exam" not in state:
                    w.exam(exam_levels)
                while True:
                    if exam_levels and time.time() - state.get("last_exam", 0) > a.exam_every * 60:
                        w.exam(exam_levels)
                    w.visit()
                    state["updates"], state["decisions"] = meta["updates"], meta["decisions"]
                    write_json(state_path, state)
                    rss = gd_rss(a.port)
                    if a.gd and rss > a.gd_max_gb * 2 ** 30:  # GD leaks ~0.5-1 GB/h: restart it between visits
                        say(f"GD uses {rss / 2 ** 30:.1f} GB: restarting it")
                        raise Disconnected("recycle")
            except Disconnected as e:
                say(f"GD disconnected ({e}); {'restarting it' if a.gd else 'waiting for it to come back'}")
                if server._conn is not None:
                    server._conn.close()
                    server._conn = None
                if a.gd:
                    start_gd(a.port)
    finally:
        state["updates"], state["decisions"] = meta["updates"], meta["decisions"]
        write_json(state_path, state)
        if meta["updates"] > 0:
            try:
                learner.save("latest.pt")
            except Exception as e:
                say(f"final save failed: {e}")
        server.close()
        if a.gd:
            from .curve import kill_gd
            kill_gd(a.port)


if __name__ == "__main__":
    main()
