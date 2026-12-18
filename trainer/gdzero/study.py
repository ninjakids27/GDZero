"""The generalisation study: trains sight-readers and measures them on levels they never saw,
unattended, for days, with progress and an ETA you can check at any time.

    python -m gdzero study                 run (or resume) the plan; Ctrl+C / kill stops it, jobs
                                           resume where they were next time
    python -m gdzero study --status        progress, ETA and results so far (also in `gdzero progress`)
    python -m gdzero study --report        the evidence: Markdown tables + paired statistics
                                           (also written to runs/study/report.md)

What it measures. Every model plays the 20 held-out levels (levels/heldout.json, never trained on)
with assist.py: interventions per minute over each level's first 60 s (how often it must be
helped), levels sight-read with 0 interventions, and the first-look % (exam.py's number). Plan
"gen1" asks three questions, all on one frozen set of training levels (runs/study/levels.json):

  E0    the current generalist (trained on Windows), as a baseline
  scale transformer trained on 8 / 16 / 32 / all levels: does more data help on unseen levels?
  arch  the same budget for transformer, +fourier, +film, +fourier+film, raster, mlp (+ a second
        transformer seed, for the noise)
  dagger the transformer collects assisted runs on its training levels (its own states, fixed by
        GD-verified search: assist.py --collect), is retrained on them, collects again, ...:
        does training on its own mistakes (DAgger) make it sight-read better?

Resources: one GPU training job at a time; --gds GD instances for evaluations and collection
(launched with tools/autopilot.sh --gd-only, restarted if they die or hang); optionally harvest
trainers (more training levels for the next study). Everything lands in runs/: models in
runs/study-<job>/generalist.pt, results in runs/assist/study-<job>.csv/.jsonl, job logs in
runs/study/logs/, state in runs/study/state.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .progress import bar, hm

TRAINER = Path(__file__).resolve().parents[1]
ROOT = TRAINER.parent
AUTOPILOT = ROOT / "tools" / "autopilot.sh"
HELDOUT = TRAINER / "levels" / "heldout.json"
STEPS = 20000
EVAL_SECONDS = 60
STALE_MIN = 25.0     # a GD job whose status file hasn't moved for this long is hung: restart it
MAX_TRIES = 3
# Search budget per intervention, in full replays (assist --fix-attempts). Dec 13: 95% of 291 fixes
# needed <= 106 attempts, but spots no fix was found for ("stuck") cost 10-20 min each at 400.
FIX_BUDGET = 150


# ---- the plan ------------------------------------------------------------------------------

def plan_gen1() -> list[dict]:
    """Jobs in priority order (the scheduler starts the first ready job a resource is free for)."""
    jobs: list[dict] = []

    def train(name, arch="", levels_n=0, seed=0, corrections=(), prio=0):
        jobs.append(dict(name=name, kind="train", arch=arch, levels_n=levels_n, seed=seed,
                         corrections=list(corrections), needs=[f"collect-{c}-{k}" for c in corrections for k in (0, 1)],
                         prio=prio))

    def evaluate(model, prio, baseline=False):
        jobs.append(dict(name=f"eval-{model}", kind="eval", model=model, baseline=baseline,
                         needs=[] if baseline else [model], prio=prio))

    def collect(c, model, prio):
        for k in (0, 1):
            jobs.append(dict(name=f"collect-{c}-{k}", kind="collect", model=model, corr=c, shard=f"{k}/2",
                             needs=[model], prio=prio))

    evaluate("E0", prio=100, baseline=True)
    train("T-all", prio=99)
    evaluate("T-all", prio=98)
    collect("c1", "T-all", prio=60)
    train("T-c1", corrections=["c1"], prio=95)
    evaluate("T-c1", prio=94)
    collect("c2", "T-c1", prio=55)
    train("T-c2", corrections=["c1", "c2"], prio=93)
    evaluate("T-c2", prio=92)
    for n, p in ((8, 90), (16, 89), (32, 88)):
        train(f"T-n{n}", levels_n=n, prio=p)
        evaluate(f"T-n{n}", prio=p - 10)
    for arch, p in (("transformer+fourier", 87), ("transformer+fourier+film", 86), ("transformer+film", 85),
                    ("raster", 84), ("mlp", 83)):
        name = "A-" + arch.replace("transformer+", "T+").replace("+", "-")
        train(name, arch=arch, prio=p)
        evaluate(name, prio=p - 10)
    train("T-all-s1", seed=1, prio=82)
    evaluate("T-all-s1", prio=72)
    # Trimmed Dec 13 (user: less time on the study, more on harvesting): the baseline, the data-scaling jobs and
    # the first correction round stay; the second round, the architectures and the seed replicate are dropped.
    dropped = {"collect-c2-0", "collect-c2-1", "T-c2", "eval-T-c2", "T-all-s1", "eval-T-all-s1"}
    return [j for j in jobs if j["name"] not in dropped and not j["name"].startswith(("A-", "eval-A-"))]


PLANS = {"gen1": plan_gen1}


# ---- helpers --------------------------------------------------------------------------------

def say(msg: str) -> None:
    print(f"[study] {time.strftime('%m-%d %H:%M:%S')} {msg}", flush=True)


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    if path.suffix == ".md":  # LaTeX version too (the user reads .tex, Dec 16)
        try:
            from .texreport import write_tex
            write_tex(text, path)
        except Exception as e:
            print(f"[report] .tex not written: {e}", flush=True)


def model_file(runs: Path, model: str) -> Path:
    return runs / "generalist" / "generalist.pt" if model == "E0" else runs / f"study-{model}" / "generalist.pt"


def level_meta() -> dict[int, dict]:
    """id -> {name, tier} from the rated-level list (main levels: tier 'main')."""
    out: dict[int, dict] = {}
    try:
        data = json.loads((TRAINER / "levels" / "rated.json").read_text(encoding="utf-8"))
        levels = data.get("levels", [])
        if isinstance(levels, dict):
            levels = [lv for tier in levels.values() for lv in tier]
        for lv in levels:
            out[int(lv["id"])] = dict(name=lv.get("name", ""), tier=lv.get("tier", ""))
    except (OSError, ValueError):
        pass
    return out


def freeze_levels(runs: Path, folder: Path) -> list[str]:
    """The study's training levels: every level with an exact run now (held-out ones excluded)."""
    from .sightread import level_id_of, training_demos
    keys = sorted(training_demos(runs))
    write_atomic(folder / "levels.json", json.dumps(keys, indent=1))
    meta = level_meta()
    levels = []
    for k in keys:
        lid = level_id_of(k)
        name = k.rsplit("_", 1)[0].replace("_", " ")
        tier = "main" if lid is not None and lid <= 22 else meta.get(lid, {}).get("tier", "")
        levels.append(dict(id=lid, name=meta.get(lid, {}).get("name") or name, tier=tier))
    write_atomic(folder / "train_levels.json", json.dumps({"levels": levels}, indent=1))
    return keys


def job_command(job: dict, runs: Path, folder: Path, port: int | None, py: str) -> list[str]:
    k = job["kind"]
    if k == "train":
        cmd = [py, "-u", "-m", "gdzero", "sightread", "--runs-dir", str(runs), "--out", f"study-{job['name']}",
               "--steps", str(STEPS), "--fresh", "--level-list", str(folder / "levels.json"),
               "--seed", str(job["seed"]), "--duty", "1.0"]
        if job["arch"]:
            cmd += ["--arch", job["arch"]]
        if job["levels_n"]:
            cmd += ["--levels-n", str(job["levels_n"])]
        if job["corrections"]:
            cmd += ["--corrections", "--corrections-runs", ",".join(f"study-{c}" for c in job["corrections"])]
        return cmd
    cmd = [py, "-u", "-m", "gdzero", "assist", "--runs-dir", str(runs), "--model", str(model_file(runs, job["model"])),
           "--port", str(port), "--tag", f"study-{job['name']}", "--resume"]
    if k == "eval":
        return cmd + ["--max-seconds", str(EVAL_SECONDS), "--fix-attempts", str(FIX_BUDGET), "--level-minutes", "8",
                      "--levels", str(HELDOUT)]
    return cmd + ["--collect", f"study-{job['corr']}", "--levels", str(folder / "train_levels.json"),
                  "--shard", job["shard"], "--fix-attempts", str(FIX_BUDGET), "--level-minutes", "10"]


def n_levels(job: dict, folder: Path) -> int:
    if job["kind"] == "eval":
        return len(json.loads(HELDOUT.read_text())["levels"])
    try:
        total = len(json.loads((folder / "train_levels.json").read_text())["levels"])
    except (OSError, ValueError):
        total = 60
    return (total + 1) // 2


def csv_rows(runs: Path, tag: str) -> list[dict]:
    path = runs / "assist" / f"{tag}.csv"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def proc_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # a zombie (exited, not reaped) isn't alive
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:
        return False


FAKE: dict[int, subprocess.Popen] = {}  # --fake (tests): fake games instead of GD, by port


def gd_pids(port: int) -> list[int]:
    """The GD processes (Wine side) started for this port."""
    if port in FAKE:
        return [FAKE[port].pid] if FAKE[port].poll() is None else []
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if "GeometryDash.exe" in cmd and f"gdzero-port={port}" in cmd and "proton" not in cmd and "srt-" not in cmd:
            out.append(int(d.name))
        elif "gdzero fake" in cmd and f"--port {port} " in cmd + " ":  # tests (--fake)
            out.append(int(d.name))
    return out


# ---- estimates and ETA ---------------------------------------------------------------------

DEFAULT_RATE = {"transformer": 7.6, "mlp": 30.0, "raster": 8.0}  # training steps/s on the RX 6700S


class Estimates:
    def __init__(self, state: dict):
        self.state = state

    def train_rate(self, arch: str) -> float:
        rates = [s["rate"] for s in self.state["jobs"].values() if s.get("rate") and s.get("arch_key") == arch]
        if rates:
            return float(np.median(rates))
        base = arch.split("+")[0] if arch else "transformer"
        return DEFAULT_RATE.get(base, 5.8) * (0.8 if "+" in arch else 1.0)

    def minutes_per_level(self, kind: str) -> float:
        vals = self.state.get("per_level", {}).get(kind, [])
        if vals:
            return float(np.mean(vals[-40:]))
        return 3.0 if kind == "eval" else 8.0

    def job_minutes(self, job: dict, folder: Path) -> float:
        if job["kind"] == "train":
            return STEPS / self.train_rate(job["arch"] or "transformer") / 60 + 1.0
        return n_levels(job, folder) * self.minutes_per_level(job["kind"]) + 1.0


def simulate(jobs: list[dict], state: dict, est: Estimates, folder: Path, gds: int, now: float,
             remaining: dict[str, float]) -> float:
    """Finish time of the whole plan by list scheduling with the current estimates."""
    status = {j["name"]: state["jobs"].get(j["name"], {}).get("status", "pending") for j in jobs}
    finish: dict[str, float] = {n: now for n, s in status.items() if s in ("done", "failed")}
    free = {"gpu": [now], "gd": [now] * max(1, gds)}
    for j in jobs:  # running jobs hold their resource until their estimated end
        if status[j["name"]] == "running":
            res = "gpu" if j["kind"] == "train" else "gd"
            end = now + remaining.get(j["name"], est.job_minutes(j, folder)) * 60
            finish[j["name"]] = end
            free[res].sort()
            free[res][0] = end
    pending = [j for j in jobs if status[j["name"]] == "pending"]
    while pending:
        ready = [j for j in pending if all(d in finish for d in j["needs"])]
        if not ready:
            break  # a dependency failed for good
        j = max(ready, key=lambda x: x["prio"])
        res = "gpu" if j["kind"] == "train" else "gd"
        free[res].sort()
        start = max(free[res][0], max([finish[d] for d in j["needs"]], default=now))
        end = start + est.job_minutes(j, folder) * 60
        free[res][0] = end
        finish[j["name"]] = end
        pending.remove(j)
    return max(finish.values(), default=now)


IDLE_GD_MIN = 3.0


class Adopted:
    """A job process started by an earlier study process, watched by pid (Popen's poll/wait/pid)."""

    def __init__(self, pid: int):
        self.pid = pid
        self.returncode = None

    def poll(self) -> int | None:
        if proc_alive(self.pid):
            return None
        self.returncode = 0  # unknown: finished() still checks the job's output
        return 0

    def wait(self) -> int:
        while proc_alive(self.pid):
            time.sleep(0.5)
        return 0


# ---- the runner ----------------------------------------------------------------------------

class Study:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.runs = Path(a.runs_dir).resolve()
        self.folder = self.runs / "study"
        self.logs = self.folder / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.state_path = self.folder / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        self.state.setdefault("plan", a.plan)
        self.state.setdefault("jobs", {})
        self.state.setdefault("per_level", {})
        self.state.setdefault("gd_restarts", 0)
        self.state["gds"] = a.gds  # for the ETA in other processes (progress, --status)
        self.jobs = PLANS[self.state["plan"]]()
        self.by_name = {j["name"]: j for j in self.jobs}
        self.procs: dict[str, subprocess.Popen] = {}
        self.ports = [a.base_port + i for i in range(a.gds)]
        self.port_job: dict[int, str | None] = {p: None for p in self.ports}
        self.gd_started: dict[int, float] = {}
        self.harvest: dict[int, subprocess.Popen] = {}
        self.idle_since: dict[int, float] = {}
        self.stop = False

    def save(self) -> None:
        write_atomic(self.state_path, json.dumps(self.state, indent=1))

    # GD instances ---------------------------------------------------------------------
    def ensure_gd(self, port: int, name: str, level: int = 1) -> bool:
        """True when a GD for this port runs and had time to load."""
        if gd_pids(port):
            return time.time() - self.gd_started.get(port, 0) > 45
        if self.a.fake:
            FAKE[port] = subprocess.Popen([self.a.python, "-m", "gdzero", "fake", "--port", str(port), "--frame-skip", "4",
                                           "--length", str(self.a.fake), "--first-seed", "300", "--levels", "6"],
                                          cwd=TRAINER, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.gd_started[port] = time.time() - 40
            return False
        say(f"starting GD on port {port}")
        subprocess.run(["bash", str(AUTOPILOT), "--gd-only", "--run", name, "--port", str(port),
                        "--level", str(level)], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.gd_started[port] = time.time()
        return False

    def kill_gd(self, port: int, restart: bool = True) -> None:
        if port in FAKE:
            FAKE.pop(port).kill()
            return
        for pid in gd_pids(port):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        self.state["gd_restarts"] += restart
        self.gd_started[port] = 0

    # jobs -------------------------------------------------------------------------------
    def start(self, job: dict, port: int | None) -> None:
        cmd = job_command(job, self.runs, self.folder, port, self.a.python)
        st = self.state["jobs"].setdefault(job["name"], {})
        st.update(status="running", started=time.time(), port=port, tries=st.get("tries", 0) + 1,
                  arch_key=(job.get("arch") or "transformer") if job["kind"] == "train" else None)
        log = open(self.logs / f"{job['name']}.log", "a")
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} try {st['tries']}: {' '.join(cmd[3:])}\n")
        log.flush()
        p = subprocess.Popen(cmd, cwd=TRAINER, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True, preexec_fn=lambda: os.nice(10))
        log.close()
        st["pid"] = p.pid
        self.procs[job["name"]] = p
        if port is not None:
            self.port_job[port] = job["name"]
        say(f"started {job['name']} (pid {p.pid}{f', GD port {port}' if port else ''})")
        self.save()

    def finished(self, job: dict, code: int) -> None:
        st = self.state["jobs"][job["name"]]
        ok = code == 0 and self.output_ok(job)
        if ok:
            st.update(status="done", ended=time.time())
            if job["kind"] == "train":
                st["rate"] = self.train_rate_from_log(job)
            else:
                rows = csv_rows(self.runs, f"study-{job['name']}")
                walls = [float(r["wall_s"]) / 60 for r in rows if r.get("wall_s") not in ("", None)]
                self.state["per_level"].setdefault(job["kind"], []).extend(walls)
            say(f"{job['name']} done")
        else:
            st["status"] = "failed" if st.get("tries", 0) >= MAX_TRIES else "pending"
            say(f"{job['name']} exited with {code}{' (gave up)' if st['status'] == 'failed' else ', will retry'}")
            if st.get("port"):
                self.kill_gd(st["port"])  # a GD-side failure is the likeliest cause: fresh GD
        if st.get("port"):
            self.port_job[st["port"]] = None
        self.procs.pop(job["name"], None)
        self.save()

    def output_ok(self, job: dict) -> bool:
        if job["kind"] == "train":
            return model_file(self.runs, job["name"]).exists()
        return len(csv_rows(self.runs, f"study-{job['name']}")) >= n_levels(job, self.folder)

    def train_rate_from_log(self, job: dict) -> float | None:
        try:
            text = (self.logs / f"{job['name']}.log").read_text(errors="replace")
        except OSError:
            return None
        text = text[text.rfind("\n=== "):]
        m = re.findall(r"\| ([\d.]+) steps/s", text)
        return float(m[-1]) if m else None

    def stale(self, job: dict) -> bool:
        if job["kind"] == "train":
            return False
        path = self.runs / "assist" / f"status-study-{job['name']}.json"
        st = self.state["jobs"][job["name"]]
        ref = path.stat().st_mtime if path.exists() else st["started"]
        return time.time() - max(ref, st["started"]) > STALE_MIN * 60

    def ready(self, job: dict) -> bool:
        st = self.state["jobs"].get(job["name"], {})
        if st.get("status", "pending") != "pending":
            return False
        for d in job["needs"]:
            if self.state["jobs"].get(d, {}).get("status") != "done":
                return False
        if job["kind"] != "train" and not model_file(self.runs, job["model"]).exists():
            return False
        return True

    # harvest -----------------------------------------------------------------------------
    def ensure_harvest(self) -> None:
        for k in self.a.harvest_shards:
            port, name = 27960 + k, f"harvest-{k}"
            p = self.harvest.get(k)
            if p is None or p.poll() is not None:
                if p is not None:
                    say(f"harvest-{k} trainer exited ({p.returncode}); restarting")
                log = self.runs / f"{name}.log"
                if log.exists():
                    log.rename(self.runs / f"{name}.{time.strftime('%Y%m%d-%H%M%S')}.log")
                args = ["--harvest", "--clones", "0", "--snapshots", "24", "--gpu-share", "0.1",
                        "--ladder-per-tier", "2", "--ladder-minutes", "15,15,20,25,30,30,30,30,30,30",
                        "--harvest-max-tier", "harder", "--ladder-shard", f"{k}/4"]
                cmd = [self.a.python, "-u", "-m", "gdzero", "train", "--run", name, "--port", str(port),
                       "--no-practice", "--campaign", "ladder", *args]
                with open(log, "w") as out, open(self.runs / f"{name}.err.log", "a") as err:
                    self.harvest[k] = subprocess.Popen(cmd, cwd=TRAINER, stdout=out, stderr=err,
                                                       stdin=subprocess.DEVNULL, start_new_session=True,
                                                       preexec_fn=lambda: os.nice(10))
                say(f"harvest-{k} trainer started (pid {self.harvest[k].pid}, port {port})")
            self.ensure_gd(port, name)

    # main loop -----------------------------------------------------------------------------
    def adopt_leftovers(self) -> None:
        """Jobs marked running by an earlier study process (it was killed or crashed): if they still
        run, keep them and watch them by pid (a code update doesn't cost a training run); otherwise
        they go back to the queue (evaluations and collections resume level by level)."""
        for name, st in self.state["jobs"].items():
            if st.get("status") != "running" or name not in self.by_name:
                continue
            pid = st.get("pid")
            if proc_alive(pid):
                self.procs[name] = Adopted(pid)
                if st.get("port"):
                    self.port_job[st["port"]] = name
                    self.gd_started[st["port"]] = time.time() - 60
                say(f"took over {name} (pid {pid}), still running")
            else:
                st["status"] = "pending"
                st["tries"] = max(0, st.get("tries", 1) - 1)
        self.save()

    def manage_gds(self) -> None:
        """GDs only while a job can use them: open one per waiting GD job, close a GD that has been
        idle for IDLE_GD_MIN (an idle autopilot GD just dies in Stereo Madness over and over)."""
        waiting = sum(1 for j in self.jobs if j["kind"] != "train" and self.ready(j))
        now = time.time()
        for port in self.ports:
            if self.port_job[port] is not None:
                self.idle_since.pop(port, None)
                continue
            if waiting > 0:
                waiting -= 1
                self.idle_since.pop(port, None)
                self.ensure_gd(port, f"study-gd{port}")
            elif gd_pids(port):
                since = self.idle_since.setdefault(port, now)
                if now - since > IDLE_GD_MIN * 60:
                    say(f"closing idle GD on port {port}")
                    self.kill_gd(port, restart=False)
                    self.idle_since.pop(port, None)

    def run(self) -> None:
        if not (self.folder / "levels.json").exists():
            keys = freeze_levels(self.runs, self.folder)
            say(f"froze {len(keys)} training levels -> {self.folder / 'levels.json'}")
        self.adopt_leftovers()
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stop", True))
        signal.signal(signal.SIGINT, lambda *_: setattr(self, "stop", True))
        say(f"plan {self.state['plan']}: {len(self.jobs)} jobs, {len(self.ports)} GD(s) on ports {self.ports}"
            + (f", harvest shards {self.a.harvest_shards}" if self.a.harvest_shards else ""))
        last_status = 0.0
        while not self.stop:
            for name, p in list(self.procs.items()):
                code = p.poll()
                job = self.by_name[name]
                if code is not None:
                    self.finished(job, code)
                elif self.stale(job):
                    say(f"{name}: no progress for {STALE_MIN:g} min (GD hung?): restarting it and its GD")
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except OSError:
                        pass
                    p.wait()
                    self.finished(job, -9)
            if self.a.harvest_shards:
                self.ensure_harvest()
            gpu_busy = any(self.by_name[n]["kind"] == "train" for n in self.procs)
            self.manage_gds()
            for job in sorted(self.jobs, key=lambda j: -j["prio"]):
                if not self.ready(job):
                    continue
                if job["kind"] == "train":
                    if not gpu_busy:
                        self.start(job, None)
                        gpu_busy = True
                else:
                    port = next((p for p in self.ports if self.port_job[p] is None and gd_pids(p)
                                 and time.time() - self.gd_started.get(p, 0) > 45), None)
                    if port is not None:
                        self.start(job, port)
            if time.time() - last_status > 30:
                last_status = time.time()
                write_atomic(self.folder / "status.txt", status_text(self.runs, self.a.gds))
            states = [self.state["jobs"].get(j["name"], {}).get("status", "pending") for j in self.jobs]
            if all(s in ("done", "failed") for s in states):
                say("all jobs finished")
                write_atomic(self.folder / "status.txt", status_text(self.runs, self.a.gds))
                write_atomic(self.folder / "report.md", report(self.runs))
                if not self.a.harvest_shards:
                    break
            time.sleep(5)
        say("stopping: jobs keep their progress (evaluations resume level by level)")
        groups = [p.pid for p in self.procs.values()] + [p.pid for p in self.harvest.values()]
        for f in FAKE.values():
            f.kill()
        for name in list(self.procs):
            self.state["jobs"][name]["status"] = "pending"
            self.state["jobs"][name]["tries"] = max(0, self.state["jobs"][name].get("tries", 1) - 1)
        self.save()
        stop_everything(groups, self.ports + [27960 + k for k in self.a.harvest_shards])
        say("stopped (training jobs, evaluations and the study's GDs)")


def stop_everything(groups: list[int], ports: list[int]) -> None:
    """SIGTERM these process groups, SIGKILL what is left after 20 s, then close the GDs on these ports."""
    for g in groups:
        try:
            os.killpg(g, signal.SIGTERM)
        except OSError:
            pass
    t0 = time.time()
    while time.time() - t0 < 20 and any(proc_alive(g) for g in groups):
        time.sleep(0.5)
    for g in groups:
        try:
            os.killpg(g, signal.SIGKILL)
        except OSError:
            pass
    for port in ports:
        for pid in gd_pids(port):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
    t0 = time.time()
    while time.time() - t0 < 15 and any(gd_pids(p) for p in ports):
        time.sleep(0.5)
    for port in ports:
        for pid in gd_pids(port):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def stop_study(runs: Path, base_port: int, gds: int) -> int:
    """The kill switch: stops a running study (it then stops its jobs and GDs), and cleans up after one
    that died without doing so. Returns 0 when nothing of the study is left running."""
    folder = runs / "study"
    pid_path = folder / "study.pid"
    pid = int(pid_path.read_text().strip()) if pid_path.exists() and pid_path.read_text().strip().isdigit() else 0
    if proc_alive(pid):
        print(f"stopping the study (pid {pid}); it stops its jobs and GDs...", flush=True)
        os.kill(pid, signal.SIGTERM)
        t0 = time.time()
        while time.time() - t0 < 90 and proc_alive(pid):
            time.sleep(0.5)
        if proc_alive(pid):
            print("the study didn't stop within 90 s: killing it", flush=True)
            os.kill(pid, signal.SIGKILL)
    else:
        print("no study process running; cleaning up leftovers", flush=True)
    # leftovers: jobs recorded as running, GDs on the study ports
    groups = []
    try:
        state = json.loads((folder / "state.json").read_text())
        for st in state.get("jobs", {}).values():
            if st.get("status") == "running" and proc_alive(st.get("pid")):
                groups.append(st["pid"])
                st["status"] = "pending"
        if groups:
            write_atomic(folder / "state.json", json.dumps(state, indent=1))
    except (OSError, ValueError):
        pass
    stop_everything(groups, [base_port + i for i in range(gds)])
    left = [g for g in groups if proc_alive(g)] + [p for i in range(gds) for p in gd_pids(base_port + i)]
    print("stopped: nothing of the study is running." if not left else f"still running: {left}", flush=True)
    return 0 if not left else 1


# ---- status and report -------------------------------------------------------------------------

def job_progress(job: dict, st: dict, runs: Path, folder: Path, est: Estimates) -> tuple[float, str, float]:
    """(fraction done, one-line detail, minutes left) for a running job."""
    if job["kind"] == "train":
        try:
            text = (folder / "logs" / f"{job['name']}.log").read_text(errors="replace")
            text = text[text.rfind("\n=== "):][-4000:]  # this try only (earlier tries are above it)
        except OSError:
            text = ""
        m = re.findall(r"step (\d+)/(\d+): loss ([\d.]+) \| ([\d.]+) steps/s, done in ~([\d.]+) min", text)
        if m:
            i, n, loss, rate, left = m[-1]
            return int(i) / int(n), f"step {i}/{n}, loss {loss}, {rate} steps/s", float(left)
        mins = (time.time() - st.get("started", time.time())) / 60
        total = est.job_minutes(job, folder)
        return min(0.99, mins / total), "loading the demos", max(0.0, total - mins)
    total = n_levels(job, folder)
    done = len(csv_rows(runs, f"study-{job['name']}"))
    detail = f"level {done + 1}/{total}"
    path = runs / "assist" / f"status-study-{job['name']}.json"
    try:
        s = json.loads(path.read_text())
        detail = (f"level {done + 1}/{total} {s['name'][:18]}: {s['covered_s']:.0f}s covered, "
                  f"{s['fixes']} fixes, {s['level_minutes']:.0f} min")
    except (OSError, ValueError, KeyError):
        pass
    left = (total - done) * est.minutes_per_level(job["kind"])
    return done / max(1, total), detail, left


def summarize(rows: list[dict]) -> dict | None:
    rows = [r for r in rows if r.get("per_min") not in ("", None)]
    if not rows:
        return None
    pm = np.array([float(r["per_min"]) for r in rows])
    return dict(n=len(rows), mean=float(pm.mean()), median=float(np.median(pm)),
                zero=sum(int(r["interventions"]) == 0 and (r["won"] == "1" or r["capped"] == "1") for r in rows),
                first=float(np.mean([float(r["first_look_pct"]) for r in rows])),
                covered=float(np.mean([float(r["covered_s"]) for r in rows])),
                stuck=sum(r["stuck"] == "1" for r in rows))


def status_text(runs: Path, gds: int) -> str:
    folder = runs / "study"
    try:
        state = json.loads((folder / "state.json").read_text())
    except (OSError, ValueError):
        return "study: not started (python -m gdzero study)"
    jobs = PLANS[state.get("plan", "gen1")]()
    gds = state.get("gds", gds)
    est = Estimates(state)
    now = time.time()
    counts = {"done": 0, "running": 0, "pending": 0, "failed": 0}
    lines, remaining = [], {}
    for j in jobs:
        st = state["jobs"].get(j["name"], {})
        s = st.get("status", "pending")
        counts[s] = counts.get(s, 0) + 1
        if s == "running":
            frac, detail, left = job_progress(j, st, runs, folder, est)
            remaining[j["name"]] = left
            where = "GPU " if j["kind"] == "train" else f"GD{st.get('port', '')}"
            lines.append(f"  {where:<9} {j['kind']:<7} {j['name']:<22} {bar(frac, 16)} {frac * 100:3.0f}%  "
                         f"{detail}, ~{hm(left)} left")
    end = simulate(jobs, state, est, folder, gds, now, remaining)
    head = (f"GDZero study '{state.get('plan')}': {counts['done']}/{len(jobs)} jobs done, {counts['running']} running"
            f"{', ' + str(counts['failed']) + ' failed' if counts['failed'] else ''} | all done in ~{hm((end - now) / 60)}"
            f" ({time.strftime('%a %H:%M', time.localtime(end))})  [{time.strftime('%H:%M:%S')}]")
    out = [head] + lines
    queue = [j["name"] for j in sorted(jobs, key=lambda x: -x["prio"])
             if state["jobs"].get(j["name"], {}).get("status", "pending") == "pending"]
    if queue:
        out.append(f"  next: {', '.join(queue[:8])}{' ...' if len(queue) > 8 else ''}")
    res = []
    for j in jobs:
        if j["kind"] != "eval":
            continue
        s = summarize(csv_rows(runs, f"study-{j['name']}"))
        if s:
            res.append(f"  {j['model']:<16} {s['n']:>3}/{n_levels(j, folder):<2} {s['mean']:6.1f}  {s['median']:6.1f}  {s['zero']:>5}  "
                       f"{s['first']:9.1f}%  {s['covered']:5.0f}s")
    if res:
        out.append(f"  held-out results (first {EVAL_SECONDS} s of each level; lower int/min = better):")
        out.append(f"  {'model':<16} levels int/min median  0-fix  first-look  covered")
        out += res
    if state.get("gd_restarts"):
        out.append(f"  GD restarts so far: {state['gd_restarts']}")
    return "\n".join(out)


def paired(rows_a: list[dict], rows_b: list[dict], rng: np.random.Generator) -> tuple[int, float, float, float]:
    """Paired per-level difference b - a in interventions/min: (levels, mean, 95% bootstrap CI)."""
    a = {r["id"]: float(r["per_min"]) for r in rows_a if r.get("per_min") not in ("", None)}
    b = {r["id"]: float(r["per_min"]) for r in rows_b if r.get("per_min") not in ("", None)}
    common = sorted(set(a) & set(b))
    if len(common) < 3:
        return len(common), float("nan"), float("nan"), float("nan")
    d = np.array([b[k] - a[k] for k in common])
    boot = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return len(common), float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def report(runs: Path) -> str:
    jobs = PLANS["gen1"]()
    rng = np.random.default_rng(0)
    rows = {j["model"]: csv_rows(runs, f"study-{j['name']}") for j in jobs if j["kind"] == "eval"}
    out = ["# GDZero generalisation study (plan gen1)", "",
           f"Held-out levels: `levels/heldout.json` (20 rated levels, 2 per tier, never trained on). Each model "
           f"plays each level's first {EVAL_SECONDS} s greedily; at every death GD-verified search finds the smallest "
           "input fix and the model plays on (`assist.py`). **int/min** = interventions per minute of level "
           "(lower = better; 0 = sight-read), **0-fix** = levels sight-read without help.", "",
           "| model | levels | int/min mean | median | 0-fix | first look % | covered s | stuck |",
           "|---|---|---|---|---|---|---|---|"]
    for m, r in rows.items():
        s = summarize(r)
        if s:
            out.append(f"| {m} | {s['n']} | {s['mean']:.1f} | {s['median']:.1f} | {s['zero']} | {s['first']:.1f} | "
                       f"{s['covered']:.0f} | {s['stuck']} |")
    out += ["", "## Paired comparisons (same levels; difference in int/min, negative = better than the reference)", "",
            "| question | reference | model | levels | mean diff | 95% CI |", "|---|---|---|---|---|---|"]
    pairs = [("more levels", "T-n8", "T-n16"), ("more levels", "T-n16", "T-n32"), ("more levels", "T-n32", "T-all"),
             ("more levels", "T-n8", "T-all"), ("DAgger round 1", "T-all", "T-c1"), ("DAgger round 2", "T-c1", "T-c2"),
             ("DAgger total", "T-all", "T-c2"), ("seed noise", "T-all", "T-all-s1"), ("vs Windows generalist", "E0", "T-all")]
    for arch in ("A-T-fourier", "A-T-fourier-film", "A-T-film", "A-raster", "A-mlp"):
        pairs.append(("architecture", "T-all", arch))
    for q, ref, m in pairs:
        if rows.get(ref) and rows.get(m):
            n, mean, lo, hi = paired(rows[ref], rows[m], rng)
            if n >= 3:
                sig = " **" if hi < 0 or lo > 0 else ""
                out.append(f"| {q} | {ref} | {m} | {n} | {mean:+.2f}{sig} | [{lo:+.2f}, {hi:+.2f}] |")
    out += ["", "`**` = the 95% bootstrap interval excludes 0. Per-level rows: `runs/assist/study-eval-*.csv`; every "
            "intervention: the matching `.jsonl`."]
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gdzero study", description=__doc__.split("\n")[0])
    p.add_argument("--runs-dir", default=str(TRAINER / "runs"))
    p.add_argument("--plan", default="gen1", choices=sorted(PLANS))
    p.add_argument("--gds", type=int, default=4, help="GD instances for evaluations and collection")
    p.add_argument("--base-port", type=int, default=27980)
    p.add_argument("--harvest", default="", help="harvest shards to keep running next to the study, e.g. 1 or 1,2 "
                   "(trainer + GD each: more training levels for the next study)")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--status", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--stop", action="store_true", help="kill switch: stop the study, its jobs and its GDs")
    p.add_argument("--steps", type=int, default=20000, help="training steps per model (tests: fewer)")
    p.add_argument("--heldout", default=str(TRAINER / "levels" / "heldout.json"), help="held-out level list (tests: fake levels)")
    p.add_argument("--fake", type=int, default=0, help="tests: fake games of this length instead of GD")
    a = p.parse_args(argv)
    STEPS_HELDOUT = (a.steps, Path(a.heldout))
    globals()["STEPS"], globals()["HELDOUT"] = STEPS_HELDOUT
    a.harvest_shards = [int(x) for x in a.harvest.split(",") if x.strip()]
    runs = Path(a.runs_dir).resolve()
    if a.status:
        print(status_text(runs, a.gds))
        return
    if a.stop:
        raise SystemExit(stop_study(runs, a.base_port, a.gds))
    if a.report:
        text = report(runs)
        (runs / "study").mkdir(parents=True, exist_ok=True)
        write_atomic(runs / "study" / "report.md", text)
        print(text)
        return
    lock = open(runs / "study" / "study.lock", "w") if (runs / "study").exists() else None
    if lock is None:
        (runs / "study").mkdir(parents=True, exist_ok=True)
        lock = open(runs / "study" / "study.lock", "w")
    import fcntl
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("a study is already running (runs/study/study.lock)")
    write_atomic(runs / "study" / "study.pid", str(os.getpid()))
    try:
        Study(a).run()
    finally:
        try:
            (runs / "study" / "study.pid").unlink()
        except OSError:
            pass


if __name__ == "__main__":
    main(sys.argv[1:])
