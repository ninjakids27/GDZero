"""Memory watchdog for unattended runs (Linux).

    python -m gdzero memwatch            loop (run it as a job: tools/linux/job.sh start memwatch 200M ...)
    python -m gdzero memwatch --report   peak / growth per unit from the log

Every --every seconds it appends to runs/memwatch.csv: free memory, gdzero.slice, every gdzero-* unit and
the five biggest processes. A leak shows up as a unit whose memory keeps rising (--report prints the growth
per hour). If the machine's available memory falls under --min-gb it stops the resumable training units
first (gdzero-train-*: they save checkpoints and resume), so the kernel never has to pick a victim.
Events: runs/memwatch-events.log.

Background (Dec 15 23:02): the OOM killer took the gen273 training (11.7 GB) while the solver harvest,
rescue, catalog and curve ran; systemd then stopped VS Code's whole scope, where all of them lived.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs"
LOG = RUNS / "memwatch.csv"
EVENTS = RUNS / "memwatch-events.log"
CG = Path(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service")


def meminfo() -> dict[str, int]:
    out = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":", 1)
        out[k] = int(v.split()[0]) * 1024
    return out


def anon(d: Path) -> int:
    """Anonymous memory of a cgroup: what a leak grows and what can't be dropped. memory.current also
    counts page cache (the training's memory-mapped demos: ~11 GB that the kernel can drop)."""
    for line in open(d / "memory.stat"):
        if line.startswith("anon "):
            return int(line.split()[1])
    return 0


def units() -> dict[str, int]:
    """gdzero.slice and its units -> anonymous memory bytes (cgroup v2); "<name>+cache" = memory.current."""
    out = {}
    s = CG / "gdzero.slice"
    if not s.exists():
        return out
    for d in [s] + [x for x in s.iterdir() if x.is_dir()]:
        try:
            if (d / "cgroup.procs").read_text().strip() == "" and d != s:
                continue  # a finished unit's leftover cgroup
            out[d.name] = anon(d)
            out[d.name + "+cache"] = int((d / "memory.current").read_text())
        except OSError:
            pass
    return out


def top_procs(n: int = 5) -> list[tuple[int, str, int]]:
    rows = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            rss = 0
            for line in open(p / "status"):
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) * 1024
                    break
            rows.append((int(p.name), (p / "comm").read_text().strip(), rss))
        except OSError:
            continue
    return sorted(rows, key=lambda r: -r[2])[:n]


RECYCLE_UNITS = ("gdzero-harvest.service", "gdzero-rescue.service")  # their owners restart a missing GD


def big_gds(limit: int) -> list[tuple[int, int, str, int]]:
    """Our GDs (GeometryDash.exe with --geode:gdzero-port=N) over `limit` bytes resident, in a unit that
    restarts its GD: (pid, port, unit, rss). Why (Dec 16): a long-running GD of ours grows with the levels it
    loads and the attempts it plays (harvest import GD ~0.45 GB/h, rescue GD ~1.2 GB/h)."""
    import re
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            cmd = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            if "GeometryDash.exe" not in cmd:
                continue
            m = re.search(r"gdzero-port=(\d+)", cmd)
            unit = (p / "cgroup").read_text().strip().rsplit("/", 1)[-1]
            if not m or unit not in RECYCLE_UNITS:
                continue
            rss = 0
            for line in open(p / "status"):
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) * 1024
            if rss > limit:
                out.append((int(p.name), int(m.group(1)), unit, rss))
        except OSError:
            continue
    return out


def temps() -> str:
    """CPU Tctl and the hottest GPU sensor, deg C (hwmon). Dec 16: under full load the laptop sat at CPU 93 C
    (cores held at 2.5 of 4.9 GHz) and dGPU junction 98 C (crit 100): the real throughput ceiling."""
    cpu = gpu = 0.0
    for h in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            name = (h / "name").read_text().strip()
            vals = [int(f.read_text()) / 1000 for f in h.glob("temp*_input")]
        except (OSError, ValueError):
            continue
        if name == "k10temp" and vals:
            cpu = max(cpu, max(vals))
        elif name == "amdgpu" and vals:
            gpu = max(gpu, max(vals))
    return f"cpu={cpu:.0f};gpu={gpu:.0f}"


def temp_vals() -> tuple[float, float]:
    """(CPU Tctl, hottest dGPU/iGPU sensor) in deg C; 0 when unreadable."""
    cpu = gpu = 0.0
    for h in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            name = (h / "name").read_text().strip()
            vals = [int(f.read_text()) / 1000 for f in h.glob("temp*_input")]
        except (OSError, ValueError):
            continue
        if name == "k10temp" and vals:
            cpu = max(cpu, max(vals))
        elif name == "amdgpu" and vals:
            gpu = max(gpu, max(vals))
    return cpu, gpu


SLICE_CPU_MAX = CG / "gdzero.slice" / "cpu.max"
THERMAL = RUNS / "thermal.json"


def pausable(u: dict[str, int]) -> list[str]:
    """Jobs that only compute (no GD on the other end): freezing them is safe; a GD-connected trainer would trip
    GD's 15 s reply limit, so those are never frozen."""
    return sorted(k for k in u if k.endswith(".service") and (k.startswith("gdzero-train-") or k == "gdzero-curve-track.service"))


class Thermal:
    """Heat protection (Dec 16, user: "protect the heat"). Under full load the CPU sat at its 95-96 C limit and the
    dGPU junction at 97-98 C (crit 100). Two levers, no root needed:
      GPU: junction >= --gpu-hot for 30 s -> freeze the pure-training jobs (systemctl freeze; they resume exactly where
           they were), thaw after 60 s <= --gpu-ok.
      (and at once at --gpu-max, 97 C: Dec 16 the junction touched 100 = crit while a training job started up)
      CPU (off by default, see --quota-steps): 2-min mean Tctl >= --cpu-hot -> one more step of CPU quota on
           gdzero.slice; 5-min mean <= --cpu-ok -> one step back. Measured useless on this Ryzen: it holds 95 C at any
           load; only the power limit (platform profile) or the fans change that.
    State in runs/thermal.json, changes in memwatch-events.log; on exit the quota is removed and jobs thawed."""

    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.steps = [int(x) for x in a.quota_steps.split(",") if x]
        self.level = 0
        self.frozen: list[str] = []
        self.hist: list[tuple[float, float, float]] = []  # (time, cpu, gpu)
        self.last_change = 0.0
        self.set_quota(None)

    def set_quota(self, pct: int | None) -> None:
        subprocess.run(["systemctl", "--user", "set-property", "--runtime", "gdzero.slice",
                        f"CPUQuota={pct}%" if pct else "CPUQuota="], stderr=subprocess.DEVNULL)

    def mean(self, key: int, secs: float) -> float:
        now = time.time()
        v = [h[key] for h in self.hist if now - h[0] <= secs]
        return sum(v) / len(v) if v else 0.0

    def run_of(self, key: int, secs: float, pred) -> bool:
        """pred holds on every sample of the last `secs` seconds (and there are samples covering it)."""
        now = time.time()
        v = [h for h in self.hist if now - h[0] <= secs]
        return len(v) >= 2 and now - v[0][0] >= secs * 0.8 and all(pred(h[key]) for h in v)

    def tick(self, u: dict[str, int]) -> None:
        cpu, gpu = temp_vals()
        now = time.time()
        self.hist.append((now, cpu, gpu))
        self.hist = [h for h in self.hist if now - h[0] <= 600]
        a = self.a
        # GPU: freeze / thaw the pure-training jobs
        if not self.frozen and (gpu >= a.gpu_max or self.run_of(2, 30, lambda g: g >= a.gpu_hot)):
            self.frozen = pausable(u)
            if self.frozen:
                why = f">= {a.gpu_max}" if gpu >= a.gpu_max else f">= {a.gpu_hot} for 30 s"
                event(f"HOT GPU {gpu:.0f} C ({why}): freezing {', '.join(self.frozen)}")
                for k in self.frozen:
                    subprocess.run(["systemctl", "--user", "freeze", k], stderr=subprocess.DEVNULL)
        elif self.frozen and self.run_of(2, 60, lambda g: g <= a.gpu_ok):
            event(f"GPU cooled to {gpu:.0f} C: thawing {', '.join(self.frozen)}")
            self.thaw()
        # CPU: quota steps, at most one change per 2 min
        if now - self.last_change >= 120:
            if self.level < len(self.steps) and len(self.hist) >= 6 and self.mean(1, 120) >= a.cpu_hot:
                self.level += 1
                self.set_quota(self.steps[self.level - 1])
                self.last_change = now
                event(f"HOT CPU {self.mean(1, 120):.0f} C (2-min mean >= {a.cpu_hot}): our jobs capped at "
                      f"{self.steps[self.level - 1] / 100:.0f} of 16 threads")
            elif self.level > 0 and self.run_of(1, 300, lambda c: True) and self.mean(1, 300) <= a.cpu_ok:
                self.level -= 1
                self.set_quota(self.steps[self.level - 1] if self.level else None)
                self.last_change = now
                event(f"CPU cooled ({self.mean(1, 300):.0f} C 5-min mean): "
                      + (f"cap raised to {self.steps[self.level - 1] / 100:.0f} threads" if self.level else "cap removed"))
        try:
            tmp = THERMAL.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), cpu=cpu, gpu=gpu,
                                           cpu_cap_threads=self.steps[self.level - 1] / 100 if self.level else None,
                                           frozen=self.frozen)) + "\n")
            os.replace(tmp, THERMAL)
        except OSError:
            pass

    def thaw(self) -> None:
        for k in self.frozen:
            subprocess.run(["systemctl", "--user", "thaw", k], stderr=subprocess.DEVNULL)
        self.frozen = []

    def close(self) -> None:
        self.thaw()
        self.set_quota(None)


def event(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(EVENTS, "a") as f:
        f.write(line + "\n")


def loop(a: argparse.Namespace) -> None:
    thermal = None if a.no_thermal else Thermal(a)
    try:
        _loop(a, thermal)
    finally:
        if thermal is not None:
            thermal.close()


def _loop(a: argparse.Namespace, thermal: "Thermal | None") -> None:
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(0)))  # run finally on systemctl stop
    gb = 1 << 30
    last_stop = 0.0
    next_log = 0.0
    while True:
        if thermal is not None:
            thermal.tick(units())
        if time.time() < next_log:
            time.sleep(10)
            continue
        next_log = time.time() + a.every
        m = meminfo()
        u = units()
        tp = top_procs()
        new = not LOG.exists()
        with open(LOG, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "avail_gb", "units", "top", "temps"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), round(m["MemAvailable"] / gb, 2),
                        ";".join(f"{k}={v / gb:.2f}" for k, v in sorted(u.items())),
                        ";".join(f"{c}:{pid}={r / gb:.2f}" for pid, c, r in tp), temps()])
        if a.gd_max_gb > 0:
            for pid, port, unit, rss in big_gds(int(a.gd_max_gb * gb)):
                event(f"RECYCLE GD port {port} ({unit}): {rss / gb:.1f} GB resident > {a.gd_max_gb} GB; "
                      f"stopping it, its owner starts a fresh one")
                try:
                    os.kill(pid, 15)
                except OSError:
                    pass
        if m["MemAvailable"] < a.min_gb * gb and time.time() - last_stop > 120:
            train = [k for k in u if k.startswith("gdzero-train") and k.endswith(".service")]
            event(f"LOW MEMORY: {m['MemAvailable'] / gb:.1f} GB available; top {tp[:3]}; stopping {train or 'nothing (no training unit)'}")
            for k in train:
                subprocess.run(["systemctl", "--user", "stop", k])
            last_stop = time.time()
        time.sleep(10)


def report() -> None:
    import collections
    series: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    for r in csv.DictReader(open(LOG)):
        t = time.mktime(time.strptime(r["time"], "%Y-%m-%d %H:%M:%S"))
        series["(available)"].append((t, float(r["avail_gb"])))
        for kv in filter(None, r["units"].split(";")):
            k, v = kv.split("=")
            series[k].append((t, float(v)))
    print(f"{'unit':40s} {'samples':>7s} {'now GB':>7s} {'peak GB':>7s} {'GB/h (fit)':>10s}")
    import numpy as np
    print("(memory = anonymous, what a leak grows; +cache = with page cache)")
    for k, s in sorted(series.items()):
        t = np.array([x[0] for x in s]); v = np.array([x[1] for x in s])
        slope = np.polyfit((t - t[0]) / 3600, v, 1)[0] if len(s) > 2 and t[-1] > t[0] else 0.0
        print(f"{k:40s} {len(s):7d} {v[-1]:7.2f} {v.max():7.2f} {slope:+10.2f}")


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gdzero memwatch")
    p.add_argument("--every", type=float, default=60)
    p.add_argument("--min-gb", type=float, default=3.0, help="stop training units under this much available memory")
    p.add_argument("--gd-max-gb", type=float, default=3.0, help="recycle a harvest/rescue GD above this RSS (0 = never)")
    p.add_argument("--no-thermal", action="store_true", help="no heat protection (see Thermal)")
    p.add_argument("--gpu-hot", type=float, default=93.0)
    p.add_argument("--gpu-ok", type=float, default=85.0)
    p.add_argument("--cpu-hot", type=float, default=93.0)
    p.add_argument("--cpu-ok", type=float, default=85.0)
    p.add_argument("--gpu-max", type=float, default=97.0, help="freeze at once at this GPU temperature (crit is 100)")
    p.add_argument("--quota-steps", default="",
                   help="CPU caps for gdzero.slice, %% of one core, e.g. 1200,1000,800. Off by default: Dec 16 a cap of "
                        "8 threads left the CPU at 96 C (the cores boosted 2.5 -> 3.9 GHz instead: the chip holds its "
                        "95 C limit whatever the load), so it only cost throughput")
    p.add_argument("--report", action="store_true")
    a = p.parse_args(argv)
    report() if a.report else loop(a)
