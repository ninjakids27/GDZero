"""Find exact runs with gdsolver (github.com/gdsolver/gdsolver, MIT) in its own Geometry Dash.

    python -m gdzero gdsolve --levels 63724244,52789466 [--minutes 20] [--tag trial] [--grid 4]
    python -m gdzero gdsolve --list [--tag trial]

gdsolver plans inputs with a reachability DP over its own model of GD's physics and lets the game
verify every plan, which is far faster than our blind search on hard levels (it cleared 93 of 100
random rated levels within 20 min each in its own survey). It runs as a Geode mod in a separate GD
(tools/linux/gdsolver-gd.sh: own game folder, own Wine prefix), driven by an autorun.cfg in a data
root; online levels are handed to it as raw level strings (levels.download) via `levelfile=`.

Each level: download -> solve (at most --minutes) -> `<runs>/gdsolver/<tag>/<id>/solution_lv<id>_dp.txt`
(240 Hz input edges); one row per level in `<runs>/gdsolver/<tag>.csv` (time to solve, presses/s,
share of seconds with 11+ presses, and our own harvest's time for the same level when it has one).
Turning a solution into a demo of ours (4-tick decisions, replayed in our mod) is `gdzero gdimport`.

--native: their GD only EXPORTS the level (stopped at its first solver call); the solve is our fork of their DP
(~/GDSolver/fork, branch gdzero; patch in tools/linux/gdsolver-fork.patch) built natively on Linux, run on the
exported files with the grid on the PRESS tick (`--gridpressphase 0`: every edge on a tick % 4 == 0, so a plan
is one of our 4-tick runs as it stands) and a soft click-rhythm preference (`--rhythm W`, rhythm.py's bell curve).
Stereo Madness: solved in 9 s, won in our GD on the first replay, 2.4 presses/s at W=32. The DP alone has no
in-game repair loop: a plan the model gets wrong is repaired by gdimport.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

import numpy as np

from . import levels as levels_mod
from .progress import bar, hm

TRAINER = Path(__file__).resolve().parents[1]
ROOT = TRAINER.parent
SCRIPT = ROOT / "tools" / "linux" / "gdsolver-gd.sh"
LEVELDP = Path(os.environ.get("GDSOLVER_LEVELDP", str(Path.home() / "GDSolver" / "fork" / "build-dp2" / "dp" / "leveldp")))
# The settings gdsolver's own cold regression uses (py/cold_regress.py CFG + worker defaults).
CFG = ["enabled=1", "attempts=1000000", "quitwhendone=1", "blockinput=1", "cbs=0", "cos=1",
       "fastdt=0.0166667", "fastloops=1800", "skiprender=1", "music=mute", "servemode=0", "dpsolve=1",
       "windowguard=1", "replaypanel=0"]
FIELDS = ["time", "tag", "id", "name", "tier", "solved", "end", "seconds", "presses_per_s", "fast", "median_hold",
          "on_grid", "grid", "harvest_status", "harvest_minutes"]


def solver_pids() -> list[int]:
    out = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                continue
            if re.search(r"GDSolver[\\/]GD[\\/]GeometryDash\.exe", cmd):
                out.append(int(d.name))
    return out


def stop_solver(wait: float = 20.0) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in solver_pids():
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        t0 = time.time()
        while solver_pids() and time.time() - t0 < wait:
            time.sleep(0.5)
        if not solver_pids():
            return


def plan_stats(path: Path) -> dict:
    ed = [(int(t), int(m)) for t, m in re.findall(r"input=(\d+),(\d+)", path.read_text())]
    press = np.array([t for t, m in ed if m & 1])
    if len(press) == 0:
        return dict(presses_per_s=0.0, fast=0.0, median_hold=0, on_grid=0.0)
    end = max(t for t, _ in ed) + 240
    holds = [ed[i + 1][0] - ed[i][0] for i in range(len(ed) - 1) if ed[i][1] & 1]
    counts = np.bincount(press // 240, minlength=end // 240)
    phase = np.bincount(np.array([t % 4 for t, _ in ed]), minlength=4)
    return dict(presses_per_s=round(len(press) / (end / 240), 2), fast=round(float(np.mean(counts >= 11)), 3),
                median_hold=int(np.median(holds)) if holds else 0, on_grid=round(float(phase.max() / len(ed)), 3))


def harvest_rows(runs: Path) -> dict[int, dict]:
    out = {}
    for f in runs.glob("harvest-*/campaign.json"):
        try:
            for r in json.loads(f.read_text()).get("levels", []):
                out[int(r["id"])] = r
        except (OSError, ValueError, KeyError):
            pass
    return out


def level_info(lid: int) -> dict:
    try:
        data = json.loads((TRAINER / "levels" / "rated.json").read_text())
        for tier in data["levels"].values():
            for lv in tier:
                if int(lv["id"]) == lid:
                    return lv
    except (OSError, ValueError, KeyError):
        pass
    return dict(name=str(lid), tier="")


def native_args(line: str, root: Path, grid: int, rhythm: float, threads: int) -> list[str]:
    """The DP call their mod made first (its `solver args:` line), for our fork on Linux: paths out of Wine, the
    whole level as the horizon, the press-tick grid and the rhythm preference. --start stays: it is the level's
    own first state (a level can start at another speed or height)."""
    a = line.split("solver args:", 1)[1].split()
    a = [re.sub(r"Z:(/[^,;]*)", r"\1", x) for x in a]
    out, i = [], 0
    while i < len(a):
        k = a[i]
        if k in ("--out", "--horizon", "--threads", "--inputgrid") and i + 1 < len(a):
            i += 2
            continue
        out.append(k)
        i += 1
    out += ["--out", str(root / f"native_plan.txt"), "--horizon", "400000", "--threads", str(threads)]
    if grid > 1:
        out += ["--inputgrid", str(grid), "--gridpressphase", "0", "--no-gridgroundpresscube"]
    if rhythm > 0:
        out += ["--rhythm", f"{rhythm:g}"]
    return [str(root / "objrects.txt")] + out


LEVELDP_MEM = os.environ.get("GDZERO_LEVELDP_MEM", "10G")


def memory_capped(cmd: list[str]) -> list[str]:
    """leveldp in its own systemd scope with a hard memory cap (Linux, when systemd-run works).
    Its own budget (--memlimit, 6 GiB by default) is an estimate of the search structures, checked every
    128 layers, without the trigger shadow (unless --memguardshadow) or the ladder-prefix saves (up to
    1 GiB): it held 3.8 GB on Ecstasy when the machine ran out of memory on Dec 15. Over the cap the
    kernel kills leveldp alone; we read that as a failed solve (rc -9), like a timeout. systemd-run
    --scope execs the command, so p.kill() still reaches leveldp."""
    import shutil
    if os.name != "posix" or not shutil.which("systemd-run") or os.environ.get("GDZERO_NO_SCOPE"):
        return cmd
    slice_ = ["--slice=gdzero.slice"] if (Path.home() / ".config/systemd/user/gdzero.slice").exists() else []
    # CPU weight (cgroup, default 100): the DP's threads yield to the experiments when the CPU is short
    return ["systemd-run", "--user", "--scope", "--quiet", *slice_, "-p", f"MemoryMax={LEVELDP_MEM}",
            "-p", "MemorySwapMax=0", "-p", f"CPUWeight={os.environ.get('GDZERO_LEVELDP_CPU_WEIGHT', '50')}",
            "--"] + cmd


def solve_native(lid: int, root: Path, minutes: float, grid: int, rhythm: float, threads: int, show) -> dict:
    """Export with their GD, solve with our fork's leveldp. {solved, end, seconds}."""
    if not LEVELDP.exists():
        raise RuntimeError(f"no leveldp at {LEVELDP} (build: tools/linux/gdsolver-gd.sh build-fork)")
    root.mkdir(parents=True, exist_ok=True)
    for f in ("result.txt", f"solution_lv{lid}_dp.txt", "native_plan.txt", "objrects.txt"):
        (root / f).unlink(missing_ok=True)
    write_cfg(lid, root, 1)
    stop_solver()
    subprocess.run(["bash", str(SCRIPT), "run", str(root)], check=True, stdout=subprocess.DEVNULL)
    t0 = time.time()
    line, end = "", "export timeout"
    while time.time() - t0 < 300:   # the export: GD start + level load, about a minute
        time.sleep(2)
        try:
            text = (root / "result.txt").read_text(errors="replace")
        except OSError:
            text = ""
        m = re.search(r"^dpsolve: solver args:.*$", text, re.M)
        if m and (root / "objrects.txt").exists():
            line = m.group(0)
            break
        if re.search(r"^error: (.*)$", text, re.M):
            end = re.search(r"^error: (.*)$", text, re.M).group(0)
            break
        show(time.time() - t0)
    stop_solver()
    if not line:
        return dict(solved=0, end=end, seconds=round(time.time() - t0, 1))
    t1 = time.time()
    with open(root / "native.log", "w") as log:
        p = subprocess.Popen(memory_capped(["nice", "-n", "10", str(LEVELDP)]) + native_args(line, root, grid, rhythm, threads),
                             stdout=log, stderr=subprocess.STDOUT)
        while p.poll() is None:
            if time.time() - t0 > minutes * 60:
                p.kill()
                break
            time.sleep(2)
            show(time.time() - t0)
        p.wait()
    text = (root / "native.log").read_text(errors="replace")
    plan = root / "native_plan.txt"
    solved = bool(re.search(r"^SOLVED at x=", text, re.M)) and plan.exists() and "input=" in plan.read_text()
    if solved:
        (root / f"solution_lv{lid}_dp.txt").write_text(plan.read_text())
    end = "level_complete (model)" if solved else ("timeout" if p.returncode and p.returncode < 0 else f"dp rc={p.returncode}")
    return dict(solved=int(solved), end=end, seconds=round(time.time() - t0, 1), solve_seconds=round(time.time() - t1, 1))


# After a level is imported (or given up on), its solver folder is scratch: gdsolver starts every solve cold and
# deletes its traces itself, and only the plan (solution_lv*_dp.txt) is read later (rescue). Dec 16: 302 GB of
# such folders (two identical trigger traces per level, up to 11 GB each). Kept: the plan, the logs, small files.
PRUNE_KEEP = {"result.txt", "native.log", "autorun.cfg", "native_plan.txt", "native_plan.txt.best", "gd.log"}
PRUNE_SMALL = 64 * 1024


def prune_level_dir(root: Path) -> int:
    """Delete a finished level's solver scratch (files over 64 KB that aren't the plan or a log). Returns bytes freed."""
    freed = 0
    for f in root.iterdir() if root.is_dir() else ():
        try:
            if not f.is_file() or f.name in PRUNE_KEEP or f.name.startswith("solution_lv"):
                continue
            size = f.stat().st_size
            if size > PRUNE_SMALL:
                f.unlink()
                freed += size
        except OSError:
            pass
    return freed


def prune_tree(root: Path, min_age_s: float = 3600) -> int:
    """prune_level_dir on every level folder under root (runs/gdsolver/<run>/<id>/) untouched for min_age_s."""
    freed, now = 0, time.time()
    for d in sorted(root.glob("*/*/")):
        if d.name == "levels" or not d.is_dir():
            continue
        try:
            if any(now - f.stat().st_mtime < min_age_s for f in d.iterdir() if f.is_file()):
                continue
        except OSError:
            continue
        freed += prune_level_dir(d)
    return freed


def write_cfg(lid: int, root: Path, grid: int) -> None:
    cfg = list(CFG) + [f"level={lid}"]
    if not 1 <= lid <= 22:
        lvl = root.parent / "levels" / f"{lid}.lvl"
        if not lvl.exists():
            lvl.parent.mkdir(parents=True, exist_ok=True)
            lvl.write_text(levels_mod.download(lid), encoding="utf-8")
        cfg.append(f"levelfile=Z:{lvl}")
    if grid > 1:
        cfg.append(f"dpinputgrid={grid}")
    (root / "autorun.cfg").write_bytes(("\n".join(cfg) + "\n").encode("ascii"))


def solve(lid: int, root: Path, minutes: float, grid: int, show) -> dict:
    """One level: returns {solved, end, seconds}."""
    root.mkdir(parents=True, exist_ok=True)
    for f in ("result.txt", f"solution_lv{lid}_dp.txt"):
        (root / f).unlink(missing_ok=True)
    write_cfg(lid, root, grid)
    stop_solver()
    subprocess.run(["bash", str(SCRIPT), "run", str(root)], check=True, stdout=subprocess.DEVNULL)
    t0 = time.time()
    end = "timeout"
    while time.time() - t0 < minutes * 60:
        time.sleep(3)
        try:
            text = (root / "result.txt").read_text(errors="replace")
        except OSError:
            text = ""
        m = re.search(r"^session_end: (.*)$", text, re.M)
        if m:
            end = m.group(1).strip()
            break
        if re.search(r"^error: (.*)$", text, re.M):
            end = re.search(r"^error: (.*)$", text, re.M).group(0)
            break
        show(time.time() - t0)
    seconds = time.time() - t0
    stop_solver()
    sol = root / f"solution_lv{lid}_dp.txt"
    return dict(solved=int(sol.exists() and end == "level_complete"), end=end, seconds=round(seconds, 1))


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gdzero gdsolve", description=__doc__.split("\n")[0])
    p.add_argument("--runs-dir", default=str(TRAINER / "runs"))
    p.add_argument("--levels", default="", help="comma-separated level ids (1-22 = main levels)")
    p.add_argument("--minutes", type=float, default=20.0, help="time limit per level")
    p.add_argument("--grid", type=int, default=4, help="gdsolver's dpinputgrid (button changes every n-th tick; 1 = off)")
    p.add_argument("--tag", default="trial")
    p.add_argument("--list", action="store_true")
    p.add_argument("--native", action="store_true", help="their GD only exports; our fork's DP solves on Linux")
    p.add_argument("--rhythm", type=float, default=32.0, help="--native: weight of the click-rhythm preference (0 = off)")
    p.add_argument("--threads", type=int, default=8, help="--native: DP threads")
    a = p.parse_args(argv)
    runs = Path(a.runs_dir).resolve()
    out = runs / "gdsolver"
    out.mkdir(parents=True, exist_ok=True)
    table = out / f"{a.tag}.csv"
    if a.list:
        with open(table) as f:
            for r in csv.DictReader(f):
                print(f"{r['name'][:20]:<20} {r['tier']:<12} solved {r['solved']} in {float(r['seconds']) / 60:5.1f} min "
                      f"({r['end'][:20]}) | {r['presses_per_s']} presses/s, {r['fast']} fast | harvest: "
                      f"{r['harvest_status']} {r['harvest_minutes']}")
        return
    ids = [int(x) for x in a.levels.split(",") if x.strip()]
    done = set()
    if table.exists():
        with open(table) as f:
            done = {int(r["id"]) for r in csv.DictReader(f)}
    todo = [i for i in ids if i not in done]
    hv = harvest_rows(runs)
    t_start, spent = time.time(), []
    print(f"[gdsolve] {len(todo)} levels ({len(ids) - len(todo)} already in {table.name}), at most {a.minutes:g} min each",
          flush=True)
    for n, lid in enumerate(todo):
        info = level_info(lid)
        name = info.get("name", str(lid))
        est_each = float(np.mean(spent)) if spent else a.minutes * 60 / 2

        def show(el, n=n, name=name, est_each=est_each):
            left = (len(todo) - n - 1) * est_each + max(0.0, min(a.minutes * 60, est_each) - el)
            status = dict(level=name, n=n + 1, total=len(todo), seconds=round(el), left_min=round(left / 60, 1),
                          finish=time.strftime("%a %H:%M", time.localtime(time.time() + left)))
            (out / f"status-{a.tag}.json").write_text(json.dumps(status))
        try:
            if a.native:
                res = solve_native(lid, out / a.tag / str(lid), a.minutes, a.grid, a.rhythm, a.threads, show)
                res.pop("solve_seconds", None)
            else:
                res = solve(lid, out / a.tag / str(lid), a.minutes, a.grid, show)
        except Exception as e:  # download failed etc.: record and go on
            res = dict(solved=0, end=f"error: {e}"[:80], seconds=0.0)
        spent.append(res["seconds"])
        st = plan_stats(out / a.tag / str(lid) / f"solution_lv{lid}_dp.txt") if res["solved"] else {}
        h = hv.get(lid, {})
        row = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), tag=a.tag, id=lid, name=name, tier=info.get("tier", ""),
                   **res, presses_per_s=st.get("presses_per_s", ""), fast=st.get("fast", ""),
                   median_hold=st.get("median_hold", ""), on_grid=st.get("on_grid", ""), grid=a.grid,
                   harvest_status=h.get("status", ""), harvest_minutes=h.get("exact_minutes", ""))
        new = not table.exists()
        with open(table, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        left = (len(todo) - n - 1) * float(np.mean(spent))
        print(f"[gdsolve] {n + 1}/{len(todo)} {bar((n + 1) / len(todo), 16)} {name} ({info.get('tier', '')}): "
              f"{'SOLVED' if res['solved'] else 'not solved'} in {res['seconds'] / 60:.1f} min ({res['end']})"
              f"{', ' + str(st['presses_per_s']) + ' presses/s' if st else ''}"
              f" | harvest: {h.get('status', '-')} {h.get('exact_minutes') or ''} | ~{hm(left / 60)} left", flush=True)
    print(f"[gdsolve] done in {hm((time.time() - t_start) / 60)}", flush=True)
