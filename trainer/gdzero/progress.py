"""Progress bars for everything that is training (the trainers run hidden, so this is the
terminal view):

    python -m gdzero progress            one snapshot
    python -m gdzero progress --watch    refresh every 10 s (Ctrl+C to stop)

Per run with a campaign.json: levels done of the list (harvest: harvested; campaign/ladder:
beaten), the current level, its search time against the tier's limit and how far its best real
run reaches. Plus the architecture benchmark (runs/archbench.log): folds done and time left.
ASCII only, so it also works in logs and in GD's font.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path


def bar(frac: float, width: int = 24) -> str:
    frac = min(1.0, max(0.0, frac))
    n = int(round(frac * width))
    return "[" + "#" * n + "-" * (width - n) + "]"


def hm(minutes: float) -> str:
    """'3h 05m' / '12 min' / '2d 4h'."""
    if minutes < 60:
        return f"{minutes:.0f} min"
    h = minutes / 60
    if h < 48:
        return f"{int(h)}h {int(minutes % 60):02d}m"
    return f"{int(h // 24)}d {int(h % 24)}h"


def run_lines(run_dir: Path, eta: dict | None = None) -> list[str]:
    try:
        data = json.loads((run_dir / "campaign.json").read_text())
    except Exception:
        return []
    rows = data.get("levels", [])
    ladder = data.get("ladder")
    harvest = any(r.get("status") == "harvested" for r in rows) or "harvest" in run_dir.name
    if harvest:
        done = sum(r.get("status") == "harvested" for r in rows)
        failed = sum(r.get("status") == "failed" for r in rows)
        total = data.get("pool_total") or data.get("total") or len(rows)
        what = f"{done} harvested, {failed} failed of {total}"
        frac = (done + failed) / max(1, total)
        # ETA at the current pace: training minutes per finished level (harvested or failed).
        finished = [r for r in rows if r.get("status") in ("harvested", "failed")]
        if finished:
            per = sum(r.get("seconds", 0.0) for r in finished) / 60 / len(finished)
            left = (total - len(finished)) * per
            what += f" | {per:.1f} min/level, done in ~{hm(left)}"
            if eta is not None:
                eta["levels_left"] = eta.get("levels_left", 0) + total - len(finished)
                eta["rate"] = eta.get("rate", 0.0) + 1.0 / max(per, 1e-6)  # levels per minute
    else:
        done, total = data.get("beaten", 0), data.get("total", len(rows))
        what = f"{done}/{total} beaten"
        frac = done / max(1, total)
    age = time.time() - (run_dir / "campaign.json").stat().st_mtime
    state = "" if age < 300 else f"  (no update for {age / 60:.0f} min: stopped?)"
    out = [f"{run_dir.name:<14} {bar(frac)} {frac * 100:5.1f}%  {what}{state}"]
    cur = next((r for r in rows if r.get("id") == data.get("current")), None)
    if cur is not None:
        tier = f"{cur['tier']}, " if cur.get("tier") else ""
        lim = (data.get("tier_minutes") or {}).get(cur.get("tier"))
        if lim and harvest and cur.get("frontier", 0.0) >= 80.0:
            lim *= 2  # train.py --harvest-extend-pct: nearly-found runs get twice the time
        mins = cur.get("seconds", 0.0) / 60
        t = f"{mins:.1f}/{lim:g} min (gives up in {max(0.0, lim - mins):.0f})" if lim else f"{mins:.1f} min"
        tfrac = mins / lim if lim else 0.0
        out.append(f"{'':<14} now: {cur['name'][:28]} ({tier}{cur.get('status', '?')}) "
                   f"{bar(tfrac, 12)} {t}, best run {cur.get('frontier', 0.0):.0f}%")
    if ladder and not harvest:
        out.append(f"{'':<14} tier {ladder.get('tier_name', '?')}, round {ladder.get('round', 0) + 1}")
    return out


def archbench_lines(log: Path) -> list[str]:
    try:
        text = log.read_text(errors="replace")
    except OSError:
        return []
    head = re.search(r"(\d+) levels, (\d+)-fold by level, \d+ steps x \d+, (\d+) seed", text)
    if not head:
        return []
    folds, seeds = int(head.group(2)), int(head.group(3))
    archs = re.findall(r"^(\S+): mistakes/10s", text, re.M)
    folds_done = len(re.findall(r"seed \d+ fold \d+/\d+", text))
    n_arch = int(m.group(1)) if (m := re.search(r"lineup of (\d+)", text)) else running_archbench_size()
    # Start = the running benchmark's process start (a recreated log file keeps the old file's
    # creation time on NTFS), else the log's creation time.
    started = running_archbench_start() or log.stat().st_ctime
    age = time.time() - log.stat().st_mtime
    finished = "name " in text and "levels  steps" in text
    if n_arch:
        total = n_arch * folds * seeds
        frac = folds_done / total
        eta = ""
        if 0 < folds_done < total and not finished:
            per = (time.time() - started) / folds_done
            eta = f", done in ~{hm(per * (total - folds_done) / 60)}"
        what = f"{folds_done}/{total} folds, {len(archs)}/{n_arch} architectures done{eta}"
    else:  # logs from before the lineup size was printed
        per = (time.time() - started) / max(1, folds_done)
        frac, what = (1.0 if finished else 0.0), f"{folds_done} folds done, ~{per / 60:.0f} min per fold"
    state = " (finished)" if finished else ("" if age < 1800 else " (stopped?)")
    return [f"{'archbench':<14} {bar(frac)} {frac * 100:5.1f}%  {what}{state}"]


def running_archbench_start() -> float | None:
    try:
        import psutil
        for p in psutil.process_iter(["cmdline", "create_time"]):
            if "archbench" in (p.info.get("cmdline") or []):
                return p.info["create_time"]
    except Exception:
        pass
    return None


def running_archbench_size() -> int | None:
    """Architectures in a running archbench (logs from before the lineup line)."""
    try:
        import psutil
        for p in psutil.process_iter(["cmdline"]):
            cmd = p.info.get("cmdline") or []
            if "archbench" in cmd:
                n = cmd.count("--arch")
                if n == 0:
                    from .archbench import LINEUP
                    n = len(LINEUP)
                return n
    except Exception:
        pass
    return None


def snapshot(runs: Path) -> str:
    lines = [time.strftime("GDZero progress, %H:%M:%S")]
    eta: dict = {}
    harvest_runs = 0
    for d in sorted(p for p in runs.iterdir() if p.is_dir() and (p / "campaign.json").exists()):
        if time.time() - (d / "campaign.json").stat().st_mtime < 6 * 3600:  # recent runs only
            lines += run_lines(d, eta if "harvest" in d.name else None)
            harvest_runs += "harvest" in d.name
    if harvest_runs > 1 and eta.get("rate"):
        left = eta["levels_left"] / eta["rate"]
        lines.append(f"{'all harvest':<14} {eta['levels_left']} levels left at {eta['rate'] * 60:.1f} levels/h "
                     f"-> done in ~{hm(left)} (at the current tiers' pace; demons are slower)")
    lines += archbench_lines(runs / "archbench.log")
    for st in sorted(runs.glob("*/status.txt")):
        if (st.parent / "harvest.pid").exists() and time.time() - st.stat().st_mtime < 24 * 3600:
            lines += ["", st.read_text().strip()]
    if (runs / "study" / "state.json").exists():
        from .study import status_text  # lazy: study imports this module
        try:
            lines += ["", status_text(runs, 2)]
        except Exception as e:  # a half-written file must not kill the watch screen
            lines.append(f"study: status unavailable ({e})")
    return "\n".join(lines)


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gdzero progress")
    p.add_argument("--runs-dir", default=str(Path(__file__).resolve().parents[1] / "runs"))
    p.add_argument("--watch", action="store_true", help="refresh every --every seconds")
    p.add_argument("--every", type=float, default=10.0)
    a = p.parse_args(argv)
    runs = Path(a.runs_dir)
    while True:
        text = snapshot(runs)
        if a.watch:
            os.system("cls" if os.name == "nt" else "clear")
        print(text, flush=True)
        if not a.watch:
            return
        time.sleep(a.every)
