"""python -m gdzero plot [--runs campaign,ladder] [--out ../docs/figures]

Is the AI getting faster at beating levels? Charts for docs/architecture.tex from every run's
campaign.json + journal.jsonl:

  progress3d.pdf  3D: difficulty tier x "n-th level of that tier" x minutes to beat it (log).
                  Each tier is a row of stems; a row that falls from left to right means
                  levels of that difficulty are getting cheaper.
  progress2d.pdf  the same data flat: one small panel per tier, minutes to beat (log) against
                  the n-th level of that tier. (No trend across tiers: easier levels would
                  pass for "faster".)

Default runs: "campaign" (main levels) plus every run whose campaign.json has a ladder
(ladder, a demon run, ...). Minutes = measured training time on the level until the AI beat
it from 0%. Levels not beaten (failed / given up) are drawn hollow at the time spent.
Main levels 1-10 were played before time was measured and are left out.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

TIERS = ["easy", "normal", "hard", "harder", "insane", "easy demon", "medium demon", "hard demon",
         "insane demon", "extreme demon"]
# Ordinal blue ramp, light = easy (dataviz reference palette, steps 250..700).
RAMP = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac",
        "#0f4a96", "#0e3d7e"]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"

# Main levels: GD's own difficulty face. The three official demons have no demon tier in
# game; they use the usual player rating (Clubstep and ToE2 easy, Deadlocked medium).
MAIN_TIERS = {1: "easy", 2: "easy", 3: "normal", 4: "normal", 5: "hard", 6: "hard", 7: "harder",
              8: "harder", 9: "harder", 10: "insane", 11: "insane", 12: "insane", 13: "insane",
              14: "easy demon", 15: "insane", 16: "insane", 17: "harder", 18: "easy demon",
              19: "harder", 20: "medium demon", 21: "insane", 22: "insane"}


def _runs(runs_dir: Path, names: str) -> list[Path]:
    if names:
        return [runs_dir / n.strip() for n in names.split(",") if n.strip()]
    out = []
    if (runs_dir / "campaign" / "campaign.json").exists():
        out.append(runs_dir / "campaign")
    for d in sorted(runs_dir.iterdir()):
        f = d / "campaign.json"
        if d.name != "campaign" and f.exists():
            try:
                if "ladder" in json.loads(f.read_text()):
                    out.append(d)
            except (OSError, json.JSONDecodeError):
                pass
    return out


def collect(runs_dir: Path, names: str = "") -> list[dict]:
    """One row per finished (beaten or failed) level: tier, minutes, beaten, start time."""
    rows, run_t0 = [], {}
    for run in _runs(runs_dir, names):
        camp = json.loads((run / "campaign.json").read_text())
        starts: dict[int, str] = {}
        j = run / "journal.jsonl"
        if j.exists():
            for line in j.read_text(encoding="utf-8").splitlines():
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if e.get("event") == "level_start" and e.get("level") is not None:
                    starts.setdefault(e["level"], e["time"])
        run_t0[run.name] = min(starts.values(), default="9999")
        for i, r in enumerate(camp["levels"]):
            tier = r.get("tier") or MAIN_TIERS.get(r["id"])
            if tier not in TIERS:
                continue
            if r["status"] == "beaten" and "beaten_minutes" in r:
                minutes, beaten = r["beaten_minutes"], True
            elif r["status"] in ("failed",) or (r["status"] == "training" and r.get("seconds", 0) > 0
                                                and "ladder" not in camp):
                minutes, beaten = r.get("seconds", 0) / 60.0, False  # e.g. Dash, stopped unbeaten
            else:
                continue  # todo / unavailable / still running / not timed (main 1-10)
            if minutes <= 0:
                continue
            rows.append(dict(run=run.name, id=r["id"], name=r["name"], tier=tier, minutes=minutes,
                             beaten=beaten, pos=i, start=starts.get(r["id"])))
    # Runs in the order they started; inside a run, campaign.json lists levels in the order
    # they were played (main levels 11-16 predate the journal, so no start times there).
    # Parallel runs (ladder shards) interleave by the time each level started.
    rows.sort(key=lambda r: (r["start"] or run_t0[r["run"]], r["run"], r["pos"]))
    seen: dict[str, int] = {}
    for n, r in enumerate(rows, 1):
        r["order"] = n
        seen[r["tier"]] = seen.get(r["tier"], 0) + 1
        r["nth"] = seen[r["tier"]]
    return rows


def _log_ticks(lo: float, hi: float) -> list[float]:
    cands = [0.25, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    return [c for c in cands if lo * 0.9 <= c <= hi * 1.1] or [lo, hi]


def _fmt(m: float) -> str:
    return f"{m / 60:g} h" if m >= 60 and m % 60 == 0 else f"{m:g} min"


def plot(rows: list[dict], out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                         "font.family": "DejaVu Sans"})
    out_dir.mkdir(parents=True, exist_ok=True)
    present = [t for t in TIERS if any(r["tier"] == t for r in rows)]
    lo = min(r["minutes"] for r in rows)
    hi = max(r["minutes"] for r in rows)
    ticks = _log_ticks(lo, hi)
    zmin = math.log10(min(ticks[0], lo) * 0.8)
    paths = []

    # ---- 3D -------------------------------------------------------------------------
    fig = plt.figure(figsize=(7.2, 5.4))
    ax = fig.add_subplot(projection="3d")
    for t in present:
        ti = TIERS.index(t)
        pts = sorted((r for r in rows if r["tier"] == t), key=lambda r: r["nth"])
        xs = [r["nth"] for r in pts]
        zs = [math.log10(r["minutes"]) for r in pts]
        col = RAMP[ti]
        ax.plot(xs, [ti] * len(xs), zs, color=col, lw=1.2, alpha=0.9)
        for r, z in zip(pts, zs):
            ax.plot([r["nth"]] * 2, [ti] * 2, [zmin, z], color=col, lw=1.0, alpha=0.55)
            ax.scatter([r["nth"]], [ti], [z], s=34, depthshade=False,
                       facecolor=col if r["beaten"] else "white", edgecolor=col if r["beaten"] else INK,
                       linewidth=1.2 if r["beaten"] else 1.0)
    ax.set_yticks([TIERS.index(t) for t in present])
    ax.set_yticklabels(present, fontsize=7.5)
    ax.set_zticks([math.log10(t) for t in ticks])
    ax.set_zticklabels([_fmt(t) for t in ticks], fontsize=7.5)
    ax.set_zlim(zmin, math.log10(max(ticks[-1], hi) * 1.1))
    nmax = max(r["nth"] for r in rows)
    ax.set_xticks(range(1, nmax + 1, max(1, nmax // 8)))
    ax.set_xlabel("n-th level of this tier", labelpad=6)
    ax.set_zlabel("time to beat from 0%", labelpad=10)
    ax.set_ylabel("")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("white")
        axis.pane.set_edgecolor(GRID)
        axis._axinfo["grid"]["color"] = GRID
        axis._axinfo["grid"]["linewidth"] = 0.6
    ax.view_init(elev=22, azim=-58)
    ax.set_title("Minutes to beat each level, by difficulty and order played", fontsize=10, loc="left")
    leg = [Line2D([], [], marker="o", ls="", color=MUTED, markerfacecolor=MUTED, label="beaten by the AI"),
           Line2D([], [], marker="o", ls="", color=INK, markerfacecolor="white", label="not beaten (time spent)")]
    ax.legend(handles=leg, loc="upper left", fontsize=7.5, frameon=False)
    fig.tight_layout()
    p = out_dir / "progress3d.pdf"
    fig.savefig(p, bbox_inches="tight")
    fig.savefig(p.with_suffix(".png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)

    # ---- 2D companion: one panel per tier (the 3D chart, flattened) -------------------
    # A trend across tiers would mislead (easier levels look like "faster"); within one
    # tier, left to right falling = getting faster at that difficulty.
    n = len(present)
    cols = min(5, n)
    nrows = math.ceil(n / cols)
    fig, axs = plt.subplots(nrows, cols, figsize=(7.2, 1.9 * nrows + 0.6), sharey=True, squeeze=False)
    for k, t in enumerate(present):
        ax = axs[k // cols][k % cols]
        col = RAMP[TIERS.index(t)]
        pts = sorted((r for r in rows if r["tier"] == t), key=lambda r: r["nth"])
        ax.plot([r["nth"] for r in pts], [r["minutes"] for r in pts], color=col, lw=2, zorder=2)
        for r in pts:
            ax.scatter(r["nth"], r["minutes"], s=36, zorder=3, linewidth=1.2 if r["beaten"] else 1.0,
                       facecolor=col if r["beaten"] else "white", edgecolor=col if r["beaten"] else INK)
        ax.set_title(f"{t} (n={len(pts)})", fontsize=8.5, loc="left")
        ax.set_yscale("log")
        ax.set_yticks(ticks)
        ax.set_yticklabels([_fmt(v) for v in ticks], fontsize=7)
        ax.minorticks_off()
        ax.set_xlim(0.5, max(2, len(pts)) + 0.5)
        ax.set_xticks(range(1, len(pts) + 1, max(1, len(pts) // 5)))
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="y", color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for k in range(n, nrows * cols):
        axs[k // cols][k % cols].axis("off")
    fig.supxlabel("n-th level of this tier (in the order played)", fontsize=8.5)
    fig.suptitle("Time to beat each new level, per difficulty (log scale; hollow = not beaten)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    p = out_dir / "progress2d.pdf"
    fig.savefig(p, bbox_inches="tight")
    fig.savefig(p.with_suffix(".png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)
    return paths


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gdzero plot")
    p.add_argument("--runs", default="", help="comma-separated run names (default: campaign + every ladder run)")
    p.add_argument("--runs-dir", default=str(Path(__file__).resolve().parents[1] / "runs"))
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "docs" / "figures"))
    a = p.parse_args(argv)
    rows = collect(Path(a.runs_dir), a.runs)
    if not rows:
        raise SystemExit("no finished, timed levels yet")
    print("| # | run | tier | n-th | level | minutes | beaten |\n|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['order']} | {r['run']} | {r['tier']} | {r['nth']} | {r['name']} | {r['minutes']:.1f} | "
              f"{'yes' if r['beaten'] else 'no'} |")
    for path in plot(rows, Path(a.out)):
        print(f"saved {path}")


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
