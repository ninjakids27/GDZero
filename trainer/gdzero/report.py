"""python -m gdzero report [--run campaign] [--runs-dir runs]

Everything docs/architecture.tex needs about a campaign, from <run>/campaign.json and
<run>/journal.jsonl (written by the trainer as milestones happen), so the PDF can be updated
without anyone watching the training log:

  1. a Markdown summary per level (status, minutes, attempts, how the run was found, exams)
  2. LaTeX rows for the "training time per level" table
  3. frontier progress over time per level (first time each 10% step was passed)
  4. totals of the search methods that found exact runs
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def _load(run_dir: Path) -> tuple[list[dict], list[dict]]:
    camp = json.loads((run_dir / "campaign.json").read_text())
    _load.ladder = camp.get("ladder")
    journal = []
    jpath = run_dir / "journal.jsonl"
    if jpath.exists():
        for line in jpath.read_text(encoding="utf-8").splitlines():
            try:
                journal.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a line cut by a kill mid-write
    return camp["levels"], journal


def _tex(s: str) -> str:
    return s.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("_", r"\_")


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gdzero report")
    p.add_argument("--run", default="campaign")
    p.add_argument("--runs-dir", default=str(Path(__file__).resolve().parents[1] / "runs"))
    a = p.parse_args(argv)
    run_dir = Path(a.runs_dir) / a.run
    levels, journal = _load(run_dir)
    by_level: dict[int, list[dict]] = defaultdict(list)
    for e in journal:
        by_level[e.get("level")].append(e)

    def last(lid: int, event: str) -> dict | None:
        ev = [e for e in by_level[lid] if e["event"] == event]
        return ev[-1] if ev else None

    print(f"# Campaign report: {run_dir}\n")
    beaten = sum(r["status"] == "beaten" for r in levels)
    print(f"{beaten}/{len(levels)} levels beaten from 0% by the AI.\n")
    print("| # | level | status | run found (min) | beaten (min) | attempts | run found by | inputs | "
          "cloning | exams | net resets | skips |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in levels:
        lid = r["id"]
        ex, cl = last(lid, "exact"), last(lid, "cloned")
        exams = [e for e in by_level[lid] if e["event"] == "exam"]
        skips = sum(e["event"] == "skipped" for e in by_level[lid])
        resets = sum(e["event"] == "network_reset" for e in by_level[lid])
        found = r.get("exact_minutes", "")
        done = r.get("beaten_minutes", "")
        by = r.get("exact_by") or (ex or {}).get("by", "")
        inputs = r.get("exact_inputs") or (ex or {}).get("inputs", "")
        clone = f"{cl['seconds']:.0f}s, {cl['match']:.1%}" if cl else ""
        exam_s = f"{sum(e['passed'] for e in exams)}/{len(exams)}" if exams else str(r.get("exams", ""))
        status = r["status"] if r["status"] != "training" else f"training ({r.get('frontier', 0):.1f}%)"
        print(f"| {lid} | {r['name']} | {status} | {found} | {done} | {r.get('attempts', '')} | {by} | {inputs} | "
              f"{clone} | {exam_s} | {resets or ''} | {skips or ''} |")

    lad = getattr(_load, "ladder", None)
    if lad:
        print(f"\n## Ladder: {'finished' if lad.get('done') else 'running'}, current tier {lad.get('tier_name')}\n")
        for h in lad.get("history", []):
            print(f"- {h['tier']} round {h['round'] + 1}: {h['beaten']}/{h['of']} beaten "
                  f"({'passed' if h['passed'] else 'not passed'}, {h['minutes']} min)")
        print("\n| tier | level | id | length | status | sight-read % | best % | minutes |")
        print("|---|---|---|---|---|---|---|---|")
        for r in levels:
            print(f"| {r.get('tier', '')} | {r['name']} | {r['id']} | {r.get('length', '')} | {r['status']} | "
                  f"{r.get('sightread', '')} | {r.get('best', 0):.1f} | {r.get('seconds', 0) / 60:.1f} |")
        by: dict[str, list[float]] = defaultdict(list)
        for r in levels:
            if "sightread" in r:
                by[r.get("tier", "?")].append(r["sightread"])
        if by:
            print("\nsight-read (first look, all-levels model) mean % by tier: " +
                  ", ".join(f"{t} {sum(v) / len(v):.1f} (n={len(v)})" for t, v in by.items()))

    print("\n## LaTeX rows (level & name & run found & beaten)\n")
    for r in levels:
        if "beaten_minutes" in r or "exact_minutes" in r:
            found = f"{r['exact_minutes']:.1f} min" if "exact_minutes" in r else "--"
            done = f"{r['beaten_minutes']:.1f} min" if "beaten_minutes" in r else "--"
            print(f"{r['id']} & {_tex(r['name'])} & {found} & {done} \\\\")

    print("\n## Frontier progress (minutes on the level when each 10% was first passed)\n")
    for r in levels:
        fr = [e for e in by_level[r["id"]] if e["event"] == "frontier"]
        if not fr:
            continue
        marks, nxt = [], 10
        for e in fr:
            while e["pct"] >= nxt and nxt <= 100:
                marks.append(f"{nxt}%@{e['minutes']:.1f}")
                nxt += 10
        print(f"- {r['name']}: " + ", ".join(marks))
        reps = [e for e in by_level[r["id"]] if e["event"] == "frontier_repaired"]
        if reps:
            print(f"  - frontier repaired {len(reps)}x (saved run didn't replay)")

    found_by = Counter(e["by"] for e in journal if e["event"] == "frontier")
    exact_by = Counter(e["by"] for e in journal if e["event"] == "exact")
    if found_by:
        print("\n## Search methods\n")
        print("- frontier improvements by: " + ", ".join(f"{k} {v}" for k, v in found_by.most_common()))
        print("- final winning attempt by: " + ", ".join(f"{k} {v}" for k, v in exact_by.most_common()))
    if not journal:
        print("\n(no journal.jsonl yet: levels before it existed only have campaign.json numbers)")


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
