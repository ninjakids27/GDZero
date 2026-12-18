"""python -m gdzero {train,play,fake} ..."""

import argparse
import sys

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "bridge":
    # The always-on Linux bridge service: don't load torch for it (the imports below do).
    from .bridge import main as _bridge_main
    _bridge_main(sys.argv[2:])
    sys.exit(0)
if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "study":
    # The study scheduler only starts other gdzero processes: no torch here either (fast --status).
    from .study import main as _study_main
    _study_main(sys.argv[2:])
    sys.exit(0)

from . import fake_game
from .train import Trainer, add_args


def main() -> None:
    parser = argparse.ArgumentParser(prog="gdzero", description="GDZero reinforcement-learning trainer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    add_args(sub.add_parser("train", help="train on whatever level is open in GD"), eval_mode=False)
    add_args(sub.add_parser("play", help="run a trained model without learning (from 0%%, no practice)"),
             eval_mode=True)
    sub.add_parser("fake", help="run the fake test game (connects to a running trainer)", add_help=False)

    sub.add_parser("verify", help="replay the saved exact runs and check they still win", add_help=False)
    sub.add_parser("sightread", help="train the sight-reading model on every exact run", add_help=False)
    sub.add_parser("levels", help="fetch rated online levels by difficulty (ladder list)", add_help=False)
    sub.add_parser("archbench", help="standard sight-reading test for network architectures", add_help=False)
    sub.add_parser("exam", help="held-out sight-reading exam: the generalist plays unseen levels once", add_help=False)
    sub.add_parser("assist", help="assisted runs: how often the sight-reader needs help per minute of level "
                   "(held-out eval, or on-policy correction data with --collect)", add_help=False)
    sub.add_parser("clean", help="drop demo presses that cannot have mattered (label cleaning)", add_help=False)
    sub.add_parser("progress", help="progress bars for every running run and the archbench", add_help=False)
    sub.add_parser("plot", help="charts: time to beat each level by difficulty (docs/figures)", add_help=False)
    sub.add_parser("study", help="the generalisation study: trains sight-readers, evaluates them on held-out "
                   "levels, ETA in --status, evidence in --report", add_help=False)
    sub.add_parser("gdsolve", help="find exact runs with gdsolver (reachability DP) in its own GD", add_help=False)
    sub.add_parser("gdimport", help="turn gdsolver solutions into verified demos (replayed in our mod)", add_help=False)
    sub.add_parser("solveharvest", help="unattended harvest: native DP solve + import into verified demos", add_help=False)
    sub.add_parser("rescue", help="finish the solver harvest's late failures with frontier search", add_help=False)
    sub.add_parser("transfer", help="paired test: do new levels learn faster from the generalist than from scratch?",
                   add_help=False)
    sub.add_parser("curve", help="first-try curve: held-out %% vs number of training levels (10/50/100/273)", add_help=False)
    sub.add_parser("autotrain", help="retrain the generalist as new levels arrive (early stopping, publish if better)", add_help=False)
    sub.add_parser("rl", help="closed-loop RL: one network plays the training levels in GD and learns (PPO)", add_help=False)
    sub.add_parser("archtest", help="architecture test on the frozen split: base vs held+history vs big", add_help=False)
    sub.add_parser("rescueab", help="rescue A/B: random timings vs the generalist as search explorer", add_help=False)
    sub.add_parser("texreport", help="convert a Markdown report to a LaTeX document", add_help=False)
    sub.add_parser("memwatch", help="memory watchdog: log per job unit, stop training when memory runs low", add_help=False)
    sub.add_parser("catalog", help="every rated level + the 10,000 most-liked unrated ones, labelled", add_help=False)
    sub.add_parser("bridge", help="Linux: lets GD's pause-menu buttons start the trainer (systemd service)",
                   add_help=False)
    sub.add_parser("report", help="campaign tables for docs/architecture.tex (from journal.jsonl)", add_help=False)

    if len(sys.argv) > 1 and sys.argv[1] == "fake":
        fake_game.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "sightread":
        from . import sightread
        sightread.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "levels":
        from . import levels
        levels.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "archbench":
        from . import archbench
        archbench.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "solveharvest":
        from . import solveharvest
        solveharvest.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "curve":
        from . import curve
        curve.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "autotrain":
        from . import autotrain
        autotrain.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "rl":
        from . import rl
        rl.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "archtest":
        from . import archtest
        archtest.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "rescueab":
        from . import rescueab
        rescueab.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "texreport":
        from . import texreport
        texreport.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "memwatch":
        from . import memwatch
        memwatch.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "catalog":
        from . import catalog
        catalog.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "transfer":
        from . import transfer
        transfer.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "rescue":
        from . import rescue
        rescue.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "gdimport":
        from . import gdimport
        gdimport.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "gdsolve":
        from . import gdsolve
        gdsolve.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "assist":
        from . import assist
        assist.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "exam":
        from . import exam
        exam.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "clean":
        from . import clean
        clean.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "progress":
        from . import progress
        progress.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "plot":
        from . import plot
        plot.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        from . import report
        report.main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        from . import verify
        verify.main(sys.argv[2:])
        return

    args = parser.parse_args()
    Trainer(args).run()


if __name__ == "__main__":
    main()
