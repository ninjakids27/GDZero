"""python -m gdzero {train,play,fake} ..."""

import argparse
import sys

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
