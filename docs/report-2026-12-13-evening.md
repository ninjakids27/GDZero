# GDZero: state of the project, Dec 13 2026 (evening)

## The goal

One network that **sight-reads Geometry Dash levels it has never seen**: plays them greedily from
0%, with no clock input and no level-specific memory. Cataclysm is the long-term target and is
reserved (`levels/reserved.json`): no model may train on it. The measure is the held-out exam on
the 20 levels in `levels/heldout.json`.

The plan to get there: collect exact runs of many rated levels (the dataset), train one
transformer on all of them (the generalist), and correct its own mistakes in the real game
(closed-loop / DAgger-style training).

## The software, in one page

| Part | What it does |
|---|---|
| Geode mod (`src/`, C++) | Runs GD in lockstep with the trainer: per-tick observations, instant resets, deterministic randomness, replay of known input prefixes without round trips, save/restore snapshots. Built on Windows; under Proton on the laptop. |
| Trainer (`trainer/gdzero/`, Python + PyTorch) | PPO, frontier search (go-explore in normal mode), cloning + backplay, exams, ladders of rated levels, harvest mode. |
| Search (`search.py`) | Keeps the farthest real run from 0% per level and rewinds 0.2-8 s before its death with random timings, mutations, the policy or the sight-reader. GD is deterministic, so the first win is an exact 0-100% run. |
| Solver harvest (`solveharvest.py`, new) | Our fork of gdsolver (an MIT-licensed reachability DP over its own model of GD physics) solves each level outside the game in seconds to minutes. Our GD replays the plan on our 4-tick grid; a win is recorded as a demo. |
| Rescue (`rescue.py`, new) | When a solver plan dies late, the part before the death is real. It becomes the frontier, and our search finishes the level in GD. |
| Sight-reader (`sightread.py`) | Transformer (0.84M parameters) over the player and nearby objects, trained on every demo except the held-out and reserved levels. |
| Evaluation | `exam` (greedy % on held-out levels) and `assist` (interventions per minute: how often search must fix the model in the first 60 s). |
| Study (`study.py`) | Unattended experiment scheduler (training jobs + GD evaluations, ETA, kill switch). |
| Click rhythm (`rhythm.py` + the DP fork) | A soft preference for ~4.5 presses/s in both search and solver, not a hard cap. Solver demos: median 3.2 presses/s. |

Data flow: rated level → solver plan → replay in our GD (→ rescue if it dies late) → verified demo
→ generalist training → held-out evaluation.

## Where things stand (numbers as of ~21:30)

### Dataset: 216 training levels (was 62 at noon)

The solver harvest has tried 269 levels and kept 139 (52%). Yield is about 40-45 demos per hour,
up from 18/h this afternoon. ETA for the whole queue: Mon ~04:00.

| Tier | Demos / tried |
|---|---|
| easy | 17/28 |
| normal | 17/28 |
| hard | 19/28 |
| harder | 16/27 |
| insane | 13/27 |
| easy demon | 16/27 |
| medium demon | 11/27 |
| hard demon | 13/26 |
| insane demon | 8/26 |
| extreme demon | 9/25 |

Demons are nearly as easy for the solver as easy levels: Cataclysm, Sonic Wave, Nine Circles and
Jawbreaker all became demos; only insane and extreme demons drop to about a third. The old in-game search harvested 0 insane levels in 330 min.

Failed imports by where the plan dies: 27 before 10%, 29 at 10-50%, 63 at 50% or later.

**Rescue: 15 of the first 17 late failures became demos**, most in 0.1-3.5 min of search
(Promises 76% → 100%, fernanfloo 97% → 100%). 2 ran out of time (Whirlwind, Aquarius). This adds
about 25% on top of the solver's yield.

### Generalisation study (gen1, finished 21:23)

Six models, each evaluated on the 20 held-out levels (interventions per minute, lower = better):

| Model | Trained on | Interventions/min |
|---|---|---|
| E0 (Windows generalist) | 53 levels, 52k steps | **36.9** |
| T-n8 | 8 levels, 20k steps | 45.1 |
| T-n16 | 16 levels, 20k steps | 40.3 |
| T-n32 | 32 levels, 20k steps | 45.8 |
| T-all | 62 levels, 20k steps | 51.2 |
| T-c1 | 62 levels + 1 DAgger round | 47.2 |

What it says:

- **No model sight-reads yet.** None passes a single held-out level without help, and first-look
  scores are 2-3%.
- **More levels did not help at a fixed 20k steps.** T-all was worse than T-n32. The likely cause
  is under-training rather than "data doesn't matter": with the same number of steps, more levels
  means fewer passes over each one. E0 had 2.6x the steps and is the best. The next study must
  scale steps with data.
- **One DAgger round helped a little** (-4.0 int/min against T-all; the 95% interval still
  includes 0).

## Speedups made today

| Change | Effect |
|---|---|
| Native solving: the DP runs on Linux, the solver GD only exports the level | Stereo Madness solved in 6 s (75 s inside GD). |
| Press-grid phase in the fork (`--gridpressphase 0`) | Plans land on our 4-tick grid, so most import on the first replay (was 0 of 9). |
| Rhythm cost inside the DP (`--rhythm 32`) | Presses/s from 9.75 to ~3. |
| Import gives up after 8 replays without progress (was always 150) | Failed imports had taken 69% of the harvest's time; yield 18 → 35/h. |
| Solve cap 10 → 2 min, solver runs 6 levels ahead | Solves over 1 min gave 8 demos from 33 levels; yield 35 → ~45/h. |
| Rescue | +15 demos from the first 17 late failures. |
| Transformer layer written out + fp16 on RDNA2 | Training 5.4 → 7.6 steps/s. |
| One demo per level ID, reserved goal levels | Correctness fixes (Back On Track counted twice; Cataclysm was about to be trained on). |

## Future optimisations, ranked by expected payoff

### A. Getting to sight-reading (the goal)

1. **Retrain the generalist on all 216+ levels with steps scaled to data** (e.g. 100-150k steps),
   then run the held-out exam and the assist eval. This is the experiment the study was missing.
   Cost: hours of GPU, no GDs.
2. **Use the solver as a DAgger teacher.** `leveldp --start` accepts a start state. Given the state
   where the model went wrong, the DP can give the correct continuation in seconds, outside the
   game. That would make expert labels far cheaper than the current in-GD intervention search, so
   we could run many correction rounds instead of one.
3. **Train on solver demos only versus mixed.** Solver runs have one consistent style (rhythm-shaped,
   on-grid); random-search runs contain presses that don't matter (29.5% of press starts). Cleaner,
   more consistent labels may be easier to generalise from, even though cleaning alone did not help
   in archbench.
4. **Frame history or memory in the model.** It has no clock and no memory now; timing within a jump
   is unobservable. The `+history` archbench variants were never run.

### B. Harvest throughput

1. **Rescue the early failures too.** There are 56 failures at 0-50%. Frontier search from 0-50%
   costs more than from 80%, but our old harvest beat easy-harder levels in 3-11 min. Run the
   rescue with `--min-pct 20` once the late queue is empty.
2. **Run more rescue GDs.** The CPU is ~80% idle during the harvest; each rescue GD + trainer uses
   about 2 cores.
3. **Find and fix the solver's physics mismatches.** Log the object types near each place a plan
   dies; recurring ones point to gaps in gdsolver's model. Fixes in the fork raise the import rate
   where it's lowest (insane demons 8/26), and they could go upstream.
4. **Export the next level while the DP solves** (the export is ~17% of solve time), or run a second
   solver GD with its own prefix.
5. **Cache downloads and plans.** Rescue and re-solves fetch the same levels again.

### C. Evaluation and infrastructure

1. A cheaper eval: the assist eval takes ~1 h per model with 4 GDs; the greedy `exam` (first look)
   takes ~15 min and is enough to rank models coarsely.
2. Laptop housekeeping: `sudo pacman -Syu` (a partial upgrade broke clang and the system cmake),
   GitHub sign-in (`gh auth login`) so main can be pushed.
3. Commit regularly; today's work is uncommitted.

## What is running now

- **Solver harvest** (`runs/solver-harvest`): solver GD + our GD on port 27990 + DP at low priority.
  ETA Mon ~04:00.
- **Rescue** (`runs/solver-rescue`): one GD on port 27991 + one trainer, 5 levels left in its
  queue; it picks up new late failures while the harvest runs.
- Progress for both: `gdzero progress` or the *GDZero Harvest: Progress* icon. Stop both: the
  *GDZero Harvest: STOP* icon or `tools/linux/harvest.sh stop`.
- The study is finished; its 4 GDs are closed.
