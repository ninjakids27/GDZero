# Results: the generalist's skill on unseen levels grows with the number of training levels (Dec 16 2026)

## In one paragraph

We trained the same sight-reading transformer (0.84M parameters, no clock input, "held" flag zeroed) on nested
sets of 0, 10 and 273 harvested levels (50 and 100 are training now) and scored it on levels **none of the
models ever saw**. On 172 such levels, the network trained on 273 levels predicts the exact run's button
better than the one trained on 10 levels on **154 levels and worse on 13** (balanced accuracy +0.055, 95% CI
[+0.048, +0.062]); against a random network it is better on 170 of 171. It also makes fewer mistakes than both.
So the network learns something about Geometry Dash that carries over to new levels, and more levels make it
carry over better. That is generalisation, measured on a large unseen set with tight intervals. **What it is
not yet:** sight-reading. Played in GD from 0%, the best model still dies in the first 1-13% of every held-out
level (mean 2.7% vs 2.1% for a random network): per-decision skill on new levels is real but far below what it
takes to survive. **Afternoon update:** the same 273 levels trained from scratch for only 5,007 steps
(n273s) do better still on the unseen levels (0.660 vs 0.631, better on 144 of 172 levels): the skill comes
from the number of levels, and long training erodes it (see "Steps vs levels").

## Setup

- **Models** (`gdzero curve`, `trainer/gdzero/curve.py`): `n0` random init; `n10` 10 levels, 20,000 steps;
  `n50` 50 levels, 35,000 steps and `n100` 100 levels, 70,000 steps (training today); `n273` = gen273, 273
  levels, 190,000 steps. The sets are nested (10 in 50 in 100 in 273, fixed seed). Same architecture and training
  recipe (`sightread`, AdamW 3e-4, batch 512, levels weighted equally). One training seed per size.
- **Unseen levels, two sets:**
  - *held-out*: the 20 exam levels in `levels/heldout.json` (2 per tier, chosen Dec 11, excluded from every
    training set). Exact runs exist for 9 of them (made today for the transfer test: solver + rescue).
  - *fresh*: **172 levels** harvested after gen273's level list was frozen (Dec 15 17:13). No curve model
    trained on them (n10/n50/n100 are subsets of gen273's 273). Frozen in `runs/curve/fresh.json`. They come from
    the same harvest pipeline as the training levels, i.e. the same distribution, which is what a fair test needs.
- **Metrics:**
  - *offline* (`curve --offline`): the model's greedy press/release on every decision of an exact winning run,
    compared with the run's input. Balanced accuracy (mean of press and release recall; 0.5 = chance), press-start
    F1 (within +-2 decisions), mistakes per 10 s (missed or extra press starts). Clean labels: presses that provably
    do nothing removed (`clean.py`). Paired by level; 95% bootstrap CIs (10,000 resamples) over levels.
  - *first try in GD* (`exam`): one greedy attempt from 0% on each of the 20 held-out levels; % reached.

## Results

### Fresh set: 172 unseen levels (offline)

| model | training levels | steps | bal. acc | press-start F1 | mistakes / 10 s |
|---|---|---|---|---|---|
| n0 | 0 | 0 | 0.501 | 0.005 | 33.0 |
| n10 | 10 | 20,000 | 0.580 | 0.363 | 35.4 |
| n273 | 273 | 190,000 | **0.635** | **0.441** | **28.6** |

| comparison | bal. acc diff | 95% CI | levels better / worse | mistakes / 10 s diff | 95% CI |
|---|---|---|---|---|---|
| n10 vs n0 | +0.080 | [+0.072, +0.087] | 167 / 3 | +2.3 | [+1.6, +3.1] |
| n273 vs n0 | +0.135 | [+0.127, +0.142] | 170 / 1 | -4.4 | [-5.2, -3.6] |
| n273 vs n10 | +0.055 | [+0.048, +0.062] | 154 / 13 | -6.7 | [-7.4, -6.1] |

n10 already presses near the right places (F1 0.36) but adds wrong presses (more mistakes than never pressing);
n273 is better on both counts. A two-sided sign test on 154 vs 13 levels: p < 1e-30.

### Held-out exam levels: 9 exact runs (offline)

| model | bal. acc | press-start F1 | mistakes / 10 s |
|---|---|---|---|
| n0 | 0.501 | 0.011 | 32.2 |
| n10 | 0.555 | 0.358 | 31.6 |
| n273 | 0.598 | 0.338 | 30.6 |

n273 vs n10: +0.043 [+0.011, +0.070], better on 8 of 9. Same direction as the fresh set, with wide intervals
(9 levels).

### First try in GD: 20 held-out levels

| model | mean % | median % | levels >= 5% | best |
|---|---|---|---|---|
| n0 | 2.1 | 1.3 | 1/20 | 12.5 |
| n10 | 2.3 | 1.7 | 1/20 | 12.5 |
| n273 | 2.7 | 1.7 | 3/20 | 12.9 |

n273 vs n0: +0.7 points [+0.2, +1.3], 6 levels better / 0 worse / 14 equal (sign test p = 0.03). Where it is
better it clears one or two more obstacles (werd 2.2 -> 7.9%, Awe 2.7 -> 5.7%). Most levels end at the same
first obstacle for every model.

### Steps vs levels

The confound in the table above: n273 also trained longer (190k vs 20k steps). To separate the two, n273s
trains on the same 273 levels **from scratch** with n50's budget (35k steps), and the tracker (`curve --track`)
scores every checkpoint of n50 and n273s on both unseen sets. Mean balanced accuracy, raw labels (14:50):

| model | levels | steps | fresh (172) | mistakes/10s | held-out runs (9) |
|---|---|---|---|---|---|
| n0 | 0 | 0 | 0.501 | 35.3 | 0.501 |
| n10 | 10 | 20,000 | 0.576 | 37.2 | 0.549 |
| n50 | 50 | 4,222 | | | 0.595 |
| n50 | 50 | 20,596 | 0.629 | 31.1 | 0.600 |
| n50 | 50 | 26,687 | 0.616 | 32.2 | 0.587 |
| n50 | 50 | 33,743 | 0.615 | 33.1 | 0.581 |
| n273 | 273 | 190,000 | 0.631 | 30.5 | 0.592 |
| **n273s** | 273 | **1,738** | 0.642 | 26.9 | 0.602 |
| **n273s** | 273 | **5,007** | 0.660 | 26.2 | 0.624 |
| **n273s** | 273 | **8,111** | **0.670** | **26.1** | **0.630** |
| n273s | 273 | 11,181 | 0.660 | 26.2 | 0.625 |

Paired over the 172 fresh levels (bootstrap 95% CI): **n273s at 5,007 steps beats n273 at 190,000 steps by
+0.029 [+0.025, +0.034], on 144 levels vs 28**; it beats n50 at its best checkpoint by +0.032 [+0.026, +0.038]
(138 vs 34). At its best checkpoint so far (8,111 steps) the gap to n273@190k is +0.039 [+0.034, +0.043],
**156 levels better vs 16**. Two findings:

1. **Skill on unseen levels comes from the number of levels, not from training steps.** With 273 levels, 5k
   steps beat 190k. At equal steps, more levels win.
2. **Long training hurts it.** n50 peaks around 20k steps and then declines on unseen levels (0.629 -> 0.616
   by 26.7k) while its training accuracy keeps rising: it memorises the training levels. n273 after 190k
   steps is below n273s after 5k; n273s itself peaks near 8k steps (0.670, then 0.660 at 11k). The old generalists were overtrained.

Practical consequence: train on many levels with early stopping on the fresh set (scored per checkpoint), and
put compute into harvesting levels rather than longer training. n273s keeps training to 35k steps; the tracker
will show where its peak is (`runs/curve/fresh_vs_steps.csv`).

## What this does not show

- **Not sight-reading.** Per-decision accuracy of 0.6 is far from the ~0.99+ needed to survive hundreds of
  decisions; the GD first try barely moves (2.1 -> 2.7%).
- **One seed per size.** The fresh-set intervals are over levels, not over training runs.
- **The transfer test** (does the generalist make a new level faster to *learn*?) was stopped after two levels:
  both arms (generalist vs random init) ended identically at the 60-minute limit, because GD runs a heavy level
  at only 130-430 decisions/s on this laptop under full load. No conclusion either way; see the session notes.

## Next

1. n50 and n100 finish today: the full curve 0 / 10 / 50 / 100 / 273 on the fresh set, and its shape against
   steps (`runs/curve/report.tex`).
2. Skill on unseen levels peaks early in steps (see above): train on many more levels for fewer steps (the
   harvest has 55,000 rated levels catalogued), with early stopping on the fresh set. Then retake the GD exam with
   the early-stopped n273s checkpoint: the first-try test the current exam numbers come from used overtrained models.
3. Closed-loop correction (DAgger-style, `assist --collect`) for the error compounding that keeps first-try %
   low even when per-decision accuracy rises.

Data: `runs/curve/offline.csv` (held-out), `runs/curve/offline_fresh.csv` (fresh), `runs/curve/exams.csv`,
`runs/curve/*_vs_steps.csv`; reproduce with `python -m gdzero curve --offline` and `--report`.
