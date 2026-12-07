# GDZero

Reinforcement-learning agent for Geometry Dash (GD 2.2091, Geode 6.1.0, Windows only).
A Geode mod (C++, `src/`) exposes the game to a Python PPO trainer (`trainer/gdzero/`)
running on the GPU (RTX 3080 Ti, CUDA PyTorch). Goal: beat levels from 0% in as few
attempts as possible, and eventually sightread unseen levels.

## Layout

- `src/main.cpp`: hooks (per-tick lockstep in `GJBaseGameLayer::processCommands`, instant
  resets, death/win capture, practice commands, checkpoint safety, turbo loop in
  `CCDirector::drawScene`, perf breakdown) and the controller used by the UI.
- `src/Observation.cpp`: player features + up to 96 nearby collidable objects; hazard-overlap check.
- `src/TrainerPopup.cpp`: pause menu **AI** button → panel with **Practice** / **Normal**
  (both train; Normal on a main level = campaign), Stop, **Watch AI** (real-time greedy
  play, `gdzero play`), **Watch best run** (real-time replay of the saved exact run,
  `play --replay`), Models folder, and a 22-cell campaign grid read from
  `<models>/<run>/campaign.json`.
- HUD (`buildHud`/`updateHud` in main.cpp): level + phase chip, progress bar (yellow =
  frontier reach, blue = part the AI has mastered via backplay, green = AI alone from 0%,
  white tick = best %), a description line and stats. Fed by the trainer's `MsgStatus`.
- `src/Net.cpp`, `src/Process.cpp`: Winsock client and trainer process launcher.
  **Compiled without the Geode PCH** (`SKIP_PRECOMPILE_HEADERS` in CMakeLists) so
  `winsock2.h`/`windows.h` include cleanly. Keep Windows headers out of other files.
- `src/Protocol.hpp` ⇄ `trainer/gdzero/protocol.py`: wire protocol. **Change both together
  and bump `kVersion`/`VERSION`**; the trainer refuses mismatched versions.
- `trainer/gdzero/`: `train.py` (PPO loop, async learner thread, frontier/backplay/exams,
  CLI flags), `actor.py` (CUDA-graph batch-1 inference), `model.py` (transformer over
  objects; `--arch mlp` experiment), `curriculum.py` (practice checkpoints + doomed-checkpoint
  removal), `exploration.py` (anti-repetition rewards, sticky exploration, distance records),
  `distill.py` (stitch practice segments into a 0-100% run, `Backplay`), `env.py` (TCP
  server), `fake_game.py` (cube-only stand-in game for tests), `search.py` (frontier search:
  persistent frontier in `<run>/frontier/<level>.npz`, rewind + timing mutations, per-mode
  random-explorer timings learned from exact runs), `verify.py` (`python -m gdzero verify`:
  replays every saved exact run in GD and checks it still wins).
- `tools/autopilot.ps1`: unattended training. Starts the trainer (hidden, below-normal
  priority, log in `trainer/runs/<run>.log`) and GD minimized + muted with launch args
  `--geode:gdzero-autopilot=true --geode:gdzero-level=<main level id>` (1 = Stereo
  Madness); the mod then opens the level itself, never pauses on focus loss, and renders
  at 1 fps (`--geode:gdzero-render-fps=N`). It also passes `--geode:gdzero-fast-visuals=true`
  (skip GD's particle/shader updates between drawn frames; visibility always runs, see the
  Clubstep entry; `-SlowVisuals` turns it off). Run `verify` after any mod change that could touch the simulation.
- `trainer/gdzero/campaign.py`: main levels 1-22 one after another; a passed exam marks a
  level beaten and the trainer sends `CmdLoadLevel` (the mod quits the level and opens the
  next main level). State in `<run>/campaign.json` (status todo/training/exact/beaten,
  best, AI best, backplay position so it resumes, `exact_minutes`/`beaten_minutes` of
  measured training, `exact_attempts`/`exact_inputs`/`exact_by`, exams).
- `<run>/journal.jsonl` (appended by `Campaign.log` via `Trainer._journal`): one line per
  milestone: level_start, frontier (every improvement: pct, method, attempts), exact (with
  per-level search counts), cloned (steps, seconds, input match), backplay, exam, beaten,
  skipped, network_reset, frontier_repaired. `python -m gdzero report [--run campaign]`
  (`report.py`) turns it into a Markdown summary, LaTeX rows for the architecture PDF's
  time table, frontier progress per 10% and search-method totals. **Use the report to
  update docs/architecture.tex instead of watching the training log** (cheap on tokens).
  Levels 1-10 predate both: their numbers in the PDF came from logs.
- Protocol v3: `ActionPayload.arg` (level ID for `CmdLoadLevel`) and `MsgStatus` (trainer
  → mod before an action, at most 4/s) carrying phase and progress for the HUD.
- Protocol v4: `MsgReplay` (trainer → mod before an action): one byte per decision *after*
  this one; the mod plays them without sending observations (no round trip), then asks
  again. Used for every known prefix (frontier, mutations, backplay). Cleared on reset.
- Protocol v6: `ActionPayload.arg` is 32-bit (online level IDs pass 65535; v5 crashed the
  trainer with a struct error on the first ladder level).
- **Ladder** (`--campaign ladder`, `campaign.Ladder`): rated online levels by tier from
  `trainer/levels/rated.json` (`python -m gdzero levels`: GD's own search API, most-liked order,
  random pages, ~78 per tier, platformer, two-player and Auto excluded; the mod also refuses a
  two-player level like a failed download, and the ladder drops unfinished picks no longer in the list; 10 tiers easy → extreme demon).
  Samples `--ladder-per-tier 5` per tier; a level fails when no full run is found within the
  tier's `--ladder-minutes` (or it isn't beaten within twice that); >= `--ladder-pass 0.6`
  beaten -> next tier, else another batch, `--ladder-rounds 2` then the ladder ends. State in
  `<run>/campaign.json` ("ladder": tier, round, history); events in journal.jsonl; the report
  has a ladder section. The mod downloads online levels with GD's client (`openLevelById`:
  ids 1-22 = main levels); 3 failed downloads -> main level 1 opens, which the trainer reads
  as "unavailable" and samples a replacement. Run: `tools/autopilot.ps1 -Run ladder -Campaign
  ladder -Sightread`.
- **Sight-reading** (`sightread.py`): one transformer for all levels, no time input, "held"
  feature zeroed (copycat shortcut), levels weighted equally, trained on every
  `runs/*/demos/*.npz`; saved to `runs/generalist/generalist.pt`. `--watch` retrains when new
  demos appear (autopilot `-Sightread`); `--curve 5,10,17` = held-out learning curve. The
  trainer gives every new ladder level one greedy attempt with it before searching
  (`SIGHT-READ ...%`, journal `sightread`, campaign row `sightread`).
- **Progress = time survived** (`search.progress_x`): the trainer sets `step.x = tick * 311.58/240`
  (normal-speed units). Frontier tests, rewards and the explorer all use it; frontier files
  derive x from their length. x stalled in Dash's sideways/leftward sections (GD's percent is
  x-based too, so percent would not have helped).
- Campaign levels start from a fresh network (`--fresh-net-per-level`, deferred while the
  learner thread runs); the level budget clock restarts when the exact run is found.
- `tools/experiment.sh`: one fake-game experiment (normal mode from scratch) with a one-line
  summary; see the research log below.

## How a level gets beaten from 0% (normal mode)

1. **Frontier** (go-explore in normal mode, `search.py`): the mod replays the inputs of the
   furthest real run from 0% so far (protocol v4, no round trips), either up to a random
   0.2-8 s before where it died (then the policy or the random explorer plays), or in full
   with one input edge in the last seconds moved by 1-3 decisions / a short tap added
   (`--frontier-mutate 0.15`; then random timings). A farther attempt becomes the new
   frontier (saved to disk). GD is deterministic, so the first attempt that wins *is* an
   exact 0-100% input sequence ("found an exact 0-100% run"); it is then replayed once
   step by step to record the observations for cloning ("recorded the run").
   Campaign: no full run after `--level-skip 45` min -> move on and come back later; the
   20-min `--level-budget` network reset only applies once an exact run exists.
2. **Clone + backplay**: that run becomes the demo. The policy is behaviour-cloned on it,
   then each attempt replays the demo up to decision k and the policy takes over; when it
   wins from k in 4 of the last 8 attempts, k moves back 1 s. k = 0 means the policy
   plays the whole level itself.
3. **Exams**: every 25 normal attempts (and after each backplay step) the policy plays
   from 0% greedily. A pass saves `beaten.pt`.

Practice-mode stitching (distill.py) still works on the fake game, but on real GD the
stitched Stereo Madness run **drifted at 2%**: GD's practice checkpoint restore isn't
bit-exact, so stitched inputs don't chain. Only normal-mode runs are trusted as exact demos;
a stitched (unverified) run is used only for behaviour cloning.

## Build

The VS Code CMake kit is *Visual Studio Community 2022 Release - amd64* (MSVC, not clang-cl).
From a shell, the Geode SDK and CLI aren't on PATH by default:

```sh
export GEODE_SDK="C:/Users/Adami/OneDrive/Documents/Geode"
export PATH="/c/Users/Adami/AppData/Local/Microsoft/WinGet/Packages/GeodeSDK.GeodeCLI_Microsoft.Winget.Source_8wekyb3d8bbwe:$PATH"
cmake --build build --config RelWithDebInfo
```

The build installs `adam-ibrahim.gdzero.geode` into the Steam GD `geode/mods` folder
automatically; GD must be restarted to load it. Python needs no build.

**Geode SDK patch:** MSVC rejects three `constexpr FileError(...)` constructors in
`$GEODE_SDK/loader/include/Geode/utils/file.hpp` (C3615). They were made non-constexpr
locally. An SDK update reverts this; re-apply it if those errors return.

## Testing

**Keep tests fast.** The user doesn't want to wait on long test runs. Pick the cheapest check
that answers the question, and escalate only if it passes:

1. **Seconds:** `python -c "import gdzero.train"` (syntax/imports), struct-size asserts in
   `protocol.py`, or a tiny tensor forward pass for model changes.
2. **< 1 min:** `tools/smoke.sh "<log regex>" [cap s] [trainer args]`. It uses 5 s fake levels
   (`fake --length 1500`), a small rollout, 200 cloning steps and exams every 5 attempts, and
   **exits as soon as the regex appears** (PASS) or on a traceback. Examples:
   `tools/smoke.sh "found an exact" 60` (8 s), `tools/smoke.sh "EXAM PASSED" 120 --arch mlp`,
   `tools/smoke.sh "moving on" 120 --campaign 300-301 --arch mlp`. Set `SMOKE_DIR` to the
   scratchpad.
3. **Minutes (only to compare ideas):** `tools/experiment.sh`, full-length levels. Run them in
   the background (`run_in_background`) and keep working; never sit waiting on them. Don't
   rerun a long experiment to re-check something a smoke test already shows.

Other ways to save time: start from saved demos/checkpoints instead of from scratch (copy
`<run>/demos/*.npz` into the test run and pass `--no-practice`), wait on events with
an early-exit loop, never a fixed `timeout`, and pass `--cpu` only when the GPU must stay
free (it is ~10x slower).

- Trainer changes: run against the fake game on a **non-default port** (the user's own
  trainer uses 27940), output into the scratchpad, e.g.
  `python -m gdzero train --run t --runs-dir <scratch>/runs --port 28xxx` and
  `python -m gdzero fake --port 28xxx --frame-skip 4 --levels 6 --first-seed 300`.
  `--first-seed 500+` gives unseen levels. Compare against a baseline run when tuning.
- The fake game must mirror mod semantics (e.g. checkpoints are placed at the end of the
  frame, after the requesting decision's ticks). Stitching depends on that.
- Mod changes can be exercised with `tools/autopilot.ps1` (ask first: it launches GD).
  GD's log with the perf line: `<GD>/geode/logs/Geode <date>.log`; Geode crash logs:
  `<GD>/geode/crashlogs`.
- `tools/experiment.sh` for A/B tests on the fake game; run 3 at a time at most (each pair
  is CPU-bound Python), on ports 281xx.
- Don't kill trainer processes you didn't start (the user may have one running from GD).

## Conventions and user preferences

- The user drives everything from inside GD (pause menu panel). Avoid workflows that need
  shell commands. Terminology: **Practice mode** and **Normal mode**, not "train/sightread".
- Defaults should be preset for fast training (turbo on, 5 FPS display, 4 ticks/decision);
  settings presets are applied once via `preset-version` in `$on_mod(Loaded)`.
- Checkpoints are saved atomically (`*.tmp` then replace); loading falls back to the newest
  good `update_*.pt` snapshot. Keep it that way: the trainer can be killed mid-save.
  On Windows a just-written file can be locked for a moment (virus scanner/indexer): use
  `search.replace_retry`, open `.npz` files with `with np.load(...)`, and never let a
  failed save crash the acting loop (it did once, on a frontier save).
- While the trainer is connected, GD's own death/complete handlers are skipped so bot
  attempts never touch the user's stats.
- **Never block GD.** The mod waits for each reply on the game thread; if the trainer's
  main loop blocks (e.g. joining the learner thread), GD stops pumping window messages,
  shows "Not Responding" and Windows kills it (happened once). The main loop must never
  wait on learning; the mod gives up after 15 s (`kRecvTimeoutMs`).
- The user works on this PC while it trains. Don't leave test processes running, keep
  heavy experiments off when asked, and use `--gpu-share` (learner duty cycle) when the
  user wants headroom. Background CPU-only tests still compete with games for the CPU.

## Research log

Newest last. Fake-game numbers come from `tools/experiment.sh` (8 min, one level each).

- **Sticky exploration + PPO ratio (Dec 6).** On real GD, sticky exploration was active on
  96% of steps (its window looked ~15 blocks ahead, and in practice every attempt starts
  near a wall). PPO used the mixed behaviour policy as its "old" policy, so clip fraction
  was 0.96 and learning stalled at ~20% in practice. Fix: ratio against pi_old with a
  truncated importance weight min(1, pi_old/mu), exploration only on 50% of attempts,
  0.75 s window. Practice best went 20% -> 100% (first practice completion after 6.8k
  attempts, ~1 h at 30% GPU).
- **Checkpoint churn.** The "died within 1 s of placing it" rule removed >3,600 checkpoints
  on Stereo Madness. Still converged; revisit if practice mode is used again.
- **Stitching vs real GD.** Three practice passes stitched (192-200 segments, ~5.4k
  inputs); the replay from 0% died at 2.0%. Practice restore is not exact -> frontier.
- **BC alone is weak.** Cloning a stitched run for 3000 steps only matched 81-93% of its
  inputs (mid-air actions of a stochastic policy are essentially unpredictable), and a
  greedy run from 0% derails at the first mismatch that matters (exams 8-40%). Backplay
  fixes this by training where the policy actually takes over.
- **Frontier on the fake game.** From scratch in normal mode: exact 0-100% run after 116
  attempts on level 302 (practice stitching needed ~400 practice attempts + verify).
- **GD hang.** Trainer main thread joined an 8-minute throttled BC job, GD waited 2 min
  per reply, Windows closed it. See "Never block GD".
- **Frontier on Stereo Madness (real GD).** Exact 0-100% run (5,083 inputs) found in
  ~700 normal-mode attempts, ~40 min, with the stitched run only used for cloning.
- **Round 1 A/B (fake levels 302-304, 8 min each, normal mode from scratch):**

  | setup | exact run found (attempt) | levels the AI beat alone |
  |---|---|---|
  | PPO only (`--no-backplay`) | none (best 32-63%) | 0/3 |
  | transformer + frontier/backplay | 3/3 (246, 599, 320) | 1/3 |
  | MLP (`--arch mlp`) + frontier/backplay | 3/3 (197, 386, 181) | 2/3 |

  Frontier is what makes levels beatable at all. The MLP finds runs and masters them
  faster (memorising one level is what backplay needs), so it became the default for new
  runs. The transformer stays for sightreading (generalising to unseen levels), where its
  set-based input should matter; test that later with `--first-seed 500+`.
- **Time input (features.py) = the breakthrough for beating a level.** Cloning without it
  plateaued at 75-96% of inputs matched; 30 min of backplay on Stereo Madness moved the
  take-over back only to 79% and the AI alone reached 1.9%. With sin/cos time features the
  MLP matched 100% of the 5,083 inputs in 29 s and **passed its first exam: Stereo Madness
  beaten from 0% by the AI**, about a minute after launch. Fake level: exam passed in 50 s
  with time input, none within 150 s without. Level-specific (muscle memory): turn off with
  `--no-time-input` for sightreading work.
- **Frontier explorer:** 50% of frontier attempts use random hold/wait timings
  (`--frontier-random`); 53 s vs 60 s to an exact run on fake level 303 (one sample, noise).
  Exams are skipped until a run exists.
- **Level budget:** `--level-budget 20` (min): not beaten in time -> fresh network, retrained
  from the saved exact run. Per-level models: `<run>/beaten_<level>.pt` (Watch AI loads it).
- **Architecture write-up:** `docs/architecture.tex` -> `docs/architecture.pdf` (MiKTeX:
  `%LOCALAPPDATA%/Programs/MiKTeX/miktex/bin/x64/pdflatex.exe`, run twice for the TOC).
- **Campaign smoke test:** levels 300-301 at length 1500: level 300 beaten by the AI and
  the trainer moved to 301 within 9 s.
- **Campaign, unattended (real GD):** levels 1-7 beaten from 0% by the AI, each passing its
  first exam right after cloning (cloning 2-29 s). Finding the run costs 700-2,000 attempts
  per level: search, not learning, is the bottleneck.
- **Search speed (Dec 6).** Profiling showed ~90% of every search attempt replayed the known
  frontier prefix, and half the wall time was the trainer round trip per decision.
  Protocol v4 `MsgReplay` (the mod plays known prefixes itself): 3,300 -> 10,300
  decisions/s, 0.7 -> 6 attempts/s; all 7 exact runs still replay to 100% (`verify`). Fast
  visuals (skip visibility/particles/shaders between drawn frames): 8,900 -> 11,700
  decisions/s in the verify run, still exact on all 7. Time Machine's frontier, lost by a
  restart, got back to 74% in ~10 min (first time: ~25 min). The frontier is now saved
  to disk, and the 20-min network reset no longer fires before an exact run exists.
- **Timing mutations (search.py) did not beat random timings.** Fake levels 302-304: exact
  run at attempt 169/164/286 with 40% mutations vs 180/81/46 without. Real GD (Time
  Machine): frontier advances per method were random timings 64, policy 38, mutations 27
  while mutations had 40% of attempts. Default cut to 15%. Random-explorer timings learned
  from exact runs needed flicker merging (raw median hold was 0.03 s: mid-air presses of a
  stochastic policy); merged: cube hold 0.23 s / wait 0.53 s, ship 0.27 / 0.45 s.
- **Multi-cube clones (src/Clones.cpp, Dec 6).** Extra GD instances scale (32 cores, the first
  instance lost ~5%), but the user prefers one instance with many cubes. All live cubes share x
  (constant horizontal speed), so x-triggered level changes stay consistent between them.
  Probe (`--geode:gdzero-clone-probe=N`): clones mirror player 1's update, postCollision,
  updateInternalActions, push/releaseButton and checkCollisions calls. First run: clones killed
  at tick 1 by GD's anticheat spike (ignored now). Second: exact until the first orb/pad/portal,
  then 3 of 4 died together: objects only have "activated by player 1/2" flags and clones shared
  player 2's. With a private used-object set per clone (EnhancedGameObject::activatedByPlayer /
  hasBeenActivatedByPlayer hooks): **4 clones stay identical to player 1 for whole runs of levels
  1-6** (0 drift, 0 deaths), player 1 still wins 14/14 (`verify`). Jumper (7) still drifts at
  tick 3788. Note: a mod rebuild can't be loaded by a second GD while another instance runs (the
  unzipped mod is locked): stop the campaign GD to test mod changes.
- **Branch-point clones (Dec 6).** Mirroring clones through the whole prefix cost ~15x
  (10,800 -> 700 decisions/s). Now clones are spawned only where the replay ends, as copies of
  player 1 (`loadFromCheckpoint` + `copyAttributes`; checkpoint alone drifted 12 ticks after the
  copy on Polargeist). Copies at tick 600 and 7000 stay exact on levels 1-6 (0 drift). The copy
  brought player 1's ghost-trail pointer along and crashed GD on Dry Out: the clone keeps its own
  trail, ghost effect off. With 16 clones: ~8,000 decisions/s.
- **Clones change the level for player 1.** Branching clones can fire global effects (toggle
  orbs, touch triggers), so a player-1 run found next to them may not replay alone: Clubstep's
  52.9% frontier really died at 29.7%, and the search sat there ~25 min (every prefix replay
  died before the branch point, so 0 clones ever branched). Fixes: player 1's run in a branched
  attempt is only a candidate (replayed alone before it counts), and a plain frontier cut that
  dies before its end repairs the frontier to the real part. With both: 29.7% -> 41.3% in ~2 min.
  The perf log line ends with clone counters (requests / branched / results).
- **Clubstep wasn't deterministic (Dec 6).** The level GD loads as 14 is "Clubstep (Cersia's Trap
  Remix)" (not the 1.9 Resources/levels/14.txt), with random triggers and platforms that start moving
  when they come into view. Replays of one input list died at 26-30% a few % of the time, and the
  search kept cutting its frontier back. Found with per-replay state fingerprints (same inputs ->
  first differing tick 3778, a landing pushed 1.4 units) and object snapshots: (1) GD re-rolls the
  layer's random seed on every reset, and random triggers also use the inlined `fast_rand` (state at
  GeometryDash.exe+0x90bfa8 and 5 other LCG states, found by scanning for `imul r32,[rip+x],214013`);
  the mod now sets m_randomSeed/m_replayRandSeed, srand and those states at every reset and before
  every tick. (2) updateVisibility activates objects; fast visuals ran it only before drawn frames
  (wall-clock timing). It now runs every decision (18% of the time: ~10,000 -> 8,600 decisions/s).
  After both: 303/303 replays of the same inputs identical. Saved runs 1-11 and 13 still win;
  Theory of Everything's dies at 49.2% (it relied on the old visibility timing; it was beaten
  already). A spinning-saw "fix" from the first hypothesis was wrong and removed. The frontier
  now needs 3 failed replays in a row before it is cut back (backups: `<level>.unreplayable-*.npz`).
  Diagnostic code (traces, divergence windows) is in the scratchpad copy only.
  Result: with the deterministic mod the frontier went 70% -> 100% in ~15 min; **Clubstep (demon)
  beaten from 0% by the AI after 93.8 min of measured training** (first exam right after cloning).
- **Campaign after determinism (Dec 6):** Electrodynamix (15) run found 5.9 min / beaten 6.1 min,
  Hexagon Force (16) 5.9 / 6.0 min (~1,100 attempts, exact run by random timings). Both passed
  the first exam right after cloning, as every level since Stereo Madness has. Search is still
  the whole cost. Journal + report added the same evening (see Layout).
- **Campaign 17-22 (Dec 6 night, journal data; full write-up and proposals in
  docs/results-2026-12-06.md):** 21/22 beaten. Full run found in 7.1 / 30.5 / 14.9 / 28.8 /
  26.8 min (17-21), beaten 10-20 s later each time (5/5 first exams). 26-45% of search time is
  stalls >1 min at single spots. Per search attempt on real GD: mutation 8.6%, random timings
  8.3%, policy 5.8% frontier-improvement rate (mutations aren't worse on real GD, unlike the
  fake game). Bug: `--level-budget` counts from level start, so levels with >20 min of search had
  their network scrapped right after the first cloning (18, 20, 21). Dash (22): stuck at 15.9%
  after 18 min / 4,965 attempts with 0.01% steps; suspected cause: progress = x (reward and
  frontier test) gives no credit in sideways/leftward/teleport sections of 2.2 levels
  (unconfirmed). Policy collapsed (entropy 0, hold 0) for ~2 min on entering Dash: weights carried
  over from the previous level.
- **Layout only (Dec 7): exact but not faster.** Removable decoration = decoration type, no
  group, not a collision block (1816): up to 18k of 27k objects on Fingerdash. Skipping
  `PlayLayer::addObject` crashed (particle decoration half set up, updateVisibility);
  `removeObjectFromSection` after setup crashed in resetLevel. Blocking
  `GameObject::activateObject` is safe (`verify` 1-21: same 20/21 as without, ToE is the old
  leftover) but 7.5k/6.3k/5.3k vs 8.1k/6.4k/5.6k decisions/s: GD's visibility pass still loops
  over every object in view. Opt-in only (`autopilot -LayoutOnly`). The perf line says player
  physics is ~1% of a tick and "other" (GD's update outside our timers: triggers, camera,
  progress, and every other installed mod's hooks; Mega Hack hooks update/postUpdate/
  updateVisibility) is 63-74%. Next: measure with the other mods disabled (user's choice), and
  if decoration still matters, strip it from the level string before objects are created.
- **Next ideas to test:** exact state save/restore in the mod (explore from just before
  the death instead of replaying the prefix: the remaining 98% of simulated decisions;
  also the basis for look-ahead search toward Cataclysm), backplay success measured greedily (sampling noise compounds over
  long takeovers), demo-state replay buffer for PPO (DQfD-style), LSTM/frame stacking for
  timing, curriculum by level difficulty, then sightreading tests on unseen levels toward
  Cataclysm.

## Status / start of next session (updated Dec 7, night)

- **Running unattended (started ~00:16 Dec 7):** ladder autopilot, run `trainer/runs/ladder`
  (log `trainer/runs/ladder.log`, port 27941, `--clones 0`), plus `gdzero sightread --watch`
  (log `trainer/runs/sightread.log`). Started at tier easy, first level Abc (244079); its
  sight-read was 2.5%. The main campaign (`runs/campaign`) is finished at 21/22 (Dash stopped
  by the user; the time-progress fix is untested on Dash).
- **Sight-reading baseline (Dec 7):** held-out learning curve on the 21 main-level runs:
  balanced accuracy on unseen levels 0.572 / 0.571 / 0.585 when trained on 5 / 10 / 17 levels
  (0.5 = chance). 21 levels is far from enough; the ladder's sight-read % per level is the
  real measure. Label noise (pointless mid-air presses in runs found by random search) likely
  caps the accuracy; cleaning labels is a candidate next step.
- **First thing to do:** `cd trainer && python -m gdzero report --run ladder` (ladder section:
  tiers passed, sight-read % by tier). Check `ladder.err.log` and `sightread.err.log`.
- **After any campaign run:** `cd trainer && python -m gdzero report` instead of reading logs.
  Paste its LaTeX rows into the "From level 11 on" table in docs/architecture.tex and recompile
  twice (MiKTeX path under Research log). Edit .tex with the Edit tool: bash heredocs have eaten
  `\\` row endings twice.
- **Unconfirmed fix:** `levelComplete` no longer leaves GD on the completion screen after a
  verify/replay win (the trainer disconnected -> resetLevel). Ask the user if it's gone.
- **Known leftovers:** Theory of Everything's saved exact run no longer replays (dies 49.2%,
  recorded before the determinism fix); re-record it if `verify` must pass on all levels.
  Clones are off: they can change the level for player 1 (see research log); re-enabling
  needs the candidate-verification path tested on real GD. The first attempt after a level
  load isn't seeded (no resetLevel yet): harmless so far.
- **Restarting the trainer alone doesn't reconnect GD**: restart both (stop GD you started,
  then `tools/autopilot.ps1 -Level <current>`; it starts GD only if none is running).
