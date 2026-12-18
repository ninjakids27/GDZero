# GDZero

Reinforcement-learning agent for Geometry Dash (GD 2.2091, Geode 6.1.0; Windows, and since Dec 12
the Linux laptop: GD under Proton, see README "Linux" and the status section).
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
- `trainer/gdzero/plot.py` (`python -m gdzero plot`): progress charts for the PDF,
  `docs/figures/progress3d.pdf` (tier x n-th level of the tier x minutes to beat, log) and
  `progress2d.pdf` (one panel per tier; no cross-tier trend line, easier levels would pass for
  "faster"). Reads `campaign` + every run with a ladder in campaign.json. Rerun it and recompile
  the PDF after ladder/demon runs.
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
  (`SIGHT-READ ...%`, journal `sightread`, campaign row `sightread`). It is also a frontier
  explorer (`--frontier-sight 0.25`, taken from the policy's share; journal `by: sight-reader`),
  reloaded at each level start and every 500 attempts: the one part of search that improves
  from level to level (the transfer the progress charts should show).
- **Progress bars** (`progress.py`, `python -m gdzero progress [--watch]`): ASCII bars per recent run
  (harvest: harvested+failed of the shard's whole list, from campaign.json `pool_total`; the current
  level's search minutes vs its tier limit `tier_minutes`; best run %) and for `runs/archbench.log`
  (folds done, minutes left). Harvest trainers also log `[progress] ...` once a minute and send the same
  line to GD's HUD description; GD's "levels X/Y" counts harvested levels in harvest mode.
- **Architecture benchmark** (`archbench.py`, `python -m gdzero archbench [--arch NAME|JSON]
  [--seeds N]`, `--list` = leaderboard): the standard offline test for a network design. Every
  saved exact run (`sightread.find_demos`, sight-reader inputs), 5-fold split *by level* with a
  fixed split seed (each level scored by a network that never saw it), same budget for every
  arch (2,000 steps x 512, AdamW 3e-4). Scores: mistakes per 10 s (missed/extra press starts,
  +-2 decisions; main score, lower = better), onset F1, reach (share of the run before the first
  mistake; harsh, ~0 now), balanced accuracy, params, batch-1 ms/act. Results append to
  `runs/archbench/results.csv` with the level count: compare only rows with the same levels and
  steps. A proxy: random-search runs contain presses that didn't matter. The real test stays the
  sight-read exam in GD. Add a new architecture to `model.build_model` and `archbench.LINEUP`.
  New Dec 11 (docs section "A theory of the GD problem"): transformer options `fourier=6` (hitbox
  edges + multi-scale sin/cos of edges and time-to-reach, `model.FourierEdges`) and `film=True`
  (mode flags player[2:13] scale/shift object tokens), and `arch="raster"` (`GDRasterNet`: objects
  drawn into a 7-channel 48x54 egocentric grid of 15-unit cells with soft edges, small CNN). The
  demos stay in RAM and training uses bf16 (`--gpu-mem GB` caps memory next to the harvest).
  **Don't run it next to the 4-GD harvest:** Dec 11 it took ~10 min per fold there, filled GPU
  memory to 11.7/12 GB and a harvest trainer missed GD's 15 s reply limit twice (GD reconnected).
  No baseline numbers yet: run `archbench --seeds 2` while the harvest is stopped.
- `--ladder-start easy-demon` starts a new ladder at that tier (ignored once campaign.json
  exists). 50-demon run: `tools/autopilot.ps1 -Run demons -Campaign ladder -Sightread
  -TrainerArgs "--clones 0 --ladder-start easy-demon --ladder-per-tier 50"`. More levels of
  one tier: `python -m gdzero levels --tiers easy-demon --pages 20 --max-page 150` (merges).
- A ladder level is "unavailable" only when GD falls back to main level 1; any other level
  (opened by hand) just gets the requested level asked for again (Dec 7 a hand-opened level
  dropped Fluorescent, restored to todo).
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
  `%LOCALAPPDATA%/Programs/MiKTeX/miktex/bin/x64/pdflatex.exe`). Since Dec 11 citations live in
  `docs/references.bib` (natbib, plainnat, `\citep`/`\citet`): build = pdflatex, `bibtex architecture`,
  pdflatex twice. Cite every outside idea; check new .bib entries against arXiv/publisher pages.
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
- **Search-speed work (Dec 7 evening; PDF subsection "Where search time goes").**
  1. *Measured:* perf medians over 5,513 lines: 6,200 decisions/s, 2 attempts/s, **99% of
     decisions replay known prefixes**, "other" (GD update outside our timers, incl. other mods'
     hooks) 81%, trainer 7%. Search = re-watching the frontier from 0% every attempt.
  2. *Tools:* `tools/restore-probe.ps1 -Percent 50` (mod `--geode:gdzero-restore-probe=P` during
     `verify`: save at P%, finish, restore, replay the rest, log first differing decision; verify's
     WON = the restored half wins). `tools/bench.ps1 -Name X [-TrainerArgs ..] [-GD ..] [-Port ..]`
     (fresh run on main 15-17, sight-reader + clones off, stops when all have an exact run or 45
     min; per-level `exact_minutes` from campaign.json). `tools/training-gd.ps1` -> `C:\GDZero-GD`
     (hard-linked GD, only GDZero + node-ids; **rerun after every mod build**, it copies the
     .geode). `autopilot -Instances N` + `--ladder-shard k/N`. Autopilot GDs skip
     `AppDelegate::trySaveGame` (shared save files).
  3. *Restore probe: bit-exact* on all 20 levels (ToE's run is stale): x, y, yVel, on-ground equal
     on every decision of the restored half, all win; only the cube's visual rotation differs.
     Probe snapshots were taken grounded + button released. (Old stitching drift = player copy
     without copyAttributes + unseeded randomness.) Probe bugs fixed on the way: state not reset on
     a new level (init), off-by-one in the comparison.
  4. *Bench round 1 (3 side by side, v6 mod):* Electrodynamix exact run: clones16 4.3 min,
     nomods (training GD) 4.2 min (then Hexagon Force 9.3, Blast Processing 3.9 min); base trainer
     **crashed** at 5 min on `os.replace(campaign.json)` PermissionError (bench.ps1 polls the file)
     while behind both (79% at 5.1 min vs 91%/96% at ~3.9 min). Fixed: Campaign.save uses
     `search.replace_retry` and never raises. Rerun as `bench-base2` (the crashed run stays
     in `runs/bench-base`, log `runs/bench-base.log`). nomods GD ran
     ~10,000 decisions/s vs ~7,100. clones16 on Hexagon Force: 23 mismatches of 60 verifications
     (clones change the level; verification catches it). bench.ps1's decisions/s line can read the
     wrong GD's log when two GDs share a folder (started in the same second).
  5. *Protocol v7 snapshot search (`--snapshots N`, default 0).* `CmdSnapshot` with a prefix reply:
     the old snapshot is dropped at once; the mod saves (createCheckpoint + hidden PlayerObject via
     copyAttributes) in the postUpdate where the replayed inputs run out, only if the button is
     released (trainer trims the cut to a release) and **grounded or flying** (see 7). Every reset
     cancels a pending request. `CmdRestore` in a terminal reply: the reset puts the checkpoint
     **directly into m_checkpointArray** (NOT storeCheckpoint), sets m_isPracticeMode for that one
     resetLevel, removes it again, copyAttributes back, tick = snapshot tick, new episode. Trainer:
     restores for N attempts while the frontier is unchanged and nothing else is due; a restored
     attempt must have tick == len(prefix)*frame_skip (else counted `restore_wrong_tick`, played,
     ignored); it sets `_bp_episode` (end-of-attempt bookkeeping only runs for it: first version
     silently dropped every restored improvement) and `_branch_ep`, so farther runs are candidates
     replayed from 0% (journal `by: verified branch`). Off with clones. Fake game mirrors all of it
     (fake level 300 length 20000: exact run 63 s -> 40 s, one sample, 0 mismatches).
  6. *First GD runs hung:* GD crashed in GJBaseGameLayer::preUpdateVisibility -> CCNode::addComponent
     (null): storeCheckpoint in practice mode adds a checkpoint diamond to the level per restore;
     releasing an old snapshot freed it while the level still drew it. A crash shows as GD idle
     (0% CPU, "responding") with a `GeodeCrashHandlerWindow` waiting for a click and the trainer
     idle in recv; check `<GD>/geode/crashlogs`. Fixed by the direct array insert. Debug aids:
     py-spy for the trainer (`C:/Users/Adami/AppData/Roaming/Python/Python313/Scripts/py-spy.exe
     dump --pid N`); test mod builds in `C:\GDZero-GD` because a GD started from the Steam folder
     can't unzip a new build while another GD from that folder runs ("Failed to unzip ... Access
     is denied" -> GDZero not loaded, GD sits in the menu).
  7. *After the crash fix (Electrodynamix, training GD, 2.5 min):* ~8 attempts/s (was ~2), 1,100
     restores, no crash, but 18 mismatches of 104 verifications. Grounded-or-flying snapshots: 17 of
     76, no better. **Probe on Electrodynamix at 25/30/35%:** 25% exact; 30% no qualifying point;
     35% (decision 1700) differs from decision 1 after the restore (yVel 3.88 vs 2.99, airborne):
     a ship restored mid-flight is not exact. Snapshots now **on the ground only, all modes**.
  8. *Ground-only, 3 min:* 81 snapshots of 504 cuts, 451 restores, 5 mismatches of 34
     verifications, all at 33.6-35.4% of Electrodynamix (some level state there isn't restored by
     GD's checkpoint; verification catches it, the frontier stays real). **Not faster yet:** 41.5%
     at 3 min vs ~64% for bench-base2 (5.4 vs 3.2 attempts/s). Causes: few cuts qualify (most
     attempts still full replays, 97% of decisions replayed), and 8 attempts from one identical
     state lose the variety of a fresh random cut (0.2-8 s before the death) per attempt.
  9. *Bench round 2:* `bench-base2` (alone for its second half): exact runs 6.1 / 7.5 / 8.0 min on
     15/16/17 (Dec 6: 5.9/5.9/7.1), 0 prefix deaths. Round 1 nomods: 4.2 / 9.3 / 3.9 (total 17.4
     vs 21.6). clones16: 4.3 on 15, no run on 16 within 45 min (23/60 candidates mismatched).
     One sample per level: suggestive only.
  10. *Snapshot search v2 = protocol v8 (built, Dec 7 evening).* `CmdSnapshot` arg = (slots << 16) |
     window decisions: during the next full prefix replay the mod saves up to `slots` grounded +
     released states spread over the last `window` decisions before the replay ends (`SnapSlot`
     array in `Agent`, `maybeTakeSnapshot` in postUpdate). `CmdRestore` arg = slot (mod takes it
     modulo the slots taken). Trainer (`--snapshots N --snapshot-slots 8`): a plain rewind cut
     0.2-0.5 s before the frontier's end with a window of min(8, 1 + fails/40) s; then N attempts
     restore a random slot (prefix = frontier.actions[:tick/fs]); restored runs are candidates
     verified from 0%; snapshots switch off for a level when >30% of >= 10 verifications mismatch.
     Fake game mirrors it (level 300 len 20000: 32 s vs v1 40 s vs none 63 s). **Real GD
     (Electrodynamix, training GD, --snapshots 24): exact run in 3.5 min** (base2 6.1, nomods 4.2;
     one sample), 559 snapshots, 1,468 restores, 11/63 verifications mismatched, no crash.
     Not benched on 16/17 yet. Not default yet (`--snapshots 0`).
- **Legit model (Dec 7 night; the user's definition, see memory "legit-model-goal").** The model
  that counts has **no time input** (sees player + objects only), the held flag zeroed, the
  sight-reader's architecture (`sightread.CONFIG`, transformer 0.84M), and is one model in two
  networks: the generalist (`sightread --watch`, all levels) + a per-level copy fine-tuned on the
  level (`beaten_<level>.pt` = the adapter). Search/snapshots/demos/backplay are only teachers; a
  level is beaten only by a greedy 0-100% exam of the network. Time-input (MLP) results are
  engineering baselines, not progress. Implemented as `train --legit`: forces that architecture,
  zeroes player[15] on every observation and in demos (`sightread.prep_player`), every new level /
  budget scrap starts from `runs/generalist/generalist.pt` (`Trainer._new_network`; random if
  missing or another architecture), `--level-budget` default 60 min instead of 20. Smoke (fake,
  random init): exam passed in 12 s. First real run: `runs/legit` (main levels, the 21 campaign
  exact runs copied in as demos, so it goes straight to clone -> backplay -> exams).
  **First result: Stereo Madness beaten legitimately** (greedy 0-100%, no time input) after
  9.8 min of measured training. Cloning can't reach 100% without a clock, so it ran all 20,000
  steps (528 s, 98.3% of inputs matched; the time-free MLP of Dec 6 plateaued at 75-96%).
  Exams 10.8 / 6.5 / 10.8 / 16.3 / 9.6 / 9.6%, then a pass while backplay was only at 81%.
  Back On Track beaten too (11.2 min measured; first exam 81%, then 13-95% swings for ~25 min:
  PPO updates flip early inputs; candidate fix: keep the best-exam weights). Done since:
  Polargeist beaten (20.1 min; 46 exams, most dying at 1.6/3.3/5.9%: the *start* of the level
  degrades while backplay trains only after k; candidate fix: some takeovers at random points
  in [0, k], or the best-exam weights). Levels 1-7 all beaten legitimately, minutes of
  measured training (BC ~9 min each not included): 9.8 / 11.2 / 20.1 / 21.3 / 19.3 / 9.1 / 12.4.
  Done since:
  BC stops after 3,000 steps without a 0.1% gain (--legit only; the running trainer predates it).
  Idea if cloning time matters: stop BC early when accuracy plateaus (legit runs never hit 100%).
- **Harvest speed (Dec 11 evening; standing order from the user: always look for speedups).**
  4 harvest GDs ran at only 220-4,700 decisions/s (one GD alone: ~10,000), waiting on their trainer
  50-60% of the time, CPU 82-90%, GPU 88-95%. Causes and fixes, measured from GD's perf lines:
  (1) `archbench` at normal priority spun ~16 cores (torch's default CPU threads busy-wait, sharing
  hyperthreads with the GDs; idle priority didn't help): it now uses 2 threads, below-normal
  priority, fp16->fp32 on the GPU. (2) Harvest learners: `--gpu-share 0.25` (in harvest the policy is
  only one explorer). (3) **Acting on the CPU** (`--actor-device auto`, = CPU for the MLP): batch-1
  latency CPU 0.32 ms median / 0.49 ms p99 vs busy GPU 0.77 / 10.9 ms. One GD went 900 -> 2,600
  decisions/s, trainer share 55% -> 12%. The transformer stays on the GPU (CPU 3.0 ms median vs 1.5).
  (4) Adaptive harvest limit: Vitality ii failed at 95.6% and GD12 at 91.1% after their full tier
  time; now a level whose best run reaches `--harvest-extend-pct 80` gets twice the time. Their saved
  frontiers (`runs/harvest-k/frontier/`) could be revisited later (failed rows aren't resampled).
  Still open: GPU contention for the sight-reader explorer while a benchmark runs; more GD
  instances once the CPU has room (it's at ~65% now).
- **Demo label cleaning (Dec 12, `clean.py`, `python -m gdzero clean [--export RUN]`).** A hold
  segment is a no-op (label -> 0) when, from 1 decision before to 2 after, the player is a cube or
  ball, airborne, no orb/dual, gravity unchanged and in pure free fall (y velocity monotone, change
  <= 0.09/decision, y continuous). Verified in GD: cleaned copies exported to a scratch run and
  replayed with `verify` (GD on port 27970). Rule v1 (no velocity check) broke 44/49 runs: a
  landing or orb *inside* a decision's 4 ticks is invisible in the per-decision observations
  (jump on landing). v2 (monotone) broke 1/49 (Destiny 92.9%): bisecting segments in GD found a
  drop orb fired by a held press (vy -0.06 -> -1.0, along gravity, orb flag never set). v3 (size
  bound): **48/48 cleaned runs win** (ToE stale as always), 22,077 -> 15,558 press starts
  (29.5% provably no-ops; Stereo Madness 971 -> ~400). `DemoSet(clean=True)`, `sightread --clean`,
  `archbench --clean` (train) / `--score-clean` (score only presses that can matter; compare only
  rows scored the same way). Bisect helper idea: clean a subset of segments, verify, halve.
  **Result (archbench, 50 levels, 1 seed, scored @clean): raw-trained 30.5 mistakes/10s, F1 0.468,
  bal-acc 0.611; clean-trained 30.6 / 0.430 / 0.603: no gain.** Label noise isn't what limits
  sight-reading; the generalist stays on raw labels. (Scored on raw labels the same net reads 45.)
- **Sight-reader explorer on the CPU (Dec 12).** Harvest GDs ran 300-2,000 decisions/s with the
  trainer at 50-75% of GD's time; py-spy on one trainer: 86% of the main thread in
  `Stream.synchronize` of the sight-reader's GPU actor (the CUDA graph of the transformer, created
  on the GPU regardless of `--actor-device`). Batch-1 latency under harvest load: GPU 12.7 ms median /
  37 ms p99, CPU (2 threads) 3.1 ms, CPU with the object rows trimmed to the filled ones 2.4 ms
  (`Actor.trim`, transformer only, identical outputs to 1e-7). `--actor-device auto` = CPU for every
  acting network now, the sight-reader included. Also: autopilot `-Sightread` no longer starts a
  second watcher when one runs (two overwrite generalist.pt).
- **Held-out sight-read exam (Dec 12, `exam.py`, `python -m gdzero exam --port 27970`; `--list` =
  the curve).** The generalist plays each of the 20 `levels/heldout.json` levels once, greedily, in
  its own GD (launch one with the autopilot args, `--geode:gdzero-port=27970`, first level
  62865428; ~45 s per level, mostly downloads). Results append to `runs/exams/heldout.csv` with
  the generalist's steps and level count: **the measure of the goal**. Baseline (generalist 44,000
  steps, 27 levels): **mean 2.3%, median 1.4%**; best Distant Horizon (easy) 16.9%, most die in the
  first 1-3%. Its *training* balanced accuracy is 0.90 vs ~0.6 held out: it memorises levels; more
  levels (harvest) and less label noise (clean.py) are the levers. Rerun after each big retrain.
  Diagnosis on 12 harvested levels the generalist never saw: it *does* press near real presses
  (max p in [-6, +2] around an onset > 0.5 for 73%), so "spread-out timing probability never crosses
  0.5" is not the failure. It also presses where the run didn't: cube on-ground frames >= 8
  decisions from any press: 13% pressed; airborne 30% (harmless); on 6/12 levels the first such
  ground press comes in the first 4% of the run, matching exam deaths at 1-3%. Offline numbers
  can't say which press is fatal; on-policy correction (DAgger-like, GD tells what kills) is the
  principled fix for this compounding error.
- **sightread --watch kept every demo on the GPU** (~2 GB with 50 levels): with 4 harvest GDs and
  archbench the card hit 11.7/12 GB and 100% utilisation and GD itself crawled (6-1,000
  decisions/s, "other"/visibility ~100%: GD renders on the same GPU). The watcher now keeps demos in
  RAM, trains in bf16 and uses 2 CPU threads (6.9 GB after the restart).
- **Unseen-level skill vs training levels (Dec 16, `curve --offline/--track`, docs/results-generalization-2026-12-16.tex).**
  Offline scoring (greedy per-decision vs exact runs) on the "fresh" set = 172 levels harvested after gen273 froze its
  273 (unseen by every curve model; runs/curve/fresh.json): bal-acc n0 0.501, n10 0.580, n50@20.6k steps 0.633, n273@190k
  0.635; n273 beats n10 on 154/13 levels (+0.055 [+0.048, +0.062]). GD first try on the 20 held-out: 2.1 / 2.3 / 2.7%.
  Real, data-driven transfer, far from sight-reading. Open (running): does it saturate at ~50 levels or did long
  training cost n273 skill? n273s = 273 levels from scratch at n50's 35k-step budget, tracked per checkpoint.
  The transfer test (A generalist vs B random init) was stopped: at 130-430 decisions/s on heavy levels (heat-limited
  laptop) 60 min per level ends every level censored and tied.
  **Steps vs levels (14:15):** n273s (same 273 levels, from scratch) at 5k steps scores 0.660 on fresh vs n273@190k 0.631
  (144/28 levels better); n50 peaks ~20k steps then declines (0.629 -> 0.616). Skill on unseen levels comes from the number
  of levels; long training memorises. Use early stopping on the fresh set (`curve --track`) and harvest more levels. Laptop under full load: CPU 93 C at 2.5/4.9 GHz, dGPU
  junction 97-98 C; training ~4 steps/s instead of 6.8. GD itself leaks (~0.45-1.2 GB/h per long-running GD):
  memwatch recycles harvest/rescue GDs above 3 GB.
- **Next ideas to test:** exact state save/restore in the mod (explore from just before
  the death instead of replaying the prefix: the remaining 98% of simulated decisions;
  also the basis for look-ahead search toward Cataclysm), backplay success measured greedily (sampling noise compounds over
  long takeovers), demo-state replay buffer for PPO (DQfD-style), LSTM/frame stacking for
  timing, curriculum by level difficulty, then sightreading tests on unseen levels toward
  Cataclysm.

## Status / start of next session (updated Dec 12, ~20:30)

- **Dec 16: start long jobs only through `tools/linux/job.sh start NAME CAP [--keep-children] CMD`** (own systemd
  unit in `gdzero.slice`, all jobs capped at 26 GB together; `job.sh status`). Dec 15 23:02 the OOM killer took the
  gen273 training (11.7 GB, demos in RAM) and systemd stopped VS Code's whole scope, where every job had been started:
  VS Code closed, all jobs died. `harvest.sh start` / `retrain.sh start` use job.sh. `--keep-children` for jobs that
  start GDs (all our GDs share one wineserver). `leveldp` runs in its own 10 GB scope (`gdsolve.memory_capped`).
  `gdzero memwatch` (unit gdzero-memwatch): runs/memwatch.csv per minute, anonymous memory per unit (`--report`:
  growth per hour = leak check); stops gdzero-train-* under 3 GB available. sightread memory-maps demo objects from
  `runs/.demo-cache` (anon 11.7 -> 1.4 GB, same speed; give the unit cap room for the page cache or it thrashes)
  and checkpoints model + optimizer every 10 min. Reports: `gdzero texreport X.md` -> .tex; curve/study/transfer
  write .tex next to .md (the user reads LaTeX). **PDFs on the laptop:** `~/.local/bin/tectonic -X compile X.tex` (Tectonic 0.17,
  no root; runs BibTeX itself; first use downloads packages). texreport makes paths breakable, wraps wide tables, keeps
  hand-numbered headings. **Disk:** gdsolver writes two identical trigger traces per level (up to 11 GB each);
  `tools/linux/compact-solver.sh` (lossless: drops the duplicate after cmp, zstd > 5 MB, skips folders touched < 1 h)
  took runs/gdsolver 302 -> 64 GB Dec 16. Rerun it now and then (no timer installed). Since 16:43 solveharvest calls `gdsolve.prune_level_dir` after each
  level (keeps the plan, logs and files < 64 KB; `gdsolve.prune_tree` sweeps old folders): 57 GB freed, ~0.5 MB/level.
  **Rescue A/B** (`gdzero rescueab setup|run A|B|report`, runs/rescue-ab, nested so its demos don't enter training):
  random timings vs the generalist as the frontier explorer on 23 rescued levels; question = does the model speed up
  harvesting yet (Dec 11-12 the old generalist was on par with random timings per attempt).
  **Test set (Dec 16, `levels/testset.json`):** the 172 fresh levels frozen, seeded split 132 `test` (report only) /
  40 `val` (early stopping). `sightread.find_demos`/`training_demos` exclude them (and heldout/reserved) unless
  `include_test=True` (only scoring, e.g. `curve.fresh_demos`). 323 trainable levels at the freeze; new harvests add more.
  **autotrain (Dec 16, `gdzero autotrain [--status]`, job `train-generalist`):** every 50 new trainable levels a fresh
  generalist on all of them, validated every 1,000 steps on the 40 val levels, stops after 6 evals without gain, keeps
  the best; published to runs/generalist/generalist.pt only if val beats runs/generalist/val.json (old file kept as
  generalist.before-roundN.pt); test score per round in runs/autotrain/rounds.csv + report.tex. Resumable.
  Round 1 (324 levels): val 0.682 / test 0.689, published; round 2 (375): 0.671 / 0.677, not published.
  **Closed-loop RL (Dec 17, `gdzero rl [--gd] [--status]`, `rl.py`, job `rl`, port 27997, dir runs/rl):** one shared
  network from the published generalist plays training levels in its own GD (visits of 6 min, least-visited level first):
  greedy first look from 0% per visit, then 4 s segments starting at random points of the level's exact run (GD replays the
  prefix; 85% restart from v8 snapshots) or at 0%; reward +0.02/decision alive, -1 death, +1 win, survived segments
  bootstrapped. PPO in a learner thread on the GPU + cloning anchor (bc-weight 0.5 on all training demos), value-only
  warm-up for 3 updates, rejects updates that leave non-finite weights (a fake-game run from random init went NaN once
  at lr 3e-4; not reproduced). Learner pauses while thermal.json GPU >= 92 C; the unit must NOT be named train-* (memwatch
  would freeze a GD-connected process). Restarts its GD above 3 GB or on disconnect (180 s socket timeout). **Measure:**
  held-out exam (20 levels of heldout.json, greedy from 0%) at start and every 120 min -> runs/rl/exams.csv; also
  visits.csv (first looks), updates.csv. Fake-game check: random init, segment survival 5% -> 30-40% in 63 updates.
  The real NaN cause: a 1-sample last minibatch (advantage std = NaN); tails < 64 are skipped now. First GD run (Dec 17,
  220 updates, 17 levels): segment survival rose within the visit on 13/17 levels; exam at start 2.13% mean.
  **archtest (Dec 17, `gdzero archtest [--status]`, job train-archtest):** base vs held+history vs big (4.1M) on the frozen
  split, trained like autotrain, test on 132 levels; held+history is scored with its own previous press as held input.
  Stopped mid-"base" (7,500 steps, val 0.669); rerun starts that variant over. Ceiling check: two different winning runs
  of the same level agree at bal-acc 0.80 mean (30 levels), so ~0.80 is a practical ceiling for this score.
  **Stopped Dec 17 ~23:20 by the user (done for the day):** rl, train-generalist, train-archtest, harvest + rescue. To
  resume: `harvest.sh start` (with the GDZERO_HARVEST_ARGS level file as before), job.sh start for autotrain / rl /
  archtest. Plan agreed next: finish archtest, then pause harvest and run RL, and build solver "safe press" labels.
  **Heat governor (memwatch `Thermal`, Dec 16):** every 10 s; GPU >= 93 C for 30 s -> `systemctl --user freeze` the
  pure-training units (gdzero-train-*, curve-track; never GD-connected ones: 15 s reply limit), at once at >= 97 C,
  thaw at <= 85 C for 60 s. CPU quota steps exist (`--quota-steps`) but are OFF: capped at 8 threads the Ryzen stayed at
  96 C with cores boosting 2.5 -> 3.9 GHz (it holds its 95 C limit at any load); only the power limit / fans lower it.
  State runs/thermal.json, events runs/memwatch-events.log; thaws (and removes a cap) on exit. GPU power cap needs root.
  **Network outages (Dec 17):** the laptop woke from sleep before its network; solveharvest marked 3,082 levels tried in
  2 s (download errors) and the rescue's ladder 3 levels "unavailable". Rows removed / reset (backups
  `harvest.csv.bak-20261217-network`, `campaign.json.bak-20261217-network`). Now `solveharvest.network_error` waits and
  retries the same level, the import waits while `netcheck.network_up()` is false, and train.py's ladder doesn't call a
  failed download "unavailable" while `NetMonitor` (cached, background thread: never block GD) says the network is down. Session notes: `docs/notes-2026-12-16.md/.tex`.
  `gdzero curve --offline`: every curve model scored on the held-out levels' exact runs (no GD).

- **Dec 13 ~21:30 summary: `docs/report-2026-12-13-evening.md`** (software map, numbers, ranked future
  optimisations). Study gen1 finished: no model sight-reads; at a fixed 20k steps more levels didn't help
  (T-all 51.2 int/min vs T-n32 45.8, E0 36.9 with 52k steps): scale steps with data next. Rescue
  (`gdzero rescue`, `rescue.py`, port 27991, started by `harvest.sh start`): failed imports save their real
  part (`<harvest>/partial/<id>.npz`), it becomes the trainer's frontier (`--no-practice` is required: the
  frontier only loads in normal mode); 15/17 late failures rescued in 0.1-3.5 min. Harvest settings now:
  solve cap 2 min, import stall 8, solver queue 6 (~45 demos/h). 216 training levels.
- **Solver harvest (Dec 13 evening, running unattended, ETA Mon ~04:50).** `gdzero solveharvest` (`solveharvest.py`,
  icons via `tools/linux/harvest.sh install`; `--status`, `--stop`): our gdsolver fork (`~/GDSolver/fork`, patch in
  `tools/linux/gdsolver-fork.patch`, build with `gdsolver-gd.sh build-fork`: `--gridpressphase 0` puts presses on our
  4-tick grid, `--rhythm W` = press-rate cost in the DP) solves each level natively (`gdsolve --native`: the solver GD
  only exports the level, `leveldp` runs outside Wine; keep `--start`), then `gdimport` replays the plan in our GD
  (port 27990) and records a demo in `runs/solver-harvest/demos`. Results in `runs/solver-harvest/harvest.csv`. First
  2 h: 62 levels, 31 demos (Cataclysm, Sonic Wave among them), every level solved; the losses are imports: either one
  spot at 75-86% (the repair budget of 150 runs out; next: hand those to frontier search from the plan's good prefix)
  or a wrong model from 0-10% (insane demons 0/6). The study was trimmed to 13 jobs (no A-*, c2 or seed replicate).
  Laptop: a partial upgrade broke clang/system cmake (`sudo pacman -Syu`); the fork builds with pip cmake + g++.
- **Click rhythm + gdsolver (Dec 13 afternoon, user's request).** (1) `rhythm.py`: soft bell-curve preference
  on the instantaneous press rate (target 4.5/s, sigma 2.5): explorer timings and mutations pick among k=4
  candidates by it, PPO behaviour mu and the sight-reader explorer get their press odds nudged (mu only, so the
  PPO ratio stays right), reward -0.01*penalty per press. The 62 study demos had 21% of seconds with 11+ presses;
  the random explorer itself presses only ~0.9/s, the spam comes from per-decision sampling. Fake A/B (302-304,
  8 min, 1 sample each): on 4.3/5.1/4.3 presses/s and 0% of seconds with 11+, vs off 9.3/4.2/8.5 and 53/16/47%;
  exact run at attempt 389/479/264 vs 92/637/107 (likely slower search; noisy). Journal `exact` rows carry
  `rhythm` stats. Press starts undercount holds (a cube hold re-jumps on landing): a converted gdsolver run read
  0.88 presses/s. (2) gdsolver (MIT, reachability DP + its own GD physics model, 193k lines; NOT vendored):
  release v0.10.0 .geode runs under Proton in its own GD copy + prefix (`tools/linux/gdsolver-gd.sh`, ~/GDSolver).
  Stereo Madness solved cold in 75 s (9.75 presses/s, median press 2 ticks: cursed); with cfg `dpinputgrid=4`
  4.42 presses/s, 609/748 edges on one 4-tick phase (not ours; the loop lifts the grid for repairs).
  `gdzero gdsolve` (download level -> autorun.cfg with `levelfile=` -> result.txt) and `gdzero gdimport`
  (plan -> 4-tick candidates -> replay in our GD port 27990 -> repair -> recorded demo in
  runs/gdsolver-demos). First import: Namice solved in 9.6 min (harvest 8.6 on Windows), imported in 3.2 min
  (13 replays, 5 repairs). Trial of 9 levels (4 harvested, 5 the harvest failed) in runs/gdsolver/trial9.csv.
- **Study restarted Dec 13 ~11:48 with speedups (user: "running really slowly").** (1) `model.encoder_layer`:
  the transformer's encoder layer written out (same weights, outputs equal to 1e-9): PyTorch's attention path on
  the RX 6700S was 20 ms vs 8 ms for plain softmax(QK^T)V. (2) fp16 autocast + GradScaler where bf16 isn't native
  (`model.amp_dtype`): every op is memory-bound (50k tokens x 128). Together 5.4 -> 7.6 steps/s, loss curve equal
  (2k/4k steps: 0.5715/0.5479 fp32 vs 0.5730/0.5457). (3) 4 GD slots, opened only when a GD job is ready and closed
  after 3 idle min (idle autopilot GDs loop deaths in Stereo Madness and slowed training 7.5 -> 6.0 steps/s).
  (4) assist budget `--fix-attempts 150` (study.FIX_BUDGET), eval 8 / collect 10 min per level: 95% of 291 fixes
  needed <= 106 attempts; stuck spots cost 10-20 min each. Old E0 rows (budget 400) in
  `runs/assist/old-budget400/`; T-all and eval-E0 rerun. A restarted study takes over running jobs by pid
  (kill -9 the scheduler to update its code without losing a training run). ETA ~18 h (Mon ~06:20).
- **Stopped by the user Dec 12 23:30 (asked for a kill switch).** Kill switch: desktop/app-menu icons
  *GDZero Study: Start / Progress / STOP* (`tools/linux/study.sh install|start|watch|stop`), `gdzero study --stop`
  (study.pid; also cleans up jobs and GDs left by a crashed study). E0 had 4/20 held-out levels done.
- **Was running on the laptop (Dec 12 22:58-23:30): `gdzero study` (plan gen1, `trainer/gdzero/study.py`)**, log
  `runs/study/study.log`, job logs `runs/study/logs/`, state `runs/study/state.json`, 2 GDs on ports 27980-81
  started via `tools/autopilot.sh --gd-only`. 29 jobs: E0 (old generalist), scaling T-n8/16/32/all, architectures
  (A-*), DAgger corrections T-c1/T-c2 (`assist --collect` into `runs/study-c1|c2/corrections`), seed replicate
  T-all-s1; models `runs/study-<job>/generalist.pt`; evals `runs/assist/study-eval-*.csv/.jsonl` (assist.py:
  interventions/min on the 20 held-out levels, first 60 s). Training levels frozen in `runs/study/levels.json`
  (62). First ETA ~22.7 h. Check: `python -m gdzero study --status` (or `progress --watch`); results:
  `study --report` -> `runs/study/report.md`. Rerunning `gdzero study` resumes. Linux bridge for the pause-menu
  buttons: `gdzero bridge` user service (`tools/linux/install-bridge.sh`). On RDNA2 training runs fp32
  (`model.fast_bf16()`: bf16 was 3x slower). A second Proton GD needs the `run` verb (autopilot.sh does it).

- **Overall goal (user, Dec 12): show that the model generalises across GD levels** (held-out exam
  `gdzero exam`, `FIRST LOOK` of the shared-network legit run, minutes per level falling). Train for
  days, not hours: **the project moves to the user's laptop, AMD GPU + EndeavourOS (Arch Linux).**
- **Everything stopped Dec 12 ~20:30 and committed** for the move. State at the stop: 30 levels
  harvested (57 demos over all runs), generalist 52,000 steps / 53 levels, held-out exam mean 2.6%,
  legit-shared still on Stereo Madness (exams up to 75%, swinging; best-exam restore just added).
  `trainer/runs/` (3.2 GB) is gitignored: copy it by hand (at least generalist/, harvest-*/,
  legit-shared/, campaign/demos, exams/), plus the built mod `adam-ibrahim.gdzero.geode` from
  `<Steam GD>/geode/mods/`.
- **Laptop port: working (Dec 12 evening, EndeavourOS, RX 6700S 8 GB + 680M iGPU).**
  1. *GD:* Steam, Proton Experimental, launch options `WINEDLLOVERRIDES="xinput1_4=n,b" %command%`,
     prefix `~/.local/share/Steam/steamapps/compatdata/322170` (Wine `Z:` = `/`). Mods in
     `<GD>/geode/mods`: the Windows-built `adam-ibrahim.gdzero.geode` (v8, from ~/GDZero-transfer)
     + `geode.node-ids` 1.25.1. Mod settings (prefix `.../AppData/Local/GeometryDash/geode/mods/
     adam-ibrahim.gdzero/settings.json`): trainer/models folder = `Z:\home\adam\Projects\GDZero\trainer[\runs]`.
     Logs: `<GD>/geode/logs`. A system-Wine GD (`~/.wine`, Geode 5.7.1) isn't the setup: use Proton.
  2. *Trainer:* `.venv` (Python 3.14, torch 2.14.1+rocm7.2). `gdzero/__init__.py` sets
     `HSA_OVERRIDE_GFX_VERSION=10.3.0` (gfx1032 has no kernels; without it torch dumps core) and
     `HIP_VISIBLE_DEVICES=0` (hide the iGPU). bf16 autocast and the HIP-graph actor work.
  3. *Scripts:* `tools/env.sh` (paths, `$PY`), `tools/autopilot.sh` (port of autopilot.ps1, launches
     GD via `SteamLinuxRuntime_4/_v2-entry-point ... proton waitforexitandrun`; `--no-gd`,
     `--gd-only`). smoke.sh/experiment.sh use `$PY`. bench/training-gd/restore-probe .ps1 not ported.
     The pause-menu Practice/Normal/Watch buttons can't start the trainer (Python inside Wine):
     start it from a shell. Rebuilding the mod on Linux isn't set up (needs clang-cl + xwin).
  4. *Checked:* smoke tests pass (GPU); `verify` levels 1-21 in GD under Proton: 26/26 saved runs win,
     ToE dies at 49.2% as on Windows. **Level 14 here is the original Clubstep** (the Windows GD
     had Cersia's Trap Remix), so the saved Clubstep run doesn't apply. Short campaign test
     (`--snapshots 24 --clones 0`, time-input MLP): Stereo Madness beaten in 1.2 min, Back On Track
     run found in 1.0 min, ~11,600 decisions/s, 655 snapshots / 895 restores, no crash.
  4. *Then:* resume harvest (with `--harvest-max-tier harder`), sight-reader watcher, legit-shared,
     and a held-out exam every ~100 new levels.

- **Was running (Dec 12, until the stop; long unattended training on this PC):** the 4-GD harvest again
  (same command as below plus `--gpu-share 0.25`; CPU actors and `--harvest-extend-pct 80` are
  defaults now) + `sightread --watch`, and next to it `archbench --score-clean` (transformer) then
  `archbench --clean --score-clean` (whole lineup), log `runs/archbench.log`. Check with
  `python -m gdzero progress` and `python -m gdzero archbench --list`.
- **Running (Dec 12 ~18:10): shared-network legit run `runs/legit-shared`** (log
  `runs/legit-shared.log`, port 27944, its own GD started by hand: single-instance autopilot doesn't
  start a GD while others run). `--legit --clones 0 --snapshots 24 --no-fresh-net-per-level
  --level-budget 0 --policy-first-look --gpu-share 0.5`, main levels 1-22 with the 21 campaign runs
  as demos. **Why:** the generalist dies at 1.6-6.5% even on its *training* levels in GD (exam on
  `levels/trainset.json`): offline cloning can't meet the error budget; only closed-loop training
  (backplay + PPO) ever beat a level legitimately. Question: does ONE network trained closed-loop
  level after level transfer? Measure = `FIRST LOOK` (journal `first_look`, campaign row
  `first_look`): its greedy % on each new level *before* training there (Stereo Madness: 1.9%, =
  generalist), and minutes per level vs the per-level legit run (9.8/11.2/20.1/21.3/19.3/9.1/12.4/
  34.6/14.3). Also watch forgetting (exams of earlier levels later).
- **Harvest near misses (Dec 12):** five insane-tier levels failed at 90-95% even with the doubled
  time (ColorShine 94.8, BER ZER KER 92.8, Code 90.2 after 60 min; Vitality ii 95.6, GD12 91.1
  earlier). New `--harvest-stall 10`: past `--harvest-extend-pct`, a level keeps going while its
  frontier improved in the last 10 min, up to 4x the tier's time. Their frontiers are saved in
  `runs/harvest-k/frontier/` for a revisit pass (failed rows aren't resampled yet).
- **GPU capped for the user (Dec 12 ~19:50, "slowing down development"):** harvest `--gpu-share
  0.1`, legit-shared `--gpu-share 0.25`, watcher `sightread --watch --duty 0.1` (started by hand;
  autopilot `-Sightread` reuses it). GPU utilisation 100% -> 17%. Memory per process
  (`GPU Process Memory(*)/Dedicated Usage` counters): GDs ~0.7 GB each, legit-shared 1.7, watcher
  1.5, harvest trainers 0.3-0.5; Medal Encoder and NVIDIA Overlay report far more.
- **Best-exam weights (`--exam-restore 3`, default on):** the actor is frozen during exams and
  first looks (no weight swap mid-attempt), the best exam's weights are kept per level
  (`<run>/best_exam_<level>.pt`, reloaded after a restart) and restored (fresh Adam, empty rollout)
  after 3 exams in a row below half the best. Tested on a stub trainer; first real use: legit-shared.
- **Harvest capped at "harder" (Dec 12 ~19:00, `--harvest-max-tier harder`).** Yield per tier
  over the first rounds: easy 8/8 (~3 min each), normal 8/8 (~2.5), hard 6/8 (~6), harder 4/8
  (~11), insane 0/8 (330 min spent), easy demon 0/1. The sight-reader can't play easy levels yet,
  so levels per hour matter most; rounds now go easy..harder and wrap. Drop the cap once the
  generalist passes easy levels, or for a demon-only shard. Current command adds
  `--harvest-max-tier harder` to the harvest TrainerArgs.
- **archbench stopped Dec 12 ~18:00** after transformer@clean, transformer+clean@clean and
  transformer+fourier+clean@clean (33.4 mistakes/10s, F1 0.479, bal-acc 0.613): GPU contention
  with 5 GDs, and the offline score proved a weak proxy (the generalist dies at 1.6-6.5% even on
  its training levels). Not run yet: film, fourier+film, raster, mlp, the two `+history` archs
  (`LINEUP`, `model.history_features`; acting code doesn't build history yet).
  GPU note: nvidia-smi's "100%" under Windows isn't per process; use the `GPU Engine(*)/Utilization
  Percentage` performance counters (Get-Counter). Dec 12 the user's Medal clip recorder used more
  GPU (3D + video encode, likely recording the GDs) than any trainer. Heavy levels (BER ZER KER)
  run at ~300-600 decisions/s with GD's own update at 97%: level cost, not contention.
- **Long-term goal (not now, per the user): move to the laptop (EndeavourOS / Arch Linux).**
  Notes from Dec 11 when it was first planned: saved state is `trainer/runs/` (2.2 GB, gitignored: copy it by hand):
  harvest-0..3 (latest.pt, campaign.json with harvested/failed rows, demos/, frontier/), generalist/
  generalist.pt (44,000 steps, retrained on the harvested levels), legit/ (main levels 1-9 beaten
  legitimately, beaten_*.pt), campaign/ (time-input baseline), archbench/results.csv. Also
  `trainer/levels/heldout.json` (the 20 held-out test levels) and `rated.json`. Nothing is committed.
  Archbench finished transformer / raster / transformer+fourier (PDF table); still to run:
  transformer+film, transformer+fourier+film, mlp. Resume the harvest with the same command
  (campaign.json resumes each shard): `--harvest --clones 0 --snapshots 24 --gpu-share 0.25
  --ladder-per-tier 2 --ladder-minutes 15,15,20,25,30,30,30,30,30,30 --ladder-shard k/4`.
  **Linux port, untested:** the trainer is plain Python (CUDA or CPU torch). GD + Geode would run
  under Proton/Wine; the mod is a Windows DLL (MSVC here; on Linux it needs Geode's cross-compile
  setup) and talks to the trainer over TCP 127.0.0.1, which crosses the Wine boundary fine. The
  mod's in-game trainer launcher (Process.cpp) starts a Windows process, so start the trainer from
  a Linux shell instead. All `tools/*.ps1` scripts, the GD/Geode/MiKTeX paths in this file and
  `C:\GDZero-GD` are Windows-specific and need Linux equivalents.

- **Harvest (stopped Dec 11 ~21:30, was running since ~21:00)**: 4 training GDs + 4 trainers + `sightread --watch`:
  `tools/autopilot.ps1 -Run harvest -Campaign ladder -Instances 4 -Port 27960 -Sightread -GD
  C:\GDZero-GD -TrainerArgs "--harvest --clones 0 --snapshots 24 --ladder-per-tier 2
  --ladder-minutes 15,15,20,25,30,30,30,30,30,30"`. Runs `runs/harvest-0..3` (ports 27960-63,
  shards k/4), logs `runs/harvest-k.log`. `--harvest` (Ladder): an exact run is recorded as a demo
  and the level is marked `harvested` (journal `harvested`), then the next tier; after extreme demon
  a new round from easy; no cloning/exams. Every new level still gets the generalist's first-look
  `SIGHT-READ %` (journal `sightread`): **that per-level number over time is the sight-reading
  learning curve** (first values Dec 11 on easy levels: 14.5 / 2.4 / 3.3%). Held-out test set
  `trainer/levels/heldout.json` (2 per tier, seed 20261211, never harvested). Known quirk: once a
  shard has tried every level it re-records its last one (days away with ~760 levels). The user
  wants real rated levels only (no level generator). Next: clean demos (drop presses that don't
  matter), frame history in the model, archbench new archs, a held-out sight-read exam command.

- **Paused (user, Dec 8 ~00:30): legit run**, levels 1-9 beaten legitimately, stopped at xStep (10). Resume with the same command and `-Level 10` (campaign.json and latest.pt resume it). Was: (`tools/autopilot.ps1 -Run legit -Level 1 -Port 27943 -GD C:\GDZero-GD
  -TrainerArgs "--legit --clones 0 --snapshots 24"`), log `trainer/runs/legit.log`, campaign
  main 1-22 with copied demos. Question it answers: can a no-time-input network, started from the
  generalist, learn whole main levels by clone + backplay alone? Check with
  `python -m gdzero report --run legit` (beaten levels, minutes, exams). If backplay stalls (the
  take-over point stops moving back), next ideas: greedy-measured backplay success, demo replay
  buffer in PPO, frame stacking (the network has no memory and no clock now).
- **Snapshot search v2 built** (research log step 10): 3.5 min vs 6.1 base on Electrodynamix.
  Next: bench on 15-17 (`tools/bench.ps1 -Name snapv2 -GD C:\GDZero-GD -TrainerArgs
  "--snapshots 24"`), then make it the default if it holds; put numbers in the PDF.
- **Installed mod is protocol v8** (Steam GD and C:\GDZero-GD). The user's `--run demons` trainer
  (pid 63956, port 27941, started 17:27, v6 code, no GD attached) refuses a v8 mod: restart
  trainer + GD together. Rerun `tools/training-gd.ps1` after every mod build.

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
