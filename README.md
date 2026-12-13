# GDZero

<img src="logo.png" width="150" alt="the mod's logo" />

# SLOP CODED

A reinforcement-learning agent for Geometry Dash. A Geode mod exposes the game to a Python
trainer, and the trainer learns a policy on your GPU with PPO. The long-term goal is a model
that can **sightread**: beat levels it has never seen, from 0%, on its first attempts. This is slop coded so don't expect that much out of me for the code quality (._.). The purpose isn't to build a good tool but a proof of concept for RL.

## How it works

```text
Geometry Dash + GDZero mod  ──observation──▶  Python trainer (PyTorch, CUDA)
       (TCP client)          ◀──hold/release──      (TCP server, port 27940)
```

- **Lockstep control.** At every decision (every 4 physics ticks by default, 60 per second) the
  mod sends an observation and the game waits for the reply. Training is therefore
  deterministic and never misses a frame, even when the trainer is busy.
- **Objects, not pixels.** The observation is the player's state (gamemode, velocity,
  gravity, size, speed, dual) plus up to 96 nearby collidable objects: type (spike, block,
  each orb/pad/portal kind), position, size, rotation, and time until the player reaches
  it. Decoration is ignored. A transformer reads this set of objects, so what it learns
  about "a spike 3 blocks ahead" applies on any level. That transfer is what sightreading
  needs.
- **Instant resets.** On death the mod skips GD's death animation and respawn delay and
  resets immediately. While the trainer is connected, GD's death and completion handling
  never runs, so bot attempts don't touch your stats or progress.
- **Practice curriculum.** During training the agent uses practice mode and places
  checkpoints as it survives, like a human practicing. Checkpoints that turn out to be
  death traps are removed. Evaluation (`play`) always runs from 0% with no checkpoints.

## Setup

1. Build the mod: `cmake -B build -A x64 && cmake --build build --config RelWithDebInfo`.
   You can also use the VS Code CMake tools with the *Visual Studio Community 2022 Release
   - amd64* kit. The Geode CLI installs the `.geode` file into GD.
2. Install the trainer dependencies (PyTorch with CUDA is already on this machine):

   ```sh
   cd trainer
   pip install -r requirements.txt
   ```

## Linux (EndeavourOS / Arch, AMD GPU)

GD runs under Steam's Proton; the mod is the same Windows `.geode` (build it on Windows, or set
up Geode's clang-cl cross-compile). The trainer runs natively and the two talk over TCP
127.0.0.1, which crosses the Wine boundary.

1. Steam: GD with **Proton Experimental** and the launch options
   `WINEDLLOVERRIDES="xinput1_4=n,b" %command%` (that override is what loads Geode).
2. Copy `adam-ibrahim.gdzero.geode` and `geode.node-ids` (Geode index) into
   `~/.local/share/Steam/steamapps/common/Geometry Dash/geode/mods/`.
3. In the mod settings, set the trainer folder to `Z:\home\<you>\Projects\GDZero\trainer` and the
   models folder to `...\trainer\runs` (Wine's `Z:` is `/`).
4. Trainer (Python 3.14 + ROCm torch, ~6 GB download):

   ```sh
   python -m venv .venv
   .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/rocm7.2
   .venv/bin/pip install numpy psutil matplotlib
   ```

   The RX 6700S (gfx1032) needs `HSA_OVERRIDE_GFX_VERSION=10.3.0`, and the 680M iGPU is hidden
   with `HIP_VISIBLE_DEVICES=0`; `gdzero/__init__.py` sets both unless they're already set.

**Pause-menu buttons (Practice/Normal/Watch):** they work through a small bridge. The mod's
"python" setting points at `tools/linux/gdzero-bridge.bat`, which asks the user service
`gdzero-bridge` (`python -m gdzero bridge`) to start the trainer natively on Linux; it stops
when GD stops it or quits. Install or repair it with `tools/linux/install-bridge.sh` (with GD
closed); logs: `journalctl --user -u gdzero-bridge`, trainer log `trainer/runs/<run>.log`.
From a shell instead:

```sh
tools/autopilot.sh --run campaign --level 1          # trainer + GD (Proton), like autopilot.ps1
tools/autopilot.sh --no-gd --run my-run --port 27940 # trainer only, for a GD you opened from Steam
tools/autopilot.sh --gd-only --port 27990 --run x    # GD only (verify / exam)
```

`tools/env.sh` holds the paths (venv Python, Steam, Proton, Steam Linux Runtime).

**gdsolver as a run finder** ([gdsolver](https://github.com/gdsolver/gdsolver), MIT: a
reachability DP over its own model of GD's physics, the game verifies every plan). It runs in its own
GD (game folder and Wine prefix copied to `~/GDSolver`, only gdsolver in its mods folder):

```sh
tools/linux/gdsolver-gd.sh setup <gdsolver.solver.geode>     # once (release asset, check its .sha256)
cd trainer && ../.venv/bin/python -m gdzero gdsolve --tag T --levels 63724244,52789466   # solve (ETA shown)
../.venv/bin/python -m gdzero gdimport --tag T                # -> runs/gdsolver-demos/demos/*.npz
```

`gdsolve` downloads each level from GD's server, solves it with `dpinputgrid=4` (button changes every
4th tick) within `--minutes`, and logs time and click rhythm to `runs/gdsolver/<tag>.csv`. `gdimport`
turns each 240 Hz plan into our 4-tick decisions (each grid phase, or "any press in the window"),
replays them in our mod, repairs the spot where the best one dies, and records the winning run as a
verified demo.

**Native solving (`gdsolve --native`, our fork of their DP).** Their GD only exports the level (stopped at
its first solver call, ~30 s); the solve runs on Linux in our fork of their DP (`leveldp`, built with
`tools/linux/gdsolver-gd.sh build-fork`; patch `tools/linux/gdsolver-fork.patch` on v0.10.0). The fork adds
`--gridpressphase 0` (the 4-tick grid on the *press* tick, after each mode's input latency: every edge on
a tick % 4 == 0, so a plan is one of our runs as it stands) and `--rhythm W` (each press start costs
W x the rhythm.py bell-curve penalty in the route score the DP's dedupe keeps the cheapest of; `gdsolve
--rhythm`, default 32). Stereo Madness and Back On Track: solved in under a minute, won in our GD on the
first replay, no repairs; Stereo Madness at 2.4 presses/s with 3% of seconds at 11+ (16% without).

**Click rhythm** (`gdzero/rhythm.py`, train flags `--rhythm-*`): a soft preference for ~4.5 presses/s.
The random explorer, the mutations, the PPO policy's sampling (behaviour policy, accounted for in
PPO's ratio) and the sight-reader explorer are nudged toward it, and the policy's reward loses a little
per press far from it. Nothing is forbidden. `--rhythm-weight 0 --rhythm-reward 0` turns it off.

**Generalisation study** (unattended, ~1 day): `cd trainer && ../.venv/bin/python -m gdzero study`
trains sight-readers (data scaling, architectures, DAgger corrections) and scores each on the
20 held-out levels with `gdzero assist` (interventions per minute; 0 = sight-read). It starts
its own GDs (ports 27980-81). Progress and ETA: `python -m gdzero progress --watch` or
`python -m gdzero study --status`; evidence: `python -m gdzero study --report`
(`runs/study/report.md`). **Desktop icons** (`tools/linux/study.sh install`): *GDZero Study: Start*,
*Progress* (live bars + ETA; closing it stops nothing) and *STOP* (the kill switch: stops the study, its
training/eval jobs and its GDs; also `tools/linux/study.sh stop` or `gdzero study --stop`). Start resumes.

## Training (in game)

1. Open any level and pause.
2. Press the **AI** button in the pause menu.
3. Choose a model name and press **Practice** (learns in practice mode with automatic
   checkpoints; start here) or **Normal** (learns from 0% every attempt).
4. Close the menu and resume. The trainer starts in a minimized console window (open it to
   watch the log) and connects within a few seconds. The top-left label shows progress.

**Stop** saves and exits. Training resumes where it left off the next time you press
**Practice** or **Normal** with the same model name. Models are stored in `trainer/runs/<name>/`; the
**Models folder** button opens it. Switch levels whenever you like: training on many
different levels is what teaches the model to sightread. The **Auto-start training**
setting starts training whenever you enter a level.

### From practice to a full run (stitching + distillation)

Like a GD player, the AI practices first and then plays from 0%. Every practice
checkpoint is placed during an attempt that started from the previous checkpoint's exact
state, so the inputs between checkpoints chain into one continuous 0-100% run. After 3
practice completions (`--distill-after`), the latest stitched run is saved to
`<model>/demos/`, the game switches to normal mode, and the stitched inputs are replayed
from 0% to verify them. Normal-mode training then also imitates that run
(behaviour cloning). The imitation weight fades over the first 10 normal-mode completions
as the model beats the level by itself. Normal mode loads saved stitched runs
automatically.

### Checkpoint safety

Practice checkpoints are never placed while either player's hitbox overlaps (or is within
2 units of) a hazard's hitbox. The mod waits until the player is clear. After every
respawn the mod checks again, and if the player respawned inside a hazard, that
checkpoint is removed and the agent respawns at the previous one.

### Breaking out of repeated deaths

Plain PPO tends to settle into dying at the same spot forever. With per-decision random
exploration at 60 Hz it almost never tries "wait a moment longer" or "hold a bit longer",
and once it accurately predicts the death, nothing pushes it to change. The trainer
counters this (`trainer/gdzero/exploration.py`):

- **Diminishing rewards:** progress over blocks it has crossed many times pays less and
  less (down to 25%). New ground pays full price.
- **Stagnation penalty:** each death costs more the longer it goes without a new best.
  This applies to every death equally, so it can't be dodged by dying somewhere new.
- **Sticky exploration:** within 1.5 s before a spot where it keeps dying, it sometimes
  repeats its previous action, trying longer holds and waits. PPO accounts for these
  forced actions correctly. The trainer prints `stuck at ~X%` when it detects a wall.
- **Adaptive entropy:** if the policy becomes too predictable to explore, the entropy
  bonus rises until it recovers.

On 6 test levels over 8 minutes: plain PPO beat 0 levels (one sat at exactly 20.7% for
500 attempts), while this version beat all 6 (55 completions). Disable it with `--no-explore`.

### From a terminal (optional)

```sh
cd trainer
python -m gdzero train --run my-run    # or: python -m gdzero play --run my-run
```

Useful flags: `--no-practice`, `--checkpoint-every 2`, `--horizon 1.5`, `--ent-coef 0.01`,
`--lr 2.5e-4`, `play --stochastic`. Run `python -m gdzero train -h` for all.

## Testing without GD

`python -m gdzero fake` connects a tiny cube-only stand-in game to a running trainer. Use it
to check the pipeline after changing code:

```sh
python -m gdzero train --run test --port 27999       # terminal 1
python -m gdzero fake --port 27999 --levels 10       # terminal 2
```

`--first-seed 500` gives levels the model hasn't seen. The fake game isn't GD physics, so
models trained on it are only useful for testing.

## Speed

- **Turbo mode** (mod): while the AI plays, the mod calls GD's physics update in a tight
  loop, exactly one decision (4 ticks) per update, and only draws ~15 frames per second.
  Physics is unchanged; only rendering is skipped.
- **CUDA-graph inference** (trainer): one forward pass takes ~0.9 ms instead of ~2.8 ms.
- **Background learning** (trainer): PPO updates run in a separate thread and GPU stream
  while the game keeps playing. New weights are swapped in when each update finishes.
- The status label and the pause-menu panel show a timing breakdown every 5 seconds
  (decisions/s, x real time, and the % of time spent in the trainer, physics,
  observation, resets and rendering), so you can see the bottleneck.

## Mod settings

| Setting | Default | Notes |
| --- | --- | --- |
| Enabled | on | Connect to the trainer when entering a level |
| Trainer port | 27940 | Must match `--port` |
| Ticks per decision | 4 | 4 = 60 decisions/s (learns fastest). Use 2 or 1 to fine-tune tight timing |
| Turbo mode | on | Physics runs as fast as the trainer can answer; only a few frames are drawn |
| Turbo display FPS | 15 | Frames drawn per second in turbo mode (lower = faster) |
| Game speed | 1.0 | Speedhack while training with turbo off |
| Python executable | python | Full path if GD can't find Python on PATH |
| Trainer folder | (empty) | Defaults to the `trainer` folder the mod was built from |
| Auto-start training | off | Start training on entering any level |
| Keep running when unfocused | on | Stops GD auto-pausing when you alt-tab |

## Limitations / roadmap

- Windows only (the mod uses Winsock). Platformer levels aren't supported: the agent can
  only jump, not move left or right.
- The observation shows each object's current position but not its velocity, so fast
  moving objects are harder. The next step is to add per-object velocity, or stack two frames.
- The agent sees collision boxes, including invisible hazards. It doesn't see visual-only
  tricks, fake spikes count as decoration, and it can't use the music as a cue.
- Only one GD instance can run at a time, which limits throughput to one environment. The
  biggest speed-up for sightreading would be a headless physics re-implementation or
  several GD instances.
