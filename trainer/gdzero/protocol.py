"""Wire protocol shared with the Geode mod. KEEP IN SYNC WITH src/Protocol.hpp."""

import struct

VERSION = 8

MSG_HELLO = 1
MSG_STEP = 2
MSG_ACTION = 3
MSG_SHUTDOWN = 4   # mod asks the trainer to save and exit (no payload)
MSG_STATUS = 5     # trainer -> mod, optional, sent before an ACTION: progress for the HUD
MSG_REPLAY = 6     # trainer -> mod, optional, before an ACTION: inputs (1 byte each) for the
                   # decisions after this one, played by the mod without asking (v4)
MAX_REPLAY = 1 << 20
MSG_BRANCH = 7          # trainer -> mod, optional, at an attempt's first decision: spawn clones (v5)
MSG_CLONE_RESULTS = 8   # mod -> trainer, before the terminal step: each clone's run
MAX_CLONES = 64

MAX_OBJECTS = 96
NUM_CATEGORIES = 38
OBJ_BASE_FEATURES = 8
OBJ_FEATURES = OBJ_BASE_FEATURES + NUM_CATEGORIES
PLAYER_FEATURES = 24

# Commands attached to an action
CMD_NONE = 0
CMD_RESET = 1
CMD_MARK_CHECKPOINT = 2
CMD_REMOVE_CHECKPOINT = 3
CMD_CLEAR_CHECKPOINTS = 4
CMD_PRACTICE_ON = 5
CMD_PRACTICE_OFF = 6
CMD_LOAD_LEVEL = 7  # leave this level and open main level <arg> (campaign)
CMD_SNAPSHOT = 8    # v8: arg = (slots << 16) | window decisions: save up to `slots` states over the
                    # last `window` inputs of the replay sent with it (released + on the ground)
CMD_RESTORE = 9     # reply to a terminal step: next attempt starts from slot <arg % taken> (else 0%)

# Training phases shown on the in-game HUD (StatusPayload.phase)
PHASE_IDLE = 0
PHASE_PRACTICE = 1
PHASE_FRONTIER = 2   # searching for a real 0-100% run
PHASE_CLONING = 3    # behaviour cloning a run
PHASE_BACKPLAY = 4   # learning the run backwards from the end
PHASE_BEATEN = 5     # the model beat the level from 0% by itself
PHASE_WATCHING = 6   # play mode (real time)

CATEGORIES = [
    "solid", "hazard", "slope", "breakable",
    "pad_yellow", "pad_pink", "pad_red", "pad_gravity", "pad_spider",
    "ring_yellow", "ring_pink", "ring_red", "ring_gravity", "ring_green", "ring_drop",
    "ring_dash", "ring_gravity_dash", "ring_spider", "ring_teleport", "ring_custom",
    "portal_gravity_up", "portal_gravity_down", "portal_gravity_toggle",
    "portal_cube", "portal_ship", "portal_ball", "portal_ufo", "portal_wave",
    "portal_robot", "portal_spider", "portal_swing",
    "portal_mini", "portal_normal_size", "portal_dual", "portal_solo",
    "portal_teleport", "portal_speed", "other",
]
assert len(CATEGORIES) == NUM_CATEGORIES
CAT = {name: i for i, name in enumerate(CATEGORIES)}

# Observation window (game units), must match the mod
WINDOW_BEHIND = 90.0
WINDOW_AHEAD = 720.0
WINDOW_VERT = 360.0

HEADER = struct.Struct("<II")                # type, length
HELLO = struct.Struct("<IiIIIIBB2x64s")      # see HelloPayload
STEP_HEADER = struct.Struct("<IIffBBBBI")    # see StepHeader
ACTION = struct.Struct("<BBxxI")             # hold, command, pad, arg (v6: 32-bit level IDs)
# phase, level best %, frontier %, take-over %, model best %, attempts, levels beaten,
# levels total, text line
STATUS = struct.Struct("<B3xffffIHH96s")
# clones, pad, seed, hold mean s per game mode [8], release mean s per mode [8], seconds the
# clones may play on after player 1 died
BRANCH = struct.Struct("<HHI8f8ff")
CLONE_RESULT = struct.Struct("<ffB3xI")   # furthest x, percent, won, input bytes that follow

STEP_PAYLOAD_SIZE = STEP_HEADER.size + 4 * (PLAYER_FEATURES + MAX_OBJECTS * OBJ_FEATURES)

assert HELLO.size == 92
assert STEP_HEADER.size == 24
assert STATUS.size == 124
assert BRANCH.size == 76
assert CLONE_RESULT.size == 16
assert ACTION.size == 8
