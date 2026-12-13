#pragma once

// Wire protocol between the GDZero mod (TCP client) and the Python trainer (TCP server).
// Everything is little-endian and tightly packed.
// KEEP IN SYNC WITH trainer/gdzero/protocol.py

#include <cstdint>

namespace gdzero::proto {

constexpr uint32_t kVersion = 8;

// Message types
constexpr uint32_t kMsgHello  = 1; // mod -> trainer, sent when a level is entered (no reply)
constexpr uint32_t kMsgStep   = 2; // mod -> trainer, one per decision; trainer replies with kMsgAction
constexpr uint32_t kMsgAction = 3; // trainer -> mod
constexpr uint32_t kMsgShutdown = 4; // mod -> trainer: save and exit (no payload)
constexpr uint32_t kMsgStatus = 5;   // trainer -> mod, optional, just before an action: HUD progress
// trainer -> mod, optional, just before an action (v4): one byte (hold 0/1) per decision
// *after* this one. The mod plays them without sending observations, then asks again.
// Cleared when the attempt ends.
constexpr uint32_t kMsgReplay = 6;
constexpr uint32_t kMaxReplay = 1u << 20;
// trainer -> mod, optional, at an attempt's first decision (v5): spawn clones that copy player
// 1 until its replay runs out, then play their own random timings (BranchPayload).
constexpr uint32_t kMsgBranch = 7;
// mod -> trainer, just before the terminal step of an attempt with clones: uint32 count, then
// per clone a CloneResult followed by CloneResult.actions input bytes (from the branch point).
constexpr uint32_t kMsgCloneResults = 8;
constexpr int kMaxClones = 64;

// Observation sizes
constexpr int kMaxObjects     = 96;
constexpr int kNumCategories  = 38;
constexpr int kObjBaseFeatures = 8;  // dx, dy, w, h, sin, cos, time-to-reach, param
constexpr int kObjFeatures    = kObjBaseFeatures + kNumCategories;
constexpr int kPlayerFeatures = 24;

// Observation window around player 1, in game units (1 block = 30 units)
constexpr float kWindowBehind = 90.f;
constexpr float kWindowAhead  = 720.f;
constexpr float kWindowVert   = 360.f;

// Commands the trainer can attach to an action
enum Command : uint8_t {
    CmdNone              = 0,
    CmdReset             = 1, // end the episode now (truncate) and reset the level
    CmdMarkCheckpoint    = 2, // practice mode: place a checkpoint at the current state
    CmdRemoveCheckpoint  = 3, // practice mode: remove the most recent checkpoint
    CmdClearCheckpoints  = 4, // practice mode: remove all checkpoints
    CmdPracticeOn        = 5,
    CmdPracticeOff       = 6,
    CmdLoadLevel         = 7, // leave this level and open main level <ActionPayload.arg> (campaign)
    // v7, search from snapshots instead of replaying the prefix from 0% each attempt:
    // v8: multi-slot. arg = (slots << 16) | window: while the inputs sent with this action
    // play, save up to `slots` states spread over their last `window` decisions (only with the
    // button released and the player on the ground). Drops the previous slots.
    CmdSnapshot          = 8,
    CmdRestore           = 9, // reply to a terminal step: restore slot <arg % slots taken>
                              // instead of 0% (the next attempt starts at that slot's tick;
                              // no slot -> a normal reset to 0%)
};

// Training phase, for the HUD
enum Phase : uint8_t {
    PhaseIdle = 0, PhasePractice, PhaseFrontier, PhaseCloning, PhaseBackplay, PhaseBeaten,
    PhaseWatching,
};

// Object categories (one-hot). -1 means "ignore this object".
enum Category : int {
    CatSolid = 0, CatHazard, CatSlope, CatBreakable,
    CatPadYellow, CatPadPink, CatPadRed, CatPadGravity, CatPadSpider,
    CatRingYellow, CatRingPink, CatRingRed, CatRingGravity, CatRingGreen, CatRingDrop,
    CatRingDash, CatRingGravityDash, CatRingSpider, CatRingTeleport, CatRingCustom,
    CatPortalGravityUp, CatPortalGravityDown, CatPortalGravityToggle,
    CatPortalCube, CatPortalShip, CatPortalBall, CatPortalUfo, CatPortalWave,
    CatPortalRobot, CatPortalSpider, CatPortalSwing,
    CatPortalMini, CatPortalNormalSize, CatPortalDual, CatPortalSolo,
    CatPortalTeleport, CatPortalSpeed, CatOther,
    CatCount
};
static_assert(CatCount == kNumCategories);

#pragma pack(push, 1)
struct MsgHeader {
    uint32_t type;
    uint32_t length; // payload bytes following this header
};

struct HelloPayload {
    uint32_t version;
    int32_t  levelID;
    uint32_t frameSkip;
    uint32_t maxObjects;
    uint32_t objFeatures;
    uint32_t playerFeatures;
    uint8_t  practice;
    uint8_t  platformer;
    uint8_t  pad[2];
    char     name[64];
};

struct StepHeader {
    uint32_t episode;
    uint32_t tick;       // physics ticks since the episode started
    float    percent;    // 0..100
    float    playerX;    // player 1 x position in game units
    uint8_t  dead;
    uint8_t  won;
    uint8_t  practice;
    uint8_t  checkpoints; // practice checkpoints currently placed (saturates at 255)
    uint32_t numObjects;  // valid rows in the object table
};
// followed by float player[kPlayerFeatures], float objects[kMaxObjects][kObjFeatures]

struct ActionPayload {
    uint8_t  hold;    // 1 = hold jump, 0 = release
    uint8_t  command; // Command
    uint8_t  pad[2];
    uint32_t arg;     // CmdLoadLevel: level ID (v6: 32-bit, online level IDs pass 65535)
};
static_assert(sizeof(ActionPayload) == 8);

struct StatusPayload {
    uint8_t  phase;        // Phase
    uint8_t  pad[3];
    float    levelBest;    // best % reached this level (any way)
    float    frontier;     // % the best real run from 0% reaches (100 = exact run found)
    float    takeover;     // backplay: % of the run where the AI takes over (100 = not started)
    float    modelBest;    // best % of the AI alone from 0% (exams)
    uint32_t attempts;
    uint16_t levelsBeaten; // campaign
    uint16_t levelsTotal;
    char     line[96];     // one-line description
};
static_assert(sizeof(StatusPayload) == 124);

struct BranchPayload {
    uint16_t clones;
    uint16_t pad;
    uint32_t seed;
    float    holdMean[8];  // mean hold / release seconds per game mode (cube, ship, ball, ufo,
    float    waitMean[8];  // wave, robot, spider, swing)
    float    maxSeconds;   // how long clones may play on after player 1 died
};
static_assert(sizeof(BranchPayload) == 76);

struct CloneResult {
    float    x;        // furthest x reached
    float    percent;
    uint8_t  won;
    uint8_t  pad[3];
    uint32_t actions;  // input bytes that follow
};
static_assert(sizeof(CloneResult) == 16);
#pragma pack(pop)

constexpr uint32_t kStepPayloadSize =
    sizeof(StepHeader) + sizeof(float) * (kPlayerFeatures + kMaxObjects * kObjFeatures);

} // namespace gdzero::proto
