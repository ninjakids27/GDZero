#pragma once
// Extra player objects ("clones") stepped alongside player 1 in the same level, so one GD
// instance explores many input sequences per attempt (protocol v5, kMsgBranch).
//
// Every live cube moves right at the same speed, so all of them are at the same x at every
// tick and x-triggered level changes stay consistent. Clones mirror every per-player call GD
// makes for player 1 (update, collisions, buttons) and keep their own "used" orbs/pads/portals.
// They are spawned where player 1's replay of a known prefix ends, as copies of player 1's
// state (PlayerCheckpoint + copyAttributes), then each plays its own random hold/release timings.
// Clones can change the level (toggle orbs, touch triggers), so the trainer trusts no run from a
// branched attempt, player 1's included, until it replays on its own. When player 1 dies the level keeps running (player 1 as a ghost) until
// every clone is dead. Each clone's inputs come back to the trainer (kMsgCloneResults), which
// replays the best one as a normal single player before trusting it.
//
// --geode:gdzero-clone-probe=<count>: clones that only mirror player 1 (fidelity check);
// --geode:gdzero-clone-probe-tick=N copies them from player 1 at tick N instead of 0%.

#include <Geode/Geode.hpp>

#include <unordered_set>
#include <vector>

#include "Protocol.hpp"

namespace gdzero::clones {

bool active();                        // any clones in this attempt
bool isClone(PlayerObject* p);
std::unordered_set<GameObject*>* usedBy(PlayerObject* p); // nullptr if not a clone
void onDeath(PlayerObject* p, uint32_t tick);
void reset(PlayLayer* pl);            // after a level reset: drop the clones (probe: respawn)
void clear();                         // leaving the level
void compare(PlayLayer* pl, uint32_t tick); // probe: drift from player 1

// Branching search
void start(PlayLayer* pl, proto::BranchPayload const& params); // clones spawn at branch()
bool pending();                       // requested, player 1 still replaying
void branch();                        // from now on each clone plays its own inputs
bool branched();
bool anyAlive();
void decide(PlayLayer* pl, int frameSkip); // once per decision after branch()
bool timeUp(uint32_t ticksSinceP1Death);
std::vector<uint8_t> results(PlayLayer* pl); // kMsgCloneResults payload
std::string stats();                  // counts since the last call (perf log)

} // namespace gdzero::clones
