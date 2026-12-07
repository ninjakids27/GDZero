#include "Clones.hpp"

#include <Geode/modify/EnhancedGameObject.hpp>
#include <Geode/modify/GJBaseGameLayer.hpp>
#include <Geode/modify/PlayerObject.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <unordered_set>
#include <vector>

using namespace geode::prelude;

namespace gdzero::clones {
namespace {

struct Clone {
    PlayerObject* p = nullptr;
    bool dead = false;
    bool won = false;
    uint32_t diedAt = 0;
    float bestX = 0;
    // Orbs/pads/portals this clone used. GD only has "used by player 1/2" flags on objects;
    // clones would otherwise share (and steal) player 2's.
    std::unordered_set<GameObject*> used;
    // Branching: own random timings
    bool hold = false;
    int left = 0;
    int pendingButton = -1; // applied with player 1's queued buttons: 0 release, 1 push
    std::vector<uint8_t> actions;
};

std::vector<Clone> s_clones;
PlayLayer* s_layer = nullptr;
bool s_pending = false, s_branched = false;
proto::BranchPayload s_params{};
std::mt19937 s_rng;

// Probe statistics for the current attempt
uint32_t s_ticks = 0;
double s_maxDy = 0, s_maxDx = 0;
int64_t s_firstDiverge = -1;
int s_attempts = 0;

int probeCount() {
    static int const n = [] {
        auto arg = Loader::get()->getLaunchArgument("gdzero-clone-probe");
        return arg ? std::clamp(std::atoi(arg->c_str()), 0, 64) : 0;
    }();
    return n;
}

// Probe variant: copy player 1 into the clones at this tick instead of spawning them at 0%
// (--geode:gdzero-clone-probe-tick=N), using --geode:gdzero-clone-copy=<1 checkpoint | 2
// copyAttributes | 3 both>.
// Branch statistics for the perf log
int s_nStarted = 0, s_nBranched = 0, s_nResults = 0;

int launchInt(char const* name, int def) {
    auto arg = Loader::get()->getLaunchArgument(name);
    return arg ? std::atoi(arg->c_str()) : def;
}
int probeTick() { static int const t = launchInt("gdzero-clone-probe-tick", 0); return t; }
int copyMethod() { static int const m = launchInt("gdzero-clone-copy", 3); return m; }

void report() {
    if (s_ticks == 0 || probeCount() == 0) return;
    int dead = 0;
    uint32_t firstDeath = 0;
    for (auto& c : s_clones) {
        if (c.dead) {
            dead++;
            if (!firstDeath || c.diedAt < firstDeath) firstDeath = c.diedAt;
        }
    }
    log::info("GDZero clone probe: attempt {}, {} ticks, {} clones: max |dy| {:.4f}, max |dx| {:.4f}, "
              "first drift at tick {}, {} clones died (first at tick {})",
              ++s_attempts, s_ticks, s_clones.size(), s_maxDy, s_maxDx, s_firstDiverge, dead, firstDeath);
}

void release() {
    for (auto& c : s_clones) {
        if (c.p) {
            c.p->removeFromParent();
            c.p->release();
        }
    }
    s_clones.clear();
    s_pending = s_branched = false;
}

void spawn(PlayLayer* pl, int n, bool copy = false) {
    s_layer = pl;
    auto p1 = pl->m_player1;
    PlayerCheckpoint* cp = nullptr;
    if (copy && (copyMethod() & 1)) {
        cp = PlayerCheckpoint::create();
        p1->saveToCheckpoint(cp);
    }
    for (int i = 0; i < n; i++) {
        auto p = PlayerObject::create(1, 1, pl, pl->m_objectLayer, true);
        if (!p) break;
        p->retain();
        pl->m_objectLayer->addChild(p, p1->getZOrder());
        p->setPosition(p1->getPosition());
        p->m_position = p1->m_position;
        if (copy) {
            // Copying can bring over player 1's effect objects (its ghost trail crashed GD):
            // keep the clone's own and switch the ghost effect off.
            auto ownGhost = p->m_ghostTrail;
            if (cp) p->loadFromCheckpoint(cp);
            if (copyMethod() & 2) p->copyAttributes(p1);
            if (p->m_ghostTrail && p->m_ghostTrail != ownGhost && p->m_ghostTrail != p1->m_ghostTrail) {
                p->m_ghostTrail->unscheduleAllSelectors();
                p->m_ghostTrail->removeFromParent();
            }
            if (ownGhost) ownGhost->unscheduleAllSelectors();
            p->m_ghostTrail = ownGhost;
            p->m_ghostType = GhostType::Disabled;
            p->setPosition(p1->getPosition());
            p->m_position = p1->m_position;
        }
        p->setOpacity(120);
        s_clones.push_back({p});
    }
}

int modeOf(PlayerObject* p) {
    if (p->m_isShip) return 1;
    if (p->m_isBall) return 2;
    if (p->m_isBird) return 3;
    if (p->m_isDart) return 4;
    if (p->m_isRobot) return 5;
    if (p->m_isSpider) return 6;
    if (p->m_isSwing) return 7;
    return 0;
}

} // namespace

bool active() { return !s_clones.empty(); }

std::unordered_set<GameObject*>* usedBy(PlayerObject* p) {
    for (auto& c : s_clones) if (c.p == p) return &c.used;
    return nullptr;
}

bool isClone(PlayerObject* p) {
    for (auto& c : s_clones) if (c.p == p) return true;
    return false;
}

void onDeath(PlayerObject* p, uint32_t tick) {
    for (auto& c : s_clones) {
        if (c.p == p && !c.dead) {
            c.dead = true;
            c.diedAt = tick;
            c.bestX = std::max(c.bestX, p->getPositionX());
            c.p->setVisible(false);
        }
    }
}

void reset(PlayLayer* pl) {
    report();
    release();
    s_ticks = 0;
    s_maxDy = s_maxDx = 0;
    s_firstDiverge = -1;
    if (probeCount() > 0 && probeTick() == 0 && pl && pl->m_player1 && pl->m_objectLayer) spawn(pl, probeCount());
}

void clear() {
    report();
    release();
    s_layer = nullptr;
    s_ticks = 0;
}

void compare(PlayLayer* pl, uint32_t tick) {
    if (probeCount() == 0 || !pl || !pl->m_player1) return;
    if (probeTick() > 0 && s_clones.empty() && s_ticks == 0 && tick >= static_cast<uint32_t>(probeTick())) {
        spawn(pl, probeCount(), true);  // copies of player 1, then mirrored
        s_firstDiverge = -1;
    }
    if (pl != s_layer || s_clones.empty()) return;
    s_ticks = tick;
    auto p1 = pl->m_player1->getPosition();
    for (auto& c : s_clones) {
        if (c.dead) continue;
        auto q = c.p->getPosition();
        double dy = std::abs(q.y - p1.y), dx = std::abs(q.x - p1.x);
        s_maxDy = std::max(s_maxDy, dy);
        s_maxDx = std::max(s_maxDx, dx);
        if (s_firstDiverge < 0 && (dy > 0.01 || dx > 0.01)) s_firstDiverge = tick;
    }
}

void start(PlayLayer* pl, proto::BranchPayload const& params) {
    release();
    if (!pl || !pl->m_player1 || !pl->m_objectLayer || params.clones == 0) return;
    s_params = params;
    s_rng.seed(params.seed);
    s_layer = pl;
    s_pending = true;
    s_nStarted++;  // spawned as copies of player 1 where its replay ends (branch())
}

bool pending() { return s_pending; }

void branch() {
    s_pending = false;
    if (s_layer && s_layer->m_player1 && s_clones.empty()) {
        spawn(s_layer, std::min<int>(s_params.clones, proto::kMaxClones), true);
    }
    s_branched = !s_clones.empty();
    if (s_branched) s_nBranched++;
    for (auto& c : s_clones) {
        c.hold = s_layer && s_layer->m_player1 ? false : false;
        c.left = 0;
    }
}

bool branched() { return s_branched; }

bool anyAlive() {
    for (auto& c : s_clones) if (!c.dead && !c.won) return true;
    return false;
}

void decide(PlayLayer* pl, int frameSkip) {
    if (!s_branched) return;
    double dps = 240.0 / std::max(1, frameSkip);
    float length = pl ? pl->m_levelLength : 0.f;
    for (auto& c : s_clones) {
        if (c.dead || c.won) continue;
        c.bestX = std::max(c.bestX, c.p->getPositionX());
        if (length > 0 && c.p->getPositionX() >= length) {
            c.won = true;
            c.p->setVisible(false);
            continue;
        }
        if (c.left <= 0) {
            c.hold = !c.hold;
            int mode = modeOf(c.p);
            float mean = c.hold ? s_params.holdMean[mode] : s_params.waitMean[mode];
            std::exponential_distribution<double> dist(1.0 / std::max(0.01f, mean));
            c.left = std::max(1, static_cast<int>(std::lround(dist(s_rng) * dps)));
            c.pendingButton = c.hold ? 1 : 0;
        }
        c.left--;
        c.actions.push_back(c.hold ? 1 : 0);
    }
}

bool timeUp(uint32_t ticksSinceP1Death) {
    return ticksSinceP1Death > static_cast<uint32_t>(std::max(0.f, s_params.maxSeconds) * 240.f);
}

std::string stats() {
    auto s = fmt::format("clones: {} branch requests, {} branched, {} results", s_nStarted, s_nBranched, s_nResults);
    s_nStarted = s_nBranched = s_nResults = 0;
    return s;
}

std::vector<uint8_t> results(PlayLayer* pl) {
    s_nResults++;
    std::vector<uint8_t> out;
    uint32_t n = static_cast<uint32_t>(s_clones.size());
    out.resize(sizeof(n));
    std::memcpy(out.data(), &n, sizeof(n));
    float length = pl ? std::max(1.f, pl->m_levelLength) : 1.f;
    for (auto& c : s_clones) {
        if (!c.dead && !c.won && c.p) c.bestX = std::max(c.bestX, c.p->getPositionX());
        proto::CloneResult r{};
        r.x = c.bestX;
        r.percent = c.won ? 100.f : std::min(100.f, 100.f * c.bestX / length);
        r.won = c.won;
        r.actions = static_cast<uint32_t>(c.actions.size());
        auto p = reinterpret_cast<uint8_t const*>(&r);
        out.insert(out.end(), p, p + sizeof(r));
        out.insert(out.end(), c.actions.begin(), c.actions.end());
    }
    return out;
}

// Called right after GD applied player 1's queued button presses for this tick, so clone
// inputs land at exactly the same point of the tick as player 1's would.
void applyButtons() {
    for (auto& c : s_clones) {
        if (c.pendingButton < 0 || c.dead || c.won) continue;
        if (c.pendingButton) c.p->pushButton(PlayerButton::Jump);
        else c.p->releaseButton(PlayerButton::Jump);
        c.pendingButton = -1;
    }
}

} // namespace gdzero::clones

using namespace gdzero;

class $modify(GDZeroCloneObject, EnhancedGameObject) {
    void activatedByPlayer(PlayerObject* p) {
        if (auto used = clones::usedBy(p)) {
            used->insert(this);
            return;
        }
        EnhancedGameObject::activatedByPlayer(p);
    }

    bool hasBeenActivatedByPlayer(PlayerObject* p) {
        if (auto used = clones::usedBy(p)) return used->count(this) > 0;
        return EnhancedGameObject::hasBeenActivatedByPlayer(p);
    }
};

namespace {
std::vector<PlayerObject*> liveClones(GJBaseGameLayer* layer) {
    std::vector<PlayerObject*> out;
    if (!layer || !layer->m_objectLayer) return out;
    for (auto node : CCArrayExt<CCNode*>(layer->m_objectLayer->getChildren())) {
        if (auto po = typeinfo_cast<PlayerObject*>(node); po && clones::isClone(po) && po->isVisible()) {
            out.push_back(po);
        }
    }
    return out;
}

bool isP1(PlayerObject* p) {
    return clones::active() && p->m_gameLayer && p == p->m_gameLayer->m_player1;
}
} // namespace

namespace gdzero::clones { void applyButtons(); }

// Mirror every per-player call GD makes for player 1 onto the clones, in the same order.
class $modify(GDZeroCloneLayer, GJBaseGameLayer) {
    int checkCollisions(PlayerObject* p, float dt, bool ignoreDamage) {
        int r = GJBaseGameLayer::checkCollisions(p, dt, ignoreDamage);
        if (clones::active() && p == m_player1 && static_cast<GJBaseGameLayer*>(PlayLayer::get()) == this) {
            for (auto c : liveClones(this)) GJBaseGameLayer::checkCollisions(c, dt, ignoreDamage);
        }
        return r;
    }

    void processQueuedButtons(float dt, bool clearInputQueue) {
        GJBaseGameLayer::processQueuedButtons(dt, clearInputQueue);
        if (clones::branched() && static_cast<GJBaseGameLayer*>(PlayLayer::get()) == this) clones::applyButtons();
    }
};

class $modify(GDZeroClonePlayer, PlayerObject) {
    void update(float dt) {
        PlayerObject::update(dt);
        if (isP1(this)) for (auto c : liveClones(m_gameLayer)) c->update(dt);
    }

    void postCollision(float dt, bool betweenSteps) {
        PlayerObject::postCollision(dt, betweenSteps);
        if (isP1(this)) for (auto c : liveClones(m_gameLayer)) c->postCollision(dt, betweenSteps);
    }

    void updateInternalActions(float dt) {
        PlayerObject::updateInternalActions(dt);
        if (isP1(this)) for (auto c : liveClones(m_gameLayer)) c->updateInternalActions(dt);
    }

    // Until they branch, clones copy player 1's inputs.
    bool pushButton(PlayerButton b) {
        bool r = PlayerObject::pushButton(b);
        if (isP1(this) && !clones::branched()) for (auto c : liveClones(m_gameLayer)) c->pushButton(b);
        return r;
    }

    bool releaseButton(PlayerButton b) {
        bool r = PlayerObject::releaseButton(b);
        if (isP1(this) && !clones::branched()) for (auto c : liveClones(m_gameLayer)) c->releaseButton(b);
        return r;
    }
};
