#include "Observation.hpp"

#include <algorithm>
#include <cmath>

using namespace geode::prelude;
using namespace gdzero::proto;

namespace gdzero {

namespace {

// Speed portal object IDs -> speed multiplier
float speedPortalMultiplier(int id) {
    switch (id) {
        case 200: return 0.5f;
        case 201: return 1.0f;
        case 202: return 2.0f;
        case 203: return 3.0f;
        case 1334: return 4.0f;
        default: return -1.f;
    }
}

// Returns a proto::Category, or -1 if the object can't affect the player.
int classify(GameObject* obj, float& param) {
    param = 0.f;
    if (obj->m_isTrigger || obj->m_isNoTouch) return -1;

    using T = GameObjectType;
    switch (obj->m_objectType) {
        case T::Solid: return obj->m_isPassable ? -1 : CatSolid;
        case T::Hazard:
        case T::AnimatedHazard: return CatHazard;
        case T::Slope: return obj->m_isPassable ? -1 : CatSlope;
        case T::Breakable: return CatBreakable;

        case T::YellowJumpPad: return CatPadYellow;
        case T::PinkJumpPad: return CatPadPink;
        case T::RedJumpPad: return CatPadRed;
        case T::GravityPad: return CatPadGravity;
        case T::SpiderPad: return CatPadSpider;

        case T::YellowJumpRing: return CatRingYellow;
        case T::PinkJumpRing: return CatRingPink;
        case T::RedJumpRing: return CatRingRed;
        case T::GravityRing: return CatRingGravity;
        case T::GreenRing: return CatRingGreen;
        case T::DropRing: return CatRingDrop;
        case T::DashRing: return CatRingDash;
        case T::GravityDashRing: return CatRingGravityDash;
        case T::SpiderOrb: return CatRingSpider;
        case T::TeleportOrb: return CatRingTeleport;
        case T::CustomRing: return CatRingCustom;

        case T::InverseGravityPortal: return CatPortalGravityUp;
        case T::NormalGravityPortal: return CatPortalGravityDown;
        case T::GravityTogglePortal: return CatPortalGravityToggle;
        case T::CubePortal: return CatPortalCube;
        case T::ShipPortal: return CatPortalShip;
        case T::BallPortal: return CatPortalBall;
        case T::UfoPortal: return CatPortalUfo;
        case T::WavePortal: return CatPortalWave;
        case T::RobotPortal: return CatPortalRobot;
        case T::SpiderPortal: return CatPortalSpider;
        case T::SwingPortal: return CatPortalSwing;
        case T::MiniSizePortal: return CatPortalMini;
        case T::RegularSizePortal: return CatPortalNormalSize;
        case T::DualPortal: return CatPortalDual;
        case T::SoloPortal: return CatPortalSolo;
        case T::TeleportPortal: return CatPortalTeleport;
        case T::InverseMirrorPortal:
        case T::NormalMirrorPortal: return CatOther;

        default: {
            float mult = speedPortalMultiplier(obj->m_objectID);
            if (mult > 0.f) {
                param = mult / 4.f;
                return CatPortalSpeed;
            }
            return -1;
        }
    }
}

// Horizontal speed in units/second for PlayerObject::m_playerSpeed
float unitsPerSecond(float playerSpeed) {
    if (playerSpeed < 0.8f) return 251.16f;
    if (playerSpeed < 1.0f) return 311.58f;
    if (playerSpeed < 1.2f) return 387.42f;
    if (playerSpeed < 1.45f) return 468.0f;
    return 576.0f;
}

bool onGround(PlayerObject* p) {
    return p->m_isOnGround;
}

struct Candidate {
    float key;
    GameObject* object;
    int category;
    float param;
};

} // namespace

void ObjectCache::clear() {
    m_layer = nullptr;
    m_sourceCount = 0;
    m_entries.clear();
}

void ObjectCache::ensureBuilt(GJBaseGameLayer* layer) {
    auto objects = layer->m_objects;
    unsigned int count = objects ? objects->count() : 0;
    if (layer == m_layer && count == m_sourceCount) return;

    m_layer = layer;
    m_sourceCount = count;
    m_entries.clear();
    if (!objects) return;

    for (auto obj : CCArrayExt<GameObject*>(objects)) {
        if (obj == layer->m_anticheatSpike) continue; // GD's hidden anticheat hazard
        float param;
        int cat = classify(obj, param);
        if (cat >= 0) m_entries.push_back({obj, cat, param});
    }
    log::info("GDZero: indexed {} collidable objects out of {}", m_entries.size(), count);
}

namespace {
bool touches(PlayerObject* player, ObjectCache const& cache, float margin) {
    if (!player) return false;
    CCRect box = player->getObjectRect();
    box.origin.x -= margin;
    box.origin.y -= margin;
    box.size.width += margin * 2.f;
    box.size.height += margin * 2.f;
    float px = box.getMidX();

    for (auto const& e : cache.entries()) {
        if (e.category != CatHazard) continue;
        auto obj = e.object;
        if (std::abs(static_cast<float>(obj->m_positionX) - px) > 300.f) continue;
        if (obj->m_isGroupDisabled) continue;
        if (box.intersectsRect(obj->getObjectRect())) return true;
    }
    return false;
}
} // namespace

bool playerTouchesHazard(GJBaseGameLayer* layer, ObjectCache& cache, float margin) {
    cache.ensureBuilt(layer);
    if (touches(layer->m_player1, cache, margin)) return true;
    return layer->m_gameState.m_isDualMode && touches(layer->m_player2, cache, margin);
}

uint32_t buildObservation(GJBaseGameLayer* layer, ObjectCache& cache, bool holding,
                          float* player, float* objects) {
    std::fill(player, player + kPlayerFeatures, 0.f);
    std::fill(objects, objects + kMaxObjects * kObjFeatures, 0.f);

    auto p1 = layer->m_player1;
    if (!p1) return 0;

    cache.ensureBuilt(layer);

    float px = p1->getPositionX();
    float py = p1->getPositionY();
    float vx = unitsPerSecond(p1->m_playerSpeed);

    // ---- player features ----
    player[0] = py / 600.f;
    player[1] = static_cast<float>(p1->m_yVelocity) / 15.f;
    bool special = p1->m_isShip || p1->m_isBall || p1->m_isBird || p1->m_isDart ||
                   p1->m_isRobot || p1->m_isSpider || p1->m_isSwing;
    player[2] = special ? 0.f : 1.f; // cube
    player[3] = p1->m_isShip;
    player[4] = p1->m_isBall;
    player[5] = p1->m_isBird;   // ufo
    player[6] = p1->m_isDart;   // wave
    player[7] = p1->m_isRobot;
    player[8] = p1->m_isSpider;
    player[9] = p1->m_isSwing;
    player[10] = p1->m_isUpsideDown;
    player[11] = p1->m_vehicleSize < 0.99f;
    player[12] = p1->m_playerSpeed;
    player[13] = vx / 600.f;
    player[14] = onGround(p1);
    player[15] = holding;
    player[16] = p1->m_touchingRings && p1->m_touchingRings->count() > 0;
    player[17] = p1->m_isSideways;
    player[18] = p1->m_isGoingLeft;
    if (layer->m_gameState.m_isDualMode && layer->m_player2) {
        auto p2 = layer->m_player2;
        player[19] = 1.f;
        player[20] = (p2->getPositionY() - py) / 300.f;
        player[21] = static_cast<float>(p2->m_yVelocity) / 15.f;
        player[22] = p2->m_isUpsideDown;
        player[23] = onGround(p2);
    }

    // ---- nearby objects ----
    static std::vector<Candidate> candidates;
    candidates.clear();

    float const left = px - kWindowBehind;
    float const right = px + kWindowAhead;
    float const bottom = py - kWindowVert;
    float const top = py + kWindowVert;
    constexpr float kCoarseMargin = 600.f; // large scaled objects can reach far from their center

    for (auto const& e : cache.entries()) {
        auto obj = e.object;
        float ox = static_cast<float>(obj->m_positionX);
        if (ox < left - kCoarseMargin || ox > right + kCoarseMargin) continue;
        if (obj->m_isGroupDisabled) continue;

        auto const& r = obj->getObjectRect();
        if (r.getMaxX() < left || r.getMinX() > right) continue;
        if (r.getMaxY() < bottom || r.getMinY() > top) continue;

        float dx = r.getMidX() - px;
        float dy = r.getMidY() - py;
        // Things ahead matter more than things behind; nearby beats far.
        float key = (dx < 0.f ? -dx * 2.f : dx) + std::abs(dy) * 0.5f;
        candidates.push_back({key, obj, e.category, e.param});
    }

    size_t n = std::min<size_t>(candidates.size(), kMaxObjects);
    std::partial_sort(candidates.begin(), candidates.begin() + n, candidates.end(),
        [](Candidate const& a, Candidate const& b) { return a.key < b.key; });

    for (size_t i = 0; i < n; i++) {
        auto const& c = candidates[i];
        auto const& r = c.object->getObjectRect();
        float dx = r.getMidX() - px;
        float dy = r.getMidY() - py;
        float rot = c.object->getRotation() * 0.0174532925f;
        float* row = objects + i * kObjFeatures;
        row[0] = dx / kWindowAhead;
        row[1] = dy / kWindowVert;
        row[2] = r.size.width / 120.f;
        row[3] = r.size.height / 120.f;
        row[4] = std::sin(rot);
        row[5] = std::cos(rot);
        row[6] = std::clamp(dx / vx, -1.f, 3.f); // seconds until the player reaches it
        row[7] = c.param;
        row[kObjBaseFeatures + c.category] = 1.f;
    }
    return static_cast<uint32_t>(n);
}

} // namespace gdzero
