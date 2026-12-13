// GDZero: exposes Geometry Dash to an external reinforcement-learning trainer.
//
// Each decision the mod sends the trainer (trainer/ in this repo) an observation of the
// player and nearby collidable objects, then blocks until the trainer replies with
// "hold" or "release". Deaths and completions end the episode, and the level is reset
// instantly with no death animation. While the trainer is connected the mod never calls
// GD's own death or level-complete logic, so nothing is saved to your stats.
//
// The trainer can be started from the pause menu (TrainerPopup.cpp) or from a terminal.

#include <Geode/Geode.hpp>
#include <unordered_set>
#include <Geode/modify/AppDelegate.hpp>
#include <Geode/modify/CCDirector.hpp>
#include <Geode/modify/CCScheduler.hpp>
#include <Geode/modify/GJBaseGameLayer.hpp>
#include <Geode/modify/GameObject.hpp>
#include <Geode/modify/MenuLayer.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <asp/fs/std.hpp>

#include <chrono>
#include <cstring>
#include <vector>

#include "Clones.hpp"
#include "Controller.hpp"
#include "Net.hpp"
#include "Observation.hpp"
#include "Process.hpp"
#include "Protocol.hpp"

using namespace geode::prelude;
using namespace gdzero;
using namespace gdzero::proto;

namespace {

constexpr int kRecvTimeoutMs = 15'000; // trainer never blocks on learning; a long wait means it hung (GD would show "Not Responding")
constexpr double kReconnectIntervalSec = 2.0;
constexpr float kCheckpointMargin = 2.f;      // units of clearance required around spikes
constexpr int kCheckpointMaxWaitFrames = 120; // give up on a deferred checkpoint after ~2 s
constexpr int kMaxRespawnFixes = 8;

// Where wall-clock time goes, reported every few seconds (log + status label).
struct Perf {
    double windowStart = 0;
    int decisions = 0, replayed = 0, ticks = 0, frames = 0, resets = 0;
    double observe = 0, trainer = 0, physics = 0, reset = 0, render = 0;
    double game = 0, visibility = 0, particles = 0, shader = 0; // inside GD's per-step update
    std::string last;
};

class ScopedTimer {
public:
    explicit ScopedTimer(double& acc);
    ~ScopedTimer();
private:
    double& m_acc;
    double m_start;
};

struct Agent {
    PlayLayer* layer = nullptr;
    ObjectCache cache;

    uint32_t episode = 0;
    uint32_t tick = 0;
    bool holding = false;
    bool dead = false;
    bool won = false;
    bool frozen = false;       // episode over; waiting for postUpdate to reset
    bool pendingReset = false;
    std::vector<std::pair<uint8_t, uint32_t>> pendingCommands; // (command, arg)
    std::vector<uint8_t> replay; // inputs the trainer sent ahead (kMsgReplay)
    size_t replayPos = 0;
    // Player 1's death, kept while clones play on after it
    uint32_t deathTick = 0;
    float deathPercent = 0.f, deathX = 0.f;

    // Progress sent by the trainer, for the HUD
    StatusPayload status{};
    bool hasStatus = false;
    bool watch = false; // play mode launched from the panel: real time, no turbo

    // Search snapshots (protocol v7): saved state to restart attempts from, instead of 0%
    // (v7.1 multi-slot): CmdSnapshot arg = (slots << 16) | window decisions: during the replay
    // sent with it, save up to `slots` states spread over its last `window` decisions.
    struct SnapSlot {
        CheckpointObject* cp = nullptr;
        PlayerObject* player = nullptr; // hidden copy of player 1 (copyAttributes)
        uint32_t tick = 0;
    };
    std::vector<SnapSlot> snaps;        // taken slots (players are kept and reused)
    size_t snapsUsed = 0;
    bool snapPlanActive = false;
    std::vector<size_t> snapTargets;    // replayPos targets, ascending
    size_t snapNext = 0;
    int restoreSlot = -1;               // CmdRestore: the coming reset restores this slot
    int snapsTaken = 0, snapsRestored = 0;

    // Checkpoint safety
    bool checkpointPending = false;
    int checkpointWaitFrames = 0;
    int checkpointsDeferred = 0;
    int checkpointsRemoved = 0;

    // Session stats for the current level
    float bestPercent = 0.f;
    int attempts = 0;
    int completions = 0;

    // Trainer process launched from the UI
    bool launched = false;
    TrainerMode launchedMode = TrainerMode::Practice;
    std::string launchedRun;
    double launchTime = 0;
    double suppressConnectUntil = 0;

    // settings (read on level entry)
    int frameSkip = 4;
    float speed = 1.f;
    bool turbo = true;
    int renderFps = 5;
    Perf perf;
    uint16_t port = 27940;
    bool keepRunningUnfocused = true;

    double lastConnectAttempt = -1e9;
    double lastRenderSeconds = 0;
    bool visualFrame = true;   // turbo: this update is followed by a drawn frame
    double avgStepSeconds = 0;
    int labelCounter = 0;
    struct Hud {
        CCNode* root = nullptr;
        CCLabelBMFont* title = nullptr;
        CCLabelBMFont* phase = nullptr;
        CCLabelBMFont* info = nullptr;
        CCLabelBMFont* stats = nullptr;
        CCLabelBMFont* perf = nullptr;
        CCNode* bar = nullptr;
        CCLayerColor* frontier = nullptr;  // reach of the best real run (yellow)
        CCLayerColor* takeover = nullptr;  // part the AI has mastered (blue)
        CCLayerColor* model = nullptr;     // AI alone from 0% (green)
        CCLayerColor* best = nullptr;      // best % marker (white)
    } hud;

    std::vector<uint8_t> sendBuffer;
};
Agent g;

double nowSeconds() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

ScopedTimer::ScopedTimer(double& acc) : m_acc(acc), m_start(nowSeconds()) {}
ScopedTimer::~ScopedTimer() { m_acc += nowSeconds() - m_start; }

void reportPerf() {
    auto& p = g.perf;
    double now = nowSeconds();
    if (p.windowStart == 0) {
        p.windowStart = now;
        return;
    }
    double wall = now - p.windowStart;
    if (wall < 5.0) return;
    auto pct = [&](double t) { return 100.0 * t / wall; };
    double other = std::max(0.0, wall - p.observe - p.trainer - p.physics - p.reset - p.render);
    p.last = fmt::format(
        "{:.0f} decisions/s ({:.1f}x real time), {} fps | trainer {:.0f}%, physics {:.0f}%, "
        "observe {:.0f}%, resets {:.0f}% ({:.1f}/s), render {:.0f}%, other {:.0f}%, replayed {:.0f}% | "
        "GD step {:.0f}% (visibility {:.0f}%, particles {:.0f}%, shader {:.0f}%)",
        p.decisions / wall, p.ticks / wall / 240.0, static_cast<int>(p.frames / wall + 0.5),
        pct(p.trainer), pct(p.physics), pct(p.observe), pct(p.reset), p.resets / wall,
        pct(p.render), pct(other), p.decisions ? 100.0 * p.replayed / p.decisions : 0.0,
        pct(p.game), pct(p.visibility), pct(p.particles), pct(p.shader));
    log::info("GDZero perf: {} | {} | snapshots: {} taken, {} restored", p.last, clones::stats(),
              g.snapsTaken, g.snapsRestored);
    std::string keep = std::move(p.last);
    p = Perf{};
    p.windowStart = now;
    p.last = std::move(keep);
}

// Experimental (--geode:gdzero-fast-visuals=true): in turbo, skip GD's purely visual
// per-step work (object visibility, particles, shaders) except right before a drawn frame.
// Only safe if saved exact runs still replay to 100% with it on.
bool fastVisuals() {
    static bool const on = Loader::get()->getLaunchFlag("gdzero-fast-visuals");
    return on;
}

bool enabled() {
    return Mod::get()->getSettingValue<bool>("enabled");
}

// Unattended training: GD started with --geode:gdzero-autopilot=true opens a main level
// (--geode:gdzero-level=<id>, default 1 = Stereo Madness) straight from the menu, mutes
// itself and never pauses when it loses focus. The trainer is started separately.
bool autopilot() {
    static bool const on = Loader::get()->getLaunchFlag("gdzero-autopilot");
    return on;
}

int autopilotLevel() {
    auto arg = Loader::get()->getLaunchArgument("gdzero-level");
    if (!arg) return 1;
    int id = std::atoi(arg->c_str());
    return id > 0 ? id : 1;
}

void muteAll() {
    auto engine = FMODAudioEngine::sharedEngine();
    if (!engine || !engine->m_system) return;
    FMOD::ChannelGroup* master = nullptr;
    if (engine->m_system->getMasterChannelGroup(&master) == FMOD_OK && master) master->setMute(true);
}

// The PlayLayer we're driving, or nullptr.
PlayLayer* current() {
    auto pl = PlayLayer::get();
    return (pl && pl == g.layer) ? pl : nullptr;
}

bool active() {
    return current() && net::isConnected();
}

void readSettings() {
    auto mod = Mod::get();
    g.frameSkip = static_cast<int>(std::clamp<int64_t>(mod->getSettingValue<int64_t>("frame-skip"), 1, 16));
    g.speed = static_cast<float>(std::clamp(mod->getSettingValue<double>("speedhack"), 0.1, 16.0));
    g.port = static_cast<uint16_t>(std::clamp<int64_t>(mod->getSettingValue<int64_t>("port"), 1024, 65535));
    g.keepRunningUnfocused = mod->getSettingValue<bool>("keep-running-unfocused");
    g.turbo = mod->getSettingValue<bool>("turbo");
    g.renderFps = static_cast<int>(std::clamp<int64_t>(mod->getSettingValue<int64_t>("turbo-render-fps"), 1, 60));
    if (autopilot()) {
        // Unattended: nobody is watching, so draw as little as possible (default 1 fps).
        auto fps = Loader::get()->getLaunchArgument("gdzero-render-fps");
        g.renderFps = std::clamp(fps ? std::atoi(fps->c_str()) : 1, 1, 60);
        // Unattended runs use their own port so they never meet a trainer started from the panel.
        if (auto port = Loader::get()->getLaunchArgument("gdzero-port")) {
            g.port = static_cast<uint16_t>(std::clamp(std::atoi(port->c_str()), 1024, 65535));
        }
        g.keepRunningUnfocused = true;
    }
}

// Turbo: while the trainer drives an unpaused level, physics runs in a tight loop and
// GD only draws turboRenderFps frames per second.
bool turboActive() {
    return g.turbo && !g.watch && active() && !g.layer->m_isPaused;
}

template <class T>
void appendBytes(std::vector<uint8_t>& buf, T const& value) {
    auto p = reinterpret_cast<uint8_t const*>(&value);
    buf.insert(buf.end(), p, p + sizeof(T));
}

void sendHello(PlayLayer* pl) {
    HelloPayload hello{};
    hello.version = kVersion;
    hello.frameSkip = static_cast<uint32_t>(g.frameSkip);
    hello.maxObjects = kMaxObjects;
    hello.objFeatures = kObjFeatures;
    hello.playerFeatures = kPlayerFeatures;
    hello.practice = pl->m_isPracticeMode;
    hello.platformer = pl->m_isPlatformer;
    if (auto level = pl->m_level) {
        hello.levelID = level->m_levelID.value();
        std::string name = level->m_levelName;
        std::strncpy(hello.name, name.c_str(), sizeof(hello.name) - 1);
    }

    std::vector<uint8_t> buf;
    appendBytes(buf, MsgHeader{kMsgHello, sizeof(HelloPayload)});
    appendBytes(buf, hello);
    if (net::sendAll(buf.data(), buf.size())) {
        log::info("GDZero: connected to trainer, level \"{}\" ({})", hello.name, hello.levelID);
    }
}

void tryConnect(PlayLayer* pl, bool force) {
    if (!enabled() || net::isConnected()) return;
    double now = nowSeconds();
    if (now < g.suppressConnectUntil) return;
    if (!force && now - g.lastConnectAttempt < kReconnectIntervalSec) return;
    g.lastConnectAttempt = now;
    if (net::connectTo("127.0.0.1", g.port, 50)) {
        g.hasStatus = false;
        sendHello(pl);
        // Start the trainer on a clean episode.
        g.frozen = true;
        g.pendingReset = true;
    }
}

void setHolding(GJBaseGameLayer* layer, bool hold) {
    if (hold == g.holding) return;
    layer->handleButton(hold, static_cast<int>(PlayerButton::Jump), true);
    g.holding = hold;
}

void clearEpisodeState() {
    g.replay.clear();
    g.replayPos = 0;
    g.frozen = false;
    g.pendingReset = false;
    g.pendingCommands.clear();
    g.checkpointPending = false;
}

void dropConnection(char const* where) {
    log::warn("GDZero: lost trainer connection during {}: {}", where, net::lastError());
    net::disconnect();
    clearEpisodeState();
    g.hasStatus = false;
}

// Sends one observation and applies the trainer's reply. Returns false if the connection
// dropped.
bool exchange(PlayLayer* pl, bool terminal) {
    auto& buf = g.sendBuffer;
    buf.resize(sizeof(MsgHeader) + kStepPayloadSize);

    auto header = reinterpret_cast<MsgHeader*>(buf.data());
    header->type = kMsgStep;
    header->length = kStepPayloadSize;

    auto step = reinterpret_cast<StepHeader*>(buf.data() + sizeof(MsgHeader));
    auto player = reinterpret_cast<float*>(buf.data() + sizeof(MsgHeader) + sizeof(StepHeader));
    auto objects = player + kPlayerFeatures;

    *step = StepHeader{};
    step->episode = g.episode;
    step->tick = g.tick;
    step->percent = g.dead ? g.deathPercent : pl->getCurrentPercent();
    step->playerX = g.dead ? g.deathX : (pl->m_player1 ? pl->m_player1->getPositionX() : 0.f);
    step->dead = g.dead;
    step->won = g.won;
    step->practice = pl->m_isPracticeMode;
    if (pl->m_isPracticeMode && pl->m_checkpointArray) {
        step->checkpoints = static_cast<uint8_t>(std::min(255u, pl->m_checkpointArray->count()));
    }
    {
        ScopedTimer t(g.perf.observe);
        step->numObjects = buildObservation(pl, g.cache, g.holding, player, objects);
    }

    ScopedTimer trainerTimer(g.perf.trainer);
    g.perf.decisions++;
    if (!net::sendAll(buf.data(), buf.size())) {
        dropConnection("send");
        return false;
    }

    MsgHeader replyHeader{};
    ActionPayload action{};
    // The trainer may send a status message (HUD progress) right before the action.
    for (;;) {
        if (!net::recvAll(&replyHeader, sizeof(replyHeader), kRecvTimeoutMs)) {
            dropConnection("receive");
            return false;
        }
        if (replyHeader.type == kMsgBranch && replyHeader.length == sizeof(BranchPayload)) {
            BranchPayload branch{};
            if (!net::recvAll(&branch, sizeof(branch), kRecvTimeoutMs)) {
                dropConnection("receive");
                return false;
            }
            if (!terminal) clones::start(pl, branch);
            continue;
        }
        if (replyHeader.type == kMsgReplay && replyHeader.length <= kMaxReplay) {
            g.replay.resize(replyHeader.length);
            g.replayPos = 0;
            if (replyHeader.length > 0 && !net::recvAll(g.replay.data(), replyHeader.length, kRecvTimeoutMs)) {
                dropConnection("receive");
                return false;
            }
            continue;
        }
        if (replyHeader.type != kMsgStatus || replyHeader.length != sizeof(StatusPayload)) break;
        if (!net::recvAll(&g.status, sizeof(StatusPayload), kRecvTimeoutMs)) {
            dropConnection("receive");
            return false;
        }
        g.status.line[sizeof(g.status.line) - 1] = 0;
        g.hasStatus = true;
    }
    if (replyHeader.type != kMsgAction || replyHeader.length != sizeof(ActionPayload) ||
        !net::recvAll(&action, sizeof(action), kRecvTimeoutMs)) {
        dropConnection("receive");
        return false;
    }

    if (action.command == CmdReset) {
        g.frozen = true;
        g.pendingReset = true;
    } else if (action.command != CmdNone) {
        g.pendingCommands.push_back({action.command, action.arg});
    }
    if (!terminal && !g.frozen) {
        setHolding(pl, action.hold != 0);
    }
    return true;
}

// Reports the end of an episode and schedules the reset.
void finishEpisode(PlayLayer* pl) {
    float percent = g.won ? 100.f : (g.dead ? g.deathPercent : pl->getCurrentPercent());
    if (clones::active()) {
        // The clones' runs go just before the terminal step.
        auto payload = clones::results(pl);
        std::vector<uint8_t> msg;
        appendBytes(msg, MsgHeader{kMsgCloneResults, static_cast<uint32_t>(payload.size())});
        msg.insert(msg.end(), payload.begin(), payload.end());
        if (!net::sendAll(msg.data(), msg.size())) {
            dropConnection("send");
            return;
        }
        clones::clear();
    }
    g.attempts++;
    if (g.won) g.completions++;
    g.bestPercent = std::max(g.bestPercent, percent);

    if (exchange(pl, true)) {
        g.frozen = true;
        g.pendingReset = true;
    }
}

// Ladder (rated online levels): ids 1-22 are main levels, anything else is downloaded with
// GD's own client and then opened. After 3 failed downloads main level 1 opens instead, which
// tells the trainer the level is unavailable (it then picks another one).
// Two-player levels need a second player the agent can't control: open main level 1 instead,
// which the trainer reads as "unavailable" (same as a failed download).
void playOnlineLevel(GJGameLevel* level) {
    if (level && level->m_twoPlayerMode) {
        log::warn("GDZero: level {} is a two-player level, skipping it", level->m_levelName);
        level = GameLevelManager::sharedState()->getMainLevel(1, false);
    }
    if (level) CCDirector::get()->replaceScene(PlayLayer::scene(level, false));
}

struct LevelDownloader : public LevelDownloadDelegate {
    int pending = 0;
    int tries = 0;

    void levelDownloadFinished(GJGameLevel* level) override {
        auto glm = GameLevelManager::sharedState();
        if (glm->m_levelDownloadDelegate == this) glm->m_levelDownloadDelegate = nullptr;
        log::info("GDZero: downloaded online level {}", pending);
        pending = 0;
        playOnlineLevel(level);
    }

    void levelDownloadFailed(int response) override {
        auto glm = GameLevelManager::sharedState();
        log::warn("GDZero: download of level {} failed ({}), try {}", pending, response, tries + 1);
        if (++tries < 3) {
            int id = pending;
            Loader::get()->queueInMainThread([id] { GameLevelManager::sharedState()->downloadLevel(id, false, 0); });
            return;
        }
        if (glm->m_levelDownloadDelegate == this) glm->m_levelDownloadDelegate = nullptr;
        pending = 0;
        if (auto level = glm->getMainLevel(1, false)) CCDirector::get()->replaceScene(PlayLayer::scene(level, false));
    }
};

void openLevelById(int id) {
    auto glm = GameLevelManager::sharedState();
    if (id >= 1 && id <= 22) {
        if (auto level = glm->getMainLevel(id, false)) CCDirector::get()->replaceScene(PlayLayer::scene(level, false));
        return;
    }
    if (glm->hasDownloadedLevel(id)) {
        auto level = glm->getSavedLevel(id);
        if (level && !std::string(level->m_levelString).empty()) {
            playOnlineLevel(level);
            return;
        }
    }
    static LevelDownloader downloader;
    downloader.pending = id;
    downloader.tries = 0;
    glm->m_levelDownloadDelegate = &downloader;
    log::info("GDZero: downloading online level {}", id);
    glm->downloadLevel(id, false, 0);
}

// Opens main level `id` once the current level has been left (onQuit fades to the level
// list first; replacing the scene in the middle of that transition would break it).
void loadMainLevelWhenReady(int id, int frames) {
    Loader::get()->queueInMainThread([id, frames] {
        auto scene = CCDirector::get()->getRunningScene();
        bool busy = PlayLayer::get() != nullptr || typeinfo_cast<CCTransitionScene*>(scene) != nullptr;
        if (busy && frames < 900) return loadMainLevelWhenReady(id, frames + 1);
        openLevelById(id);
    });
}

// Campaign: the trainer asks for the next level.
void openMainLevel(PlayLayer* pl, int id) {
    log::info("GDZero: campaign: leaving this level for main level {}", id);
    if (g.holding) setHolding(pl, false);
    clearEpisodeState();
    g.frozen = true; // stop driving this layer; the new one says hello when it starts
    Loader::get()->queueInMainThread([id] {
        if (auto layer = PlayLayer::get()) layer->onQuit();
        loadMainLevelWhenReady(id, 0);
    });
}

void applyCommand(PlayLayer* pl, uint8_t cmd, uint32_t arg) {
    switch (cmd) {
        case CmdLoadLevel:
            if (arg > 0) openMainLevel(pl, static_cast<int>(arg));
            break;
        case CmdSnapshot: {
            // The old slots go now: if none can be taken (the attempt dies early, never on the
            // ground), a restore finds none and the trainer sees tick 0.
            for (size_t i = 0; i < g.snapsUsed; i++) {
                if (g.snaps[i].cp) g.snaps[i].cp->release();
                g.snaps[i].cp = nullptr;
            }
            g.snapsUsed = 0;
            size_t slots = std::clamp<size_t>(arg >> 16, 1, 32), window = arg & 0xFFFF;
            // replayPos counts the inputs played so far; the replay ends at replay.size().
            size_t end = g.replay.size(), start = end > window ? end - window : 0;
            g.snapTargets.clear();
            for (size_t i = 0; i < slots; i++) g.snapTargets.push_back(start + (end - start) * i / slots);
            g.snapNext = 0;
            g.snapPlanActive = true;
            break;
        }
        case CmdRestore:
            g.restoreSlot = static_cast<int>(arg);
            break;
        case CmdMarkCheckpoint:
            // Placed in postUpdate once the player is clear of spikes (see placePendingCheckpoint).
            if (pl->m_isPracticeMode) {
                g.checkpointPending = true;
                g.checkpointWaitFrames = 0;
            }
            break;
        case CmdRemoveCheckpoint:
            if (pl->m_isPracticeMode) pl->removeCheckpoint(false);
            break;
        case CmdClearCheckpoints:
            if (pl->m_isPracticeMode) pl->removeAllCheckpoints();
            g.checkpointPending = false;
            break;
        case CmdPracticeOn:
            if (!pl->m_isPracticeMode) {
                pl->togglePracticeMode(true);
                g.frozen = true;
                g.pendingReset = true;
            }
            break;
        case CmdPracticeOff:
            if (pl->m_isPracticeMode) {
                pl->togglePracticeMode(false);
                g.frozen = true;
                g.pendingReset = true;
            }
            g.checkpointPending = false;
            break;
        default:
            break;
    }
}

// Modes that can't steer in mid-air: a checkpoint taken while airborne locks in a
// trajectory that may already end in a spike.
bool needsGround(PlayerObject* p) {
    return !(p->m_isShip || p->m_isBird || p->m_isDart || p->m_isSwing);
}

bool safeToCheckpoint(PlayLayer* pl) {
    auto airborne = [](PlayerObject* p) { return p && needsGround(p) && !p->m_isOnGround; };
    if (airborne(pl->m_player1)) return false;
    if (pl->m_gameState.m_isDualMode && airborne(pl->m_player2)) return false;
    return !playerTouchesHazard(pl, g.cache, kCheckpointMargin);
}

// Places a requested checkpoint only when it's safe: no hitbox in or right next to a spike,
// and (for cube/ball/robot/spider) standing on something rather than mid-jump. If that
// doesn't happen within kCheckpointMaxWaitFrames, the request is dropped.
void placePendingCheckpoint(PlayLayer* pl) {
    if (!g.checkpointPending) return;
    if (!pl->m_isPracticeMode || g.dead || g.won || g.frozen || g.pendingReset) {
        g.checkpointPending = false;
        return;
    }
    if (!safeToCheckpoint(pl)) {
        if (g.checkpointWaitFrames == 0) g.checkpointsDeferred++;
        if (++g.checkpointWaitFrames > kCheckpointMaxWaitFrames) g.checkpointPending = false;
        return;
    }
    pl->markCheckpoint();
    g.checkpointPending = false;
}

bool isMainLevel(PlayLayer* pl) {
    if (!pl || !pl->m_level) return false;
    int id = pl->m_level->m_levelID.value();
    return id >= 1 && id <= 22;
}

std::string trainerExecutableCommand(TrainerMode mode, std::string const& run) {
    auto python = Mod::get()->getSettingValue<std::string>("python");
    if (python.empty()) python = "python";
    std::string args;
    switch (mode) {
        case TrainerMode::Practice: args = "train"; break;
        // Normal mode on a main level runs the campaign: beat it, then the next one, ...
        case TrainerMode::Normal:
            args = isMainLevel(PlayLayer::get()) ? "train --no-practice --campaign main" : "train --no-practice";
            break;
        case TrainerMode::Watch: args = "play"; break;
        case TrainerMode::WatchReplay: args = "play --replay"; break;
    }
    // cmd.exe keeps the console open if python fails to start, so the error is readable.
    auto runsDir = gdzero::modelsFolder().string();
    return fmt::format("cmd.exe /s /c \"\"{}\" -u -m gdzero {} --run {} --runs-dir \"{}\" --port {} || pause\"",
                       python, args, run, runsDir, g.port);
}

// ---- HUD ---------------------------------------------------------------------------------
// Top-left panel: level + phase, a progress bar over the level (yellow: how far the best
// real run from 0% reaches; blue: the part the AI has mastered; green: how far the AI gets
// alone from 0%; white tick: best % reached), a description line and stats.

constexpr float kHudW = 260.f, kHudH = 66.f, kBarW = 244.f, kBarH = 8.f;

struct PhaseStyle {
    char const* name;
    ccColor3B color;
};

PhaseStyle phaseStyle(uint8_t phase) {
    switch (phase) {
        case PhasePractice: return {"PRACTICE", {255, 160, 40}};
        case PhaseFrontier: return {"SEARCHING", {255, 220, 40}};
        case PhaseCloning:  return {"STUDYING", {200, 130, 255}};
        case PhaseBackplay: return {"LEARNING", {40, 180, 255}};
        case PhaseBeaten:   return {"BEATEN", {70, 235, 100}};
        case PhaseWatching: return {"WATCHING", {255, 255, 255}};
        default:            return {"IDLE", {160, 160, 160}};
    }
}

CCLayerColor* barLayer(ccColor4B color, float x, float w, float h = kBarH) {
    auto layer = CCLayerColor::create(color, std::max(0.f, w), h);
    layer->setPosition({x, 0.f});
    return layer;
}

void buildHud(PlayLayer* pl) {
    auto& h = g.hud;
    h = {};
    auto win = CCDirector::get()->getWinSize();
    h.root = CCNode::create();
    h.root->setID("hud"_spr);
    h.root->setPosition({6.f, win.height - 6.f});
    pl->addChild(h.root, 1000);

    auto bg = CCScale9Sprite::create("square02_001.png", {0, 0, 80, 80});
    bg->setContentSize({kHudW, kHudH});
    bg->setAnchorPoint({0.f, 1.f});
    bg->setOpacity(130);
    h.root->addChild(bg);

    auto label = [&](char const* font, float scale, CCPoint pos, CCPoint anchor) {
        auto l = CCLabelBMFont::create("", font);
        l->setScale(scale);
        l->setAnchorPoint(anchor);
        l->setPosition(pos);
        h.root->addChild(l, 2);
        return l;
    };
    h.title = label("bigFont.fnt", 0.36f, {8.f, -6.f}, {0.f, 1.f});
    h.phase = label("bigFont.fnt", 0.3f, {kHudW - 8.f, -7.f}, {1.f, 1.f});
    h.info = label("chatFont.fnt", 0.5f, {8.f, -38.f}, {0.f, 1.f});
    h.stats = label("chatFont.fnt", 0.45f, {8.f, -51.f}, {0.f, 1.f});
    h.perf = label("chatFont.fnt", 0.4f, {2.f, -kHudH - 3.f}, {0.f, 1.f});
    h.perf->setColor({170, 170, 170});
    h.perf->setOpacity(170);

    h.bar = CCNode::create();
    h.bar->setPosition({8.f, -32.f});
    h.root->addChild(h.bar, 1);
    h.bar->addChild(barLayer({255, 255, 255, 35}, 0.f, kBarW));
    h.frontier = barLayer({255, 210, 40, 110}, 0.f, 0.f);
    h.takeover = barLayer({40, 170, 255, 230}, kBarW, 0.f);
    h.model = barLayer({70, 235, 100, 255}, 0.f, 0.f, kBarH - 2.f);
    h.model->setPositionY(1.f);
    h.best = barLayer({255, 255, 255, 255}, 0.f, 1.5f, kBarH + 4.f);
    h.best->setPositionY(-2.f);
    for (auto layer : {h.frontier, h.takeover, h.model, h.best}) h.bar->addChild(layer);
}

void updateHud(PlayLayer* pl) {
    auto& h = g.hud;
    if (!h.root) return;
    if (++g.labelCounter % 15 != 0) return;

    std::string levelName = pl->m_level ? std::string(pl->m_level->m_levelName) : "GDZero";
    h.title->setString(levelName.c_str());
    h.title->limitLabelWidth(kHudW - 100.f, 0.36f, 0.15f);

    bool connected = enabled() && net::isConnected();
    auto& st = g.status;
    uint8_t phase = connected ? (g.hasStatus ? st.phase : static_cast<uint8_t>(PhaseIdle)) : PhaseIdle;
    if (connected && !g.hasStatus) phase = pl->m_isPracticeMode ? PhasePractice : PhaseFrontier;
    auto style = phaseStyle(phase);
    h.phase->setString(style.name);
    h.phase->setColor(style.color);
    h.bar->setVisible(connected);

    if (!connected) {
        h.info->setString(!enabled() ? "disabled in the mod settings"
                          : process::isRunning() ? "starting the trainer..."
                                                 : "idle: pause menu > AI to start");
        h.stats->setString("");
        h.perf->setString("");
        return;
    }

    auto pct = [](float v) { return std::clamp(v, 0.f, 100.f) / 100.f; };
    float best = g.hasStatus ? st.levelBest : g.bestPercent;
    h.frontier->setContentSize({kBarW * pct(g.hasStatus ? st.frontier : best), kBarH});
    float take = g.hasStatus ? pct(st.takeover) : 1.f;
    h.takeover->setPositionX(kBarW * take);
    h.takeover->setContentSize({kBarW * (1.f - take), kBarH});
    h.model->setContentSize({kBarW * pct(g.hasStatus ? st.modelBest : 0.f), kBarH - 2.f});
    h.best->setPositionX(kBarW * pct(best) - 0.75f);

    h.info->setString(g.hasStatus && st.line[0] ? st.line : "training");
    h.info->limitLabelWidth(kHudW - 16.f, 0.5f, 0.2f);

    std::string stats;
    if (g.hasStatus) {
        stats = fmt::format("attempt {}  |  best {:.1f}%  |  AI alone {:.1f}%", st.attempts + 1, st.levelBest,
                            st.modelBest);
        if (st.levelsTotal > 0) stats += fmt::format("  |  levels {}/{}", st.levelsBeaten, st.levelsTotal);
    } else {
        stats = fmt::format("attempt {}  |  best {:.1f}%", g.attempts + 1, g.bestPercent);
    }
    h.stats->setString(stats.c_str());
    h.stats->limitLabelWidth(kHudW - 16.f, 0.45f, 0.2f);
    h.perf->setString(g.perf.last.c_str());
    h.perf->limitLabelWidth(kHudW + 120.f, 0.4f, 0.2f);
}

} // namespace

// ---- Controller (used by the pause-menu popup) -------------------------------------------

namespace gdzero {

namespace {
std::filesystem::path folderSetting(char const* key) {
    auto value = Mod::get()->getSettingValue<asp::fs::Path>(key);
    return value.toStdPath().unwrapOrDefault();
}

void setFolderSetting(char const* key, std::filesystem::path const& path) {
    Mod::get()->setSettingValue<asp::fs::Path>(key, asp::fs::Path::fromStdPath(path));
}

std::filesystem::path defaultTrainerFolder() {
    return std::filesystem::path(GDZERO_TRAINER_DIR).make_preferred();
}
} // namespace

std::filesystem::path trainerFolder() {
    auto folder = folderSetting("trainer-folder");
    return folder.empty() ? defaultTrainerFolder() : folder.make_preferred();
}

std::filesystem::path campaignFile(std::string const& runName) {
    return modelsFolder() / (runName.empty() ? std::string("default") : runName) / "campaign.json";
}

char const* modeName(TrainerMode mode) {
    switch (mode) {
        case TrainerMode::Practice: return "Practice mode";
        case TrainerMode::Normal: return "Normal mode";
        case TrainerMode::Watch: return "Watching the AI";
        case TrainerMode::WatchReplay: return "Replaying the best run";
    }
    return "";
}

std::filesystem::path modelsFolder() {
    auto folder = folderSetting("models-folder");
    return folder.empty() ? trainerFolder() / "runs" : folder.make_preferred();
}

void stopTrainer() {
    if (net::isConnected()) {
        MsgHeader bye{kMsgShutdown, 0};
        net::sendAll(&bye, sizeof(bye));
        net::disconnect();
    }
    if (auto pl = current(); pl && g.holding) setHolding(pl, false);
    clearEpisodeState();
    // Swallowed deaths need a real reset now that nobody will report them.
    if (auto pl = current(); pl && (g.dead || g.won)) pl->resetLevel();
    process::stop(20000);
    g.launched = false;
    g.watch = false;
    g.hasStatus = false;
    // Don't reconnect to the trainer while it's shutting down.
    g.suppressConnectUntil = nowSeconds() + 3.0;
}

bool startTrainer(TrainerMode mode, std::string const& runName, std::string& error) {
    auto folder = trainerFolder();
    std::error_code ec;
    if (!std::filesystem::exists(folder / "gdzero" / "__main__.py", ec)) {
        error = fmt::format("Trainer not found in\n{}\nSet the trainer folder in the mod settings.",
                            folder.string());
        return false;
    }
    std::string run = runName.empty() ? "default" : runName;

    if (net::isConnected() || process::isRunning()) stopTrainer();
    readSettings();

    if (!process::launch(trainerExecutableCommand(mode, run), folder.string(), error)) {
        return false;
    }
    g.launched = true;
    g.launchedMode = mode;
    g.watch = mode == TrainerMode::Watch || mode == TrainerMode::WatchReplay;
    g.launchedRun = run;
    g.launchTime = nowSeconds();
    g.suppressConnectUntil = 0;
    g.lastConnectAttempt = -1e9;
    log::info("GDZero: launched trainer ({}, run '{}')", modeName(mode), run);
    return true;
}

std::string trainerStatus() {
    bool running = process::isRunning();
    if (g.launched && !running && !net::isConnected()) {
        g.launched = false;
        return "Trainer exited (check its console window for errors)";
    }
    if (net::isConnected()) {
        if (!g.launched) return "Connected to a trainer started outside GD";
        return fmt::format("{} with model '{}'", modeName(g.launchedMode), g.launchedRun);
    }
    if (running) {
        double t = nowSeconds() - g.launchTime;
        return t < 30 ? "Starting trainer (loading PyTorch)... resume the level"
                      : "Trainer running, waiting to connect: resume the level";
    }
    return "Not running";
}

std::string sessionSummary() {
    auto text = fmt::format("This level: best {:.1f}% | {} attempts | {} completions\n"
                            "Spike checkpoints: {} moved, {} removed on respawn",
                            g.bestPercent, g.attempts, g.completions, g.checkpointsDeferred, g.checkpointsRemoved);
    if (!g.perf.last.empty()) text += "\n" + g.perf.last;
    return text;
}

} // namespace gdzero

// Show real default paths in the settings menu instead of empty boxes.
$on_mod(Loaded) {
    // One-time "fast training" preset, applied over previously saved settings.
    constexpr int kPresetVersion = 2;
    auto mod = Mod::get();
    if (mod->getSavedValue<int64_t>("preset-version", 0) < kPresetVersion) {
        mod->setSettingValue<bool>("turbo", true);
        mod->setSettingValue<int64_t>("turbo-render-fps", 5);
        mod->setSettingValue<int64_t>("frame-skip", 4);
        mod->setSettingValue<bool>("keep-running-unfocused", true);
        mod->setSavedValue<int64_t>("preset-version", kPresetVersion);
        log::info("GDZero: applied fast-training settings preset v{}", kPresetVersion);
    }

    if (folderSetting("trainer-folder").empty()) setFolderSetting("trainer-folder", defaultTrainerFolder());
    if (folderSetting("models-folder").empty()) setFolderSetting("models-folder", trainerFolder() / "runs");
    if (Mod::get()->getSavedValue<std::string>("run-name").empty()) {
        Mod::get()->setSavedValue<std::string>("run-name", "default");
    }
}

// ---- Hooks -------------------------------------------------------------------------------

bool skipVisuals() {
    return fastVisuals() && !g.visualFrame && turboActive();
}

// Player 1 is dead but clones that branched off are still alive (and within their time).
bool ghosting() {
    return g.dead && !g.won && clones::branched() && clones::anyAlive() && !clones::timeUp(g.tick - g.deathTick);
}

// ---- Deterministic randomness ----------------------------------------------------------------
// GameToolbox::fast_rand is inlined on Windows (state = state * 214013 + 2531011): its state
// variables, found by scanning GeometryDash.exe (2.2091; other versions need a new scan) for `imul r32, [rip+x], 214013`. Random
// triggers draw from them, so the bot sets them like the other seeds.
void seedInlinedRand(uint32_t seed) {
    static constexpr uintptr_t kStates[] = {0x90bfa8, 0x90bf68, 0x90bfd8, 0x90bff0, 0x90c080, 0x90c088};
    auto base = geode::base::get();
    for (size_t i = 0; i < std::size(kStates); i++) {
        *reinterpret_cast<uint32_t*>(base + kStates[i]) = seed + static_cast<uint32_t>(i) * 0x9e3779b9u;
    }
}

// ---- Restore probe (--geode:gdzero-restore-probe=P, used with `gdzero verify`) ---------------
// Question: can the search branch from a saved state instead of replaying the prefix from 0%
// (99% of all simulated decisions on Dec 7)? Only if a restore is exact. During a replay of a
// saved run, at the first decision past P% of it where the button is released and the player
// is grounded (or flying), save GD's checkpoint + a copy of player 1, record player 1 every
// decision until the run ends; then restore, replay the same inputs from there, and log the
// first decision where the two playthroughs differ. The restored playthrough is what the trainer
// sees, so `verify` prints WON for a level only if the restored run still wins.
namespace probe {
enum class Phase { Idle, Recording, Restoring, Replaying, Done };
struct Print {
    float x, y, yVel, rot;
    bool ground;
    bool operator==(Print const& o) const {
        // Physics only; rotation is compared separately (mostly visual for the cube).
        return x == o.x && y == o.y && yVel == o.yVel && ground == o.ground;
    }
};
Phase phase = Phase::Idle;
CheckpointObject* cp = nullptr;
PlayerObject* shadow = nullptr;
uint32_t snapTick = 0;
size_t snapPos = 0;
std::vector<uint8_t> savedReplay;
std::vector<Print> a, b;
float aEnd = 0.f;

int percent() {
    static int const p = [] {
        auto arg = Loader::get()->getLaunchArgument("gdzero-restore-probe");
        return arg ? std::clamp(std::atoi(arg->c_str()), 0, 99) : 0;
    }();
    return p;
}

Print print(PlayerObject* p) {
    return {p->m_position.x, p->m_position.y, static_cast<float>(p->m_yVelocity), p->getRotation(), p->m_isOnGround};
}

// Copies attributes without taking over the source's ghost trail (that crashed clones).
void copyPlayer(PlayerObject* dst, PlayerObject* src) {
    auto ownGhost = dst->m_ghostTrail;
    dst->copyAttributes(src);
    dst->m_ghostTrail = ownGhost;
}

void release() {
    if (cp) cp->release();
    if (shadow) {
        shadow->removeFromParent();
        shadow->release();
    }
    cp = nullptr;
    shadow = nullptr;
    savedReplay.clear();
    a.clear();
    b.clear();
}

void onReset() {
    release();
    phase = Phase::Idle;
}

// postUpdate, between decisions (turbo: one update = one decision).
void afterUpdate(PlayLayer* pl) {
    if (percent() == 0 || g.dead || g.won || g.frozen) return;
    auto p1 = pl->m_player1;
    if (phase == Phase::Idle && g.replay.size() > 200 && g.tick % static_cast<uint32_t>(g.frameSkip) == 0 &&
        g.replayPos * 100 >= g.replay.size() * static_cast<size_t>(percent()) && g.replayPos < g.replay.size() &&
        !g.holding && (p1->m_isOnGround || p1->m_isShip || p1->m_isBird || p1->m_isDart || p1->m_isSwing)) {
        cp = pl->createCheckpoint();
        if (!cp) return;
        cp->retain();
        shadow = PlayerObject::create(1, 1, pl, pl->m_objectLayer, true);
        shadow->retain();
        shadow->setVisible(false);
        pl->m_objectLayer->addChild(shadow);
        copyPlayer(shadow, p1);
        snapTick = g.tick;
        snapPos = g.replayPos;
        savedReplay = g.replay;
        phase = Phase::Recording;
    }
    if (phase == Phase::Recording) a.push_back(print(p1));
    if (phase == Phase::Replaying) b.push_back(print(p1));
}

// Episode end (processCommands): true = handled here, don't report it to the trainer yet.
bool interceptEnd(PlayLayer* pl) {
    if (phase == Phase::Recording) {
        aEnd = g.won ? 100.f : g.deathPercent;
        phase = Phase::Restoring;
        g.frozen = true; // physics stop; postUpdate restores
        return true;
    }
    if (phase == Phase::Replaying) {
        size_t n = std::min(a.size(), b.size()), first = n;
        float dy = 0.f;
        for (size_t i = 0; i < n; i++) {
            if (!(a[i] == b[i])) {
                if (first == n) first = i;
                dy = std::max(dy, std::abs(a[i].y - b[i].y));
            }
        }
        size_t rotFirst = n;
        for (size_t i = 0; i < n && rotFirst == n; i++) {
            if (a[i].rot != b[i].rot) rotFirst = i;
        }
        log::info("GDZero restore probe: rotation first differs at decision {} of {}", rotFirst, n);
        if (first < n) {
            auto const& u = a[first];
            auto const& v = b[first];
            log::info("GDZero restore probe: first difference: x {} / {}, y {} / {}, yVel {} / {}, rot {} / {}, "
                      "ground {} / {}", u.x, v.x, u.y, v.y, u.yVel, v.yVel, u.rot, v.rot, u.ground, v.ground);
        }
        float bEnd = g.won ? 100.f : g.deathPercent;
        log::info("GDZero restore probe: \"{}\" snapshot at decision {} of {}: original ended {:.1f}% after {} "
                  "decisions, restored ended {:.1f}% after {}; first difference: {} (max |dy| {:.4f})",
                  pl->m_level->m_levelName, snapPos, savedReplay.size(), aEnd, a.size(), bEnd, b.size(),
                  first == n ? std::string("none") : fmt::format("decision {} after the snapshot", first), dy);
        phase = Phase::Done;
    }
    return false;
}

} // namespace probe

// ---- Search snapshots (protocol v7) -------------------------------------------------------
// GD's checkpoint + a hidden copy of player 1 (copyAttributes): restoring both was bit-exact on
// the second half of all 20 saved main-level runs (restore probe, Dec 7).
void clearSnapshot() {
    for (auto& slot : g.snaps) {
        if (slot.cp) slot.cp->release();
        if (slot.player) {
            slot.player->removeFromParent();
            slot.player->release();
        }
    }
    g.snaps.clear();
    g.snapsUsed = 0;
    g.snapPlanActive = false;
    g.restoreSlot = -1;
}

void takeSnapshot(PlayLayer* pl) {
    auto cp = pl->createCheckpoint();
    if (!cp) return;
    cp->retain();
    if (g.snapsUsed == g.snaps.size()) g.snaps.emplace_back();
    auto& slot = g.snaps[g.snapsUsed++];
    slot.cp = cp;
    if (!slot.player) {
        slot.player = PlayerObject::create(1, 1, pl, pl->m_objectLayer, true);
        slot.player->retain();
        slot.player->setVisible(false);
        pl->m_objectLayer->addChild(slot.player);
    }
    probe::copyPlayer(slot.player, pl->m_player1);
    slot.tick = g.tick;
    g.snapsTaken++;
}

// postUpdate: while the requested replay plays, take a snapshot at the first good moment after
// each target. Good = button released (restoring a held button would need a press GD never saw)
// and on the ground in every mode (a ship restored mid-flight differed from the first decision
// on: restore probe at 35% of Electrodynamix, yVel 3.88 vs 2.99).
void maybeTakeSnapshot(PlayLayer* pl) {
    if (!g.snapPlanActive) return;
    if (g.dead || g.won || g.frozen || g.snapNext >= g.snapTargets.size()) {
        g.snapPlanActive = false;
        return;
    }
    if (g.replayPos < g.snapTargets[g.snapNext]) return;
    auto p1 = pl->m_player1;
    if (!g.holding && g.tick % static_cast<uint32_t>(g.frameSkip) == 0 && p1->m_isOnGround) {
        takeSnapshot(pl);
        g.snapNext++;
    }
    // Skip targets this moment has already passed (no good moment in between).
    while (g.snapNext < g.snapTargets.size() && g.snapNext + 1 < g.snapTargets.size() &&
           g.replayPos >= g.snapTargets[g.snapNext + 1]) {
        g.snapNext++;
    }
    if (g.replayPos >= g.replay.size()) g.snapPlanActive = false; // the replay is over
}

class $modify(GDZeroBaseLayer, GJBaseGameLayer) {
    void update(float dt) {
        if (current() != static_cast<GJBaseGameLayer*>(this)) return GJBaseGameLayer::update(dt);
        ScopedTimer t(g.perf.game);
        GJBaseGameLayer::update(dt);
    }

    void updateParticles(float dt) {
        if (current() != static_cast<GJBaseGameLayer*>(this)) return GJBaseGameLayer::updateParticles(dt);
        if (skipVisuals()) return;
        ScopedTimer t(g.perf.particles);
        GJBaseGameLayer::updateParticles(dt);
    }

    void updateShaderLayer(float dt) {
        if (current() != static_cast<GJBaseGameLayer*>(this)) return GJBaseGameLayer::updateShaderLayer(dt);
        if (skipVisuals()) return;
        ScopedTimer t(g.perf.shader);
        GJBaseGameLayer::updateShaderLayer(dt);
    }

    // Called once per physics tick (240 per second).
    void processCommands(float dt, bool isHalfTick, bool isLastTick) {
        auto pl = current();
        if (!pl || static_cast<GJBaseGameLayer*>(pl) != this || !net::isConnected()) {
            return GJBaseGameLayer::processCommands(dt, isHalfTick, isLastTick);
        }
        if (g.frozen) return; // physics paused until postUpdate resets the level

        bool decision = g.tick % static_cast<uint32_t>(g.frameSkip) == 0;
        if (g.dead || g.won) {
            if (!ghosting()) {
                if (!probe::interceptEnd(pl)) finishEpisode(pl);
                return;
            }
            // Player 1 died but clones are still exploring: keep the level running (player 1
            // goes on as a ghost, its death is already recorded).
            if (decision) {
                clones::decide(pl, g.frameSkip);
                setHolding(pl, false);
                g.perf.decisions++;
            }
            g.tick++;
            g.perf.ticks++;
            GJBaseGameLayer::processCommands(dt, isHalfTick, isLastTick);
            return;
        }

        if (decision) {
            clones::compare(pl, g.tick);
            if (clones::pending() && g.replayPos >= g.replay.size()) clones::branch();
            if (clones::branched()) clones::decide(pl, g.frameSkip);
        }
        if (g.tick % static_cast<uint32_t>(g.frameSkip) == 0 && g.replayPos < g.replay.size()) {
            // Inputs sent ahead by the trainer (a known prefix): no observation, no round trip.
            setHolding(pl, g.replay[g.replayPos++] != 0);
            g.perf.decisions++;
            g.perf.replayed++;
        } else if (g.tick % static_cast<uint32_t>(g.frameSkip) == 0) {
            if (!exchange(pl, false)) {
                return GJBaseGameLayer::processCommands(dt, isHalfTick, isLastTick);
            }
            if (g.frozen) return;
        }

        g.tick++;
        g.perf.ticks++;
        {
            // Random triggers: the same values at the same tick in every attempt, whatever the
            // visual updates between ticks consumed (see resetLevel).
            uint64_t s = (0x6d2b79f5ull + g.tick) * 0x9e3779b97f4a7c15ull;
            s ^= s >> 31;
            pl->m_randomSeed = s;
            pl->m_replayRandSeed = s;
            std::srand(static_cast<unsigned>(s));
            seedInlinedRand(static_cast<uint32_t>(s));
        }
        {
            ScopedTimer t(g.perf.physics);
            GJBaseGameLayer::processCommands(dt, isHalfTick, isLastTick);
        }

        if (!g.dead && m_levelEndAnimationStarted) g.won = true;
        if ((g.dead || g.won) && !ghosting() && !probe::interceptEnd(pl)) finishEpisode(pl);
    }
};

class $modify(GDZeroPlayLayer, PlayLayer) {
    bool init(GJGameLevel* level, bool dontCreateObjects) {
        if (!PlayLayer::init(level, dontCreateObjects)) return false;

        g.layer = this;
        g.cache.clear();
        probe::onReset(); // a new level: probe again
        g.snaps.clear(); // the old level's were released in onQuit
        g.snapsUsed = 0;
        g.snapPlanActive = false;
        g.restoreSlot = -1;
        g.tick = 0;
        g.holding = g.dead = g.won = false;
        clearEpisodeState();
        g.bestPercent = 0.f;
        g.attempts = g.completions = 0;
        g.checkpointsDeferred = g.checkpointsRemoved = 0;
        readSettings();

        buildHud(this);

        if (autopilot()) muteAll();
        if (enabled()) {
            if (!net::isConnected() && !process::isRunning() &&
                Mod::get()->getSettingValue<bool>("auto-start-trainer")) {
                std::string error;
                auto run = Mod::get()->getSavedValue<std::string>("run-name", "default");
                if (!startTrainer(TrainerMode::Practice, run, error)) {
                    log::error("GDZero: auto-start failed: {}", error);
                }
            }
            if (net::isConnected()) {
                sendHello(this);
            } else {
                tryConnect(this, true);
            }
        }
        return true;
    }

    void postUpdate(float dt) {
        PlayLayer::postUpdate(dt);
        if (current() != this) return;

        if (!net::isConnected()) {
            // The trainer vanished right after a death/win we swallowed: reset so the
            // player isn't left running through hazards.
            if (g.dead || g.won) this->resetLevel();
            tryConnect(this, false);
        } else {
            auto commands = std::move(g.pendingCommands);
            g.pendingCommands.clear();
            for (auto [cmd, arg] : commands) {
                applyCommand(this, cmd, arg);
                if (cmd == CmdLoadLevel) return; // leaving this level
            }

            if (probe::phase == probe::Phase::Restoring) {
                this->resetLevel(); // restores the probe's snapshot (see resetLevel)
            } else if (g.pendingReset) {
                g.checkpointPending = false;
                this->resetLevel();
            } else {
                placePendingCheckpoint(this);
                maybeTakeSnapshot(this);
                probe::afterUpdate(this);
            }
            reportPerf();
        }
        updateHud(this);
    }

    void updateVisibility(float dt) {
        if (current() != this) return PlayLayer::updateVisibility(dt);
        // Not skipped with fast visuals: it activates objects (Clubstep's trap remix starts
        // moving a group of platforms when they come into view), so running it only before
        // drawn frames (wall-clock timing) made the same inputs meet a different level.
        // In turbo every update is exactly one decision, so this runs on a fixed tick schedule.
        ScopedTimer t(g.perf.visibility);
        PlayLayer::updateVisibility(dt);
    }

    void resetLevel() {
        bool ours = current() == this;
        if (ours && probe::phase == probe::Phase::Restoring) {
            // Restore probe: GD's own checkpoint restore + player 1's saved attributes, and the
            // episode goes on from the snapshot (same tick, same remaining inputs).
            bool practice = m_isPracticeMode;
            m_isPracticeMode = true;
            m_checkpointArray->addObject(probe::cp); // not storeCheckpoint: see the snapshot restore
            if (g.holding) setHolding(this, false);
            PlayLayer::resetLevel();
            m_checkpointArray->removeObject(probe::cp);
            m_isPracticeMode = practice;
            probe::copyPlayer(m_player1, probe::shadow);
            g.tick = probe::snapTick;
            g.replay = probe::savedReplay;
            g.replayPos = probe::snapPos;
            g.dead = g.won = g.frozen = g.pendingReset = false;
            g.holding = false;
            probe::phase = probe::Phase::Replaying;
            return;
        }
        if (ours && g.restoreSlot >= 0 && g.snapsUsed > 0) {
            // Search snapshot: the new attempt starts where the chosen slot was taken.
            auto const& slot = g.snaps[static_cast<size_t>(g.restoreSlot) % g.snapsUsed];
            g.restoreSlot = -1;
            if (g.holding) setHolding(this, false);
            g.episode++;
            g.perf.resets++;
            ScopedTimer restoreTimer(g.perf.reset);
            // The checkpoint goes straight into GD's list for this one reset: storeCheckpoint in
            // practice mode also puts a checkpoint diamond into the level, one per restore, which
            // GD freed with the old snapshot while the level still drew it (crash in
            // preUpdateVisibility, Dec 7).
            bool practice = m_isPracticeMode;
            m_isPracticeMode = true;
            m_checkpointArray->addObject(slot.cp);
            PlayLayer::resetLevel();
            m_checkpointArray->removeObject(slot.cp);
            m_isPracticeMode = practice;
            probe::copyPlayer(m_player1, slot.player);
            g.tick = slot.tick;
            g.replay.clear();
            g.replayPos = 0;
            g.dead = g.won = g.frozen = g.pendingReset = false;
            g.holding = false;
            g.snapsRestored++;
            g.snapPlanActive = false;
            clones::reset(this);
            return;
        }
        g.restoreSlot = -1;
        g.snapPlanActive = false; // a request is for the attempt it came with
        if (ours) probe::onReset();
        if (ours) {
            if (g.holding) setHolding(this, false);
            // A reset we didn't ask for (e.g. the R key) also starts a new episode; the
            // trainer sees the episode number change and treats it as a truncation.
            if (g.tick > 0 || g.pendingReset || g.dead || g.won) g.episode++;
            g.tick = 0;
            g.dead = g.won = g.frozen = g.pendingReset = false;
            g.replay.clear();
            g.replayPos = 0;
            g.perf.resets++;
        }
        ScopedTimer resetTimer(g.perf.reset);
        PlayLayer::resetLevel();
        if (ours) {
            // Levels with random triggers (e.g. Clubstep's trap remix places some platforms at
            // random) draw from the layer's seed, which GD re-rolls on every reset: the same
            // inputs then met a different level. The bot uses the same seed every attempt.
            constexpr uint64_t kSeed = 0x6d2b79f5ull;
            m_randomSeed = kSeed;
            m_replayRandSeed = kSeed;
            std::srand(static_cast<unsigned>(kSeed));
            seedInlinedRand(static_cast<uint32_t>(kSeed));
            clones::reset(this);
        }

        // Respawned inside a spike? Drop that checkpoint and fall back to the previous one.
        if (ours && net::isConnected() && m_isPracticeMode) {
            for (int i = 0; i < kMaxRespawnFixes; i++) {
                if (!m_checkpointArray || m_checkpointArray->count() == 0) break;
                if (!playerTouchesHazard(this, g.cache, 0.f)) break;
                log::info("GDZero: respawned inside a hazard, removing that checkpoint");
                this->removeCheckpoint(false);
                g.checkpointsRemoved++;
                PlayLayer::resetLevel();
            }
        }
    }

    void destroyPlayer(PlayerObject* player, GameObject* object) {
        if (clones::isClone(player)) {
            if (object != m_anticheatSpike) clones::onDeath(player, g.tick);
            return;
        }
        // GD "kills" the player with a hidden anticheat spike at level start; let that through.
        if (!active() || current() != this || object == m_anticheatSpike) {
            return PlayLayer::destroyPlayer(player, object);
        }
        // Skip the original: no explosion, no respawn delay, no new-best saving.
        if (!g.dead) {
            g.deathTick = g.tick;
            g.deathPercent = this->getCurrentPercent();
            g.deathX = player->getPositionX();
        }
        g.dead = true;
    }

    void levelComplete() {
        // Never record bot completions, also when the trainer disconnected during the end
        // animation of a bot win (e.g. `gdzero verify` exiting after the last level): then the
        // level just resets instead of showing the completion screen.
        if (current() == this && (active() || g.won)) {
            if (!net::isConnected()) this->resetLevel();
            return;
        }
        PlayLayer::levelComplete();
    }

    void pauseGame(bool unfocused) {
        if (unfocused && autopilot()) return;
        if (unfocused && g.keepRunningUnfocused && active() && current() == this) return;
        PlayLayer::pauseGame(unfocused);
    }

    void onQuit() {
        clones::clear();
        if (current() == this) clearSnapshot();
        if (current() == this) {
            if (g.holding) setHolding(this, false);
            g.layer = nullptr;
            g.hud = {};
            g.cache.clear();
        }
        PlayLayer::onQuit();
    }
};

// Layout only (--geode:gdzero-layout-only=true, autopilot default): decoration that can't
// affect play is never activated, so GD doesn't update, fade, colour or draw it on
// every tick. Removed: decoration-type objects (no hitbox) in no group (no trigger can move,
// toggle or follow them). Kept: everything else, and collision blocks (1816; triggers find
// them by block ID, not group). Saved exact runs must still win with it (`gdzero verify`).
bool layoutOnly() {
    static bool const on = Loader::get()->getLaunchFlag("gdzero-layout-only");
    return on;
}

bool isRemovableDecoration(GameObject* obj) {
    if (!obj || obj->m_objectType != GameObjectType::Decoration) return false;
    if (obj->m_objectID == 1816) return false;  // collision block
    if (obj->m_groupCount > 0) return false;
    return true;
}

// The objects to keep switched off (pointers of the current level; rebuilt per level).
std::unordered_set<GameObject*> g_layoutOff;

class $modify(GDZeroLayoutLayer, PlayLayer) {
    // Two earlier attempts broke GD's bookkeeping: skipping addObject left particle
    // decoration half set up (crash in updateVisibility, Deadlocked), and removing objects
    // from their sections crashed resetLevel. Now the level stays intact and removable
    // decoration simply never activates (GDZeroLayoutObject): inactive objects aren't
    // updated, coloured or drawn.
    void createObjectsFromSetupFinished() {
        g_layoutOff.clear();
        PlayLayer::createObjectsFromSetupFinished();
        if (!layoutOnly() || !m_objects) return;
        int kept = 0;
        for (auto obj : CCArrayExt<GameObject*>(m_objects)) {
            if (isRemovableDecoration(obj)) g_layoutOff.insert(obj);
            else kept++;
        }
        log::info("GDZero: layout only: switched off {} decoration objects, kept {}", g_layoutOff.size(), kept);
    }

    void onQuit() {
        g_layoutOff.clear();
        PlayLayer::onQuit();
    }
};

class $modify(GDZeroLayoutObject, GameObject) {
    void activateObject() {
        if (!g_layoutOff.empty() && g_layoutOff.contains(this)) return;
        GameObject::activateObject();
    }
};

// An autopilot GD never writes GD's save files (CCGameManager.dat, ...): it shares them with
// the GD you play in, and with other autopilot instances, and on exit it would overwrite their
// progress with its own copy (bot attempts never touch stats anyway).
class $modify(GDZeroAppDelegate, AppDelegate) {
    void trySaveGame(bool synchronous) {
        if (autopilot()) {
            log::info("GDZero: autopilot instance, not saving GD's save files");
            return;
        }
        AppDelegate::trySaveGame(synchronous);
    }
};

class $modify(GDZeroMenuLayer, MenuLayer) {
    bool init() {
        if (!MenuLayer::init()) return false;
        static bool opened = false;
        if (autopilot() && !opened) {
            opened = true;
            int id = autopilotLevel();
            log::info("GDZero: autopilot, opening main level {}", id);
            // The panel then shows (and watches) the model the unattended run trains.
            if (auto run = Loader::get()->getLaunchArgument("gdzero-run"); run && !run->empty()) {
                Mod::get()->setSavedValue<std::string>("run-name", *run);
            }
            Loader::get()->queueInMainThread([id] {
                muteAll();
                openLevelById(id);
            });
        }
        return true;
    }
};

class $modify(GDZeroScheduler, CCScheduler) {
    void update(float dt) {
        if (turboActive()) {
            // Exactly one decision's worth of physics per update; real time is irrelevant.
            dt = static_cast<float>(g.frameSkip) / 240.f;
        } else if (g.speed != 1.f && active() && !g.layer->m_isPaused) {
            dt *= g.speed;
        }
        CCScheduler::update(dt);
    }
};

class $modify(GDZeroDirector, CCDirector) {
    void drawScene() {
        if (turboActive()) {
            // Spend this frame's budget stepping the game, then draw once.
            auto scheduler = this->getScheduler();
            double budget = std::max(0.004, 1.0 / g.renderFps - g.lastRenderSeconds);
            double deadline = nowSeconds() + budget;
            for (int i = 0; i < 100000 && nowSeconds() < deadline && turboActive(); i++) {
                double t0 = nowSeconds();
                g.visualFrame = t0 + 2.0 * g.avgStepSeconds >= deadline; // last update before drawing
                scheduler->update(0.f); // dt is replaced by the scheduler hook
                g.avgStepSeconds = 0.95 * g.avgStepSeconds + 0.05 * (nowSeconds() - t0);
            }
            g.visualFrame = true;
        }
        g.perf.frames++;
        double start = nowSeconds();
        CCDirector::drawScene();
        g.lastRenderSeconds = nowSeconds() - start;
        if (turboActive()) g.perf.render += g.lastRenderSeconds;
    }
};
