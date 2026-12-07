// In-game control panel: pause menu > AI button.
//
//   [Practice] [Normal] [Stop]          learn (Normal on a main level = campaign 1-22)
//   [Watch AI] [Watch best run]         real time, no learning
//   campaign grid: one cell per main level, coloured by status (read from campaign.json)

#include <Geode/Geode.hpp>
#include <Geode/modify/PauseLayer.hpp>
#include <Geode/ui/TextInput.hpp>
#include <asp/fs/std.hpp>

#include "Controller.hpp"
#include "Process.hpp"

using namespace geode::prelude;
using namespace gdzero;

namespace {

constexpr float W = 400.f, H = 300.f;
constexpr int kLevels = 22, kPerRow = 11;
constexpr float kCell = 30.f, kGap = 3.f;

ccColor4B statusColor(std::string const& status) {
    if (status == "beaten") return {70, 235, 100, 255};
    if (status == "exact") return {40, 180, 255, 255};
    if (status == "training") return {255, 210, 40, 255};
    return {70, 70, 70, 200};
}

class TrainerPopup : public geode::Popup {
public:
    static TrainerPopup* create() {
        auto ret = new TrainerPopup();
        if (ret->init()) {
            ret->autorelease();
            return ret;
        }
        delete ret;
        return nullptr;
    }

protected:
    TextInput* m_runInput = nullptr;
    CCLabelBMFont* m_status = nullptr;
    CCLabelBMFont* m_summary = nullptr;
    CCLabelBMFont* m_campaignTitle = nullptr;
    std::vector<CCLayerColor*> m_cells;
    std::vector<CCLayerColor*> m_cellOutlines;
    int m_refreshes = 0;

    bool init() {
        if (!Popup::init(W, H)) return false;
        this->setTitle("GDZero");

        auto menu = CCMenu::create();
        menu->setPosition({0.f, 0.f});
        menu->setContentSize({W, H});
        m_mainLayer->addChild(menu, 2);

        m_status = CCLabelBMFont::create("", "bigFont.fnt");
        m_status->setScale(0.36f);
        m_status->setPosition({W / 2, H - 46.f});
        m_mainLayer->addChild(m_status);

        auto runLabel = CCLabelBMFont::create("Model", "goldFont.fnt");
        runLabel->setScale(0.5f);
        runLabel->setAnchorPoint({1.f, 0.5f});
        runLabel->setPosition({W / 2 - 84.f, H - 72.f});
        m_mainLayer->addChild(runLabel);

        m_runInput = TextInput::create(150.f, "default");
        m_runInput->setFilter("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_");
        m_runInput->setMaxCharCount(32);
        auto savedName = Mod::get()->getSavedValue<std::string>("run-name", "default");
        m_runInput->setString(savedName.empty() ? "default" : savedName);
        m_runInput->setScale(0.85f);
        m_runInput->setPosition({W / 2, H - 72.f});
        m_runInput->setCallback([this](std::string const&) { this->refreshCampaign(); });
        m_mainLayer->addChild(m_runInput);

        auto addButton = [&](char const* text, char const* bg, CCPoint pos, SEL_MenuHandler cb, float scale) {
            auto spr = ButtonSprite::create(text, "goldFont.fnt", bg, 0.8f);
            spr->setScale(scale);
            auto btn = CCMenuItemSpriteExtra::create(spr, this, cb);
            btn->setPosition(pos);
            menu->addChild(btn);
        };
        addButton("Practice", "GJ_button_01.png", {W / 2 - 110.f, H - 106.f}, menu_selector(TrainerPopup::onPractice), 0.75f);
        addButton("Normal", "GJ_button_02.png", {W / 2, H - 106.f}, menu_selector(TrainerPopup::onNormal), 0.75f);
        addButton("Stop", "GJ_button_06.png", {W / 2 + 110.f, H - 106.f}, menu_selector(TrainerPopup::onStop), 0.75f);
        addButton("Watch AI", "GJ_button_05.png", {W / 2 - 70.f, H - 138.f}, menu_selector(TrainerPopup::onWatch), 0.6f);
        addButton("Watch best run", "GJ_button_04.png", {W / 2 + 75.f, H - 138.f}, menu_selector(TrainerPopup::onWatchReplay), 0.6f);

        // Campaign grid
        m_campaignTitle = CCLabelBMFont::create("", "goldFont.fnt");
        m_campaignTitle->setScale(0.5f);
        m_campaignTitle->setPosition({W / 2, H - 166.f});
        m_mainLayer->addChild(m_campaignTitle);

        float gridW = kPerRow * kCell + (kPerRow - 1) * kGap;
        float x0 = (W - gridW) / 2;
        for (int i = 0; i < kLevels; i++) {
            int row = i / kPerRow, col = i % kPerRow;
            CCPoint pos{x0 + col * (kCell + kGap), H - 204.f - row * (kCell * 0.75f + kGap)};
            auto outline = CCLayerColor::create({255, 255, 255, 255}, kCell + 3.f, kCell * 0.75f + 3.f);
            outline->setPosition(pos - CCPoint{1.5f, 1.5f});
            outline->setVisible(false);
            m_mainLayer->addChild(outline);
            m_cellOutlines.push_back(outline);
            auto cell = CCLayerColor::create(statusColor("todo"), kCell, kCell * 0.75f);
            cell->setPosition(pos);
            m_mainLayer->addChild(cell);
            m_cells.push_back(cell);
            auto num = CCLabelBMFont::create(std::to_string(i + 1).c_str(), "bigFont.fnt");
            num->setScale(0.32f);
            num->setPosition({kCell / 2, kCell * 0.375f});
            cell->addChild(num);
        }

        // Legend
        struct Item { char const* text; char const* status; };
        Item items[] = {{"not started", "todo"}, {"learning", "training"},
                        {"full run found", "exact"}, {"beaten by the AI", "beaten"}};
        float lx = 34.f;
        for (auto& it : items) {
            auto sw = CCLayerColor::create(statusColor(it.status), 8.f, 8.f);
            sw->setPosition({lx, H - 262.f});
            m_mainLayer->addChild(sw);
            auto l = CCLabelBMFont::create(it.text, "chatFont.fnt");
            l->setScale(0.5f);
            l->setAnchorPoint({0.f, 0.5f});
            l->setPosition({lx + 12.f, H - 258.f});
            m_mainLayer->addChild(l);
            lx += 22.f + l->getScaledContentSize().width;
        }

        m_summary = CCLabelBMFont::create("", "chatFont.fnt");
        m_summary->setScale(0.45f);
        m_summary->setAlignment(kCCTextAlignmentCenter);
        m_summary->setColor({200, 200, 200});
        m_summary->setPosition({W / 2, 18.f});
        m_mainLayer->addChild(m_summary);

        auto folderSpr = ButtonSprite::create("Models folder", "bigFont.fnt", "GJ_button_04.png", 0.6f);
        folderSpr->setScale(0.42f);
        auto folderBtn = CCMenuItemSpriteExtra::create(folderSpr, this, menu_selector(TrainerPopup::onOpenFolder));
        folderBtn->setPosition({W - 54.f, H - 20.f});
        menu->addChild(folderBtn);

        this->refresh(0.f);
        this->schedule(schedule_selector(TrainerPopup::refresh), 0.25f);
        return true;
    }

    void refresh(float) {
        m_status->setString(trainerStatus().c_str());
        m_status->limitLabelWidth(W - 30.f, 0.36f, 0.2f);
        m_summary->setString(sessionSummary().c_str());
        if (m_refreshes++ % 8 == 0) this->refreshCampaign();  // every 2 s
    }

    void refreshCampaign() {
        int beaten = 0, current = -1;
        for (auto cell : m_cells) cell->setColor({70, 70, 70});
        for (auto o : m_cellOutlines) o->setVisible(false);
        auto json = file::readJson(asp::fs::Path::fromStdPath(campaignFile(currentRunName())));
        if (json) {
            auto& root = json.unwrap();
            current = root["current"].asInt().unwrapOr(-1);
            if (auto levels = root["levels"].asArray()) {
                for (auto& row : levels.unwrap()) {
                    int id = row["id"].asInt().unwrapOr(0);
                    auto status = row["status"].asString().unwrapOr("todo");
                    if (id < 1 || id > kLevels) continue;
                    auto c = statusColor(status);
                    m_cells[id - 1]->setColor({c.r, c.g, c.b});
                    m_cells[id - 1]->setOpacity(c.a);
                    if (status == "beaten") beaten++;
                }
            }
        }
        if (current >= 1 && current <= kLevels) m_cellOutlines[current - 1]->setVisible(true);
        auto title = json ? fmt::format("Main levels: {}/{} beaten from 0% by the AI", beaten, kLevels)
                          : std::string("Main levels (press Normal on a main level to start the campaign)");
        if (json && json.unwrap().contains("ladder")) {
            auto& root = json.unwrap();
            auto tier = root["ladder"]["tier_name"].asString().unwrapOr("?");
            title = fmt::format("Ladder (rated levels): tier {}, {}/{} beaten", tier,
                                root["beaten"].asInt().unwrapOr(0), root["total"].asInt().unwrapOr(0));
        }
        m_campaignTitle->setString(title.c_str());
        m_campaignTitle->limitLabelWidth(W - 30.f, 0.5f, 0.2f);
    }

    std::string currentRunName() {
        auto name = m_runInput->getString();
        return name.empty() ? "default" : name;
    }

    std::string runName() {
        auto name = currentRunName();
        Mod::get()->setSavedValue("run-name", name);
        return name;
    }

    void start(TrainerMode mode) {
        std::string error;
        if (!startTrainer(mode, runName(), error)) {
            FLAlertLayer::create("GDZero", error, "OK")->show();
        }
        this->refresh(0.f);
    }

    void onPractice(CCObject*) { start(TrainerMode::Practice); }
    void onNormal(CCObject*) { start(TrainerMode::Normal); }
    void onWatch(CCObject*) { start(TrainerMode::Watch); }
    void onWatchReplay(CCObject*) { start(TrainerMode::WatchReplay); }

    void onStop(CCObject*) {
        stopTrainer();
        this->refresh(0.f);
    }

    void onOpenFolder(CCObject*) {
        auto folder = modelsFolder();
        auto utf8 = folder.u8string();
        if (!process::openInExplorer(std::string(utf8.begin(), utf8.end()))) {
            FLAlertLayer::create("GDZero", fmt::format("Couldn't open {}", folder.string()), "OK")->show();
        }
    }
};

} // namespace

class $modify(GDZeroPauseLayer, PauseLayer) {
    void customSetup() {
        PauseLayer::customSetup();

        auto spr = ButtonSprite::create("AI", "bigFont.fnt", "GJ_button_01.png", 0.8f);
        spr->setScale(0.7f);
        auto btn = CCMenuItemSpriteExtra::create(spr, this, menu_selector(GDZeroPauseLayer::onGDZero));
        btn->setID("gdzero-button"_spr);

        if (auto menu = this->getChildByID("right-button-menu")) {
            menu->addChild(btn);
            menu->updateLayout();
        } else {
            auto winSize = CCDirector::get()->getWinSize();
            auto own = CCMenu::create();
            own->setPosition({winSize.width - 36.f, winSize.height / 2});
            own->addChild(btn);
            this->addChild(own, 10);
        }
    }

    void onGDZero(CCObject*) {
        if (auto popup = TrainerPopup::create()) popup->show();
    }
};
