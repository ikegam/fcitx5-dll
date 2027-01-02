/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * fcitx5 front end of DLL. All input method logic lives in the Rust core
 * (dllcore.h); this file only translates between fcitx5 and that core.
 * Structure follows fcitx5-skk.
 */
#ifndef _FCITX5_DLL_DLL_H_
#define _FCITX5_DLL_DLL_H_

#include "dllcore.h"
#include <memory>
#include <string>
#include <vector>
#include <fcitx-config/configuration.h>
#include <fcitx-config/enum.h>
#include <fcitx-config/iniparser.h>
#include <fcitx-config/option.h>
#include <fcitx-utils/eventloopinterface.h>
#include <fcitx-utils/i18n.h>
#include <fcitx-utils/key.h>
#include <fcitx/action.h>
#include <fcitx/addonfactory.h>
#include <fcitx/addoninstance.h>
#include <fcitx/addonmanager.h>
#include <fcitx/candidatelist.h>
#include <fcitx/inputcontextproperty.h>
#include <fcitx/inputmethodengine.h>
#include <fcitx/instance.h>
#include <fcitx/menu.h>

namespace fcitx {

enum class DllInputMode { Hiragana, Katakana, HankakuKatakana, Latin, WideLatin };
FCITX_CONFIG_ENUM_NAME_WITH_I18N(DllInputMode, N_("Hiragana"), N_("Katakana"),
                                 N_("Half width Katakana"), N_("Latin"),
                                 N_("Wide latin"));

enum class DllPeriodStyle { JaJa, EnEn, JaEn, EnJa };
FCITX_CONFIG_ENUM_NAME_WITH_I18N(DllPeriodStyle, N_("Japanese"), N_("Latin"),
                                 N_("Wide latin"), N_("Wide latin Japanese"));

enum class CandidateChooseKey { Digit, ABC, Qwerty };
FCITX_CONFIG_ENUM_NAME_WITH_I18N(CandidateChooseKey, N_("Digit (0,1,2,...)"),
                                 N_("ABC (a,b,c,...)"),
                                 N_("Qwerty Center Row (a,s,d,...)"));

enum class DllModel { Classic, Zenz };
FCITX_CONFIG_ENUM_NAME_WITH_I18N(DllModel, N_("Classic"), N_("Zenz"));

FCITX_CONFIG_ENUM_NAME_WITH_I18N(CandidateLayoutHint, N_("Not set"),
                                 N_("Vertical"), N_("Horizontal"));

FCITX_CONFIGURATION(
    DllConfig,
    Option<std::string> rule{this, "Rule", _("Rule"), "default"};
    OptionWithAnnotation<DllPeriodStyle, DllPeriodStyleI18NAnnotation>
        punctuationStyle{this, "PunctuationStyle", _("Punctuation Style"),
                         DllPeriodStyle::JaJa};
    OptionWithAnnotation<DllInputMode, DllInputModeI18NAnnotation> inputMode{
        this, "InitialInputMode", _("Initial Input Mode"),
        DllInputMode::Hiragana};
    Option<int, IntConstrain> pageSize{this, "PageSize", _("Page size"), 7,
                                       IntConstrain(1, 10)};
    OptionWithAnnotation<CandidateLayoutHint, CandidateLayoutHintI18NAnnotation>
        candidateLayout{this, "Candidate Layout", _("Candidate Layout"),
                        CandidateLayoutHint::Vertical};
    Option<bool> eggLikeNewLine{
        this, "EggLikeNewLine",
        _("Return-key does not insert new line on commit"), false};
    Option<bool> showAnnotation{this, "ShowAnnotation", _("Show Annotation"),
                                true};
    OptionWithAnnotation<CandidateChooseKey, CandidateChooseKeyI18NAnnotation>
        candidateChooseKey{this, "CandidateChooseKey", _("Candidate Key"),
                           CandidateChooseKey::Digit};
    KeyListOption prevPageKey{
        this,
        "CandidatesPageUpKey",
        _("Candidates Page Up"),
        {Key(FcitxKey_Page_Up)},
        KeyListConstrain({KeyConstrainFlag::AllowModifierLess})};
    KeyListOption nextPageKey{
        this,
        "CandidatesPageDownKey",
        _("Candidates Page Down"),
        {Key(FcitxKey_Page_Down)},
        KeyListConstrain({KeyConstrainFlag::AllowModifierLess})};
    KeyListOption cursorUpKey{
        this,
        "CursorUp",
        _("Cursor Up"),
        {Key(FcitxKey_Up)},
        KeyListConstrain({KeyConstrainFlag::AllowModifierLess})};
    KeyListOption cursorDownKey{
        this,
        "CursorDown",
        _("Cursor Down"),
        {Key(FcitxKey_Down)},
        KeyListConstrain({KeyConstrainFlag::AllowModifierLess})};
    Option<int, IntConstrain> nTriggersToShowCandWin{
        this, "NTriggersToShowCandWin",
        _("Number candidate of Triggers To Show Candidate Window"), 4,
        IntConstrain(0, 7)};
    Option<bool> learn{this, "Learn",
                       _("Learn from committed text (never in password "
                         "fields)"),
                       true};
    Option<bool> rankWithoutContext{
        this, "RankWithoutContext",
        _("Reorder candidates even when no context is known"), false};
    Option<int, IntConstrain> priorWeight{
        this, "DictionaryOrderWeight",
        _("Weight of dictionary order against context (x10)"), 10,
        IntConstrain(0, 100)};
    Option<int, IntConstrain> modeInfoDuration{
        this, "ModeInfoDuration",
        _("How long to show the input mode after it changes (ms, 0 to "
          "disable)"),
        1250, IntConstrain(0, 10000)};
    Option<int, IntConstrain> userWeight{
        this, "UserModelWeight",
        _("Weight of learned text against the base model"), 4,
        IntConstrain(1, 100)};
    Option<int, IntConstrain> historyLength{
        this, "HistoryLength",
        _("Characters of recent typing kept per window"), 5000,
        IntConstrain(0, 100000)};
    OptionWithAnnotation<DllModel, DllModelI18NAnnotation> model{
        this, "Model", _("Model that orders the candidates (Zenz: tables and zenz)"),
        DllModel::Classic};
    Option<std::string> zenzModel{
        this, "ZenzModel",
        _("zenz model file (GGUF; empty: dll/zenz.gguf)"), ""};
    Option<int, IntConstrain> zenzThreads{
        this, "ZenzThreads", _("Threads for the neural model"), 2,
        IntConstrain(1, 16)};
    Option<int, IntConstrain> contextLength{
        this, "ContextLength",
        _("Characters before the cursor counted for recent words"), 1000,
        IntConstrain(0, 100000)};
    Option<bool> windowText{
        this, "WindowText",
        _("Count words the active window shows (needs accessibility on)"),
        false};
    Option<bool> studyFirst{
        this, "StudyFirst",
        _("Learn skk-study associations from first-candidate commits too"),
        false};);

class DllIMEngine;

class DllIMState final : public InputContextProperty {
public:
    DllIMState(DllIMEngine *engine, InputContext *ic);
    ~DllIMState();

    DllState *core() const { return core_; }

    void keyEvent(KeyEvent &keyEvent);
    void updateUI();
    void reset();
    void clearContext();
    void applyConfig();
    void setInputMode(int mode);
    // Run an operation on the core, then commit output and refresh.
    template <typename F>
    void apply(F &&f) {
        int mode = dll_state_input_mode(core_);
        f(core_);
        commitOutput();
        updateUI();
        if (mode != dll_state_input_mode(core_)) {
            updateInputMode();
        }
    }
    void copyTo(InputContextProperty *property) override;

private:
    bool handleCandidate(KeyEvent &keyEvent);
    void syncSurrounding();
    void commitOutput();
    void updateInputMode();
    void showModeInfo();

    DllIMEngine *engine_;
    InputContext *ic_;
    DllState *core_;
    // Our own mode popup: fcitx5's disappears after a fixed, short time.
    Text modeInfo_;
    std::unique_ptr<EventSourceTime> modeInfoTimer_;
    bool modeInfoVisible_ = false;
};

class DllIMEngine final : public InputMethodEngineV2 {
public:
    DllIMEngine(Instance *instance);
    ~DllIMEngine();
    Instance *instance() { return instance_; }

    void activate(const InputMethodEntry &entry,
                  InputContextEvent &event) override;
    void deactivate(const InputMethodEntry &entry,
                    InputContextEvent &event) override;
    void keyEvent(const InputMethodEntry &entry, KeyEvent &keyEvent) override;
    void reloadConfig() override;
    void reset(const InputMethodEntry &entry,
               InputContextEvent &event) override;
    void save() override;
    std::string subMode(const InputMethodEntry &entry,
                        InputContext &ic) override;
    std::string subModeLabelImpl(const InputMethodEntry &entry,
                                 InputContext &ic) override;

    const Configuration *getConfig() const override { return &config_; }
    void setConfig(const RawConfig &config) override {
        config_.load(config, true);
        safeSaveAsIni(config_, "conf/dll.conf");
        reloadConfig();
    }

    const DllConfig &config() const { return config_; }
    ::DllEngine *core() { return core_; }
    DllIMState *state(InputContext *ic) { return ic->propertyFor(&factory_); }
    Action *modeAction() { return modeAction_.get(); }
    bool constructed() const { return constructed_; }

private:
    DllCoreConfig coreConfig() const;
    void applyModel();

    Instance *instance_;
    DllConfig config_;
    ::DllEngine *core_ = nullptr;
    FactoryFor<DllIMState> factory_;
    std::unique_ptr<Action> modeAction_;
    std::unique_ptr<Menu> menu_;
    std::vector<std::unique_ptr<SimpleAction>> subModeActions_;
    bool constructed_ = false;
};

class DllAddonFactory final : public AddonFactory {
public:
    AddonInstance *create(AddonManager *manager) override {
        registerDomain("fcitx5-dll", FCITX_INSTALL_LOCALEDIR);
        return new DllIMEngine(manager->instance());
    }
};

} // namespace fcitx

#endif
