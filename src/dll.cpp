/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Based on fcitx5-skk (SPDX-FileCopyrightText: 2020~2020 CSSlayer
 * <wengxt@gmail.com>).
 */
#include "dll.h"
#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <fcitx-utils/capabilityflags.h>
#include <fcitx-utils/event.h>
#include <fcitx-utils/keysym.h>
#include <fcitx-utils/log.h>
#include <fcitx-utils/macros.h>
#include <fcitx-utils/standardpaths.h>
#include <fcitx-utils/stringutils.h>
#include <fcitx-utils/textformatflags.h>
#include <fcitx-utils/utf8.h>
#include <fcitx/event.h>
#include <fcitx/globalconfig.h>
#include <fcitx/inputcontext.h>
#include <fcitx/inputcontextmanager.h>
#include <fcitx/inputmethodentry.h>
#include <fcitx/inputpanel.h>
#include <fcitx/statusarea.h>
#include <fcitx/text.h>
#include <fcitx/userinterface.h>
#include <fcitx/userinterfacemanager.h>

namespace fcitx {

namespace {

FCITX_DEFINE_LOG_CATEGORY(dll_logcategory, "dll");
#define DLL_DEBUG() FCITX_LOGC(::fcitx::dll_logcategory, Debug)

struct CoreString {
    char *ptr = nullptr;
    ~CoreString() { dll_string_free(ptr); }
    std::string str() const { return ptr ? ptr : ""; }
};

struct ModeStatus {
    const char *label;
    const char *description;
};

constexpr std::array<ModeStatus, 5> inputModeStatus = {{
    {"\xe3\x81\x82", N_("Hiragana")},
    {"\xe3\x82\xa2", N_("Katakana")},
    {"\xef\xbd\xb1", N_("Half width Katakana")},
    {"A_", N_("Latin")},
    {"\xef\xbc\xa1", N_("Wide latin")},
}};

const ModeStatus *modeStatus(DllIMEngine *engine, InputContext *ic) {
    auto mode = dll_state_input_mode(engine->state(ic)->core());
    if (mode >= 0 && mode < static_cast<int>(inputModeStatus.size())) {
        return &inputModeStatus[mode];
    }
    return nullptr;
}

Text corePreedit(DllState *core) {
    uint32_t offset = 0;
    uint32_t nchars = 0;
    CoreString s{dll_state_preedit(core, &offset, &nchars)};
    std::string str = s.str();
    Text preedit;
    if (str.empty()) {
        return preedit;
    }
    if (nchars > 0 && utf8::validate(str)) {
        auto len = utf8::length(str);
        offset = std::min<uint32_t>(offset, len);
        nchars = std::min<uint32_t>(nchars, len - offset);
        auto start = utf8::ncharByteLength(str.begin(), offset);
        auto mid = utf8::ncharByteLength(str.begin() + start, nchars);
        if (start > 0) {
            preedit.append(str.substr(0, start), TextFormatFlag::Underline);
        }
        preedit.append(str.substr(start, mid),
                       {TextFormatFlag::HighLight, TextFormatFlag::Underline});
        if (static_cast<size_t>(start + mid) < str.size()) {
            preedit.append(str.substr(start + mid), TextFormatFlag::Underline);
        }
    } else {
        preedit.append(str, TextFormatFlag::Underline);
    }
    preedit.setCursor(str.size());
    return preedit;
}

} // namespace

class DllModeAction : public Action {
public:
    explicit DllModeAction(DllIMEngine *engine) : engine_(engine) {}

    std::string shortText(InputContext *ic) const override {
        if (const auto *status = modeStatus(engine_, ic)) {
            return stringutils::concat(status->label, " - ",
                                       _(status->description));
        }
        return "";
    }
    std::string longText(InputContext *ic) const override {
        if (const auto *status = modeStatus(engine_, ic)) {
            return _(status->description);
        }
        return "";
    }
    std::string icon(InputContext * /*ic*/) const override { return ""; }

private:
    DllIMEngine *engine_;
};

class DllModeSubAction : public SimpleAction {
public:
    DllModeSubAction(DllIMEngine *engine, int mode)
        : engine_(engine), mode_(mode) {
        setShortText(stringutils::concat(inputModeStatus[mode].label, " - ",
                                         _(inputModeStatus[mode].description)));
        setLongText(_(inputModeStatus[mode].description));
        setCheckable(true);
    }
    bool isChecked(InputContext *ic) const override {
        return mode_ == dll_state_input_mode(engine_->state(ic)->core());
    }
    void activate(InputContext *ic) override {
        engine_->state(ic)->setInputMode(mode_);
    }

private:
    DllIMEngine *engine_;
    int mode_;
};

class DllCandidateWord : public CandidateWord {
public:
    DllCandidateWord(DllIMEngine *engine, Text text, Text comment,
                     uint32_t indexInPage)
        : engine_(engine), indexInPage_(indexInPage) {
        setText(std::move(text));
        setComment(std::move(comment));
    }

    void select(InputContext *ic) const override {
        auto index = indexInPage_;
        engine_->state(ic)->apply(
            [index](DllState *core) { dll_state_select_in_page(core, index); });
    }

private:
    DllIMEngine *engine_;
    uint32_t indexInPage_;
};

class DllFcitxCandidateList : public CandidateList,
                              public PageableCandidateList,
                              public CursorMovableCandidateList {
public:
    DllFcitxCandidateList(DllIMEngine *engine, InputContext *ic)
        : engine_(engine), ic_(ic) {
        setPageable(this);
        setCursorMovable(this);
        auto *core = engine_->state(ic_)->core();
        int size = static_cast<int>(dll_state_candidate_count(core));
        int cursor = dll_state_cursor_pos(core);
        int pageStart = static_cast<int>(dll_state_page_start(core));
        int pageSize = std::max(1, static_cast<int>(dll_state_page_size(core)));

        // Candidates before pageStart are shown inline, not in the window.
        int currentPage = std::max(0, (cursor - pageStart) / pageSize);
        int totalPage = (size - pageStart + pageSize - 1) / pageSize;
        int pageFirst = (currentPage * pageSize) + pageStart;
        int pageLast = std::min(size, pageFirst + pageSize);

        static constexpr char labels[3][11] = {
            "1234567890",
            "abcdefghij",
            "asdfghjkl;",
        };
        const auto keySet =
            static_cast<int>(*engine_->config().candidateChooseKey);
        for (int i = pageFirst; i < pageLast; i++) {
            CoreString text;
            CoreString annotation;
            if (!dll_state_candidate(core, i, &text.ptr, &annotation.ptr)) {
                break;
            }
            Text comment;
            auto ann = annotation.str();
            if (*engine_->config().showAnnotation && !ann.empty() &&
                ann != "?") {
                comment.append(stringutils::concat("[", ann, "]"));
            }
            if (i == cursor) {
                cursorIndex_ = i - pageFirst;
            }
            const char label[] = {labels[keySet][(i - pageFirst) % 10], '\0'};
            labels_.emplace_back(stringutils::concat(label, ". "));
            words_.emplace_back(std::make_unique<DllCandidateWord>(
                engine_, Text(text.str()), std::move(comment), i - pageFirst));
        }
        hasPrev_ = currentPage != 0;
        hasNext_ = currentPage + 1 < totalPage;
    }

    bool hasPrev() const override { return hasPrev_; }
    bool hasNext() const override { return hasNext_; }
    void prev() override { run(dll_state_page_up); }
    void next() override { run(dll_state_page_down); }
    bool usedNextBefore() const override { return true; }
    void prevCandidate() override { run(dll_state_cursor_up); }
    void nextCandidate() override { run(dll_state_cursor_down); }
    const Text &label(int idx) const override { return labels_[idx]; }
    const CandidateWord &candidate(int idx) const override {
        return *words_[idx];
    }
    int size() const override { return words_.size(); }
    int cursorIndex() const override { return cursorIndex_; }
    CandidateLayoutHint layoutHint() const override {
        return *engine_->config().candidateLayout;
    }

private:
    void run(bool (*op)(DllState *)) {
        auto *state = engine_->state(ic_);
        if (dll_state_page_visible(state->core())) {
            state->apply([op](DllState *core) { op(core); });
        }
    }

    DllIMEngine *engine_;
    InputContext *ic_;
    std::vector<Text> labels_;
    std::vector<std::unique_ptr<DllCandidateWord>> words_;
    int cursorIndex_ = -1;
    bool hasPrev_ = false;
    bool hasNext_ = false;
};

/////////////////////////////////////////////////////////////////////////////
/// DllIMEngine

DllIMEngine::DllIMEngine(Instance *instance)
    : instance_(instance), factory_([this](InputContext &ic) {
          return new DllIMState(this, &ic);
      }) {
    readAsIni(config_, "conf/dll.conf");

    const auto &paths = StandardPaths::global();
    auto userDir = paths.userDirectory(StandardPathsType::PkgData);
    auto dictList = paths.locate(StandardPathsType::PkgData,
                                 "dll/dictionary_list");
    std::vector<std::string> models;
    for (const auto &path : {paths.locate(StandardPathsType::PkgData,
                                          "dll/base.ngram")}) {
        if (!path.empty()) {
            models.push_back(path.string());
        }
    }
    std::vector<const char *> modelPtrs;
    for (const auto &m : models) {
        modelPtrs.push_back(m.c_str());
    }
    auto cfg = coreConfig();
    auto dictListStr = dictList.string();
    core_ = dll_engine_new(userDir.string().c_str(),
                           dictListStr.empty() ? nullptr : dictListStr.c_str(),
                           modelPtrs.data(), modelPtrs.size(), &cfg);
    if (!dll_engine_has_rule(core_)) {
        dll_engine_free(core_);
        throw std::runtime_error("Failed to load any skk rule.");
    }
    DLL_DEBUG() << "dictionary_list: " << dictListStr
                << " models: " << models.size();
    applyModel();

    modeAction_ = std::make_unique<DllModeAction>(this);
    menu_ = std::make_unique<Menu>();
    modeAction_->setMenu(menu_.get());
    instance_->userInterfaceManager().registerAction("dll-input-mode",
                                                     modeAction_.get());
    static constexpr std::array<const char *, 5> names = {
        "dll-input-mode-hiragana", "dll-input-mode-katakana",
        "dll-input-mode-hankaku-katakana", "dll-input-mode-latin",
        "dll-input-mode-wide-latin"};
    for (int mode = 0; mode < static_cast<int>(names.size()); mode++) {
        subModeActions_.emplace_back(
            std::make_unique<DllModeSubAction>(this, mode));
        instance_->userInterfaceManager().registerAction(
            names[mode], subModeActions_.back().get());
        menu_->addAction(subModeActions_.back().get());
    }

    instance_->inputContextManager().registerProperty("dllState", &factory_);
    constructed_ = true;
}

DllIMEngine::~DllIMEngine() {
    // States hold references to the core engine; fcitx destroys them when
    // the factory unregisters, before this body's members go away.
    factory_.unregister();
    dll_engine_free(core_);
}

DllCoreConfig DllIMEngine::coreConfig() const {
    DllCoreConfig cfg{};
    cfg.page_size = *config_.pageSize;
    cfg.page_start = *config_.nTriggersToShowCandWin;
    cfg.period_style = static_cast<int32_t>(*config_.punctuationStyle);
    cfg.egg_like_newline = *config_.eggLikeNewLine;
    cfg.rule = config_.rule->c_str();
    cfg.input_mode = static_cast<int32_t>(*config_.inputMode);
    cfg.prior_weight = *config_.priorWeight / 10.0;
    cfg.rank_without_context = *config_.rankWithoutContext;
    cfg.learn = *config_.learn;
    cfg.user_weight = *config_.userWeight;
    cfg.recent_chars = static_cast<uint32_t>(*config_.historyLength);
    cfg.context_chars = static_cast<uint32_t>(*config_.contextLength);
    cfg.window_text = *config_.windowText;
    cfg.study_first = *config_.studyFirst;
    return cfg;
}

void DllIMEngine::activate(const InputMethodEntry & /*entry*/,
                           InputContextEvent &event) {
    event.inputContext()->statusArea().addAction(StatusGroup::InputMethod,
                                                 modeAction_.get());
}

void DllIMEngine::deactivate(const InputMethodEntry &entry,
                             InputContextEvent &event) {
    if (event.type() == EventType::InputContextSwitchInputMethod) {
        auto *state = this->state(event.inputContext());
        auto str = corePreedit(state->core()).toString();
        if (!str.empty()) {
            event.inputContext()->commitString(str);
        }
    }
    reset(entry, event);
}

void DllIMEngine::keyEvent(const InputMethodEntry & /*entry*/,
                           KeyEvent &keyEvent) {
    state(keyEvent.inputContext())->keyEvent(keyEvent);
}

void DllIMEngine::applyModel() {
    if (*config_.model != DllModel::Zenz) {
        dll_engine_set_neural(core_, nullptr, 0);
        return;
    }
    std::string path = *config_.zenzModel;
    if (path.empty()) {
        path = StandardPaths::global()
                   .locate(StandardPathsType::PkgData, "dll/zenz.gguf")
                   .string();
    }
    if (path.empty() ||
        !dll_engine_set_neural(core_, path.c_str(), *config_.zenzThreads)) {
        FCITX_LOGC(::fcitx::dll_logcategory, Warn)
            << "zenz model not loaded (" << path
            << "); ordering with the tables only";
    }
}

void DllIMEngine::reloadConfig() {
    readAsIni(config_, "conf/dll.conf");
    if (!core_) {
        return;
    }
    auto cfg = coreConfig();
    dll_engine_set_config(core_, &cfg);
    applyModel();
    dll_engine_reload_dictionaries(core_);
    instance_->inputContextManager().foreach([this](InputContext *ic) {
        state(ic)->applyConfig();
        return true;
    });
}

void DllIMEngine::reset(const InputMethodEntry & /*entry*/,
                        InputContextEvent &event) {
    auto *state = this->state(event.inputContext());
    state->reset();
    // Focus moved or the cursor jumped: what came before no longer applies.
    if (event.type() == EventType::InputContextFocusOut ||
        event.type() == EventType::InputContextReset) {
        state->clearContext();
    }
}

void DllIMEngine::save() { dll_engine_save(core_); }

std::string DllIMEngine::subMode(const InputMethodEntry & /*entry*/,
                                 InputContext &ic) {
    if (const auto *status = modeStatus(this, &ic)) {
        return _(status->description);
    }
    return "";
}

std::string DllIMEngine::subModeLabelImpl(const InputMethodEntry & /*entry*/,
                                          InputContext &ic) {
    if (const auto *status = modeStatus(this, &ic)) {
        return status->label;
    }
    return "";
}

/////////////////////////////////////////////////////////////////////////////
/// DllIMState

DllIMState::DllIMState(DllIMEngine *engine, InputContext *ic)
    : engine_(engine), ic_(ic), core_(dll_state_new(engine->core())) {}

DllIMState::~DllIMState() { dll_state_free(core_); }

void DllIMState::syncSurrounding() {
    const auto caps = ic_->capabilityFlags();
    dll_state_set_learning(core_, !caps.test(CapabilityFlag::Password) &&
                                      !caps.test(CapabilityFlag::Sensitive));
    const auto &surrounding = ic_->surroundingText();
    if (!caps.test(CapabilityFlag::SurroundingText) ||
        !surrounding.isValid()) {
        // Fall back to the core's own history of committed text.
        dll_state_set_surrounding(core_, nullptr, nullptr);
        return;
    }
    const auto &text = surrounding.text();
    if (!utf8::validate(text)) {
        return;
    }
    auto cursor = std::min<size_t>(surrounding.cursor(), utf8::length(text));
    auto split = utf8::ncharByteLength(text.begin(), cursor);
    DLL_DEBUG() << "surrounding: " << cursor << " chars before the cursor, "
                << utf8::length(text) - cursor << " after";
    dll_state_set_surrounding(core_, text.substr(0, split).c_str(),
                              text.substr(split).c_str());
}

void DllIMState::keyEvent(KeyEvent &keyEvent) {
    syncSurrounding();
    if (handleCandidate(keyEvent)) {
        updateUI();
        return;
    }
    uint32_t modifiers = static_cast<uint32_t>(keyEvent.rawKey().states() &
                                               KeyState::SimpleMask);
    if (keyEvent.isRelease()) {
        modifiers |= 1U << 30; // SKK_MODIFIER_TYPE_RELEASE_MASK
    }
    apply([&](DllState *core) {
        if (dll_state_process_key(core, keyEvent.rawKey().sym(), modifiers)) {
            keyEvent.filterAndAccept();
        }
    });
}

bool DllIMState::handleCandidate(KeyEvent &keyEvent) {
    const auto &config = engine_->config();
    if (!dll_state_page_visible(core_) || keyEvent.isRelease()) {
        return false;
    }
    if (keyEvent.key().checkKeyList(*config.cursorUpKey)) {
        dll_state_cursor_up(core_);
    } else if (keyEvent.key().checkKeyList(*config.cursorDownKey)) {
        if (!dll_state_cursor_down(core_)) {
            return false;
        }
    } else if (keyEvent.key().checkKeyList(*config.prevPageKey)) {
        dll_state_page_up(core_);
    } else if (keyEvent.key().checkKeyList(*config.nextPageKey)) {
        dll_state_page_down(core_);
    } else {
        std::array<KeySym, 10> syms = {
            FcitxKey_1, FcitxKey_2, FcitxKey_3, FcitxKey_4, FcitxKey_5,
            FcitxKey_6, FcitxKey_7, FcitxKey_8, FcitxKey_9, FcitxKey_0,
        };
        if (*config.candidateChooseKey == CandidateChooseKey::ABC) {
            syms = {FcitxKey_a, FcitxKey_b, FcitxKey_c, FcitxKey_d,
                    FcitxKey_e, FcitxKey_f, FcitxKey_g, FcitxKey_h,
                    FcitxKey_i, FcitxKey_j};
        } else if (*config.candidateChooseKey == CandidateChooseKey::Qwerty) {
            syms = {FcitxKey_a, FcitxKey_s, FcitxKey_d, FcitxKey_f,
                    FcitxKey_g, FcitxKey_h, FcitxKey_j, FcitxKey_k,
                    FcitxKey_l, FcitxKey_semicolon};
        }
        KeyList selectionKeys;
        for (auto sym : syms) {
            selectionKeys.emplace_back(sym);
        }
        auto idx = keyEvent.key().keyListIndex(selectionKeys);
        if (idx < 0) {
            return false;
        }
        auto pageSize = std::max<uint32_t>(1, dll_state_page_size(core_));
        dll_state_select_in_page(core_, idx % pageSize);
        commitOutput();
    }
    keyEvent.filterAndAccept();
    return true;
}

void DllIMState::commitOutput() {
    CoreString out{dll_state_take_output(core_)};
    if (out.ptr && out.ptr[0]) {
        ic_->commitString(out.ptr);
    }
}

void DllIMState::updateUI() {
    auto &inputPanel = ic_->inputPanel();
    inputPanel.reset();
    if (modeInfoVisible_) {
        // Shown only while the panel has nothing else to show.
        inputPanel.setOverlayMessage(modeInfo_);
    }
    if (dll_state_page_visible(core_)) {
        inputPanel.setCandidateList(
            std::make_unique<DllFcitxCandidateList>(engine_, ic_));
    }
    auto preedit = corePreedit(core_);
    if (ic_->capabilityFlags().test(CapabilityFlag::Preedit)) {
        inputPanel.setClientPreedit(preedit);
        ic_->updatePreedit();
    } else {
        inputPanel.setPreedit(preedit);
    }
    ic_->updateUserInterface(UserInterfaceComponent::InputPanel);
}

void DllIMState::updateInputMode() {
    if (!engine_->constructed()) {
        return;
    }
    engine_->modeAction()->update(ic_);
    if (ic_->hasFocus()) {
        showModeInfo();
    }
}

void DllIMState::showModeInfo() {
    auto *instance = engine_->instance();
    const int duration = *engine_->config().modeInfoDuration;
    if (duration <= 0 || !instance->globalConfig().showInputMethodInformation()) {
        return;
    }
    const auto *status = modeStatus(engine_, ic_);
    if (!status) {
        return;
    }
    modeInfo_ = Text(stringutils::concat(status->label, "  ",
                                         _(status->description)));
    modeInfoTimer_ = instance->eventLoop().addTimeEvent(
        CLOCK_MONOTONIC,
        now(CLOCK_MONOTONIC) + static_cast<uint64_t>(duration) * 1000, 0,
        [this](EventSourceTime * /*source*/, uint64_t /*usec*/) {
            modeInfoVisible_ = false;
            ic_->inputPanel().setOverlayMessage(Text());
            ic_->updateUserInterface(UserInterfaceComponent::InputPanel);
            return true;
        });
    modeInfoVisible_ = true;
    ic_->inputPanel().setOverlayMessage(modeInfo_);
    ic_->updateUserInterface(UserInterfaceComponent::InputPanel);
}

void DllIMState::setInputMode(int mode) {
    apply([mode](DllState *core) { dll_state_set_input_mode(core, mode); });
}

void DllIMState::reset() {
    dll_state_reset(core_);
    updateUI();
}

void DllIMState::clearContext() { dll_state_clear_context(core_); }

void DllIMState::applyConfig() { dll_state_apply_config(core_); }

void DllIMState::copyTo(InputContextProperty *property) {
    auto *other = static_cast<DllIMState *>(property);
    dll_state_set_input_mode(other->core_, dll_state_input_mode(core_));
}

} // namespace fcitx

FCITX_ADDON_FACTORY_V2(dll, fcitx::DllAddonFactory)
