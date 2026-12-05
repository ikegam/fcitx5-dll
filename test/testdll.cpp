/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Drives the DLL addon through fcitx5's test frontend: the same reading
 * converts differently depending on the text before the cursor.
 */
#include <string>
#include <fcitx-utils/capabilityflags.h>
#include <fcitx-utils/eventdispatcher.h>
#include <fcitx-utils/key.h>
#include <fcitx-utils/log.h>
#include <fcitx-utils/macros.h>
#include <fcitx-utils/stringutils.h>
#include <fcitx-utils/testing.h>
#include <fcitx-utils/utf8.h>
#include <fcitx/action.h>
#include <fcitx/addonmanager.h>
#include <fcitx/inputcontextmanager.h>
#include <fcitx/inputmethodgroup.h>
#include <fcitx/inputmethodmanager.h>
#include <fcitx/inputpanel.h>
#include <fcitx/instance.h>
#include <fcitx/userinterfacemanager.h>
#include "testdir.h"
#include "testfrontend_public.h"

using namespace fcitx;

namespace {

void typeKeys(AddonInstance *frontend, ICUUID uuid, const std::string &keys) {
    for (const auto &name : stringutils::split(keys, " ")) {
        // Not every key is consumed: Return commits and then still reaches
        // the application as a newline unless EggLikeNewLine is set.
        frontend->call<ITestFrontend::sendKeyEvent>(uuid, Key(name), false);
        frontend->call<ITestFrontend::sendKeyEvent>(uuid, Key(name), true);
    }
}

void convertWithContext(Instance *instance, AddonInstance *frontend,
                        ICUUID uuid, const std::string &before,
                        const std::string &expected) {
    auto *ic = instance->inputContextManager().findByUUID(uuid);
    ic->surroundingText().setText(before, utf8::length(before),
                                  utf8::length(before));
    frontend->call<ITestFrontend::pushCommitExpectation>(expected);
    // K a w a K u: かわ + okurigana く; dictionary order is 乾 then 渇.
    typeKeys(frontend, uuid, "K a w a K u Return");
}

void testContextRanking(Instance *instance) {
    instance->eventDispatcher().schedule([instance]() {
        auto *dll = instance->addonManager().addon("dll", true);
        FCITX_ASSERT(dll);

        auto group = instance->inputMethodManager().currentGroup();
        group.inputMethodList().clear();
        group.inputMethodList().push_back(InputMethodGroupItem("keyboard-us"));
        group.inputMethodList().push_back(InputMethodGroupItem("dll"));
        group.setDefaultInputMethod("");
        instance->inputMethodManager().setGroup(group);

        auto *frontend = instance->addonManager().addon("testfrontend");
        FCITX_ASSERT(frontend);
        auto uuid =
            frontend->call<ITestFrontend::createInputContext>("testapp");
        auto *ic = instance->inputContextManager().findByUUID(uuid);
        FCITX_ASSERT(ic);
        ic->setCapabilityFlags(CapabilityFlags{CapabilityFlag::SurroundingText,
                                               CapabilityFlag::Preedit});
        FCITX_ASSERT(frontend->call<ITestFrontend::sendKeyEvent>(
            uuid, Key("Control+space"), false));
        FCITX_ASSERT(instance->inputMethod(ic) == "dll");

        auto *hiragana = instance->userInterfaceManager().lookupAction(
            "dll-input-mode-hiragana");
        auto *katakana = instance->userInterfaceManager().lookupAction(
            "dll-input-mode-katakana");
        FCITX_ASSERT(hiragana && katakana);

        // Changing the mode shows our own popup with the mode.
        ic->inputPanel().reset();
        katakana->activate(ic);
        FCITX_ASSERT(katakana->isChecked(ic));
        auto info = ic->inputPanel().overlayMessage().toString();
        FCITX_ASSERT(info.starts_with("\xe3\x82\xa2")) << info; // ア
        hiragana->activate(ic);
        FCITX_ASSERT(hiragana->isChecked(ic));

        convertWithContext(instance, frontend, uuid, "喉が", "渇く");
        convertWithContext(instance, frontend, uuid, "洗濯物が", "乾く");

        // Plain kana input commits as typed.
        frontend->call<ITestFrontend::pushCommitExpectation>("か");
        typeKeys(frontend, uuid, "k a");

        instance->exit();
    });
}

} // namespace

int main() {
    setupTestingEnvironment(TESTING_BINARY_DIR, {"bin"},
                            {TESTING_BINARY_DIR "/test"});
    char arg0[] = "testdll";
    char arg1[] = "--disable=all";
    char arg2[] = "--enable=testim,testfrontend,dll";
    char *argv[] = {arg0, arg1, arg2};
    fcitx::Log::setLogRule("default=5,dll=5");
    Instance instance(FCITX_ARRAY_SIZE(argv), argv);
    instance.addonManager().registerDefaultLoader(nullptr);
    testContextRanking(&instance);
    instance.exec();
    return 0;
}
