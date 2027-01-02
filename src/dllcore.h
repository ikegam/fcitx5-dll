/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * C API of the Rust core (rust/src/capi.rs). Strings in are UTF-8 and
 * borrowed; strings out are owned by the caller and freed with
 * dll_string_free.
 */
#ifndef _FCITX5_DLL_DLLCORE_H_
#define _FCITX5_DLL_DLLCORE_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DllEngine DllEngine;
typedef struct DllState DllState;

typedef struct DllCoreConfig {
    uint32_t page_size;
    uint32_t page_start;
    int32_t period_style;
    bool egg_like_newline;
    const char *rule;
    int32_t input_mode;
    double prior_weight;
    bool rank_without_context;
    bool learn;
    double user_weight;
    uint32_t recent_chars;
    uint32_t context_chars;
    bool window_text;
    bool study_first;
} DllCoreConfig;

DllEngine *dll_engine_new(const char *fcitx_config_dir,
                          const char *dictionary_list,
                          const char *const *base_models, size_t n_base_models,
                          const DllCoreConfig *config);
void dll_engine_free(DllEngine *engine);
bool dll_engine_set_neural(DllEngine *engine, const char *path,
                           int32_t threads);
void dll_engine_set_config(DllEngine *engine, const DllCoreConfig *config);
void dll_engine_reload_dictionaries(DllEngine *engine);
bool dll_engine_has_rule(DllEngine *engine);
void dll_engine_save(DllEngine *engine);

DllState *dll_state_new(DllEngine *engine);
void dll_state_free(DllState *state);
void dll_state_apply_config(DllState *state);
void dll_state_set_surrounding(DllState *state, const char *before,
                               const char *after);
void dll_state_set_learning(DllState *state, bool on);
void dll_state_clear_context(DllState *state);
bool dll_state_process_key(DllState *state, uint32_t keysym,
                           uint32_t modifiers);
char *dll_state_take_output(DllState *state);
char *dll_state_preedit(DllState *state, uint32_t *highlight_offset,
                        uint32_t *highlight_len);
void dll_string_free(char *str);
void dll_state_reset(DllState *state);
int32_t dll_state_input_mode(DllState *state);
void dll_state_set_input_mode(DllState *state, int32_t mode);
bool dll_state_page_visible(DllState *state);
size_t dll_state_candidate_count(DllState *state);
bool dll_state_candidate(DllState *state, size_t index, char **text,
                         char **annotation);
int32_t dll_state_cursor_pos(DllState *state);
uint32_t dll_state_page_start(DllState *state);
uint32_t dll_state_page_size(DllState *state);
bool dll_state_select_in_page(DllState *state, uint32_t index);
bool dll_state_cursor_up(DllState *state);
bool dll_state_cursor_down(DllState *state);
bool dll_state_page_up(DllState *state);
bool dll_state_page_down(DllState *state);

#ifdef __cplusplus
}
#endif

#endif
