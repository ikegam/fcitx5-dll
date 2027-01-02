//! C API used by the fcitx5 addon (`src/dllcore.h` declares it).
//!
//! Strings passed in are UTF-8 and borrowed for the call. Strings returned
//! as `char *` are owned by the caller and freed with `dll_string_free`.
//! Every pointer argument must be valid; only those documented as nullable
//! may be null.

#![allow(clippy::missing_safety_doc)] // contract is in the module docs

use crate::engine::{Config, Engine, Paths, State};
use crate::rank::RankOptions;
use std::ffi::{c_char, CStr, CString};
use std::path::PathBuf;
use std::ptr;
use std::rc::Rc;

pub struct DllEngine(Rc<Engine>);
pub struct DllState(Box<State>);

#[repr(C)]
pub struct DllCoreConfig {
    pub page_size: u32,
    pub page_start: u32,
    pub period_style: i32,
    pub egg_like_newline: bool,
    /// libskk typing rule name, e.g. "default".
    pub rule: *const c_char,
    pub input_mode: i32,
    pub prior_weight: f64,
    pub rank_without_context: bool,
    pub learn: bool,
    pub user_weight: f64,
    /// Characters of recent history each window keeps.
    pub recent_chars: u32,
    /// Characters before the cursor the cache counts in full.
    pub context_chars: u32,
    /// Read the text the active window shows (AT-SPI).
    pub window_text: bool,
    /// Learn skk-study associations from first-candidate commits too.
    pub study_first: bool,
}

unsafe fn str_arg(p: *const c_char) -> Option<String> {
    (!p.is_null()).then(|| CStr::from_ptr(p).to_string_lossy().into_owned())
}

fn out_string(s: String) -> *mut c_char {
    CString::new(s.replace('\0', "")).unwrap().into_raw()
}

unsafe fn config_from(c: &DllCoreConfig) -> Config {
    Config {
        page_size: c.page_size,
        page_start: c.page_start,
        period_style: c.period_style,
        egg_like_newline: c.egg_like_newline,
        rule: str_arg(c.rule).unwrap_or_else(|| "default".into()),
        input_mode: c.input_mode,
        rank: RankOptions {
            prior_weight: c.prior_weight,
            without_context: c.rank_without_context,
            ..RankOptions::default()
        },
        learn: c.learn,
        user_weight: c.user_weight,
        recent_chars: c.recent_chars as usize,
        context_chars: c.context_chars as usize,
        window_text: c.window_text,
        study_first: c.study_first,
        ..Config::default()
    }
}

/// `dictionary_list` may be null. `base_models` holds `n_base_models`
/// paths, searched in order. The learned model is kept in
/// `<fcitx_config_dir>/dll/user.ngram`.
#[no_mangle]
pub unsafe extern "C" fn dll_engine_new(
    fcitx_config_dir: *const c_char,
    dictionary_list: *const c_char,
    base_models: *const *const c_char,
    n_base_models: usize,
    config: *const DllCoreConfig,
) -> *mut DllEngine {
    let dir = PathBuf::from(str_arg(fcitx_config_dir).unwrap_or_default());
    let base_models: Vec<PathBuf> = (0..n_base_models)
        .filter_map(|i| str_arg(*base_models.add(i)))
        .map(PathBuf::from)
        .collect();
    // A word table sits next to a base model, or in the user's directory.
    let mut word_models = vec![dir.join("dll/words.bin")];
    word_models.extend(
        base_models
            .iter()
            .filter_map(|p: &PathBuf| p.parent().map(|d| d.join("words.bin"))),
    );
    let paths = Paths {
        word_models,
        user_model: dir.join("dll/user.ngram"),
        fcitx_config_dir: dir,
        dictionary_list: str_arg(dictionary_list).map(PathBuf::from),
        base_models,
    };
    Box::into_raw(Box::new(DllEngine(Engine::new(
        paths,
        config_from(&*config),
    ))))
}

/// Score candidates with a neural model (zenz, GGUF) too; null for none.
/// Returns whether one is in use.
#[no_mangle]
pub unsafe extern "C" fn dll_engine_set_neural(e: *mut DllEngine, path: *const c_char, threads: i32) -> bool {
    let path = str_arg(path).filter(|p| !p.is_empty()).map(PathBuf::from);
    (*e).0.set_neural(path.as_deref(), threads)
}

#[no_mangle]
pub unsafe extern "C" fn dll_engine_free(e: *mut DllEngine) {
    if !e.is_null() {
        drop(Box::from_raw(e));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dll_engine_set_config(e: *mut DllEngine, config: *const DllCoreConfig) {
    (*e).0.set_config(config_from(&*config));
}

#[no_mangle]
pub unsafe extern "C" fn dll_engine_reload_dictionaries(e: *mut DllEngine) {
    (*e).0.reload_dictionaries();
}

#[no_mangle]
pub unsafe extern "C" fn dll_engine_has_rule(e: *mut DllEngine) -> bool {
    (*e).0.has_rule()
}

#[no_mangle]
pub unsafe extern "C" fn dll_engine_save(e: *mut DllEngine) {
    (*e).0.save_soon();
}

#[no_mangle]
pub unsafe extern "C" fn dll_state_new(e: *mut DllEngine) -> *mut DllState {
    Box::into_raw(Box::new(DllState(State::new((*e).0.clone()))))
}

#[no_mangle]
pub unsafe extern "C" fn dll_state_free(s: *mut DllState) {
    if !s.is_null() {
        drop(Box::from_raw(s));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dll_state_apply_config(s: *mut DllState) {
    (*s).0.apply_config();
}

/// Text before and after the cursor. Pass null for both when the
/// application does not report surrounding text.
#[no_mangle]
pub unsafe extern "C" fn dll_state_set_surrounding(
    s: *mut DllState,
    before: *const c_char,
    after: *const c_char,
) {
    let around = str_arg(before).map(|b| (b, str_arg(after).unwrap_or_default()));
    (*s).0.set_surrounding(around);
}

#[no_mangle]
pub unsafe extern "C" fn dll_state_set_learning(s: *mut DllState, on: bool) {
    (*s).0.set_learning(on);
}

#[no_mangle]
pub unsafe extern "C" fn dll_state_clear_context(s: *mut DllState) {
    (*s).0.clear_context();
}

/// `modifiers` uses libskk's SkkModifierType bits.
#[no_mangle]
pub unsafe extern "C" fn dll_state_process_key(
    s: *mut DllState,
    keysym: u32,
    modifiers: u32,
) -> bool {
    (*s).0.process_key(keysym, modifiers)
}

/// Text to commit, or null.
#[no_mangle]
pub unsafe extern "C" fn dll_state_take_output(s: *mut DllState) -> *mut c_char {
    (*s).0.take_output().map_or(ptr::null_mut(), out_string)
}

#[no_mangle]
pub unsafe extern "C" fn dll_state_preedit(
    s: *mut DllState,
    highlight_offset: *mut u32,
    highlight_len: *mut u32,
) -> *mut c_char {
    let p = (*s).0.preedit();
    *highlight_offset = p.highlight_offset;
    *highlight_len = p.highlight_len;
    out_string(p.text)
}

#[no_mangle]
pub unsafe extern "C" fn dll_string_free(p: *mut c_char) {
    if !p.is_null() {
        drop(CString::from_raw(p));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dll_state_reset(s: *mut DllState) {
    (*s).0.reset();
}

#[no_mangle]
pub unsafe extern "C" fn dll_state_input_mode(s: *mut DllState) -> i32 {
    (*s).0.input_mode()
}

#[no_mangle]
pub unsafe extern "C" fn dll_state_set_input_mode(s: *mut DllState, mode: i32) {
    (*s).0.set_input_mode(mode);
}

#[no_mangle]
pub unsafe extern "C" fn dll_state_page_visible(s: *mut DllState) -> bool {
    (*s).0.page_visible()
}

#[no_mangle]
pub unsafe extern "C" fn dll_state_candidate_count(s: *mut DllState) -> usize {
    (*s).0.candidate_count()
}

/// Fills `text` and `annotation` (caller frees both). Returns false when
/// `index` is out of range.
#[no_mangle]
pub unsafe extern "C" fn dll_state_candidate(
    s: *mut DllState,
    index: usize,
    text: *mut *mut c_char,
    annotation: *mut *mut c_char,
) -> bool {
    match (*s).0.candidate(index) {
        Some(c) => {
            *text = out_string(c.text);
            *annotation = out_string(c.annotation);
            true
        }
        None => false,
    }
}

#[no_mangle]
pub unsafe extern "C" fn dll_state_cursor_pos(s: *mut DllState) -> i32 {
    (*s).0.cursor_pos()
}

#[no_mangle]
pub unsafe extern "C" fn dll_state_page_start(s: *mut DllState) -> u32 {
    (*s).0.page_start()
}

#[no_mangle]
pub unsafe extern "C" fn dll_state_page_size(s: *mut DllState) -> u32 {
    (*s).0.page_size()
}

#[no_mangle]
pub unsafe extern "C" fn dll_state_select_in_page(s: *mut DllState, index: u32) -> bool {
    (*s).0.select_in_page(index)
}

#[no_mangle]
pub unsafe extern "C" fn dll_state_cursor_up(s: *mut DllState) -> bool {
    (*s).0.cursor_up()
}

#[no_mangle]
pub unsafe extern "C" fn dll_state_cursor_down(s: *mut DllState) -> bool {
    (*s).0.cursor_down()
}

#[no_mangle]
pub unsafe extern "C" fn dll_state_page_up(s: *mut DllState) -> bool {
    (*s).0.page_up()
}

#[no_mangle]
pub unsafe extern "C" fn dll_state_page_down(s: *mut DllState) -> bool {
    (*s).0.page_down()
}
