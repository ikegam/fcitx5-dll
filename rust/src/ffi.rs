//! Raw bindings to the parts of libskk, GLib and GObject that DLL uses.
//!
//! Only the functions we call are declared. Signatures follow
//! `/usr/include/libskk/libskk.h` (libskk 1.0 / 1.1).

#![allow(non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_void};

pub type gboolean = c_int;
pub type gpointer = *mut c_void;
pub type GCallback = Option<unsafe extern "C" fn()>;

#[repr(C)]
pub struct GError {
    pub domain: u32,
    pub code: c_int,
    pub message: *mut c_char,
}

macro_rules! opaque {
    ($($name:ident),* $(,)?) => {
        $(#[repr(C)] pub struct $name { _p: [u8; 0] })*
    };
}

opaque!(
    SkkContext,
    SkkCandidateList,
    SkkCandidate,
    SkkDict,
    SkkRule,
    SkkKeyEvent,
    GObject,
    GParamSpec,
);

#[repr(C)]
pub struct SkkRuleMetadata {
    pub base_dir: *mut c_char,
    pub name: *mut c_char,
    pub label: *mut c_char,
    pub description: *mut c_char,
    pub filter: *mut c_char,
}

pub const SKK_MODIFIER_TYPE_SHIFT_MASK: c_uint = 1 << 0;
pub const SKK_MODIFIER_TYPE_LOCK_MASK: c_uint = 1 << 1;
pub const SKK_MODIFIER_TYPE_CONTROL_MASK: c_uint = 1 << 2;
pub const SKK_MODIFIER_TYPE_MOD1_MASK: c_uint = 1 << 3;
pub const SKK_MODIFIER_TYPE_MOD4_MASK: c_uint = 1 << 6;
pub const SKK_MODIFIER_TYPE_SUPER_MASK: c_uint = 1 << 26;
pub const SKK_MODIFIER_TYPE_RELEASE_MASK: c_uint = 1 << 30;

extern "C" {
    // GLib / GObject
    pub fn g_free(p: gpointer);
    pub fn g_error_free(e: *mut GError);
    pub fn g_object_unref(o: gpointer);
    pub fn g_object_ref(o: gpointer) -> gpointer;
    pub fn g_signal_connect_data(
        instance: gpointer,
        signal: *const c_char,
        handler: GCallback,
        data: gpointer,
        destroy: gpointer,
        flags: c_int,
    ) -> u64;
    pub fn g_signal_handlers_disconnect_matched(
        instance: gpointer,
        mask: c_int,
        signal_id: c_uint,
        detail: u32,
        closure: gpointer,
        func: gpointer,
        data: gpointer,
    ) -> c_uint;

    // libskk: global
    pub fn skk_init();

    // Dictionaries
    pub fn skk_file_dict_new(
        path: *const c_char,
        encoding: *const c_char,
        error: *mut *mut GError,
    ) -> *mut SkkDict;
    pub fn skk_cdb_dict_new(
        path: *const c_char,
        encoding: *const c_char,
        error: *mut *mut GError,
    ) -> *mut SkkDict;
    pub fn skk_user_dict_new(
        path: *const c_char,
        encoding: *const c_char,
        error: *mut *mut GError,
    ) -> *mut SkkDict;
    pub fn skk_skk_serv_new(
        host: *const c_char,
        port: u16,
        encoding: *const c_char,
        error: *mut *mut GError,
    ) -> *mut SkkDict;

    // Rules
    pub fn skk_rule_find_rule(name: *const c_char) -> *mut SkkRuleMetadata;
    pub fn skk_rule_metadata_free(m: *mut SkkRuleMetadata);
    pub fn skk_rule_new(name: *const c_char, error: *mut *mut GError) -> *mut SkkRule;

    // Key events
    pub fn skk_key_event_new_from_x_keysym(
        keyval: c_uint,
        modifiers: c_uint,
        error: *mut *mut GError,
    ) -> *mut SkkKeyEvent;

    // Context
    pub fn skk_context_new(dicts: *mut *mut SkkDict, len: c_int) -> *mut SkkContext;
    pub fn skk_context_set_dictionaries(ctx: *mut SkkContext, dicts: *mut *mut SkkDict, len: c_int);
    pub fn skk_context_save_dictionaries(ctx: *mut SkkContext, error: *mut *mut GError);
    pub fn skk_context_process_key_event(ctx: *mut SkkContext, key: *mut SkkKeyEvent) -> gboolean;
    pub fn skk_context_process_key_events(ctx: *mut SkkContext, keyseq: *const c_char) -> gboolean;
    pub fn skk_context_reset(ctx: *mut SkkContext);
    pub fn skk_context_poll_output(ctx: *mut SkkContext) -> *mut c_char;
    pub fn skk_context_get_preedit(ctx: *mut SkkContext) -> *const c_char;
    pub fn skk_context_get_preedit_underline(
        ctx: *mut SkkContext,
        offset: *mut c_uint,
        nchars: *mut c_uint,
    );
    pub fn skk_context_get_candidates(ctx: *mut SkkContext) -> *mut SkkCandidateList;
    pub fn skk_context_get_input_mode(ctx: *mut SkkContext) -> c_int;
    pub fn skk_context_set_input_mode(ctx: *mut SkkContext, mode: c_int);
    pub fn skk_context_set_period_style(ctx: *mut SkkContext, style: c_int);
    pub fn skk_context_set_egg_like_newline(ctx: *mut SkkContext, v: gboolean);
    pub fn skk_context_set_typing_rule(ctx: *mut SkkContext, rule: *mut SkkRule);
    pub fn skk_context_set_auto_start_henkan_keywords(
        ctx: *mut SkkContext,
        keywords: *mut *mut c_char,
        len: c_int,
    );

    // Candidate list
    pub fn skk_candidate_list_get(list: *mut SkkCandidateList, index: c_int) -> *mut SkkCandidate;
    pub fn skk_candidate_list_get_size(list: *mut SkkCandidateList) -> c_int;
    pub fn skk_candidate_list_get_cursor_pos(list: *mut SkkCandidateList) -> c_int;
    pub fn skk_candidate_list_get_page_start(list: *mut SkkCandidateList) -> c_uint;
    pub fn skk_candidate_list_set_page_start(list: *mut SkkCandidateList, v: c_uint);
    pub fn skk_candidate_list_get_page_size(list: *mut SkkCandidateList) -> c_uint;
    pub fn skk_candidate_list_set_page_size(list: *mut SkkCandidateList, v: c_uint);
    pub fn skk_candidate_list_get_page_visible(list: *mut SkkCandidateList) -> gboolean;
    pub fn skk_candidate_list_cursor_up(list: *mut SkkCandidateList) -> gboolean;
    pub fn skk_candidate_list_cursor_down(list: *mut SkkCandidateList) -> gboolean;
    pub fn skk_candidate_list_page_up(list: *mut SkkCandidateList) -> gboolean;
    pub fn skk_candidate_list_page_down(list: *mut SkkCandidateList) -> gboolean;
    pub fn skk_candidate_list_select_at(
        list: *mut SkkCandidateList,
        index_in_page: c_uint,
    ) -> gboolean;

    // Dictionary
    pub fn skk_dict_lookup(
        dict: *mut SkkDict,
        midasi: *const c_char,
        okuri: gboolean,
        n: *mut c_int,
    ) -> *mut *mut SkkCandidate;
    pub fn skk_dict_get_read_only(dict: *mut SkkDict) -> gboolean;
    pub fn skk_dict_purge_candidate(dict: *mut SkkDict, c: *mut SkkCandidate) -> gboolean;
    pub fn skk_dict_select_candidate(dict: *mut SkkDict, c: *mut SkkCandidate) -> gboolean;

    // Candidate
    pub fn skk_candidate_new(
        midasi: *const c_char,
        okuri: gboolean,
        text: *const c_char,
        annotation: *const c_char,
        output: *const c_char,
    ) -> *mut SkkCandidate;
    pub fn skk_candidate_get_midasi(c: *mut SkkCandidate) -> *const c_char;
    pub fn skk_candidate_get_okuri(c: *mut SkkCandidate) -> gboolean;
    pub fn skk_candidate_get_text(c: *mut SkkCandidate) -> *const c_char;
    pub fn skk_candidate_set_text(c: *mut SkkCandidate, v: *const c_char);
    pub fn skk_candidate_get_annotation(c: *mut SkkCandidate) -> *const c_char;
    pub fn skk_candidate_set_annotation(c: *mut SkkCandidate, v: *const c_char);
    pub fn skk_candidate_get_output(c: *mut SkkCandidate) -> *const c_char;
    pub fn skk_candidate_set_output(c: *mut SkkCandidate, v: *const c_char);
}
