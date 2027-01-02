//! The DLL engine: libskk does the SKK part, the n-gram model reorders the
//! candidates libskk finds.
//!
//! Reordering works by rewriting candidates in place when libskk emits the
//! candidate list's `populated` signal: candidate `i` gets the text,
//! annotation and output of the candidate ranked `i`-th. libskk then shows,
//! commits and learns the reordered list as if its dictionaries had
//! returned it in that order.
//!
//! Everything here runs on fcitx5's single thread.

use crate::dictlist::{self, DictSpec, PathEnv};
use crate::ffi::*;
use crate::ngram::{LanguageModel, NgramCounts, DEFAULT_ORDER};
use crate::rank::{self, RankOptions};
use crate::links::WordLinks;
use crate::starts::WordStarts;
use crate::words::WordCosts;
use std::cell::{Cell, RefCell};
use std::ffi::{c_char, c_int, c_uint, CStr, CString};
use std::path::PathBuf;
use std::ptr::{self, NonNull};
use std::rc::Rc;

/// Owned reference to a GObject.
struct GObj<T>(NonNull<T>);

impl<T> GObj<T> {
    /// Takes ownership of a new reference; `None` for null.
    unsafe fn from_full(p: *mut T) -> Option<Self> {
        NonNull::new(p).map(Self)
    }
    fn as_ptr(&self) -> *mut T {
        self.0.as_ptr()
    }
}

impl<T> Clone for GObj<T> {
    fn clone(&self) -> Self {
        unsafe { g_object_ref(self.as_ptr().cast()) };
        Self(self.0)
    }
}

impl<T> Drop for GObj<T> {
    fn drop(&mut self) {
        unsafe { g_object_unref(self.as_ptr().cast()) }
    }
}

unsafe fn take_error(err: *mut GError) -> Option<String> {
    if err.is_null() {
        return None;
    }
    let msg = cstr_lossy((*err).message);
    g_error_free(err);
    Some(msg)
}

unsafe fn cstr_lossy(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}

/// A committed candidate, and what to put back if the commit is erased.
struct Pick {
    /// The association this pick added (skk-study) and the list it had
    /// before, to take it back.
    study: Option<(StudyKey, String, Option<Vec<String>>)>,
    midasi: String,
    okuri: bool,
    text: String,
    /// The text committed (the candidate and its okurigana).
    out: String,
    entry: UserEntry,
    choices: Option<Vec<String>>,
}

/// A committed word: its midasi and the candidate.
type StudyKey = (String, String);
type StudyMap = std::collections::HashMap<StudyKey, std::collections::HashMap<String, Vec<String>>>;

/// How many commits back skk-study looks for a word it knows.
const STUDY_BACK: usize = 5;
/// How many words it keeps for each word and midasi.
const STUDY_WORDS: usize = 5;
/// Farther than this many characters from the last commit, a commit says
/// nothing about it.
const STUDY_DISTANCE: usize = 30;

/// A candidate list as shown: midasi, okuri-ari, texts in the order
/// shown, and the user dictionaries' entry before the commit.
type ShownList = (String, bool, Vec<String>, UserEntry);

/// A midasi's candidates in each writable dictionary.
type UserEntry = Vec<(GObj<SkkDict>, Vec<GObj<SkkCandidate>>)>;

/// The candidates `dict` has for `midasi`, in order.
unsafe fn lookup_candidates(
    dict: &GObj<SkkDict>,
    midasi: &CStr,
    okuri: bool,
) -> Vec<GObj<SkkCandidate>> {
    let mut n: c_int = 0;
    let arr = skk_dict_lookup(dict.as_ptr(), midasi.as_ptr(), okuri as gboolean, &mut n);
    if arr.is_null() {
        return Vec::new();
    }
    let out = (0..n.max(0) as usize)
        .filter_map(|i| GObj::from_full(*arr.add(i)))
        .collect();
    g_free(arr.cast());
    out
}

/// A new candidate with the same fields (a null annotation stays null).
unsafe fn copy_candidate(c: *mut SkkCandidate) -> Option<GObj<SkkCandidate>> {
    let field = |p: *const c_char| (!p.is_null()).then(|| CStr::from_ptr(p).to_owned());
    let midasi = field(skk_candidate_get_midasi(c));
    let text = field(skk_candidate_get_text(c));
    let annotation = field(skk_candidate_get_annotation(c));
    let output = field(skk_candidate_get_output(c));
    let ptr = |s: &Option<CString>| s.as_ref().map_or(ptr::null(), |s| s.as_ptr());
    GObj::from_full(skk_candidate_new(
        ptr(&midasi),
        skk_candidate_get_okuri(c),
        ptr(&text),
        ptr(&annotation),
        ptr(&output),
    ))
}

/// Owns a string allocated by GLib.
unsafe fn take_gstring(p: *mut c_char) -> String {
    let s = cstr_lossy(p);
    if !p.is_null() {
        g_free(p.cast());
    }
    s
}

fn cstring(s: &str) -> CString {
    CString::new(s.replace('\0', "")).unwrap()
}

pub fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe { skk_init() });
}

#[derive(Debug, Clone)]
pub struct Config {
    pub page_size: u32,
    /// Number of conversions shown inline before the candidate window opens.
    pub page_start: u32,
    pub period_style: i32,
    pub egg_like_newline: bool,
    pub rule: String,
    pub input_mode: i32,
    pub rank: RankOptions,
    /// Learn from committed text.
    pub learn: bool,
    pub user_weight: f64,
    /// Keep which word the user chose for a reading right after another
    /// word (skk-study), and favour it the next time that word came a few
    /// conversions before.
    pub study: bool,
    /// Keep it for plain commits of the first candidate too, as skk-study
    /// does by default; otherwise only when the user picked another.
    pub study_first: bool,
    /// Characters of recent history each window keeps, for the cache and
    /// as context where the application reports none.
    pub recent_chars: usize,
    /// Characters before the cursor, as the application reports them, the
    /// cache counts in full.
    pub context_chars: usize,
    /// Read the text the active window shows (AT-SPI): a word it shows
    /// loses nothing on general frequency. Off by default, as it reads
    /// other applications' text.
    pub window_text: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            page_size: 7,
            page_start: 4,
            period_style: 0,
            egg_like_newline: false,
            rule: "default".into(),
            input_mode: 0,
            rank: RankOptions::default(),
            learn: true,
            user_weight: 4.0,
            study: true,
            study_first: false,
            recent_chars: RECENT_CHARS,
            context_chars: CONTEXT_CHARS,
            window_text: false,
        }
    }
}

/// Files the engine reads and writes.
#[derive(Debug, Clone)]
pub struct Paths {
    /// The user's fcitx5 data dir; `$FCITX_CONFIG_DIR` in dictionary_list.
    pub fcitx_config_dir: PathBuf,
    /// dictionary_list to read (user's copy or the installed default).
    pub dictionary_list: Option<PathBuf>,
    /// Base n-gram models, first existing one wins.
    pub base_models: Vec<PathBuf>,
    /// Where the learned model is kept.
    pub user_model: PathBuf,
    /// Word-cost tables built by dll-words, first existing one wins.
    pub word_models: Vec<PathBuf>,
}

pub struct Engine {
    paths: Paths,
    config: RefCell<Config>,
    dicts: RefCell<Vec<GObj<SkkDict>>>,
    rule: RefCell<Option<GObj<SkkRule>>>,
    lm: RefCell<LanguageModel>,
    words: Option<WordCosts>,
    /// The SKK user dictionaries changed since the last save.
    dicts_dirty: Cell<bool>,
    /// The weights or the record changed since the last save.
    weights_dirty: Cell<bool>,
    last_save: Cell<Option<std::time::Instant>>,
    /// Score weights: the defaults, or what weights.txt sets.
    weights: Cell<rank::Weights>,
    /// Conversions committed, those where DLL's first was right, and extra
    /// space presses (how far down the pick was), as kept in weights.txt.
    record: Cell<[u64; 3]>,
    /// Where verbs start (starts.bin next to the word table).
    starts: Option<WordStarts>,
    /// How words start after a few characters (heads.ngram next to the
    /// word table).
    heads: Option<LanguageModel>,
    /// Word links (links.bin next to the word table).
    links: Option<WordLinks>,
    user_dirty: Cell<bool>,
    /// Candidates the user picked over DLL's proposal, by midasi, most
    /// recent first (saved as `choices.txt` next to the learned model).
    choices: RefCell<std::collections::HashMap<String, Vec<String>>>,
    choices_dirty: Cell<bool>,
    /// skk-study's associations: for a word committed (midasi, text), what
    /// the user chose next for each midasi, most recent first.
    study: RefCell<StudyMap>,
    /// Reads the text the active window shows, started on first use.
    #[cfg(feature = "window")]
    window: RefCell<Option<crate::window::WindowText>>,
    /// Log every reordering (DLL_TRACE set when the engine starts).
    trace: bool,
    /// A context that holds the dictionaries, used to save them.
    saver: RefCell<Option<GObj<SkkContext>>>,
    /// The neural model that scores candidates too, when one is loaded.
    #[cfg(feature = "zenz")]
    zenz: RefCell<Option<crate::zenz::Zenz>>,
    #[cfg(feature = "zenz")]
    zenz_path: RefCell<Option<std::path::PathBuf>>,
}

impl Engine {
    /// Score candidates with a zenz model (GGUF) too.
    #[cfg(feature = "zenz")]
    pub fn load_zenz(&self, path: &std::path::Path, threads: i32) -> Result<(), String> {
        *self.zenz.borrow_mut() = Some(crate::zenz::Zenz::load(path, threads)?);
        Ok(())
    }

    /// Use a neural model (zenz, GGUF) beside the tables, or none. A model
    /// already loaded from the same path stays. Returns whether one is in
    /// use: false where it failed to load, or DLL was built without
    /// llama.cpp.
    #[allow(unused_variables)]
    pub fn set_neural(&self, path: Option<&std::path::Path>, threads: i32) -> bool {
        #[cfg(feature = "zenz")]
        {
            let Some(path) = path else {
                *self.zenz.borrow_mut() = None;
                *self.zenz_path.borrow_mut() = None;
                return false;
            };
            if self.zenz.borrow().is_some() && self.zenz_path.borrow().as_deref() == Some(path) {
                return true;
            }
            *self.zenz_path.borrow_mut() = Some(path.to_path_buf());
            match self.load_zenz(path, threads) {
                Ok(()) => return true,
                Err(e) => {
                    log(&format!("neural model: {e}"));
                    *self.zenz.borrow_mut() = None;
                    return false;
                }
            }
        }
        #[cfg(not(feature = "zenz"))]
        {
            if path.is_some() {
                log("neural model: DLL was built without llama.cpp");
            }
            false
        }
    }

    /// The neural model's log probabilities for the candidates (empty
    /// without one).
    #[allow(unused_variables)]
    fn neural(&self, left: &str, reading: &str, okuri: &str, candidates: &[String]) -> Vec<f64> {
        #[cfg(feature = "zenz")]
        if let Some(z) = self.zenz.borrow_mut().as_mut() {
            return z.scores(left, reading, okuri, candidates).unwrap_or_default();
        }
        Vec::new()
    }

    pub fn new(paths: Paths, config: Config) -> Rc<Self> {
        init();
        let base = paths
            .base_models
            .iter()
            .find(|p| p.exists())
            .and_then(|p| match NgramCounts::load(p) {
                Ok(m) => Some(m),
                Err(e) => {
                    log(&format!("failed to load model {}: {e}", p.display()));
                    None
                }
            })
            .unwrap_or_else(|| NgramCounts::new(DEFAULT_ORDER));
        let user = if paths.user_model.exists() {
            NgramCounts::load(&paths.user_model).unwrap_or_else(|e| {
                log(&format!(
                    "failed to load {}: {e}",
                    paths.user_model.display()
                ));
                NgramCounts::new(base.order())
            })
        } else {
            NgramCounts::new(base.order())
        };
        let lm = LanguageModel::new(base, user, config.user_weight);
        let words_path = paths.word_models.iter().find(|p| p.exists());
        let words = words_path.and_then(|p| {
            WordCosts::load(p)
                .map_err(|e| log(&format!("failed to load {}: {e}", p.display())))
                .ok()
        });
        let starts = words_path
            .map(|p| p.with_file_name("starts.bin"))
            .filter(|p| p.exists())
            .and_then(|p| {
                WordStarts::load(&p)
                    .map_err(|e| log(&format!("failed to load {}: {e}", p.display())))
                    .ok()
            });
        let heads = words_path
            .map(|p| p.with_file_name("heads.ngram"))
            .filter(|p| p.exists())
            .and_then(|p| {
                NgramCounts::load(&p)
                    .map_err(|e| log(&format!("failed to load {}: {e}", p.display())))
                    .ok()
            })
            .map(|t| {
                let order = t.order();
                LanguageModel::new(t, NgramCounts::new(order), 0.0)
            });
        let links = words_path
            .map(|p| p.with_file_name("links.bin"))
            .filter(|p| p.exists())
            .and_then(|p| {
                WordLinks::load(&p)
                    .map_err(|e| log(&format!("failed to load {}: {e}", p.display())))
                    .ok()
            });
        let choices_file = paths.user_model.with_file_name("choices.txt");
        let (weights, record) = load_weights(&paths.user_model.with_file_name("weights.txt"));
        let engine = Rc::new(Self {
            weights: Cell::new(weights),
            record: Cell::new(record),
            paths,
            config: RefCell::new(config),
            dicts: RefCell::new(Vec::new()),
            rule: RefCell::new(None),
            lm: RefCell::new(lm),
            words,
            starts,
            heads,
            links,
            user_dirty: Cell::new(false),
            dicts_dirty: Cell::new(false),
            weights_dirty: Cell::new(false),
            last_save: Cell::new(None),
            trace: std::env::var_os("DLL_TRACE").is_some(),
            choices: RefCell::new(load_choices(&choices_file)),
            choices_dirty: Cell::new(false),
            study: RefCell::new(StudyMap::new()),
            #[cfg(feature = "window")]
            window: RefCell::new(None),
            saver: RefCell::new(None),
            #[cfg(feature = "zenz")]
            zenz: RefCell::new(None),
            #[cfg(feature = "zenz")]
            zenz_path: RefCell::new(None),
        });
        engine.reload_dictionaries();
        engine.reload_rule();
        engine
    }

    pub fn config(&self) -> Config {
        self.config.borrow().clone()
    }

    /// Apply a new configuration. Callers then call `State::apply_config`
    /// on every state.
    pub fn set_config(&self, config: Config) {
        let rule_changed = config.rule != self.config.borrow().rule;
        self.lm.borrow_mut().user_weight = config.user_weight;
        *self.config.borrow_mut() = config;
        if rule_changed {
            self.reload_rule();
        }
    }

    pub fn reload_dictionaries(&self) {
        self.save();
        let specs = self
            .paths
            .dictionary_list
            .as_deref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .map(|text| {
                let env = PathEnv {
                    fcitx_config_dir: &self.paths.fcitx_config_dir,
                    xdg_data_dirs: dictlist::xdg_data_dirs(),
                };
                dictlist::parse(&text, &env)
            })
            .unwrap_or_default();
        let dicts: Vec<_> = specs.iter().filter_map(open_dict).collect();
        unsafe {
            let mut raw: Vec<*mut SkkDict> = dicts.iter().map(|d| d.as_ptr()).collect();
            *self.saver.borrow_mut() =
                GObj::from_full(skk_context_new(raw.as_mut_ptr(), raw.len() as c_int));
        }
        *self.dicts.borrow_mut() = dicts;
    }

    /// The candidates for this midasi in the read-only (system)
    /// dictionaries, or in the writable (user) ones, in dictionary order.
    /// Read the active window's text again, for the input context `by`
    /// (in the background; the next conversion uses it).
    #[allow(unused_variables)]
    fn ask_window(&self, by: u64) {
        #[cfg(feature = "window")]
        if self.config().window_text {
            let mut w = self.window.borrow_mut();
            if w.is_none() {
                *w = crate::window::WindowText::start();
            }
            if let Some(w) = w.as_ref() {
                w.request(by);
            }
        }
    }

    /// The text the active window showed when `by` last asked, if lately.
    #[allow(unused_variables)]
    fn window_text(&self, by: u64) -> String {
        #[cfg(feature = "window")]
        if self.config().window_text {
            if let Some(w) = self.window.borrow().as_ref() {
                return w.text_for(by, WINDOW_MAX_AGE).unwrap_or_default();
            }
        }
        String::new()
    }

    /// The candidates that make one word of the dictionaries with the kana
    /// just before the cursor (up to three): その and 後 for そのご /その後/.
    fn split_words(&self, left: &str, midasi: &str, texts: &[String]) -> Vec<String> {
        let kana: Vec<char> = left
            .chars()
            .rev()
            .take(3)
            .take_while(|c| ('ぁ'..='ゖ').contains(c))
            .collect();
        let mut out = Vec::new();
        for k in 1..=kana.len() {
            let tail: String = kana[..k].iter().rev().collect();
            let key = format!("{tail}{midasi}");
            let words: Vec<String> = [false, true]
                .into_iter()
                .flat_map(|w| self.lookup_dicts(&key, false, w))
                .collect();
            for t in texts {
                if !out.contains(t) && words.iter().any(|w| *w == format!("{tail}{t}")) {
                    out.push(t.clone());
                }
            }
        }
        out
    }

    fn lookup_dicts(&self, midasi: &str, okuri: bool, writable: bool) -> Vec<String> {
        let midasi = cstring(midasi);
        let mut out: Vec<String> = Vec::new();
        for dict in self.dicts.borrow().iter() {
            unsafe {
                if (skk_dict_get_read_only(dict.as_ptr()) == 0) != writable {
                    continue;
                }
                let mut n: c_int = 0;
                let arr =
                    skk_dict_lookup(dict.as_ptr(), midasi.as_ptr(), okuri as gboolean, &mut n);
                if arr.is_null() {
                    continue;
                }
                for i in 0..n.max(0) as usize {
                    let c = *arr.add(i);
                    let text = cstr_lossy(skk_candidate_get_text(c));
                    if !out.contains(&text) {
                        out.push(text);
                    }
                    g_object_unref(c.cast());
                }
                g_free(arr.cast());
            }
        }
        out
    }

    /// What the user chose for this midasi, most recent first: candidates
    /// they picked over DLL's proposal, then words only the user dictionary
    /// has (ones they registered). Also the user dictionary's own order
    /// for the midasi, plain commits included: its first word is the last
    /// one committed for it, which earns a small bonus (SKK's recency,
    /// softened; see `RankOptions::latest_bonus`).
    fn user_choices(&self, midasi: &str, okuri: bool, system: &[String]) -> (Vec<String>, Vec<String>) {
        let mut out = self
            .choices
            .borrow()
            .get(midasi)
            .cloned()
            .unwrap_or_default();
        let user_order = self.lookup_dicts(midasi, okuri, true);
        for word in &user_order {
            if !system.contains(word) && !out.contains(word) {
                out.push(word.clone());
            }
        }
        (out, user_order)
    }

    /// A conversion was committed with the candidate shown at `index`:
    /// keep the record.
    fn score_pick(&self, index: usize) {
        self.weights_dirty.set(true);
        let [n, first, extra] = self.record.get();
        self.record.set([n + 1, first + u64::from(index == 0), extra + index as u64]);
    }

    /// How DLL has done: conversions, first-candidate hits, extra presses.
    pub fn record(&self) -> [u64; 3] {
        self.record.get()
    }

    pub fn weights(&self) -> rank::Weights {
        self.weights.get()
    }

    /// The user picked `text` for `midasi` over DLL's proposal.
    fn choose(&self, midasi: &str, text: &str) {
        let mut choices = self.choices.borrow_mut();
        let list = choices.entry(midasi.to_string()).or_default();
        list.retain(|t| t != text);
        list.insert(0, text.to_string());
        list.truncate(8);
        self.choices_dirty.set(true);
    }

    /// Undo [`Self::choose`] (the pick was erased right away): the list
    /// goes back to what it was before, `None` meaning there was none.
    fn unchoose(&self, midasi: &str, before: Option<Vec<String>>) {
        let mut choices = self.choices.borrow_mut();
        if choices.get(midasi) == before.as_ref() {
            return;
        }
        match before {
            Some(list) => choices.insert(midasi.to_string(), list),
            None => choices.remove(midasi),
        };
        self.choices_dirty.set(true);
    }

    /// What the user chose for `midasi` after one of the last commits,
    /// newest first: the first commit that has something wins.
    fn study_for(&self, recent: &std::collections::VecDeque<(StudyKey, usize)>, midasi: &str) -> Vec<String> {
        let study = self.study.borrow();
        recent
            .iter()
            .take(STUDY_BACK)
            .find_map(|(key, _)| study.get(key).and_then(|m| m.get(midasi)).cloned())
            .unwrap_or_default()
    }

    /// Keep that `text` was chosen for `midasi` after `key`. Returns what
    /// the list was before.
    fn associate(&self, key: &StudyKey, midasi: &str, text: &str) -> Option<Vec<String>> {
        let mut study = self.study.borrow_mut();
        let list = study.entry(key.clone()).or_default().entry(midasi.to_string()).or_default();
        let before = (!list.is_empty()).then(|| list.clone());
        list.retain(|t| t != text);
        list.insert(0, text.to_string());
        list.truncate(STUDY_WORDS);
        before
    }

    fn unassociate(&self, key: &StudyKey, midasi: &str, before: Option<Vec<String>>) {
        let mut study = self.study.borrow_mut();
        let Some(m) = study.get_mut(key) else { return };
        match before {
            Some(list) => {
                m.insert(midasi.to_string(), list);
            }
            None => {
                m.remove(midasi);
                if m.is_empty() {
                    study.remove(key);
                }
            }
        }
    }

    /// The recorded choices for a midasi (for tests).
    pub fn choices_for(&self, midasi: &str) -> Vec<String> {
        self.choices
            .borrow()
            .get(midasi)
            .cloned()
            .unwrap_or_default()
    }

    fn choices_path(&self) -> PathBuf {
        self.paths.user_model.with_file_name("choices.txt")
    }

    /// The entry for this midasi in each writable (user) dictionary, as it
    /// is now: what [`Self::restore_entry`] puts back.
    fn user_entry(&self, midasi: &str, okuri: bool) -> UserEntry {
        let midasi = cstring(midasi);
        let mut out = Vec::new();
        for dict in self.dicts.borrow().iter() {
            unsafe {
                if skk_dict_get_read_only(dict.as_ptr()) != 0 {
                    continue;
                }
                let copies = lookup_candidates(dict, &midasi, okuri)
                    .iter()
                    .filter_map(|c| copy_candidate(c.as_ptr()))
                    .collect();
                out.push((dict.clone(), copies));
            }
        }
        out
    }

    /// libskk's candidate list holds the user dictionaries' own candidate
    /// objects, so rewriting the list in place would rewrite the user
    /// dictionaries too (their order, and words from the system
    /// dictionaries written over the user's). Give them copies of their
    /// entry, the same in order and annotations, before the list is
    /// reordered.
    fn detach_user_entry(&self, midasi: &str, okuri: bool) {
        let midasi_c = cstring(midasi);
        for dict in self.dicts.borrow().iter() {
            unsafe {
                if skk_dict_get_read_only(dict.as_ptr()) != 0 {
                    continue;
                }
                let now = lookup_candidates(dict, &midasi_c, okuri);
                let copies: Vec<_> = now.iter().filter_map(|c| copy_candidate(c.as_ptr())).collect();
                if copies.len() != now.len() {
                    continue;
                }
                for c in &now {
                    skk_dict_purge_candidate(dict.as_ptr(), c.as_ptr());
                }
                // libskk puts a new candidate first: add from the end.
                for c in copies.iter().rev() {
                    skk_dict_select_candidate(dict.as_ptr(), c.as_ptr());
                }
            }
        }
    }

    /// The commit of `text` for `midasi` is taken back: put the user
    /// dictionaries back as they were before it. A word the commit added
    /// goes; a word that was there already (learned earlier, registered,
    /// carried over from SKK) stays, in its old place and with its
    /// annotation.
    fn restore_entry(&self, midasi: &str, okuri: bool, text: &str, before: &UserEntry) {
        let midasi_c = cstring(midasi);
        let dicts = self.dicts.borrow();
        for (dict, old) in before {
            // Dictionaries reloaded in between: these are gone.
            if !dicts.iter().any(|d| d.as_ptr() == dict.as_ptr()) {
                continue;
            }
            unsafe {
                let now = lookup_candidates(dict, &midasi_c, okuri);
                let texts = |v: &[GObj<SkkCandidate>]| -> Vec<String> {
                    v.iter()
                        .map(|c| cstr_lossy(skk_candidate_get_text(c.as_ptr())))
                        .collect()
                };
                let (old_texts, now_texts) = (texts(old), texts(&now));
                if old_texts == now_texts {
                    continue;
                }
                self.dicts_dirty.set(true);
                if !old_texts.iter().any(|t| t == text) {
                    // New with this commit: only it goes.
                    for (c, t) in now.iter().zip(&now_texts) {
                        if t == text {
                            skk_dict_purge_candidate(dict.as_ptr(), c.as_ptr());
                        }
                    }
                    continue;
                }
                let mut a = old_texts.clone();
                let mut b = now_texts.clone();
                a.sort();
                b.sort();
                if a != b {
                    // Something else changed the entry since (a later
                    // commit): leave it rather than undo that too.
                    continue;
                }
                // Only the order changed: rebuild the entry as it was.
                // libskk puts a new candidate first, so add from the end.
                for c in &now {
                    skk_dict_purge_candidate(dict.as_ptr(), c.as_ptr());
                }
                for c in old.iter().rev() {
                    skk_dict_select_candidate(dict.as_ptr(), c.as_ptr());
                }
            }
        }
        if self.trace {
            log(&format!("trace: restored user entry {midasi:?}"));
        }
    }

    fn reload_rule(&self) {
        let name = self.config.borrow().rule.clone();
        let rule = load_rule(&name).or_else(|| {
            log(&format!("failed to load rule {name}, using default"));
            load_rule("default")
        });
        *self.rule.borrow_mut() = rule;
    }

    pub fn has_rule(&self) -> bool {
        self.rule.borrow().is_some()
    }

    /// Save if the last save was a while ago. fcitx5 asks often (several
    /// times at once on some events); learning is kept in memory and
    /// written in batches to spare the disk. Exit and a dictionary reload
    /// still save at once ([`Engine::save`]).
    pub fn save_soon(&self) {
        if self.last_save.get().is_some_and(|t| t.elapsed() < SAVE_INTERVAL) {
            return;
        }
        self.save();
    }

    /// Write what changed since the last save: the learned model, choices,
    /// weights and the SKK user dictionaries. Nothing that did not change
    /// is written.
    pub fn save(&self) {
        self.last_save.set(Some(std::time::Instant::now()));
        if self.dicts_dirty.replace(false) {
            if let Some(saver) = self.saver.borrow().as_ref() {
                let mut err = ptr::null_mut();
                unsafe {
                    skk_context_save_dictionaries(saver.as_ptr(), &mut err);
                    if let Some(e) = take_error(err) {
                        log(&format!("failed to save dictionaries: {e}"));
                        self.dicts_dirty.set(true);
                    }
                }
            }
        }
        if self.choices_dirty.get() {
            let text: String = self
                .choices
                .borrow()
                .iter()
                .map(|(m, list)| format!("{m}\t{}\n", list.join("\t")))
                .collect();
            match std::fs::write(self.choices_path(), text) {
                Ok(()) => self.choices_dirty.set(false),
                Err(e) => log(&format!("failed to save choices: {e}")),
            }
        }
        let w = self.weights.get();
        let [n, first, extra] = self.record.get();
        if self.weights_dirty.replace(false) {
            let text = format!(
                "evidence {}\nlink {}\nfrequency {}\nprior {}\nconversions {n}\nfirst {first}\nextra {extra}\n",
                w.evidence, w.link, w.frequency, w.prior
            );
            if let Err(e) = std::fs::write(self.paths.user_model.with_file_name("weights.txt"), text) {
                log(&format!("failed to save weights: {e}"));
                self.weights_dirty.set(true);
            }
        }
        if self.user_dirty.get() {
            match self.lm.borrow().user.save(&self.paths.user_model) {
                Ok(()) => self.user_dirty.set(false),
                Err(e) => log(&format!(
                    "failed to save {}: {e}",
                    self.paths.user_model.display()
                )),
            }
        }
    }

    fn learn(&self, context: &str, text: &str) {
        self.lm.borrow_mut().learn(context, text);
        self.user_dirty.set(true);
    }

    pub fn model_stats(&self) -> (usize, usize) {
        let lm = self.lm.borrow();
        (lm.base.len(), lm.user.len())
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.save();
    }
}

fn open_dict(spec: &DictSpec) -> Option<GObj<SkkDict>> {
    let mut err = ptr::null_mut();
    let p = unsafe {
        match spec {
            DictSpec::File { path, encoding } => skk_file_dict_new(
                cstring(&path.to_string_lossy()).as_ptr(),
                cstring(encoding).as_ptr(),
                &mut err,
            ),
            DictSpec::Cdb { path, encoding } => skk_cdb_dict_new(
                cstring(&path.to_string_lossy()).as_ptr(),
                cstring(encoding).as_ptr(),
                &mut err,
            ),
            DictSpec::User { path, encoding } => {
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent).ok();
                }
                skk_user_dict_new(
                    cstring(&path.to_string_lossy()).as_ptr(),
                    cstring(encoding).as_ptr(),
                    &mut err,
                )
            }
            DictSpec::Server {
                host,
                port,
                encoding,
            } => skk_skk_serv_new(
                cstring(host).as_ptr(),
                *port,
                cstring(encoding).as_ptr(),
                &mut err,
            ),
        }
    };
    if let Some(e) = unsafe { take_error(err) } {
        log(&format!("failed to open dictionary {spec:?}: {e}"));
    }
    unsafe { GObj::from_full(p) }
}

fn load_rule(name: &str) -> Option<GObj<SkkRule>> {
    unsafe {
        let meta = skk_rule_find_rule(cstring(name).as_ptr());
        if meta.is_null() {
            return None;
        }
        let mut err = ptr::null_mut();
        let rule = skk_rule_new((*meta).name, &mut err);
        skk_rule_metadata_free(meta);
        if let Some(e) = take_error(err) {
            log(&format!("failed to load rule {name}: {e}"));
        }
        GObj::from_full(rule)
    }
}

/// Weights and the record of how DLL has done, from weights.txt.
fn load_weights(path: &std::path::Path) -> (rank::Weights, [u64; 3]) {
    let mut w = rank::Weights::default();
    let mut record = [0; 3];
    for line in std::fs::read_to_string(path).unwrap_or_default().lines() {
        let Some((k, v)) = line.split_once(' ') else { continue };
        let (f, n) = (v.parse::<f64>().ok(), v.parse::<u64>().ok());
        match (k, f, n) {
            ("evidence", Some(f), _) => w.evidence = f,
            ("link", Some(f), _) => w.link = f,
            ("frequency", Some(f), _) => w.frequency = f,
            ("prior", Some(f), _) => w.prior = f,
            ("conversions", _, Some(n)) => record[0] = n,
            ("first", _, Some(n)) => record[1] = n,
            ("extra", _, Some(n)) => record[2] = n,
            _ => {}
        }
    }
    (w, record)
}

fn load_choices(path: &std::path::Path) -> std::collections::HashMap<String, Vec<String>> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| {
            let mut f = line.split('\t');
            let midasi = f.next()?.to_string();
            let list: Vec<String> = f.filter(|t| !t.is_empty()).map(String::from).collect();
            (!list.is_empty()).then_some((midasi, list))
        })
        .collect()
}

/// A candidate with no letter, kana or kanji in it: ↑, 〜, ※, ○.
fn is_symbol(text: &str) -> bool {
    !text.chars().any(char::is_alphanumeric)
}

/// Log to standard error, or to the file `DLL_TRACE` names when it is a
/// path (fcitx5 run as a daemon drops standard error).
fn log(msg: &str) {
    use std::io::Write;
    let file = std::env::var_os("DLL_TRACE")
        .filter(|p| p.to_string_lossy().contains('/'))
        .and_then(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).ok());
    match file {
        Some(mut f) => {
            let _ = writeln!(f, "dll: {msg}");
        }
        None => eprintln!("dll: {msg}"),
    }
}

const AUTO_START_HENKAN_KEYWORDS: &[&str] = &[
    "を", "、", "。", "．", "，", "？", "」", "！", "；", "：", ")", ";", ":", "）", "”", "】",
    "』", "》", "〉", "｝", "］", "〕", "}", "]", "?", ".", ",", "!",
];

/// Least time between saves fcitx5 asks for ([`Engine::save_soon`]).
const SAVE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(600);

/// Characters of recent typing each input context keeps, by default. The
/// cache counts the last [`rank::RankOptions::cache_near_chars`] of them in
/// full; older ones only say a word is the user's.
pub const RECENT_CHARS: usize = 5000;

/// How old a reading of the window may be and still count, and how often
/// typing asks for a new one.
#[cfg(feature = "window")]
const WINDOW_MAX_AGE: std::time::Duration = std::time::Duration::from_secs(120);
const WINDOW_ASK_EVERY: std::time::Duration = std::time::Duration::from_secs(2);

/// Numbers input contexts, so a reading of the window goes to the one that
/// asked for it.
static NEXT_STATE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Characters before the cursor the cache counts, by default, where the
/// application reports them, beside the end of the history. They follow the
/// cursor wherever it goes (back into a paragraph written earlier), which
/// the history cannot.
pub const CONTEXT_CHARS: usize = 1000;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Preedit {
    pub text: String,
    /// Highlighted span, in characters.
    pub highlight_offset: u32,
    pub highlight_len: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub text: String,
    pub annotation: String,
}

/// Per-input-context state. Always lives in a `Box` (libskk signal handlers
/// hold a pointer to it).
pub struct State {
    engine: Rc<Engine>,
    ctx: GObj<SkkContext>,
    /// (before cursor, after cursor) as last reported by the application.
    surrounding: RefCell<Option<(String, String)>>,
    learning: Cell<bool>,
    /// The last commit and its left context, not learned yet: it is learned
    /// when the next one comes, unless it was erased in between (a wrong
    /// conversion that the user deletes must not be learned).
    pending: RefCell<Option<(String, String)>>,
    /// The candidate list shown last: (midasi, okuri-ari, texts in the
    /// order shown, the user dictionaries' entry before the commit).
    last_list: RefCell<Option<ShownList>>,
    /// The candidate behind the last commit. Erased right away, it is
    /// taken back: the user dictionary and the choices go back to what
    /// they were.
    last_pick: RefCell<Option<Pick>>,
    /// Scores of the last reordering, in dictionary order (for debugging).
    last_scores: RefCell<Vec<(String, rank::Score)>>,
    /// What the user typed lately in this input context (one application
    /// window: fcitx5 gives each its own): committed text and direct
    /// input, minus what was erased with BackSpace. The cache counts it,
    /// and it is the context where the application reports none. Kept in
    /// memory only, and never shared: what was typed in one window says
    /// little about another, and the context must not cross over.
    recent: RefCell<String>,
    /// Characters added to the history so far, to tell how far apart two
    /// commits are.
    typed: Cell<usize>,
    /// The last conversions committed here, newest first, with where the
    /// history ended after each (skk-study looks back at them).
    commits: RefCell<std::collections::VecDeque<(StudyKey, usize)>>,
    /// This input context's number, and when it last asked to read the
    /// window.
    id: u64,
    window_asked: Cell<Option<std::time::Instant>>,
}

impl State {
    pub fn new(engine: Rc<Engine>) -> Box<Self> {
        init();
        let ctx = unsafe { GObj::from_full(skk_context_new(ptr::null_mut(), 0)) }
            .expect("skk_context_new returned null");
        unsafe {
            let words: Vec<CString> = AUTO_START_HENKAN_KEYWORDS
                .iter()
                .map(|s| cstring(s))
                .collect();
            let mut ptrs: Vec<*mut c_char> = words.iter().map(|s| s.as_ptr().cast_mut()).collect();
            skk_context_set_auto_start_henkan_keywords(
                ctx.as_ptr(),
                ptrs.as_mut_ptr(),
                ptrs.len() as c_int,
            );
        }
        let state = Box::new(Self {
            engine,
            ctx,
            surrounding: RefCell::new(None),
            learning: Cell::new(true),
            pending: RefCell::new(None),
            last_list: RefCell::new(None),
            last_pick: RefCell::new(None),
            last_scores: RefCell::new(Vec::new()),
            recent: RefCell::new(String::new()),
            typed: Cell::new(0),
            commits: RefCell::new(std::collections::VecDeque::new()),
            id: NEXT_STATE.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            window_asked: Cell::new(None),
        });
        unsafe {
            let cb: unsafe extern "C" fn(*mut SkkCandidateList, gpointer) = on_populated;
            g_signal_connect_data(
                state.list().cast(),
                c"populated".as_ptr(),
                Some(std::mem::transmute::<
                    unsafe extern "C" fn(*mut SkkCandidateList, gpointer),
                    unsafe extern "C" fn(),
                >(cb)),
                (&*state as *const State).cast_mut().cast(),
                ptr::null_mut(),
                0,
            );
        }
        state.apply_config();
        state.set_input_mode(state.engine.config().input_mode);
        state
    }

    fn list(&self) -> *mut SkkCandidateList {
        unsafe { skk_context_get_candidates(self.ctx.as_ptr()) }
    }

    pub fn apply_config(&self) {
        let cfg = self.engine.config();
        unsafe {
            let ctx = self.ctx.as_ptr();
            skk_candidate_list_set_page_start(self.list(), cfg.page_start);
            skk_candidate_list_set_page_size(self.list(), cfg.page_size.max(1));
            skk_context_set_period_style(ctx, cfg.period_style);
            skk_context_set_egg_like_newline(ctx, cfg.egg_like_newline as gboolean);
            if let Some(rule) = self.engine.rule.borrow().as_ref() {
                skk_context_set_typing_rule(ctx, rule.as_ptr());
            }
            let mut raw: Vec<*mut SkkDict> = self
                .engine
                .dicts
                .borrow()
                .iter()
                .map(|d| d.as_ptr())
                .collect();
            skk_context_set_dictionaries(ctx, raw.as_mut_ptr(), raw.len() as c_int);
        }
    }

    /// Text before and after the cursor, as the application reports it.
    /// `None` when the application does not support surrounding text.
    pub fn set_surrounding(&self, around: Option<(String, String)>) {
        *self.surrounding.borrow_mut() = around;
    }

    /// Turn learning off for password and other sensitive fields.
    pub fn set_learning(&self, on: bool) {
        self.learning.set(on);
    }

    /// Forget the context (focus moved elsewhere). What was committed last
    /// stayed, so it is learned now. The history stays as it is: it is this
    /// window's own, and focus comes back to where it left off.
    pub fn clear_context(&self) {
        self.settle_pending();
        *self.surrounding.borrow_mut() = None;
    }

    /// Add typed text to the recent history.
    pub fn remember(&self, text: &str) {
        let mut recent = self.recent.borrow_mut();
        recent.push_str(text);
        self.typed.set(self.typed.get() + text.chars().count());
        let n = recent.chars().count();
        let keep = self.engine.config().recent_chars;
        if n > keep {
            let i = recent.char_indices().nth(n - keep).map_or(recent.len(), |(i, _)| i);
            recent.drain(..i);
        }
    }

    /// Mark a break in the history (the cursor moved): the text before it
    /// is no longer the immediate context, but still counts for the cache.
    fn break_recent(&self) {
        if !self.recent.borrow().ends_with('\n') && !self.recent.borrow().is_empty() {
            self.remember("\n");
        }
    }

    /// The application deleted a character before the cursor.
    fn forget_last(&self) {
        let mut recent = self.recent.borrow_mut();
        if !recent.ends_with('\n') {
            recent.pop();
        }
    }

    /// This window's recent history (for the cache model and as context).
    pub fn recent(&self) -> String {
        self.recent.borrow().clone()
    }

    fn left_context(&self) -> String {
        // Some applications (terminals) claim surrounding text but always
        // report it empty: then what the user typed lately is the context.
        match self.surrounding.borrow().as_ref() {
            Some((before, _)) if !before.is_empty() => before.clone(),
            _ => self.recent(),
        }
    }

    /// The text before the cursor, as the application reports it, for the
    /// cache (beside the end of the history). Empty where it reports none.
    fn near_context(&self) -> String {
        let keep = self.engine.config().context_chars;
        match self.surrounding.borrow().as_ref() {
            Some((before, _)) if !before.is_empty() && keep > 0 => {
                let n = before.chars().count();
                before.chars().skip(n.saturating_sub(keep)).collect()
            }
            _ => String::new(),
        }
    }

    fn right_context(&self) -> String {
        match self.surrounding.borrow().as_ref() {
            Some((_, after)) => after.clone(),
            None => String::new(),
        }
    }

    /// Feed one key. Returns whether libskk consumed it. Text to commit is
    /// returned by `take_output`.
    pub fn process_key(&self, keysym: u32, modifiers: u32) -> bool {
        // Typing here: have the window read again now and then, so the
        // conversion it leads to finds the text the window shows. Not in
        // password fields.
        if self.learning.get()
            && self.window_asked.get().is_none_or(|t| t.elapsed() >= WINDOW_ASK_EVERY)
        {
            self.window_asked.set(Some(std::time::Instant::now()));
            self.engine.ask_window(self.id);
        }
        unsafe {
            let key = skk_key_event_new_from_x_keysym(keysym, modifiers, ptr::null_mut());
            let Some(key) = GObj::from_full(key) else {
                return false;
            };
            let consumed = skk_context_process_key_event(self.ctx.as_ptr(), key.as_ptr()) != 0;
            if !consumed && modifiers & (RELEASE_MASK | CONTROL_MASK | ALT_MASK) == 0 {
                self.typed_through(keysym);
            } else if !consumed && is_ctrl_h(keysym, modifiers) {
                // BackSpace in terminals, Emacs and readline.
                self.typed_through(KEY_BACKSPACE);
            }
            if !consumed && modifiers & RELEASE_MASK == 0 && moves_cursor(keysym, modifiers) {
                // The cursor went somewhere the history cannot follow (back
                // into a sentence typed earlier): the end of the history is
                // no longer what is before the cursor. No context is safer
                // than a wrong one; the cache still sees the history.
                self.break_recent();
            }
            consumed
        }
    }

    /// A key libskk let through to the application (direct input).
    fn typed_through(&self, keysym: u32) {
        if matches!(keysym, KEY_BACKSPACE | KEY_DELETE) {
            // The application deletes text: the last commit may be what
            // goes.
            self.pending.borrow_mut().take();
            self.take_back_pick();
            if keysym == KEY_BACKSPACE && self.learning.get() {
                self.forget_last();
            }
            return;
        }
        if !self.learning.get() {
            return;
        }
        let c = match keysym {
            0x20..=0x7e => char::from_u32(keysym),
            0x100_0000..=0x110_ffff => char::from_u32(keysym - 0x100_0000),
            KEY_RETURN => Some('\n'),
            _ => None,
        };
        if let Some(c) = c {
            self.remember(c.encode_utf8(&mut [0; 4]));
        }
    }

    /// Learn the pending commit if it is still there.
    fn settle_pending(&self) {
        let Some((left, text)) = self.pending.borrow_mut().take() else {
            return;
        };
        // Applications that report surrounding text as always empty cannot
        // tell; assume it stayed.
        let still_there = match self.surrounding.borrow().as_ref() {
            Some((before, _)) if !before.is_empty() => before.contains(&text),
            _ => true,
        };
        if still_there {
            self.engine.learn(&left, &text);
        } else if self
            .last_pick
            .borrow()
            .as_ref()
            .is_some_and(|p| p.out == text)
        {
            self.take_back_pick();
        }
    }

    /// The last commit was erased: undo what libskk and DLL recorded for
    /// it, so the mistake does not come first next time. Only the commit
    /// is undone: a word the user dictionary had before stays.
    fn take_back_pick(&self) {
        let pick = self.last_pick.borrow_mut().take();
        if let Some(p) = pick {
            if self.engine.trace {
                log(&format!("trace: take back {:?} for {:?}", p.text, p.midasi));
            }
            self.engine.restore_entry(&p.midasi, p.okuri, &p.text, &p.entry);
            self.engine.unchoose(&p.midasi, p.choices);
            if let Some((key, midasi, before)) = p.study {
                self.engine.unassociate(&key, &midasi, before);
            }
            let mut commits = self.commits.borrow_mut();
            if commits.front().is_some_and(|(k, _)| k.0 == p.midasi && k.1 == p.text) {
                commits.pop_front();
            }
        }
    }

    /// Feed a libskk key sequence such as `"K a w a SPC"` (for tests).
    pub fn process_keys(&self, keys: &str) -> bool {
        unsafe { skk_context_process_key_events(self.ctx.as_ptr(), cstring(keys).as_ptr()) != 0 }
    }

    /// Text libskk wants committed since the last call, if any. Committed
    /// text becomes context and, when learning is on, trains the model.
    pub fn take_output(&self) -> Option<String> {
        let out = unsafe { take_gstring(skk_context_poll_output(self.ctx.as_ptr())) };
        if out.is_empty() {
            return None;
        }
        self.settle_pending();
        // libskk records conversions (and registered words) in the user
        // dictionary as they are committed.
        self.engine.dicts_dirty.set(true);
        // Which candidate this was: the longest one the output starts with
        // (the output adds the okurigana).
        let list = self.last_list.borrow_mut().take();
        let picked = list.and_then(|(midasi, okuri, texts, entry)| {
            let (i, text) = texts
                .iter()
                .enumerate()
                .filter(|(_, t)| out.starts_with(t.as_str()))
                .max_by_key(|(_, t)| t.len())?;
            let choices = self.engine.choices.borrow().get(&midasi).cloned();
            Some((
                i,
                Pick {
                    study: None,
                    midasi,
                    okuri,
                    text: text.clone(),
                    out: out.clone(),
                    entry,
                    choices,
                },
            ))
        });
        // Taking DLL's first proposal says little (the user may not have
        // looked, or not minded), and the model already predicted it;
        // learning it would only let DLL reinforce its own mistakes. A
        // conversion is learned when the user picked something else.
        let proposal_taken = matches!(picked, Some((0, _)));
        let mut picked = picked;
        if let Some((i, p)) = &mut picked {
            let cfg = self.engine.config();
            if cfg.study && self.learning.get() {
                // skk-study: the word committed just before, if close
                // enough, is what this choice goes with.
                let key = (p.midasi.clone(), p.text.clone());
                let prev = self.commits.borrow().front().cloned();
                if let Some((prev, at)) = prev {
                    if (*i > 0 || cfg.study_first)
                        && !is_symbol(&p.text)
                        && prev != key
                        && self.typed.get().saturating_sub(at) < STUDY_DISTANCE
                    {
                        let before = self.engine.associate(&prev, &p.midasi, &p.text);
                        p.study = Some((prev, p.midasi.clone(), before));
                    }
                }
                let mut commits = self.commits.borrow_mut();
                commits.push_front((key, self.typed.get() + out.chars().count()));
                commits.truncate(STUDY_BACK);
            }
            if self.learning.get() {
                self.engine.score_pick(*i);
                // A symbol picked by its name (↑ for うえ, ○ for まる) is
                // no choice of word: kept, it would come before 上 and 丸
                // in every context.
                if *i > 0 && !is_symbol(&p.text) {
                    self.engine.choose(&p.midasi, &p.text);
                }
            }
        }
        if self.engine.trace {
            log(&format!(
                "trace: commit {out:?} pick {:?}",
                picked.as_ref().map(|(i, p)| (i, &p.text))
            ));
        }
        *self.last_pick.borrow_mut() = picked.map(|(_, p)| p);
        if !self.learning.get() {
            // Nothing typed in a password field is kept, not even in the
            // user dictionary.
            self.take_back_pick();
        }
        if self.learning.get() && self.engine.config().learn && !proposal_taken {
            *self.pending.borrow_mut() = Some((self.left_context(), out.clone()));
        }
        if self.learning.get() {
            self.remember(&out);
        }
        // The application will report the new text on the next key; until
        // then keep our copy in step.
        if let Some((before, _)) = self.surrounding.borrow_mut().as_mut() {
            before.push_str(&out);
        }
        Some(out)
    }

    pub fn reset(&self) {
        unsafe { skk_context_reset(self.ctx.as_ptr()) }
    }

    /// How the last candidate list was scored, in dictionary order. Empty
    /// when it was left alone.
    pub fn last_scores(&self) -> Vec<(String, rank::Score)> {
        self.last_scores.borrow().clone()
    }

    pub fn preedit(&self) -> Preedit {
        unsafe {
            let ctx = self.ctx.as_ptr();
            let text = cstr_lossy(skk_context_get_preedit(ctx));
            let (mut offset, mut nchars): (c_uint, c_uint) = (0, 0);
            if !text.is_empty() {
                skk_context_get_preedit_underline(ctx, &mut offset, &mut nchars);
            }
            Preedit {
                text,
                highlight_offset: offset,
                highlight_len: nchars,
            }
        }
    }

    pub fn input_mode(&self) -> i32 {
        unsafe { skk_context_get_input_mode(self.ctx.as_ptr()) }
    }

    pub fn set_input_mode(&self, mode: i32) {
        unsafe { skk_context_set_input_mode(self.ctx.as_ptr(), mode) }
    }

    pub fn page_visible(&self) -> bool {
        unsafe { skk_candidate_list_get_page_visible(self.list()) != 0 }
    }

    pub fn candidate_count(&self) -> usize {
        unsafe { skk_candidate_list_get_size(self.list()).max(0) as usize }
    }

    pub fn candidate(&self, index: usize) -> Option<Candidate> {
        if index >= self.candidate_count() {
            return None;
        }
        unsafe {
            let c = skk_candidate_list_get(self.list(), index as c_int);
            if c.is_null() {
                return None;
            }
            let cand = Candidate {
                text: cstr_lossy(skk_candidate_get_text(c)),
                annotation: cstr_lossy(skk_candidate_get_annotation(c)),
            };
            g_object_unref(c.cast());
            Some(cand)
        }
    }

    pub fn candidates(&self) -> Vec<Candidate> {
        (0..self.candidate_count())
            .filter_map(|i| self.candidate(i))
            .collect()
    }

    pub fn cursor_pos(&self) -> i32 {
        unsafe { skk_candidate_list_get_cursor_pos(self.list()) }
    }

    pub fn page_start(&self) -> u32 {
        unsafe { skk_candidate_list_get_page_start(self.list()) }
    }

    pub fn page_size(&self) -> u32 {
        unsafe { skk_candidate_list_get_page_size(self.list()) }
    }

    pub fn select_in_page(&self, index: u32) -> bool {
        unsafe { skk_candidate_list_select_at(self.list(), index) != 0 }
    }

    pub fn cursor_up(&self) -> bool {
        unsafe { skk_candidate_list_cursor_up(self.list()) != 0 }
    }

    pub fn cursor_down(&self) -> bool {
        unsafe { skk_candidate_list_cursor_down(self.list()) != 0 }
    }

    pub fn page_up(&self) -> bool {
        unsafe { skk_candidate_list_page_up(self.list()) != 0 }
    }

    pub fn page_down(&self) -> bool {
        unsafe { skk_candidate_list_page_down(self.list()) != 0 }
    }

    /// Okurigana typed so far, read from the preedit (`▽かわ*く`).
    fn okuri(&self) -> String {
        let text = self.preedit().text;
        match text.rsplit_once('*') {
            Some((_, okuri)) => okuri.chars().filter(|c| is_kana(*c)).collect(),
            None => String::new(),
        }
    }

    fn rerank(&self, list: *mut SkkCandidateList) {
        // The last commit survived until the next conversion: learn it
        // first, so it counts here already.
        self.settle_pending();
        unsafe {
            let n = skk_candidate_list_get_size(list);
            if n < 2 {
                return;
            }
            let items: Vec<*mut SkkCandidate> =
                (0..n).map(|i| skk_candidate_list_get(list, i)).collect();
            let okuri_entry = skk_candidate_get_okuri(items[0]) != 0;
            let texts: Vec<String> = items
                .iter()
                .map(|&c| cstr_lossy(skk_candidate_get_text(c)))
                .collect();
            let okuri = if okuri_entry {
                self.okuri()
            } else {
                String::new()
            };
            let left = self.left_context();
            let right = self.right_context();
            let recent = self.recent();
            let near = self.near_context();
            let window = if self.learning.get() { self.engine.window_text(self.id) } else { String::new() };
            let midasi_full = cstr_lossy(skk_candidate_get_midasi(items[0]));
            let system = self.engine.lookup_dicts(&midasi_full, okuri_entry, false);
            let (chosen, latest) = self.engine.user_choices(&midasi_full, okuri_entry, &system);
            let study = if self.engine.config().study {
                self.engine.study_for(&self.commits.borrow(), &midasi_full)
            } else {
                Vec::new()
            };
            // The midasi is the reading, with the okuri's consonant at the
            // end for okuri-ari entries (かわk).
            let midasi = cstr_lossy(skk_candidate_get_midasi(items[0]));
            let stem = midasi.trim_end_matches(|c: char| c.is_ascii_alphabetic());
            let okuri = if okuri_entry && okuri.is_empty() {
                // While the list is being filled the preedit already reads
                // ▼きま, without the * marker: the okuri is what follows
                // the stem.
                let text = self.preedit().text;
                let text = text.trim_start_matches(['▼', '▽']);
                text.strip_prefix(stem)
                    .map(|o| o.chars().filter(|c| is_kana(*c)).collect())
                    .unwrap_or_default()
            } else {
                okuri
            };
            let reading = format!("{stem}{okuri}");
            let neural = self.engine.neural(&left, &reading, &okuri, &texts);
            let split = if okuri_entry { Vec::new() } else { self.engine.split_words(&left, stem, &texts) };
            let ctx = rank::Context {
                left: &left,
                okuri: &okuri,
                right: &right,
                reading: &reading,
                recent: &recent,
                near: &near,
                chosen: &chosen,
                latest: &latest,
                study: &study,
                system: &system,
                starts: self.engine.starts.as_ref(),
                heads: self.engine.heads.as_ref(),
                links: self.engine.links.as_ref(),
                neural: &neural,
                split: &split,
                window: &window,
            };
            let opts = self.engine.config().rank;
            let scores = rank::scores(
                &self.engine.lm.borrow(),
                self.engine.words.as_ref(),
                &texts,
                &ctx,
                &opts,
            );
            let mut order: Vec<usize> = (0..texts.len()).collect();
            if let Some(scores) = &scores {
                let w = self.engine.weights.get();
                order.sort_by(|&a, &b| scores[b].weighted(&w).total_cmp(&scores[a].weighted(&w)));
            }
            *self.last_scores.borrow_mut() = scores
                .map(|s| texts.iter().cloned().zip(s).collect())
                .unwrap_or_default();
            if self.engine.trace {
                let tail: String = left
                    .chars()
                    .rev()
                    .take(20)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                log(&format!(
                    "trace: left {tail:?} okuri {okuri:?} reading {reading:?} chosen {chosen:?} window {} chars",
                    window.chars().count()
                ));
                for (t, sc) in self.last_scores.borrow().iter() {
                    log(&format!(
                        "trace:   {t} evidence {:.2} link {:.2} frequency {:.2} cache {:.2} chosen {:.2} prior {:.2} = {:.2}",
                        sc.evidence, sc.link, sc.frequency, sc.cache, sc.chosen, sc.prior, sc.weighted(&self.engine.weights.get())
                    ));
                }
            }
            // As shown: the first is what DLL proposed.
            let reordered = order.iter().enumerate().any(|(i, &j)| i != j);
            if reordered {
                self.engine.detach_user_entry(&midasi_full, okuri_entry);
            }
            let entry = self.engine.user_entry(&midasi_full, okuri_entry);
            *self.last_list.borrow_mut() = Some((
                midasi_full,
                okuri_entry,
                order.iter().map(|&j| texts[j].clone()).collect(),
                entry,
            ));
            if reordered {
                // No annotation stays none: an empty one would be written
                // to the user dictionary as a bare `;`.
                let fields: Vec<(CString, Option<CString>, CString)> = order
                    .iter()
                    .map(|&j| {
                        let c = items[j];
                        let annotation = skk_candidate_get_annotation(c);
                        (
                            cstring(&cstr_lossy(skk_candidate_get_text(c))),
                            (!annotation.is_null()).then(|| cstring(&cstr_lossy(annotation))),
                            cstring(&cstr_lossy(skk_candidate_get_output(c))),
                        )
                    })
                    .collect();
                for (c, (text, annotation, output)) in items.iter().zip(&fields) {
                    skk_candidate_set_text(*c, text.as_ptr());
                    skk_candidate_set_annotation(
                        *c,
                        annotation.as_ref().map_or(ptr::null(), |a| a.as_ptr()),
                    );
                    skk_candidate_set_output(*c, output.as_ptr());
                }
            }
            for c in items {
                g_object_unref(c.cast());
            }
        }
    }
}

const KEY_BACKSPACE: u32 = 0xff08;

/// Keys that move the cursor without typing: arrows, Home, End, Page Up
/// and Down, and the Emacs-style Ctrl+A, E, B, F, P, N of terminals.
fn moves_cursor(keysym: u32, modifiers: u32) -> bool {
    matches!(keysym, 0xff50..=0xff57)
        || (modifiers & CONTROL_MASK != 0 && matches!(char::from_u32(keysym), Some('a' | 'e' | 'b' | 'f' | 'p' | 'n')))
}
/// Ctrl+H and nothing else held.
fn is_ctrl_h(keysym: u32, modifiers: u32) -> bool {
    keysym == u32::from('h') && modifiers & (RELEASE_MASK | CONTROL_MASK | ALT_MASK | SHIFT_MASK) == CONTROL_MASK
}
const KEY_RETURN: u32 = 0xff0d;
const SHIFT_MASK: u32 = 1;
const CONTROL_MASK: u32 = 1 << 2;
const ALT_MASK: u32 = 1 << 3;
const RELEASE_MASK: u32 = 1 << 30;
const KEY_DELETE: u32 = 0xffff;

fn is_kana(c: char) -> bool {
    matches!(c, '\u{3041}'..='\u{309F}' | '\u{30A0}'..='\u{30FF}' | '\u{FF66}'..='\u{FF9F}')
}

impl Drop for State {
    fn drop(&mut self) {
        self.settle_pending();
        unsafe {
            // G_SIGNAL_MATCH_DATA
            g_signal_handlers_disconnect_matched(
                self.list().cast(),
                1 << 4,
                0,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                (self as *const State).cast_mut().cast(),
            );
        }
    }
}

unsafe extern "C" fn on_populated(list: *mut SkkCandidateList, data: gpointer) {
    let state = &*(data as *const State);
    state.rerank(list);
}
