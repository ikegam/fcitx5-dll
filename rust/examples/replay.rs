//! Type a text through in order, as a user would, and count how often the
//! right word came first: SKK alone, SKK with skk-study, and DLL with and
//! without a skk-study-like part. Unlike `convert`, everything learns as it
//! goes, so what helps only once the user's own words repeat shows up.
//!
//! ```text
//! dll-evalgen -d system.dic -k jisyo.utf8 -n 20000 --every 1 --offsets TEXT > cases.tsv
//! cargo run --release --example replay -- MODEL_DIR TEXT cases.tsv [DICT]
//! ```
//!
//! MODEL_DIR holds base.ngram and words.bin (starts.bin and links.bin next
//! to it). Between conversions the text in TEXT is typed directly. At each
//! conversion the simulated user presses space until the word the text has
//! comes up and commits it; a word missing from the dictionary is typed
//! directly instead and not counted.
//!
//! `DLL_ARMS` picks arms by name (comma-separated; default all):
//! skk, skk+study, dll, dll+study, dll+study-all, and with
//! `--features zenz`, dll+zenz (DLL with study, and zenz scoring the
//! candidates too) and zenz (zenz alone orders the candidates): `DLL_ZENZ` names the model, `DLL_ZENZ_WEIGHT` its
//! weight, `DLL_ZENZ_THREADS` the threads).
//! `DLL_STUDY_WEIGHT` overrides the bonus of the study part, `DLL_RECENT`
//! the characters of history each window keeps, `DLL_CONTEXT` the
//! characters before the cursor the cache counts.
//! `DLL_COMPOUND_CACHE` and `DLL_LATEST_BONUS` override those rank
//! weights. `DLL_MISTAKE_PCT` makes the simulated DLL user plain-commit
//! the first candidate with that probability even when it is wrong, to
//! measure how much learning from plain commits can hurt.
//! `DLL_REPLAY_DIFF` prints, on stderr, each conversion where the arms
//! disagree on whether the word came first, with each arm's place for it.

use dll::engine::{Config, Engine, Paths, State};
use std::collections::{HashMap, VecDeque};
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// Characters before the cursor the simulated application reports.
const BEFORE_CHARS: usize = 5000;

struct Case {
    keys: String,
    expected: String,
    line: usize,
    at: usize,
}

fn load_cases(path: &Path) -> Vec<Case> {
    let f = std::io::BufReader::new(std::fs::File::open(path).expect("cases"));
    f.lines()
        .filter_map(|l| {
            let l = l.ok()?;
            let cols: Vec<&str> = l.split('\t').collect();
            let (line, at) = cols.get(3)?.split_once(':')?;
            Some(Case {
                keys: cols[1].to_string(),
                expected: cols[2].to_string(),
                line: line.parse().ok()?,
                at: at.parse().ok()?,
            })
        })
        .collect()
}

/// The lines of TEXT the cases point into, as characters.
fn load_lines(path: &Path, upto: usize) -> Vec<Vec<char>> {
    let f = std::io::BufReader::new(std::fs::File::open(path).expect("text"));
    f.lines()
        .take(upto + 1)
        .map(|l| l.map(|l| l.chars().collect()).unwrap_or_default())
        .collect()
}

/// What happens at one conversion, whoever ranks the candidates.
trait Arm {
    fn name(&self) -> &str;
    /// Text typed directly (no conversion).
    fn type_text(&mut self, text: &str);
    /// Convert `keys`; return where `expected` was in the list (None: not
    /// there), and commit it if it was. `pos` is where the conversion
    /// starts in the whole stream of text, in characters.
    fn convert(&mut self, keys: &str, expected: &str, pos: usize) -> Option<(usize, String)>;
}

/// SKK's own midasi, near enough: the keys with the okurigana cut to its
/// first letter (T u k u T t e → つくt).
fn midasi_of(keys: &str) -> String {
    let toks: Vec<&str> = keys.split(' ').filter(|t| *t != "SPC").collect();
    let mut out = String::new();
    for (i, t) in toks.iter().enumerate() {
        let upper = t.chars().next().is_some_and(|c| c.is_ascii_uppercase());
        if upper && i > 0 {
            out.push('*');
            out.push_str(&t.to_ascii_lowercase());
            break;
        }
        out.push_str(&t.to_ascii_lowercase());
    }
    out
}

/// Plain SKK: the system dictionary's order, with the user dictionary
/// putting the last word committed for a midasi first. With `study`,
/// skk-study's defaults on top: remember what was committed for a midasi
/// after the previous commit (within 30 characters), and look back over
/// the last 5 commits for one that has something.
struct Skk {
    name: String,
    lister: Box<State>,
    system: HashMap<String, Vec<String>>,
    user: HashMap<String, Vec<String>>,
    study: Option<HashMap<(String, String), HashMap<String, Vec<String>>>>,
    ring: VecDeque<((String, String), usize)>,
}

impl Skk {
    fn system_list(&mut self, keys: &str) -> Vec<String> {
        if let Some(l) = self.system.get(keys) {
            return l.clone();
        }
        // The plain engine has no models: it leaves the system order.
        self.lister.reset();
        self.lister.set_surrounding(Some((String::new(), String::new())));
        self.lister.process_keys(keys);
        let list: Vec<String> = self.lister.candidates().into_iter().map(|c| c.text).collect();
        self.lister.reset();
        self.system.insert(keys.to_string(), list.clone());
        list
    }
}

impl Arm for Skk {
    fn name(&self) -> &str {
        &self.name
    }

    fn type_text(&mut self, _text: &str) {}

    fn convert(&mut self, keys: &str, expected: &str, pos: usize) -> Option<(usize, String)> {
        let midasi = midasi_of(keys);
        let system = self.system_list(keys);
        let mut list: Vec<String> = self.user.get(&midasi).cloned().unwrap_or_default();
        list.retain(|w| system.contains(w));
        for w in &system {
            if !list.contains(w) {
                list.push(w.clone());
            }
        }
        if let Some(study) = &self.study {
            // skk-study-search: the first of the last commits that has
            // words for this midasi moves them to the front.
            if let Some(words) = self
                .ring
                .iter()
                .take(5)
                .find_map(|(k, _)| study.get(k).and_then(|m| m.get(&midasi)))
            {
                for w in words.iter().rev() {
                    if let Some(i) = list.iter().position(|x| x == w) {
                        let w = list.remove(i);
                        list.insert(0, w);
                    }
                }
            }
        }
        let i = list.iter().position(|w| w == expected)?;
        // The user dictionary: the committed word comes first next time.
        let u = self.user.entry(midasi.clone()).or_default();
        u.retain(|w| w != expected);
        u.insert(0, expected.to_string());
        let key = (midasi.clone(), expected.to_string());
        if let Some(study) = &mut self.study {
            // skk-study-update: with the commit just before, if it is near
            // and not the same word.
            if let Some((prev, at)) = self.ring.front() {
                if pos.saturating_sub(*at) < 30 && *prev != key {
                    let l = study.entry(prev.clone()).or_default().entry(midasi).or_default();
                    l.retain(|w| w != expected);
                    l.insert(0, expected.to_string());
                    l.truncate(5);
                }
            }
        }
        self.ring.push_front((key, pos));
        self.ring.truncate(5);
        Some((i, expected.to_string()))
    }
}

/// DLL as it runs in fcitx5, learning as it goes, in a fresh data dir.
struct Dll {
    name: String,
    _engine: Rc<Engine>,
    state: Box<State>,
    /// The text before the cursor (what the application would report: at
    /// least the last [`BEFORE_CHARS`] characters).
    before: String,
    dir: PathBuf,
    mistakes: u64,
}

impl Dll {
    fn new(name: &str, models: &Path, dict: &str, study: bool, study_first: bool) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "dll-replay-{}-{}",
            std::process::id(),
            name.replace('+', "-")
        ));
        std::fs::create_dir_all(&dir).unwrap();
        if let Ok(w) = std::env::var("DLL_WEIGHTS") {
            std::fs::copy(w, dir.join("weights.txt")).unwrap();
        }
        std::fs::write(
            dir.join("dictionary_list"),
            format!(
                "type=file,file={}/user.dict,mode=readwrite\ntype=file,file={dict},mode=readonly\n",
                dir.display()
            ),
        )
        .unwrap();
        let mut config = Config {
            study,
            study_first,
            ..Config::default()
        };
        for (k, f) in [
            ("DLL_DOMAIN_K", &mut config.rank.domain_hits),
            ("DLL_DOMAIN_FREQ", &mut config.rank.domain_frequency),
        ] {
            if let Some(v) = std::env::var(k).ok().and_then(|v| v.parse().ok()) {
                *f = v;
            }
        }
        if let Some(w) = std::env::var("DLL_STUDY_WEIGHT").ok().and_then(|v| v.parse().ok()) {
            config.rank.study_weight = w;
        }
        for (k, f) in [
            ("DLL_COMPOUND_CACHE", &mut config.rank.compound_cache),
            ("DLL_CACHE_WEIGHT", &mut config.rank.cache_weight),
            ("DLL_LATEST_BONUS", &mut config.rank.latest_bonus),
            ("DLL_DISCOUNT", &mut config.rank.frequency_discount),
            ("DLL_PRIOR", &mut config.rank.prior_weight),
        ] {
            if let Some(v) = std::env::var(k).ok().and_then(|v| v.parse().ok()) {
                *f = v;
            }
        }
        if let Some(n) = std::env::var("DLL_RECENT").ok().and_then(|v| v.parse().ok()) {
            config.recent_chars = n;
        }
        if let Some(n) = std::env::var("DLL_CONTEXT").ok().and_then(|v| v.parse().ok()) {
            config.context_chars = n;
        }
        if let Some(w) = std::env::var("DLL_ZENZ_WEIGHT").ok().and_then(|v| v.parse().ok()) {
            config.rank.neural_weight = w;
        }
        config.rank.neural_only = name == "zenz";
        let engine = Engine::new(
            Paths {
                fcitx_config_dir: dir.clone(),
                dictionary_list: Some(dir.join("dictionary_list")),
                base_models: vec![models.join("base.ngram")],
                user_model: dir.join("user.ngram"),
                word_models: vec![models.join("words.bin")],
            },
            config,
        );
        #[cfg(feature = "zenz")]
        if name.ends_with("zenz") {
            let path = std::env::var("DLL_ZENZ").expect("DLL_ZENZ: the zenz model (GGUF)");
            let threads = std::env::var("DLL_ZENZ_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
            engine.load_zenz(Path::new(&path), threads).unwrap();
        }
        let state = State::new(engine.clone());
        Self {
            name: name.to_string(),
            _engine: engine,
            state,
            before: String::new(),
            dir,
            mistakes: 0,
        }
    }

    fn push_before(&mut self, text: &str) {
        self.before.push_str(text);
        let n = self.before.chars().count();
        if n > 2 * BEFORE_CHARS {
            let (i, _) = self.before.char_indices().nth(n - BEFORE_CHARS).unwrap();
            self.before.drain(..i);
        }
    }
}

impl Drop for Dll {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

impl Arm for Dll {
    fn name(&self) -> &str {
        &self.name
    }

    fn type_text(&mut self, text: &str) {
        self.state.remember(text);
        self.push_before(text);
    }

    fn convert(&mut self, keys: &str, expected: &str, _pos: usize) -> Option<(usize, String)> {
        self.state
            .set_surrounding(Some((self.before.clone(), String::new())));
        self.state.process_keys(keys);
        let texts: Vec<String> = self.state.candidates().into_iter().map(|c| c.text).collect();
        let Some(i) = texts.iter().position(|t| t == expected) else {
            self.state.reset();
            return None;
        };
        // DLL_MISTAKE_PCT: with this probability (deterministic), the user
        // plain-commits the first candidate even when it is wrong.
        if i > 0 {
            if let Some(pct) = std::env::var("DLL_MISTAKE_PCT").ok().and_then(|v| v.parse::<u64>().ok()) {
                self.mistakes += 1;
                if (self.mistakes.wrapping_mul(2654435761) >> 16) % 100 < pct {
                    self.state.process_keys("C-j");
                    let out = self.state.take_output().unwrap_or_default();
                    self.push_before(&out);
                    return Some((i, out));
                }
            }
        }
        // Space down to it, as a user would: one at a time over the first
        // few, then a page at a time, then the key of its place in the page.
        let page_start = self.state.page_start() as usize;
        for _ in 0..i.min(page_start) {
            self.state.process_keys("SPC");
        }
        if i < page_start {
            self.state.process_keys("C-j");
        } else {
            while (self.state.cursor_pos() as usize) + (self.state.page_size() as usize) <= i {
                self.state.page_down();
            }
            let in_page = i - self.state.cursor_pos() as usize;
            self.state.select_in_page(in_page as u32);
        }
        let out = self.state.take_output().unwrap_or_default();
        self.push_before(&out);
        Some((i, out))
    }
}

#[derive(Default, Clone)]
struct Tally {
    n: usize,
    first: usize,
    presses: usize,
    missing: usize,
    wrong: usize,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: replay MODEL_DIR TEXT cases.tsv [DICT]");
        std::process::exit(2);
    }
    let models = PathBuf::from(&args[1]);
    let cases = load_cases(Path::new(&args[3]));
    let dict = args
        .get(4)
        .cloned()
        .unwrap_or_else(|| "/usr/share/skk/SKK-JISYO.L".into());
    let lines = load_lines(Path::new(&args[2]), cases.iter().map(|c| c.line).max().unwrap_or(0));
    let wanted: Option<Vec<String>> = std::env::var("DLL_ARMS")
        .ok()
        .map(|v| v.split(',').map(str::to_string).collect());
    let want = |n: &str| wanted.as_ref().map_or(true, |w| w.iter().any(|x| x == n));

    let lister = || {
        let dir = std::env::temp_dir().join(format!("dll-replay-{}-plain", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        if let Ok(w) = std::env::var("DLL_WEIGHTS") {
            std::fs::copy(w, dir.join("weights.txt")).unwrap();
        }
        std::fs::write(
            dir.join("dictionary_list"),
            format!("type=file,file={dict},mode=readonly\n"),
        )
        .unwrap();
        let engine = Engine::new(
            Paths {
                fcitx_config_dir: dir.clone(),
                dictionary_list: Some(dir.join("dictionary_list")),
                base_models: vec![],
                user_model: dir.join("none.ngram"),
                word_models: vec![],
            },
            Config {
                learn: false,
                ..Config::default()
            },
        );
        State::new(engine)
    };
    let mut arms: Vec<Box<dyn Arm>> = Vec::new();
    for (name, study) in [("skk", false), ("skk+study", true)] {
        if want(name) {
            arms.push(Box::new(Skk {
                name: name.into(),
                lister: lister(),
                system: HashMap::new(),
                user: HashMap::new(),
                study: study.then(HashMap::new),
                ring: VecDeque::new(),
            }));
        }
    }
    for (name, study, first) in [
        ("dll", false, false),
        ("dll+study", true, false),
        ("dll+study-all", true, true),
        #[cfg(feature = "zenz")]
        ("dll+zenz", true, false),
        #[cfg(feature = "zenz")]
        ("zenz", false, false),
    ] {
        if want(name) {
            arms.push(Box::new(Dll::new(name, &models, &dict, study, first)));
        }
    }

    let mut tallies = vec![Tally::default(); arms.len()];
    // Where typing has got to: line, character in it, and characters in
    // the whole stream so far.
    let (mut line, mut col, mut pos) = (usize::MAX, 0usize, 0usize);
    let report = |done: usize, arms: &[Box<dyn Arm>], tallies: &[Tally]| {
        println!("after {done} conversions:");
        for (a, t) in arms.iter().zip(tallies) {
            println!(
                "  {:14} first {:5}/{:5} ({:.2}%)  extra presses {:5}  missing {} wrong {}",
                a.name(),
                t.first,
                t.n,
                100.0 * t.first as f64 / t.n.max(1) as f64,
                t.presses,
                t.missing,
                t.wrong
            );
        }
    };
    for (k, case) in cases.iter().enumerate() {
        let Some(text) = lines.get(case.line) else { continue };
        // The text between the last conversion and this one is typed as is.
        let mut gap = String::new();
        if case.line != line {
            if line != usize::MAX {
                gap.push('\n');
            }
            line = case.line;
            col = 0;
        }
        if case.at > col {
            gap.extend(&text[col..case.at.min(text.len())]);
            col = case.at;
        }
        if !gap.is_empty() {
            pos += gap.chars().count();
            for a in arms.iter_mut() {
                a.type_text(&gap);
            }
        }
        // How the text goes on after the word: what was committed.
        let mut advance = 0;
        let mut places = Vec::new();
        for (a, t) in arms.iter_mut().zip(tallies.iter_mut()) {
            let got = a.convert(&case.keys, &case.expected, pos);
            places.push(got.as_ref().map(|g| g.0));
            match got {
                None => t.missing += 1,
                Some((i, out)) => {
                    t.n += 1;
                    t.first += usize::from(i == 0);
                    t.presses += i;
                    if !out.starts_with(&case.expected) {
                        t.wrong += 1;
                    }
                    let n = out.chars().count();
                    let matches = text.get(case.at..case.at + n).is_some_and(|s| s.iter().copied().eq(out.chars()));
                    if matches {
                        advance = advance.max(n);
                    }
                }
            }
        }
        // DLL_REPLAY_DIFF: show the conversions where the arms disagree on
        // whether the word came first.
        if std::env::var_os("DLL_REPLAY_DIFF").is_some()
            && places.iter().any(|p| *p == Some(0))
            && places.iter().any(|p| p.is_some_and(|i| i > 0))
        {
            let left: String = text[case.at.saturating_sub(20)..case.at.min(text.len())].iter().collect();
            let p: Vec<String> = places.iter().map(|p| p.map_or("-".into(), |i| i.to_string())).collect();
            eprintln!("diff {k}\t{left}\t{}\t{}\t{}", case.keys, case.expected, p.join(" "));
        }
        // The commit is the text from here on: move past it. (A word no
        // arm could convert stays, and is typed with the next gap.)
        if advance > 0 {
            col = case.at + advance;
            pos += advance;
        }
        if (k + 1) % 5000 == 0 {
            report(k + 1, &arms, &tallies);
        }
    }
    report(cases.len(), &arms, &tallies);
}
