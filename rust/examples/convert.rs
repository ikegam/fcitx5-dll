//! Try conversions against a base model and SKK-JISYO.L, without fcitx5.
//!
//! ```text
//! cargo run --release --example convert -- MODEL [DICT] < cases.tsv
//! ```
//!
//! Each input line is `left context<TAB>libskk keys[<TAB>expected]`, for
//! example `研究の\tK i k a n SPC\t機関`. Prints the candidates in DLL's
//! order, and the dictionary's own order for comparison; with expected
//! answers, also how many each got first. No learning happens.
//!
//! `DLL_DISCOUNT`, `DLL_PRIOR`, `DLL_EVIDENCE_FLOOR`, `DLL_COMPOUND_CACHE`,
//! `DLL_LATEST_BONUS`, `DLL_STUDY_WEIGHT`, `DLL_CACHE_WEIGHT`, `DLL_MAX_LEFT`
//! and `DLL_MAX_RIGHT` override the ranking parameters; `DLL_NO_PLAIN`
//! skips the dictionary-order engine (faster when only DLL is measured);
//! `DLL_USER` loads a learned model (read only), `DLL_USER_DICT` a copy of
//! an SKK user dictionary, `DLL_WORDS` a word table,
//! and `DLL_EXPLAIN` prints each candidate's score by part. A left context written
//! `before|after` also sets the text after the cursor. A model path of `-` means
//! no base model. `\n` in the context stands for a line break.

use dll::engine::{Config, Engine, Paths, State};
use std::io::BufRead;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = PathBuf::from(args.get(1).expect("usage: convert MODEL [DICT]"));
    let dict = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| "/usr/share/skk/SKK-JISYO.L".into());
    let dir = std::env::temp_dir().join(format!("dll-convert-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // DLL_USER_DICT: a user dictionary, read from a copy so the original
    // is never written.
    let mut list = String::new();
    if let Some(user) = std::env::var_os("DLL_USER_DICT") {
        std::fs::copy(user, dir.join("user.dict")).unwrap();
        list += &format!(
            "type=file,file={}/user.dict,mode=readwrite\n",
            dir.display()
        );
    }
    if let Ok(w) = std::env::var("DLL_WEIGHTS") {
        std::fs::copy(w, dir.join("weights.txt")).unwrap();
    }
    if let Ok(c) = std::env::var("DLL_CHOICES") {
        std::fs::copy(c, dir.join("choices.txt")).unwrap();
    }
    list += &format!("type=file,file={dict},mode=readonly\n");
    std::fs::write(dir.join("dictionary_list"), list).unwrap();
    let words: Vec<PathBuf> = std::env::var_os("DLL_WORDS")
        .map(PathBuf::from)
        .into_iter()
        .collect();
    let paths = |base: Vec<PathBuf>, words: Vec<PathBuf>| Paths {
        word_models: words,
        fcitx_config_dir: dir.clone(),
        dictionary_list: Some(dir.join("dictionary_list")),
        base_models: base,
        user_model: std::env::var_os("DLL_USER")
            .map_or_else(|| dir.join("none.ngram"), PathBuf::from),
    };
    let mut config = Config {
        learn: false,
        ..Config::default()
    };
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok());
    if let Some(v) = env("DLL_DISCOUNT") {
        config.rank.frequency_discount = v;
    }
    if let Some(v) = env("DLL_PRIOR") {
        config.rank.prior_weight = v;
    }
    if let Some(v) = env("DLL_DOMAIN_K") {
        config.rank.domain_hits = v;
    }
    if let Some(v) = env("DLL_DOMAIN_FREQ") {
        config.rank.domain_frequency = v;
    }
    if let Some(v) = env("DLL_EVIDENCE_FLOOR") {
        config.rank.evidence_floor = Some(v);
    }
    for (k, f) in [
        ("DLL_COMPOUND_CACHE", &mut config.rank.compound_cache),
        ("DLL_LATEST_BONUS", &mut config.rank.latest_bonus),
        ("DLL_STUDY_WEIGHT", &mut config.rank.study_weight),
        ("DLL_CACHE_WEIGHT", &mut config.rank.cache_weight),
    ] {
        if let Some(v) = env(k) {
            *f = v;
        }
    }
    if let Some(v) = env("DLL_MAX_RIGHT") {
        config.rank.max_right = v as usize;
    }
    if let Some(v) = env("DLL_MAX_LEFT") {
        config.rank.max_left = v as usize;
    }
    let dll = Engine::new(paths(vec![model], words), config.clone());
    let plain = Engine::new(paths(vec![], vec![]), config);
    let (mut cases, mut dll_ok, mut dict_ok) = (0, 0, 0);
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut cols = line.split('\t');
        let (Some(left), Some(keys)) = (cols.next(), cols.next()) else {
            continue;
        };
        let expected = cols.next();
        let show = |engine: &std::rc::Rc<Engine>| -> Vec<String> {
            let state = State::new(engine.clone());
            // `before|after` gives text after the cursor too.
            let (before, after) = left.split_once('|').unwrap_or((left, ""));
            state.set_surrounding(Some((before.replace("\\n", "\n"), after.to_string())));
            state.process_keys(keys);
            if std::env::var_os("DLL_EXPLAIN").is_some() && std::rc::Rc::ptr_eq(engine, &dll) {
                for (t, sc) in state.last_scores() {
                    eprintln!(
                        "    {t}: evidence {:.2} link {:.2} frequency {:.2} cache {:.2} chosen {:.2} study {:.2} prior {:.2} = {:.2}",
                        sc.evidence,
                        sc.link,
                        sc.frequency,
                        sc.cache,
                        sc.chosen,
                        sc.study,
                        sc.prior,
                        sc.weighted(&engine.weights())
                    );
                }
            }
            state
                .candidates()
                .into_iter()
                .take(5)
                .map(|c| c.text)
                .collect()
        };
        let a = show(&dll);
        let b = if std::env::var_os("DLL_NO_PLAIN").is_some() {
            Vec::new()
        } else {
            show(&plain)
        };
        let mark = |v: &[String]| match expected {
            Some(e) if v.first().map(String::as_str) == Some(e) => "o",
            Some(_) => "x",
            None => " ",
        };
        if let Some(e) = expected {
            cases += 1;
            dll_ok += usize::from(a.first().map(String::as_str) == Some(e));
            dict_ok += usize::from(b.first().map(String::as_str) == Some(e));
        }
        println!(
            "{left} + {keys}\n  {} DLL : {}\n  {} 辞書: {}",
            mark(&a),
            a.join(" "),
            mark(&b),
            b.join(" ")
        );
    }
    if cases > 0 {
        println!("first candidate right: DLL {dll_ok}/{cases}, dictionary {dict_ok}/{cases}");
    }
    std::fs::remove_dir_all(dir).ok();
}
