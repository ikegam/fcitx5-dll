//! End-to-end tests against the real libskk.

use dll::engine::{Config, Engine, Paths, State};
use dll::ngram::NgramCounts;
use dll::words::WordCosts;
use std::path::PathBuf;
use std::rc::Rc;

const DICT: &str = ";; -*- coding: utf-8 -*-\n\
;; okuri-ari entries.\n\
きm /来/決/\n\
かわk /乾/渇/\n\
;; okuri-nasi entries.\n\
かわ /川/皮/革/河/\n\
きかん /期間/機関/器官/\n\
けんきゅう /研究/\n";

const CORPUS: &str = "喉が渇く。喉が渇いた。洗濯物が乾く。髪が乾いた。\
りんごの皮をむく。川が流れる。研究機関の発表。";

struct Fixture {
    dir: PathBuf,
    engine: Rc<Engine>,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

fn fixture(name: &str, corpus: &str) -> Fixture {
    fixture_with_words(name, corpus, &[])
}

/// With a Mozc-style word table (`reading\tl\tr\tcost\tsurface` lines).
fn fixture_with_words(name: &str, corpus: &str, mozc: &[&str]) -> Fixture {
    let dir = std::env::temp_dir().join(format!("dll-test-{}-{name}", std::process::id()));
    std::fs::create_dir_all(dir.join("dll")).unwrap();
    std::fs::write(dir.join("dict"), DICT).unwrap();
    std::fs::write(
        dir.join("dictionary_list"),
        format!(
            "type=file,file={0}/user.dict,mode=readwrite,encoding=UTF-8\n\
             type=file,file={0}/dict,mode=readonly,encoding=UTF-8\n",
            dir.display()
        ),
    )
    .unwrap();
    let mut base = NgramCounts::new(3);
    base.add_text("", corpus);
    base.save_compact(&dir.join("dll/base.ngram")).unwrap();
    // A corpus of a few sentences gives far weaker context evidence than
    // a real table: count it in full, not at the default half.
    std::fs::write(dir.join("dll/weights.txt"), "evidence 1\n").unwrap();
    let paths = Paths {
        fcitx_config_dir: dir.clone(),
        dictionary_list: Some(dir.join("dictionary_list")),
        base_models: vec![dir.join("dll/base.ngram")],
        user_model: dir.join("dll/user.ngram"),
        word_models: if mozc.is_empty() {
            vec![]
        } else {
            let path = dir.join("dll/words.bin");
            WordCosts::from_mozc_lines(mozc.iter().copied())
                .save(&path)
                .unwrap();
            vec![path]
        },
    };
    let engine = Engine::new(paths, Config::default());
    Fixture { dir, engine }
}

fn convert(state: &State, before: &str, keys: &str) -> String {
    state.set_surrounding(Some((before.to_string(), String::new())));
    state.process_keys(keys);
    state.process_keys("RET");
    state.take_output().unwrap_or_default()
}

#[test]
fn okurigana_conversion_follows_context() {
    let f = fixture("okuri", CORPUS);
    let state = State::new(f.engine.clone());
    // Context alone: the last pick must not come back through the cache or
    // the user dictionary (the tiny corpus cannot outweigh them).
    state.set_learning(false);
    assert_eq!(convert(&state, "喉が", "K a w a K u"), "渇く");
    assert_eq!(convert(&state, "洗濯物が", "K a w a K u"), "乾く");
}

#[test]
fn okuri_ari_word_frequency_uses_the_okurigana() {
    // きm with ま typed: 決まる/決まり are common words, 来 only as the
    // stem of 来る (き). The okurigana must reach the word table even though
    // the preedit already reads ▼きま when the list is filled.
    let f = fixture_with_words(
        "kima",
        CORPUS,
        &[
            "き\t1\t1\t19\t来",
            "きまり\t1\t1\t3008\t決まり",
            "きまる\t1\t1\t3049\t決まる",
        ],
    );
    let state = State::new(f.engine.clone());
    assert_eq!(convert(&state, "IMEはDLLで", "K i M a"), "決ま");
}

#[test]
fn okuri_nasi_conversion_follows_context() {
    let f = fixture("nasi", CORPUS);
    let state = State::new(f.engine.clone());
    assert_eq!(convert(&state, "りんごの", "K a w a SPC"), "皮");
    // Unseen left context; "をむく" after the cursor favours 皮.
    state.set_surrounding(Some(("あの".into(), "をむく".into())));
    state.process_keys("K a w a SPC RET");
    assert_eq!(state.take_output().as_deref(), Some("皮"));
    assert_eq!(convert(&state, "研究", "K i k a n SPC"), "機関");
}

#[test]
fn no_context_keeps_dictionary_order() {
    let f = fixture("noctx", CORPUS);
    let state = State::new(f.engine.clone());
    state.process_keys("K a w a K u RET");
    assert_eq!(state.take_output().as_deref(), Some("乾く"));
}

#[test]
fn history_is_used_without_surrounding_text() {
    let f = fixture("history", CORPUS);
    let state = State::new(f.engine.clone());
    state.set_surrounding(None);
    state.process_keys("K e n k y u u SPC RET");
    assert_eq!(state.take_output().as_deref(), Some("研究"));
    state.process_keys("K i k a n SPC RET");
    assert_eq!(state.take_output().as_deref(), Some("機関"));
    // Focus moves: 研究 is no longer the immediate context, but 機関 was
    // just typed, so the cache keeps it first.
    state.clear_context();
    state.process_keys("K i k a n SPC RET");
    assert_eq!(state.take_output().as_deref(), Some("機関"));
}

#[test]
fn empty_surrounding_text_falls_back_to_history() {
    // Terminals report surrounding text, but always empty.
    let f = fixture("empty-surrounding", CORPUS);
    let state = State::new(f.engine.clone());
    state.set_surrounding(Some((String::new(), String::new())));
    state.process_keys("K e n k y u u SPC RET");
    assert_eq!(state.take_output().as_deref(), Some("研究"));
    state.set_surrounding(Some((String::new(), String::new())));
    state.process_keys("K i k a n SPC RET");
    assert_eq!(state.take_output().as_deref(), Some("機関"));
}

#[test]
fn moving_the_cursor_drops_the_history_context() {
    // After the cursor goes back, the end of the history is not what is
    // before it.
    let f = fixture("cursor-moved", CORPUS);
    let state = State::new(f.engine.clone());
    state.set_surrounding(Some((String::new(), String::new())));
    state.process_keys("K e n k y u u SPC RET");
    assert_eq!(state.take_output().as_deref(), Some("研究"));
    state.process_key(0xff51, 0); // Left
    state.set_surrounding(Some((String::new(), String::new())));
    state.process_keys("K i k a n SPC");
    let scores = state.last_scores();
    assert!(!scores.is_empty());
    assert!(
        scores.iter().all(|(_, s)| s.evidence == 0.0),
        "研究 is no longer the context: {scores:?}"
    );
}

/// Later in the same window, in a place whose surrounding text says
/// nothing: only the cache can tell.
fn later(state: &State) -> String {
    state.set_surrounding(Some((" ".into(), String::new())));
    state.process_keys("C-j"); // back to hiragana
    // Looking must not add to the history itself.
    state.set_learning(false);
    state.process_keys("K i k a n SPC RET");
    let out = state.take_output().unwrap_or_default();
    state.set_learning(true);
    out
}

#[test]
fn recent_words_come_first_later_in_the_same_window() {
    let f = fixture("cache", CORPUS);
    let state = State::new(f.engine.clone());
    assert_ne!(later(&state), "器官");
    assert_eq!(pick(&state, "呼吸", "K i k a n SPC", "器官"), "器官");
    assert_eq!(later(&state), "器官");
}

#[test]
fn recent_words_follow_the_cursor() {
    // Beside the history, the cache counts the text before the cursor, as
    // the application reports it: a word there counts though it was never
    // typed here.
    let f = fixture("cache-cursor", CORPUS);
    let state = State::new(f.engine.clone());
    let at = |state: &State, before: &str| {
        state.set_surrounding(Some((before.to_string(), String::new())));
        state.set_learning(false);
        state.process_keys("K i k a n SPC RET");
        state.set_learning(true);
        state.take_output().unwrap_or_default()
    };
    let pad = " ".repeat(20);
    assert_eq!(at(&state, &format!("呼吸器官の話。\n{pad}")), "器官");
    // Counted no further back than set.
    f.engine.set_config(Config {
        context_chars: 10,
        ..f.engine.config()
    });
    let fresh = State::new(f.engine.clone());
    assert_ne!(at(&fresh, &format!("呼吸器官の話。\n{pad}")), "器官");
}

#[test]
fn the_history_keeps_as_many_characters_as_set() {
    let f = fixture("history-length", CORPUS);
    f.engine.set_config(Config {
        recent_chars: 10,
        ..f.engine.config()
    });
    let state = State::new(f.engine.clone());
    state.remember("あいうえおかきくけこさしすせそ");
    assert_eq!(state.recent(), "かきくけこさしすせそ");
    f.engine.set_config(Config {
        recent_chars: 0,
        ..f.engine.config()
    });
    state.remember("た");
    assert_eq!(state.recent(), "");
}

#[test]
fn recent_words_stay_in_their_window() {
    // Another application (another input context) has its own history.
    // (What the user picked over DLL's proposal counts everywhere; typed
    // text only where it was typed.)
    let f = fixture("cache-apart", CORPUS);
    let state = State::new(f.engine.clone());
    state.process_keys("l");
    for c in "器官".chars() {
        state.process_key(0x100_0000 + c as u32, 0);
    }
    assert_eq!(later(&state), "器官");
    let other = State::new(f.engine.clone());
    assert_eq!(other.recent(), "");
    assert_ne!(later(&other), "器官");
}

#[test]
fn the_context_waits_while_focus_is_elsewhere() {
    // A terminal reports no surrounding text: after focus comes back, what
    // was typed there before is still the context.
    let f = fixture("cache-focus", CORPUS);
    let state = State::new(f.engine.clone());
    state.set_surrounding(Some((String::new(), String::new())));
    state.process_keys("K e n k y u u SPC RET");
    assert_eq!(state.take_output().as_deref(), Some("研究"));
    state.clear_context();
    state.set_surrounding(Some((String::new(), String::new())));
    state.process_keys("K i k a n SPC");
    let scores = state.last_scores();
    assert!(
        scores.iter().any(|(_, s)| s.evidence != 0.0),
        "研究 is still the context: {scores:?}"
    );
}

#[test]
fn erased_words_do_not_count_as_recent() {
    let f = fixture("cache-erase", CORPUS);
    let state = State::new(f.engine.clone());
    assert_eq!(pick(&state, "呼吸", "K i k a n SPC", "器官"), "器官");
    state.process_key(0xff08, 0);
    state.process_key(0xff08, 0);
    assert_ne!(later(&state), "器官");
}

#[test]
fn private_fields_are_not_remembered() {
    let f = fixture("cache-private", CORPUS);
    let state = State::new(f.engine.clone());
    state.set_learning(false);
    assert_eq!(pick(&state, "呼吸", "K i k a n SPC", "器官"), "器官");
    for c in "器官".chars() {
        state.process_key(0x100_0000 + c as u32, 0);
    }
    assert_eq!(state.recent(), "");
}

#[test]
fn direct_input_counts_as_recent() {
    let f = fixture("cache-direct", CORPUS);
    let state = State::new(f.engine.clone());
    // Unicode keysyms that libskk lets through, as from direct input.
    state.process_keys("l");
    for c in "器官".chars() {
        state.process_key(0x100_0000 + c as u32, 0);
    }
    assert!(state.recent().ends_with("器官"), "{:?}", state.recent());
    assert_eq!(later(&state), "器官");
}

#[test]
fn candidate_window_shows_reordered_list() {
    let f = fixture("window", CORPUS);
    let state = State::new(f.engine.clone());
    state.set_surrounding(Some(("研究".into(), String::new())));
    state.process_keys("K i k a n SPC");
    assert!(
        state.preedit().text.contains("機関"),
        "{:?}",
        state.preedit()
    );
    let texts: Vec<_> = state.candidates().into_iter().map(|c| c.text).collect();
    assert_eq!(texts[0], "機関");
    assert_eq!(texts.len(), 3);
}

/// Converts `keys` after `before`, pressing SPC until `want` is shown.
fn pick(state: &State, before: &str, keys: &str, want: &str) -> String {
    state.set_surrounding(Some((before.to_string(), String::new())));
    state.process_keys(keys);
    for _ in 0..8 {
        if state.preedit().text.contains(want) {
            break;
        }
        state.process_keys("SPC");
    }
    state.process_keys("RET");
    state.take_output().unwrap_or_default()
}

#[test]
fn learning_changes_ranking_and_persists() {
    // With a base model in the background, one learned phrase stands out.
    let f = fixture("learn", CORPUS);
    let state = State::new(f.engine.clone());
    // 合成革 (synthetic leather): nothing in the corpus links 合成 to any
    // かわ, so the dictionary order holds until the user picks 革 once.
    // (Committing learns too, so look without learning first.)
    state.set_learning(false);
    assert_eq!(convert(&state, "合成", "K a w a SPC"), "川");
    state.set_learning(true);
    assert_eq!(pick(&state, "合成", "K a w a SPC", "革"), "革");
    // Learned once it is still there at the next conversion.
    assert_eq!(convert(&state, "合成革と合成", "K a w a SPC"), "革");
    f.engine.save();
    assert!(f.dir.join("dll/user.ngram").exists());
}

#[test]
fn learning_off_does_not_learn() {
    let f = fixture("nolearn", "");
    let state = State::new(f.engine.clone());
    state.set_learning(false);
    state.set_surrounding(Some(("その".into(), String::new())));
    state.process_keys("K a w a SPC SPC SPC RET");
    assert_eq!(state.take_output().as_deref(), Some("革"));
    assert_eq!(f.engine.model_stats().1, 0);
}

#[test]
fn erased_commit_is_not_learned() {
    // A wrong conversion the user deletes right away must not be learned.
    let f = fixture("erase", CORPUS);
    let state = State::new(f.engine.clone());
    assert_eq!(pick(&state, "合成", "K a w a SPC", "革"), "革");
    for _ in 0.."革".chars().count() {
        assert!(!state.process_key(0xff08, 0), "BackSpace goes to the app");
    }
    state.set_surrounding(Some(("合成".into(), String::new())));
    assert_eq!(convert(&state, "合成", "K a w a SPC"), "川");
    assert_eq!(f.engine.model_stats().1, 0);
}

#[test]
fn ctrl_h_erases_a_pick_like_backspace() {
    // Ctrl+H is BackSpace in terminals: the pick is taken back.
    let f = fixture("ctrlh", CORPUS);
    let state = State::new(f.engine.clone());
    assert_eq!(pick(&state, "合成", "K a w a SPC", "革"), "革");
    assert_eq!(f.engine.choices_for("かわ"), vec!["革".to_string()]);
    for _ in 0.."革".chars().count() {
        assert!(!state.process_key(u32::from('h'), 1 << 2), "Ctrl+H goes to the app");
    }
    assert!(f.engine.choices_for("かわ").is_empty());
    state.set_surrounding(Some(("合成".into(), String::new())));
    assert_eq!(convert(&state, "合成", "K a w a SPC"), "川");
    assert_eq!(f.engine.model_stats().1, 0);
}

#[test]
fn commit_gone_from_surrounding_text_is_not_learned() {
    // Erased some other way (selection, cut): the application no longer
    // shows it before the cursor.
    let f = fixture("gone", CORPUS);
    let state = State::new(f.engine.clone());
    assert_eq!(pick(&state, "合成", "K a w a SPC", "革"), "革");
    state.set_surrounding(Some(("合成".into(), String::new())));
    state.process_keys("K a w a SPC");
    state.reset();
    assert_eq!(f.engine.model_stats().1, 0);
    // libskk had already ordered that list; the next one no longer has 革
    // first from the user dictionary.
    assert_eq!(convert(&state, "合成", "K a w a SPC"), "川");
}

#[test]
fn the_users_own_pick_is_not_outvoted_by_general_frequency() {
    // 期間 is everywhere in the corpus, 器官 nowhere; the user picks 器官
    // over DLL's proposal once, and DLL keeps that across restarts.
    let corpus = "期間。期間中。この期間。期間限定。期間の延長。";
    let f = fixture("chosen", corpus);
    let state = State::new(f.engine.clone());
    assert_eq!(convert(&state, "その", "K i k a n SPC"), "期間");
    assert!(
        f.engine.choices_for("きかん").is_empty(),
        "taking the proposal is no choice"
    );
    assert_eq!(pick(&state, "", "K i k a n SPC", "器官"), "器官");
    assert_eq!(f.engine.choices_for("きかん"), vec!["器官".to_string()]);
    // Two conversions, the first proposal right once, and the pick was
    // the third candidate: two extra presses.
    assert_eq!(f.engine.record(), [2, 1, 2]);
    f.engine.save();
    let again = Engine::new(
        Paths {
            fcitx_config_dir: f.dir.clone(),
            dictionary_list: Some(f.dir.join("dictionary_list")),
            base_models: vec![f.dir.join("dll/base.ngram")],
            user_model: f.dir.join("dll/none.ngram"),
            word_models: vec![],
        },
        Config::default(),
    );
    assert_eq!(again.choices_for("きかん"), vec!["器官".to_string()]);
    assert_eq!(again.record(), [2, 1, 2], "the record is kept");
    assert_eq!(again.weights(), f.engine.weights());
    let state = State::new(again.clone());
    state.set_learning(false);
    assert_eq!(convert(&state, "", "K i k a n SPC"), "器官");
}

#[test]
fn registered_words_count_as_chosen() {
    // A word only the user dictionary has was registered by the user.
    let f = fixture("registered", "期間。期間中。この期間。");
    std::fs::write(
        f.dir.join("user.dict"),
        ";; okuri-ari entries.\n;; okuri-nasi entries.\nきかん /季刊誌/\n",
    )
    .unwrap();
    let engine = Engine::new(
        Paths {
            fcitx_config_dir: f.dir.clone(),
            dictionary_list: Some(f.dir.join("dictionary_list")),
            base_models: vec![f.dir.join("dll/base.ngram")],
            user_model: f.dir.join("dll/none.ngram"),
            word_models: vec![],
        },
        Config::default(),
    );
    let state = State::new(engine.clone());
    state.set_learning(false);
    assert_eq!(convert(&state, "", "K i k a n SPC"), "季刊誌");
}

#[test]
fn erased_pick_leaves_the_user_dictionary() {
    let f = fixture("unpick", CORPUS);
    let state = State::new(f.engine.clone());
    assert_eq!(pick(&state, "合成", "K a w a SPC", "革"), "革");
    state.process_key(0xff08, 0);
    let other = State::new(f.engine.clone());
    other.set_learning(false);
    assert_eq!(convert(&other, "合成", "K a w a SPC"), "川");
}

#[test]
fn taking_the_first_proposal_is_not_learned() {
    // DLL proposed 川; taking it says little and must not reinforce it.
    let f = fixture("proposal", CORPUS);
    let state = State::new(f.engine.clone());
    assert_eq!(convert(&state, "合成", "K a w a SPC"), "川");
    assert_eq!(convert(&state, "合成川と", "K a w a SPC"), "川");
    assert_eq!(f.engine.model_stats().1, 0);
}

#[test]
fn saves_are_batched() {
    // fcitx5 asks to save often; within the interval nothing is written,
    // and what did not change is never written.
    let f = fixture("batched", "期間。期間中。この期間。期間限定。期間の延長。");
    let state = State::new(f.engine.clone());
    let choices = f.dir.join("dll/choices.txt");
    let weights = f.dir.join("dll/weights.txt");
    // The fixture's own, already read.
    std::fs::remove_file(&weights).unwrap();
    f.engine.save();
    assert!(!weights.exists(), "nothing learned, nothing written");
    assert_eq!(pick(&state, "", "K i k a n SPC", "器官"), "器官");
    f.engine.save_soon();
    assert!(!choices.exists(), "a save right after the last one waits");
    f.engine.save();
    assert!(choices.exists() && weights.exists());
}

/// An engine over the fixture's files, with `user_dict` as the user
/// dictionary.
fn with_user_dict(f: &Fixture, okuri_ari: &str, okuri_nasi: &str) -> Rc<Engine> {
    std::fs::write(
        f.dir.join("user.dict"),
        format!(";; okuri-ari entries.\n{okuri_ari};; okuri-nasi entries.\n{okuri_nasi}"),
    )
    .unwrap();
    Engine::new(
        Paths {
            fcitx_config_dir: f.dir.clone(),
            dictionary_list: Some(f.dir.join("dictionary_list")),
            base_models: vec![f.dir.join("dll/base.ngram")],
            user_model: f.dir.join("dll/none.ngram"),
            word_models: vec![],
        },
        Config::default(),
    )
}

#[test]
fn a_symbol_picked_by_its_name_is_no_choice() {
    // ○ typed as まる: the user wanted the symbol there, not in place of
    // 丸 everywhere.
    let f = fixture("symbol", "丸い。丸。赤い丸。");
    let engine = with_user_dict(&f, "", "まる /丸/○/\n");
    let state = State::new(engine.clone());
    assert_eq!(pick(&state, "", "M a r u SPC", "○"), "○");
    assert!(engine.choices_for("まる").is_empty());
}

#[test]
fn erasing_a_pick_keeps_words_the_user_dictionary_had() {
    // 革 was in the user dictionary (from SKK, with an annotation) before
    // this commit: erasing the commit puts the entry back as it was.
    let f = fixture("keep", CORPUS);
    let engine = with_user_dict(&f, "", "かわ /皮/革;なめし-/\n");
    let state = State::new(engine.clone());
    assert_eq!(pick(&state, "合成", "K a w a SPC", "革"), "革");
    state.process_key(0xff08, 0);
    engine.save();
    let dict = std::fs::read_to_string(f.dir.join("user.dict")).unwrap();
    assert!(dict.contains("かわ /皮/革;なめし-/\n"), "{dict}");
}

#[test]
fn erasing_a_pick_keeps_earlier_choices() {
    let f = fixture("rechoose", "期間。期間中。この期間。期間限定。");
    let state = State::new(f.engine.clone());
    assert_eq!(pick(&state, "", "K i k a n SPC", "器官"), "器官");
    assert_eq!(pick(&state, "", "K i k a n SPC", "機関"), "機関");
    let before = f.engine.choices_for("きかん");
    assert_eq!(before, vec!["機関".to_string(), "器官".to_string()]);
    // 器官 again, erased right away: it stays a choice the user made before.
    assert_eq!(pick(&state, "", "K i k a n SPC", "器官"), "器官");
    state.process_key(0xff08, 0);
    assert_eq!(f.engine.choices_for("きかん"), before);
}

#[test]
fn reordering_adds_no_empty_annotations() {
    let f = fixture("noann", CORPUS);
    let state = State::new(f.engine.clone());
    assert_eq!(convert(&state, "喉が", "K a w a K u"), "渇く");
    f.engine.save();
    let dict = std::fs::read_to_string(f.dir.join("user.dict")).unwrap();
    assert!(dict.contains("/渇/"), "{dict}");
    assert!(!dict.contains(";/"), "{dict}");
}


#[test]
fn reordering_leaves_the_user_dictionary_alone() {
    // libskk's candidate list holds the user dictionary's own candidates:
    // reordering the list must not rewrite them.
    let f = fixture("shared", CORPUS);
    let engine = with_user_dict(&f, "かわk /乾;dry/渇;thirsty/\n", "");
    let state = State::new(engine.clone());
    state.set_surrounding(Some(("喉が".into(), String::new())));
    state.process_keys("K a w a K u");
    // 乾 is first in the user dictionary (last committed for かわk), so
    // the latest bonus puts it first even after 喉が.
    assert_eq!(state.candidates()[0].text, "乾");
    state.reset();
    // Something else is committed, so the user dictionary is written.
    assert_eq!(convert(&state, "", "K e n k y u u SPC"), "研究");
    engine.save();
    let dict = std::fs::read_to_string(f.dir.join("user.dict")).unwrap();
    assert!(dict.contains("かわk /乾;dry/渇;thirsty/"), "{dict}");
}
