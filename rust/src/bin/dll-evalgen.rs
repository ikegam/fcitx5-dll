//! Make evaluation cases from plain text: every word SKK would have to
//! choose for (a reading with two or more candidates in the dictionary)
//! becomes one conversion, with the text before it as context and the word
//! the text really has as the answer. The output feeds `examples/convert`.
//! With `--offsets`, each case also says where its word starts in TEXT
//! (`line:character`, both from 0), for `examples/replay`, which types the
//! text through in order.
//!
//! ```text
//! iconv -f euc-jp -t utf-8 /usr/share/skk/SKK-JISYO.L > jisyo.utf8
//! dll-evalgen -d ipadic/system.dic -k jisyo.utf8 [-n 4000] [--every 7] [--offsets] TEXT... > cases.tsv
//! ```
//!
//! Nouns are typed as their reading and SPC (研究の + K i k a n SPC →
//! 機関); verbs and adjectives as their stem and the okurigana after it
//! (紹介ページは + T u k u T t e → 作). Use text the models were not
//! trained on.

use dll::starts::stem;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use vibrato::{Dictionary, Tokenizer};

/// Characters of left context kept.
const CONTEXT: usize = 40;

fn hira(katakana: &str) -> String {
    katakana
        .chars()
        .map(|c| match c {
            'ァ'..='ヶ' => char::from_u32(c as u32 - 0x60).unwrap(),
            c => c,
        })
        .collect()
}

fn is_hira(c: char) -> bool {
    matches!(c, 'ぁ'..='ゖ' | 'ー')
}

/// Romaji of one kana (or kana + small ya/yu/yo), as libskk's default rule
/// takes it.
fn romaji(s: &str) -> Option<&'static str> {
    const T: &[(&str, &str)] = &[
        ("きゃ", "kya"), ("きゅ", "kyu"), ("きょ", "kyo"), ("しゃ", "sya"), ("しゅ", "syu"), ("しょ", "syo"),
        ("ちゃ", "tya"), ("ちゅ", "tyu"), ("ちょ", "tyo"), ("にゃ", "nya"), ("にゅ", "nyu"), ("にょ", "nyo"),
        ("ひゃ", "hya"), ("ひゅ", "hyu"), ("ひょ", "hyo"), ("みゃ", "mya"), ("みゅ", "myu"), ("みょ", "myo"),
        ("りゃ", "rya"), ("りゅ", "ryu"), ("りょ", "ryo"), ("ぎゃ", "gya"), ("ぎゅ", "gyu"), ("ぎょ", "gyo"),
        ("じゃ", "zya"), ("じゅ", "zyu"), ("じょ", "zyo"), ("びゃ", "bya"), ("びゅ", "byu"), ("びょ", "byo"),
        ("ぴゃ", "pya"), ("ぴゅ", "pyu"), ("ぴょ", "pyo"),
        ("あ", "a"), ("い", "i"), ("う", "u"), ("え", "e"), ("お", "o"),
        ("か", "ka"), ("き", "ki"), ("く", "ku"), ("け", "ke"), ("こ", "ko"),
        ("さ", "sa"), ("し", "si"), ("す", "su"), ("せ", "se"), ("そ", "so"),
        ("た", "ta"), ("ち", "ti"), ("つ", "tu"), ("て", "te"), ("と", "to"),
        ("な", "na"), ("に", "ni"), ("ぬ", "nu"), ("ね", "ne"), ("の", "no"),
        ("は", "ha"), ("ひ", "hi"), ("ふ", "hu"), ("へ", "he"), ("ほ", "ho"),
        ("ま", "ma"), ("み", "mi"), ("む", "mu"), ("め", "me"), ("も", "mo"),
        ("や", "ya"), ("ゆ", "yu"), ("よ", "yo"),
        ("ら", "ra"), ("り", "ri"), ("る", "ru"), ("れ", "re"), ("ろ", "ro"),
        ("わ", "wa"), ("を", "wo"),
        ("が", "ga"), ("ぎ", "gi"), ("ぐ", "gu"), ("げ", "ge"), ("ご", "go"),
        ("ざ", "za"), ("じ", "zi"), ("ず", "zu"), ("ぜ", "ze"), ("ぞ", "zo"),
        ("だ", "da"), ("ぢ", "di"), ("づ", "du"), ("で", "de"), ("ど", "do"),
        ("ば", "ba"), ("び", "bi"), ("ぶ", "bu"), ("べ", "be"), ("ぼ", "bo"),
        ("ぱ", "pa"), ("ぴ", "pi"), ("ぷ", "pu"), ("ぺ", "pe"), ("ぽ", "po"),
        ("ー", "-"),
    ];
    T.iter().find(|(k, _)| *k == s).map(|(_, v)| *v)
}

/// Split hiragana into the units [`romaji`] knows (っ and ん stay alone).
fn morae(s: &str) -> Vec<String> {
    let cs: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        if i + 1 < cs.len() && matches!(cs[i + 1], 'ゃ' | 'ゅ' | 'ょ') {
            out.push(cs[i..i + 2].iter().collect());
            i += 2;
        } else {
            out.push(cs[i].to_string());
            i += 1;
        }
    }
    out
}

/// The romaji letters typing the hiragana `s`, or `None` if some kana has
/// no plain spelling.
fn letters(s: &str) -> Option<String> {
    let m = morae(s);
    let mut out = String::new();
    for (i, u) in m.iter().enumerate() {
        let next = m.get(i + 1).map(String::as_str);
        match u.as_str() {
            "っ" => out.push(romaji(next?)?.chars().next().filter(|c| !"aiueon-".contains(*c))?),
            "ん" => {
                out.push('n');
                if next.map_or(false, |n| matches!(romaji(n).and_then(|r| r.chars().next()), Some('a' | 'i' | 'u' | 'e' | 'o' | 'y' | 'n'))) {
                    out.push('n');
                }
            }
            u => out += romaji(u)?,
        }
    }
    Some(out)
}

/// libskk key names for `letters`, the first one shifted.
fn keys(letters: &str, shift_first: bool) -> String {
    letters
        .chars()
        .enumerate()
        .map(|(i, c)| if i == 0 && shift_first { c.to_ascii_uppercase().to_string() } else { c.to_string() })
        .collect::<Vec<_>>()
        .join(" ")
}

fn load_dict(path: &PathBuf) -> std::io::Result<HashMap<String, Vec<String>>> {
    let mut m = HashMap::new();
    for line in BufReader::new(std::fs::File::open(path)?).lines() {
        let line = line?;
        if line.starts_with(';') {
            continue;
        }
        let Some((midasi, rest)) = line.split_once(" /") else { continue };
        let cands: Vec<String> = rest
            .split('/')
            .filter(|c| !c.is_empty() && !c.starts_with('['))
            .map(|c| c.split(';').next().unwrap_or("").to_string())
            .filter(|c| !c.is_empty() && !c.starts_with('('))
            .collect();
        m.insert(midasi.to_string(), cands);
    }
    Ok(m)
}

fn main() -> ExitCode {
    let (mut dic, mut jisyo, mut limit, mut every) = (None, None, 4000usize, 7usize);
    let mut offsets = false;
    let mut inputs = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "-d" => dic = args.next().map(PathBuf::from),
            "-k" => jisyo = args.next().map(PathBuf::from),
            "-n" => limit = args.next().and_then(|v| v.parse().ok()).unwrap_or(limit),
            "--offsets" => offsets = true,
            "--every" => every = args.next().and_then(|v| v.parse().ok()).unwrap_or(every).max(1),
            _ => inputs.push(PathBuf::from(a)),
        }
    }
    let (Some(dic), Some(jisyo)) = (dic, jisyo) else {
        eprintln!("usage: dll-evalgen -d system.dic -k SKK-JISYO.utf8 [-n N] [--every K] [--offsets] TEXT...");
        return ExitCode::FAILURE;
    };
    let dict = load_dict(&jisyo).expect("SKK dictionary");
    let tokenizer = Tokenizer::new(
        Dictionary::read(std::fs::File::open(&dic).expect("system.dic")).expect("system.dic"),
    );
    let mut worker = tokenizer.new_worker();
    let out = std::io::stdout();
    let mut out = out.lock();
    let (mut seen, mut written) = (0usize, 0usize);
    'files: for input in &inputs {
        let f = BufReader::new(std::fs::File::open(input).expect("input"));
        for (line_no, line) in f.lines().enumerate() {
            let line = line.expect("read");
            // Japanese prose only: skip lists of names in other scripts.
            let total = line.chars().count().max(1);
            let ja = line.chars().filter(|&c| matches!(c, '\u{3040}'..='\u{30FF}' | '\u{4E00}'..='\u{9FFF}' | '、' | '。')).count();
            if ja * 10 < total * 8 {
                continue;
            }
            worker.reset_sentence(&line);
            worker.tokenize();
            let toks: Vec<(String, String, usize)> = (0..worker.num_tokens())
                .map(|i| {
                    let t = worker.token(i);
                    (t.surface().to_string(), t.feature().to_string(), t.range_byte().start)
                })
                .collect();
            for (i, (surface, feature, at)) in toks.iter().enumerate() {
                let fs: Vec<&str> = feature.split(',').collect();
                let Some(reading) = fs.get(7).map(|r| hira(r)) else { continue };
                let left = &line[..*at];
                let s = stem(surface);
                let case = if fs[0] == "名詞" && !matches!(fs[1], "数" | "接尾" | "非自立") && !s.is_empty() {
                    // A noun: the whole token, typed as its reading.
                    if surface.chars().any(|c| is_hira(c) && c != 'ー') {
                        None
                    } else {
                        dict.get(&reading)
                            .filter(|c| c.len() >= 2 && c.contains(surface))
                            .and_then(|_| letters(&reading))
                            .map(|l| (format!("{} SPC", keys(&l, true)), surface.clone()))
                    }
                } else if (feature.starts_with("動詞,自立") || feature.starts_with("形容詞,自立")) && !s.is_empty() {
                    // A verb or adjective: its kanji stem, then the
                    // okurigana as the text has it (one mora, two after っ).
                    let tail = &surface[s.len()..];
                    let after: String = toks[i + 1..].iter().take(3).map(|t| t.0.as_str()).collect();
                    let okuri_src: String = tail.chars().chain(after.chars()).take_while(|&c| is_hira(c)).collect();
                    let m = morae(&okuri_src);
                    let okuri: String = match m.first().map(String::as_str) {
                        Some("っ" | "ん") => m.iter().take(2).cloned().collect(),
                        Some(_) => m[0].clone(),
                        None => String::new(),
                    };
                    let tail_h = tail.to_string();
                    (!okuri.is_empty() && reading.ends_with(&tail_h) && tail_h.chars().all(is_hira))
                        .then(|| reading[..reading.len() - tail_h.len()].to_string())
                        .filter(|r| !r.is_empty())
                        .and_then(|stem_reading| {
                            let ol = letters(&okuri)?;
                            let midasi = format!("{stem_reading}{}", ol.chars().next()?);
                            let c = dict.get(&midasi)?;
                            (c.len() >= 2 && c.iter().any(|x| x == s)).then_some(())?;
                            Some(format!("{} {}", keys(&letters(&stem_reading)?, true), keys(&ol, true)))
                        })
                        .map(|k| (k, s.to_string()))
                } else {
                    None
                };
                let Some((k, expected)) = case else { continue };
                seen += 1;
                if seen % every != 0 {
                    continue;
                }
                let ctx: String = {
                    let cs: Vec<char> = left.chars().collect();
                    cs[cs.len().saturating_sub(CONTEXT)..].iter().collect()
                };
                if ctx.contains('\t') || ctx.contains('|') {
                    continue;
                }
                if offsets {
                    writeln!(out, "{ctx}\t{k}\t{expected}\t{line_no}:{}", left.chars().count()).unwrap();
                } else {
                    writeln!(out, "{ctx}\t{k}\t{expected}").unwrap();
                }
                written += 1;
                if written >= limit {
                    break 'files;
                }
            }
        }
    }
    eprintln!("dll-evalgen: {written} cases ({seen} candidates seen)");
    ExitCode::SUCCESS
}
