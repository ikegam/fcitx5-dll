//! Pack DLL's tables (base.ngram, heads.ngram, words.bin, starts.bin,
//! links.bin) into
//! the small read-only format of [`dll::packed`]: counts found by a hash of
//! the key, without the keys.
//!
//! ```text
//! dll-pack -i ~/.local/share/fcitx5/dll -o packed/ \
//!     [--only-dict /usr/share/skk/SKK-JISYO.L ...] \
//!     [--base-keep N] [--starts-keep N] [--links-keep N] ...
//! ```
//!
//! `--only-dict` drops what conversion with those dictionaries can never
//! ask for: word costs and links of words that are not candidates in them,
//! and verb starts of verbs that are not. This changes no conversion with
//! those dictionaries. Words added to a dictionary later get no word cost,
//! verb start or link: pack again after adding many.
//!
//! `--*-keep N` keeps the N counts that matter most and drops the rest: a
//! count matters by how often it was seen times how far dropping it moves
//! the probability it gives (what the shorter context, or the particle
//! alone, would say instead). `--*-min N` drops counts under N. These
//! change conversions: measure with `examples/convert`.

use dll::ngram::NgramCounts;
use dll::packed::{self, Options, Scale};
use dll::starts::stem;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Candidates of SKK dictionaries that DLL has to choose among: those of
/// readings with two or more candidates (all dictionaries together), by
/// okuri-nasi and okuri-ari. A reading with one candidate is never
/// reordered, so nothing about its word is ever asked.
#[derive(Default)]
struct Dicts {
    entries: HashMap<(bool, String), HashSet<String>>,
    nasi: HashSet<String>,
    ari: HashSet<String>,
}

fn is_hira(c: char) -> bool {
    matches!(c, '\u{3041}'..='\u{3096}')
}

impl Dicts {
    fn read(&mut self, path: &Path) -> std::io::Result<()> {
        let bytes = std::fs::read(path)?;
        let text = match std::str::from_utf8(&bytes) {
            Ok(s) => s.to_string(),
            Err(_) => encoding_rs::EUC_JP.decode(&bytes).0.into_owned(),
        };
        for line in text.lines() {
            if line.starts_with(';') {
                continue;
            }
            let Some((midasi, rest)) = line.split_once(" /") else { continue };
            let ari = !midasi.starts_with(|c: char| c.is_ascii())
                && midasi.ends_with(|c: char| c.is_ascii_lowercase());
            for c in rest.split('/') {
                let c = c.trim_start_matches('[').trim_end_matches(']');
                let c = c.split(';').next().unwrap_or("");
                if c.is_empty() || c.starts_with('(') {
                    continue;
                }
                self.entries.entry((ari, midasi.to_string())).or_default().insert(c.to_string());
            }
        }
        Ok(())
    }

    /// Collect the candidates of ambiguous readings, once every
    /// dictionary is read.
    fn finish(&mut self) {
        for ((ari, _), cands) in &self.entries {
            if cands.len() >= 2 {
                let set = if *ari { &mut self.ari } else { &mut self.nasi };
                set.extend(cands.iter().cloned());
            }
        }
    }

    /// A surface the word table can be asked for: a candidate, or an
    /// okuri-ari candidate and the okurigana typed after it.
    fn word(&self, surface: &str) -> bool {
        if self.nasi.contains(surface) || self.ari.contains(surface) {
            return true;
        }
        surface
            .char_indices()
            .rev()
            .take_while(|(_, c)| is_hira(*c))
            .any(|(i, _)| self.ari.contains(&surface[..i]))
    }

    /// A verb key ([`dll::starts::verb_key`]) a candidate can give: an
    /// all-kanji okuri-ari candidate and one kana.
    fn verb(&self, key: &str) -> bool {
        let Some((i, c)) = key.char_indices().last() else { return false };
        let s = &key[..i];
        is_hira(c) && !s.is_empty() && stem(s) == s && self.ari.contains(s)
    }

    /// The word after a link: an okuri-nasi candidate as written, or a
    /// verb key.
    fn next(&self, x: &str) -> bool {
        self.nasi.contains(x) || self.verb(x)
    }
}

#[derive(Default)]
struct Args {
    input: PathBuf,
    output: PathBuf,
    dicts: Option<Dicts>,
    base_min: u32,
    base_keep: Option<usize>,
    starts_min: u32,
    starts_keep: Option<usize>,
    links_min: u32,
    links_keep: Option<usize>,
    drop_bare_frames: bool,
    words_max_cost: Option<u32>,
    extra_bits: u32,
    val_bits: u32,
    base_extra_bits: Option<u32>,
    base_val_bits: Option<u32>,
}

fn fmt(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

const NOT_IN_DICT: &str = "for words not in the dictionaries (--only-dict)";

/// Which entries to keep, and why the others went.
struct Selection {
    keep: Vec<bool>,
    dropped: Vec<(&'static str, usize)>,
    /// Kept entries stored with [`packed::FLAG`].
    flag: HashSet<usize>,
}

impl Selection {
    fn new(n: usize) -> Self {
        Selection { keep: vec![true; n], dropped: Vec::new(), flag: HashSet::new() }
    }

    /// Drop entries where `drop` gives a reason.
    fn drop_where(&mut self, why: &'static str, drop: impl Fn(usize) -> bool) {
        let mut n = 0;
        for i in 0..self.keep.len() {
            if self.keep[i] && drop(i) {
                self.keep[i] = false;
                n += 1;
            }
        }
        if n > 0 {
            self.dropped.push((why, n));
        }
    }

    /// Of the kept entries `scored` (index, importance), keep the `n` most
    /// important.
    fn keep_top(&mut self, why: &'static str, mut scored: Vec<(usize, f64)>, n: Option<usize>) {
        let Some(n) = n else { return };
        scored.retain(|&(i, _)| self.keep[i]);
        if scored.len() <= n {
            return;
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        let cut: HashSet<usize> = scored[n..].iter().map(|e| e.0).collect();
        self.drop_where(why, |i| cut.contains(&i));
    }
}

fn counts<'a>(all: &[(&'a str, u32)]) -> HashMap<&'a str, f64> {
    all.iter().map(|&(k, v)| (k, f64::from(v))).collect()
}

/// The character model. Trigrams go by whole histories: a history whose
/// continuations are all dropped is flagged, and the model then treats it
/// as never seen, which moves every candidate alike. Dropping single
/// continuations would count against just those characters. A history
/// matters by how far its continuations move P(c | history) from P(c |
/// shorter history), weighted by their counts, per entry it costs.
fn select_base(args: &Args, all: &[(&str, u32)], _total: u64) -> Selection {
    let c = counts(all);
    let get = |g: &str| c.get(g).copied().unwrap_or(0.0);
    let chars = |g: &str| g.chars().count();
    fn drop_first(g: &str) -> &str {
        &g[g.chars().next().map_or(0, char::len_utf8)..]
    }
    fn drop_last(g: &str) -> &str {
        &g[..g.char_indices().last().map_or(0, |x| x.0)]
    }
    let mut s = Selection::new(all.len());
    s.drop_where("rare n-grams (--base-min)", |i| all[i].1 < args.base_min && chars(all[i].0) > 1);
    let Some(budget) = args.base_keep else { return s };
    let order = all.iter().map(|e| chars(e.0)).max().unwrap_or(1);
    if order < 3 {
        return s;
    }
    // History -> (importance, its kept top-order grams).
    let mut hist: HashMap<&str, (f64, Vec<usize>)> = HashMap::new();
    for i in 0..all.len() {
        let g = all[i].0;
        if !s.keep[i] || chars(g) != order {
            continue;
        }
        let n = f64::from(all[i].1);
        let h = drop_last(g);
        let suffix = drop_first(g);
        let low = get(suffix) / get(drop_last(suffix)).max(1.0);
        let e = hist.entry(h).or_default();
        // As LanguageModel::association: dropping the gram leaves
        // SMOOTHING * p_low where gc + SMOOTHING * p_low was.
        e.0 += n * (1.0 + n / (10.0 * low.max(1e-6))).ln();
        e.1.push(i);
    }
    let mut ranked: Vec<(&str, f64, Vec<usize>)> =
        hist.into_iter().map(|(h, (imp, v))| (h, imp / v.len() as f64, v)).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut used = 0;
    let mut dropped: HashSet<usize> = HashSet::new();
    let index: HashMap<&str, usize> = all.iter().enumerate().map(|(i, e)| (e.0, i)).collect();
    for (h, _, grams) in ranked {
        if used + grams.len() <= budget {
            used += grams.len();
        } else {
            dropped.extend(grams);
            if let Some(&hi) = index.get(h) {
                s.flag.insert(hi);
            }
        }
    }
    s.drop_where("trigrams of histories that matter least (--base-keep)", |i| dropped.contains(&i));
    s.dropped.push(("(histories flagged as dropped)", s.flag.len()));
    s
}

/// Word costs, keyed reading\tsurface, valued cost + 1.
fn select_words(args: &Args, all: &[(&str, u32)]) -> Selection {
    let mut s = Selection::new(all.len());
    if let Some(d) = &args.dicts {
        s.drop_where(NOT_IN_DICT, |i| !d.word(all[i].0.split('\t').nth(1).unwrap_or("")));
    }
    if let Some(m) = args.words_max_cost {
        s.drop_where("rare words (--words-max-cost)", |i| all[i].1 > m);
    }
    s
}

fn tail(s: &str, n: usize) -> &str {
    match s.char_indices().rev().nth(n.wrapping_sub(1)) {
        Some((i, _)) if n > 0 => &s[i..],
        _ if n == 0 => "",
        _ => s,
    }
}

/// Verb starts: H\tV, with totals H\t and Witten-Bell weights H\t*. A
/// count matters by how far it moves P(V | H) from the estimate of the
/// shorter histories. A history with no verb left says the same about
/// every candidate, so its totals go too; one-character histories stay,
/// they decide whether the table speaks at all.
fn select_starts(args: &Args, all: &[(&str, u32)]) -> Selection {
    let c = counts(all);
    let get = |k: &str| c.get(k).copied().unwrap_or(0.0);
    let split = |i: usize| all[i].0.split_once('\t').unwrap_or((all[i].0, ""));
    let is_entry = |i: usize| {
        let (h, v) = split(i);
        !h.is_empty() && !v.is_empty() && v != "*"
    };
    let mut s = Selection::new(all.len());
    if let Some(d) = &args.dicts {
        s.drop_where(NOT_IN_DICT, |i| {
            let v = split(i).1;
            !v.is_empty() && v != "*" && !d.verb(v)
        });
    }
    s.drop_where("rare verb starts (--starts-min)", |i| is_entry(i) && all[i].1 < args.starts_min);
    let total = get("\t");
    let scored: Vec<(usize, f64)> = (0..all.len())
        .filter(|&i| is_entry(i))
        .map(|i| {
            let (h, v) = split(i);
            let mut p = (get(&format!("\t{v}")) + 1.0) / (total + 1.0);
            let len = h.chars().count();
            for n in 1..len {
                let hs = tail(h, n);
                let hc = get(&format!("{hs}\t"));
                if hc == 0.0 {
                    break;
                }
                let t = get(&format!("{hs}\t*")).max(1.0);
                p = (get(&format!("{hs}\t{v}")) + t * p) / (hc + t);
            }
            let t = get(&format!("{h}\t*")).max(1.0);
            let n = f64::from(all[i].1);
            (i, n * (1.0 + n / (t * p)).ln())
        })
        .collect();
    s.keep_top("verb starts that matter least (--starts-keep)", scored, args.starts_keep);
    let live: HashSet<&str> = (0..all.len()).filter(|&i| s.keep[i] && is_entry(i)).map(|i| split(i).0).collect();
    s.drop_where("totals of histories with no verb left", |i| {
        let (h, v) = split(i);
        (v.is_empty() || v == "*") && h.chars().nth(1).is_some() && !live.contains(h)
    });
    s
}

/// Word links: W\tP\tX, W\tP (which also finds the word before the
/// particle), W\tP\t*, and the particle-only \tP\tX, \tP. A count
/// matters by how far it moves P(X | W, P) from P(X | P).
fn select_links(args: &Args, all: &[(&str, u32)]) -> Selection {
    let c = counts(all);
    let get = |k: &str| c.get(k).copied().unwrap_or(0.0);
    let fields = |i: usize| -> Vec<&str> { all[i].0.split('\t').collect() };
    let is_next = |i: usize| {
        let f = fields(i);
        f.len() == 3 && f[2] != "*"
    };
    let is_entry = |i: usize| is_next(i) && !all[i].0.starts_with('\t');
    let mut s = Selection::new(all.len());
    if let Some(d) = &args.dicts {
        s.drop_where(NOT_IN_DICT, |i| is_next(i) && !d.next(fields(i)[2]));
    }
    s.drop_where("rare links (--links-min)", |i| is_entry(i) && all[i].1 < args.links_min);
    let scored: Vec<(usize, f64)> = (0..all.len())
        .filter(|&i| is_entry(i))
        .map(|i| {
            let f = fields(i);
            let pp = (get(&format!("\t{}\t{}", f[1], f[2])) + 1.0) / (get(&format!("\t{}", f[1])) + 1.0);
            let t = get(&format!("{}\t{}\t*", f[0], f[1])).max(1.0);
            let n = f64::from(all[i].1);
            (i, n * (1.0 + n / (t * pp)).ln())
        })
        .collect();
    s.keep_top("links that matter least (--links-keep)", scored, args.links_keep);
    let live: HashSet<&str> = (0..all.len())
        .filter(|&i| s.keep[i] && is_entry(i))
        .map(|i| all[i].0.rsplit_once('\t').unwrap().0)
        .collect();
    // The weight of a word and particle with no next word left moves
    // every candidate alike.
    s.drop_where("weights of words with no link left", |i| {
        all[i].0.strip_suffix("\t*").is_some_and(|wp| !wp.starts_with('\t') && !live.contains(wp))
    });
    if args.drop_bare_frames {
        s.drop_where("words with no link left (--drop-bare-frames)", |i| {
            let f = fields(i);
            f.len() == 2 && !f[0].is_empty() && !live.contains(all[i].0)
        });
    }
    s
}

fn pack_one(args: &Args, name: &str, opts: Options) -> Result<(), String> {
    let path = args.input.join(name);
    if !path.exists() {
        return Ok(());
    }
    let table = NgramCounts::load(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !table.has_keys() {
        return Err(format!("{}: already packed", path.display()));
    }
    let all = table.entries();
    let sel = match name {
        "base.ngram" => select_base(args, &all, table.total()),
        // Already cut to size by dll-train --max-grams.
        "heads.ngram" => Selection::new(all.len()),
        "words.bin" => select_words(args, &all),
        "starts.bin" => select_starts(args, &all),
        _ => select_links(args, &all),
    };
    let kept: Vec<(&str, u32)> = (0..all.len())
        .filter(|&i| sel.keep[i])
        .map(|i| (all[i].0, if sel.flag.contains(&i) { all[i].1 | packed::FLAG } else { all[i].1 }))
        .collect();
    let before = std::fs::metadata(&path).map(|m| m.len() as usize).unwrap_or(0);
    let out = args.output.join(name);
    let r = packed::write(&out, table.order(), table.total(), table.len(), &kept, opts)
        .map_err(|e| format!("{}: {e}", out.display()))?;
    println!(
        "{name}: {} → {} entries, {:.1}MB → {:.1}MB",
        fmt(all.len()),
        fmt(r.entries),
        before as f64 / 1e6,
        r.bytes as f64 / 1e6
    );
    for (why, n) in sel.dropped {
        println!("  dropped {:>10} {why}", fmt(n));
    }
    if r.collisions > 0 {
        println!("  {} keys shared a fingerprint (kept the larger count)", fmt(r.collisions));
    }
    if r.distinct > r.codes {
        println!("  {} distinct counts rounded to {} codes", fmt(r.distinct), r.codes);
    }
    Ok(())
}

fn run(args: &Args) -> Result<(), String> {
    std::fs::create_dir_all(&args.output).map_err(|e| e.to_string())?;
    let log = Options { extra_bits: args.extra_bits, val_bits: args.val_bits, scale: Scale::Log };
    let linear = Options { extra_bits: args.extra_bits, val_bits: 10, scale: Scale::Linear };
    let base = Options {
        extra_bits: args.base_extra_bits.unwrap_or(args.extra_bits),
        val_bits: args.base_val_bits.unwrap_or(args.val_bits),
        scale: Scale::Log,
    };
    pack_one(args, "base.ngram", base)?;
    pack_one(args, "heads.ngram", base)?;
    pack_one(args, "words.bin", linear)?;
    pack_one(args, "starts.bin", log)?;
    pack_one(args, "links.bin", log)?;
    if args.dicts.is_some() {
        println!("note: words added to the dictionaries later get no word cost, verb start or link; pack again after adding many.");
    }
    Ok(())
}

fn main() -> ExitCode {
    let usage = "usage: dll-pack -i DIR -o DIR [--only-dict DICT]... \
                 [--base-keep N] [--starts-keep N] [--links-keep N] [--drop-bare-frames] \
                 [--base-min N] [--starts-min N] [--links-min N] [--words-max-cost N] \
                 [--extra-bits N] [--val-bits N] [--base-extra-bits N] [--base-val-bits N]";
    let mut a = Args { extra_bits: 12, val_bits: 8, ..Args::default() };
    let mut it = std::env::args().skip(1);
    let num = |v: Option<String>| v.and_then(|v| v.parse::<u32>().ok());
    let size = |v: Option<String>| v.and_then(|v| v.parse::<usize>().ok());
    while let Some(arg) = it.next() {
        let ok = match arg.as_str() {
            "-i" => it.next().map(|v| a.input = v.into()).is_some(),
            "-o" => it.next().map(|v| a.output = v.into()).is_some(),
            "--only-dict" => it
                .next()
                .map(|v| {
                    let d = a.dicts.get_or_insert_with(Dicts::default);
                    if let Err(e) = d.read(Path::new(&v)) {
                        eprintln!("{v}: {e}");
                        std::process::exit(1);
                    }
                })
                .is_some(),
            "--base-min" => num(it.next()).map(|n| a.base_min = n).is_some(),
            "--starts-min" => num(it.next()).map(|n| a.starts_min = n).is_some(),
            "--links-min" => num(it.next()).map(|n| a.links_min = n).is_some(),
            "--base-keep" => size(it.next()).map(|n| a.base_keep = Some(n)).is_some(),
            "--starts-keep" => size(it.next()).map(|n| a.starts_keep = Some(n)).is_some(),
            "--links-keep" => size(it.next()).map(|n| a.links_keep = Some(n)).is_some(),
            "--drop-bare-frames" => {
                a.drop_bare_frames = true;
                true
            }
            "--words-max-cost" => num(it.next()).map(|n| a.words_max_cost = Some(n + 1)).is_some(),
            "--extra-bits" => num(it.next()).filter(|n| (1..=40).contains(n)).map(|n| a.extra_bits = n).is_some(),
            "--val-bits" => num(it.next()).filter(|n| (1..=16).contains(n)).map(|n| a.val_bits = n).is_some(),
            "--base-extra-bits" => num(it.next()).filter(|n| (1..=40).contains(n)).map(|n| a.base_extra_bits = Some(n)).is_some(),
            "--base-val-bits" => num(it.next()).filter(|n| (1..=16).contains(n)).map(|n| a.base_val_bits = Some(n)).is_some(),
            "-h" | "--help" => {
                println!("{usage}");
                return ExitCode::SUCCESS;
            }
            _ => false,
        };
        if !ok {
            eprintln!("{usage}");
            return ExitCode::FAILURE;
        }
    }
    if a.input.as_os_str().is_empty() || a.output.as_os_str().is_empty() || a.input == a.output {
        eprintln!("{usage}\n(-i and -o must be different directories)");
        return ExitCode::FAILURE;
    }
    if let Some(d) = &mut a.dicts {
        d.finish();
        println!(
            "dictionaries: {} okuri-nasi and {} okuri-ari candidates of readings with more than one; dropping what conversion never asks for",
            fmt(d.nasi.len()),
            fmt(d.ari.len())
        );
    }
    match run(&a) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dll-pack: {e}");
            ExitCode::FAILURE
        }
    }
}
