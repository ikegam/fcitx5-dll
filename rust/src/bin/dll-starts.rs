//! Build DLL's table of verb starts (which verb or adjective begins after a
//! few characters) and of word links (which word follows a word and a
//! particle), from text analysed with Vibrato (IPADIC). Only this
//! tool needs Vibrato; conversion reads the finished table.
//!
//! ```text
//! dll-starts -d ipadic/system.dic -o starts.bin -l links.bin jawiki.txt
//! ```

use dll::links::{LinkCounter, MAX_WORD, PARTICLES};
use dll::starts::{stem, verb_key, StartCounter};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{mpsc, Arc, Mutex};
use vibrato::{Dictionary, Tokenizer};

/// The key a verb or adjective is counted by, from its IPADIC feature
/// (品詞,細分類1,細分類2,細分類3,活用型,活用形,原形,…).
fn base_key(feature: &str) -> Option<String> {
    let base = feature.split(',').nth(6)?;
    let s = stem(base);
    verb_key(s, base[s.len()..].chars().next())
}

fn is_verb(f: &str) -> bool {
    f.starts_with("動詞,自立") || f.starts_with("形容詞,自立")
}

fn is_noun(f: &str) -> bool {
    f.starts_with("名詞,") && !f.starts_with("名詞,数")
}

fn has_kanji(s: &str) -> bool {
    s.chars().any(|c| !stem(c.encode_utf8(&mut [0; 4])).is_empty())
}

/// Where a word starts that SKK would convert (kanji or katakana first),
/// as `BEFORE<TAB>BOUNDARY+START`: the two characters before it and the
/// first two of the text from there, for `dll-train --with-context`.
fn word_start(line: &str, at: usize) -> Option<String> {
    let start: String = line[at..].chars().take(2).collect();
    let first = start.chars().next()?;
    if !(matches!(first, '\u{30A1}'..='\u{30FA}') || !stem(first.encode_utf8(&mut [0; 4])).is_empty()) {
        return None;
    }
    let before: Vec<char> = line[..at].chars().rev().take(2).collect();
    let before: String = before.into_iter().rev().collect();
    Some(format!("{before}\t{}{start}", dll::ngram::BOUNDARY))
}

fn count_line(
    worker: &mut vibrato::tokenizer::worker::Worker,
    line: &str,
    starts: &mut StartCounter,
    links: &mut LinkCounter,
    windows: &mut Option<Vec<String>>,
) {
    worker.reset_sentence(line);
    worker.tokenize();
    let n = worker.num_tokens();
    let toks: Vec<(&str, &str, usize)> = (0..n)
        .map(|i| {
            let t = worker.token(i);
            (t.surface(), t.feature(), t.range_byte().start)
        })
        .collect();
    for (i, &(surface, f, at)) in toks.iter().enumerate() {
        if let Some(w) = windows.as_mut().and_then(|w| word_start(line, at).map(|s| (w, s))) {
            w.0.push(w.1);
        }
        let next = if is_verb(f) {
            let Some(v) = base_key(f) else { continue };
            starts.add(&line[..at], &v);
            v
        } else if is_noun(f) && has_kanji(surface) {
            surface.to_string()
        } else {
            continue;
        };
        if i == 0 {
            continue;
        }
        let (p, pf, _) = toks[i - 1];
        if pf.starts_with("助詞,") && PARTICLES.contains(&p) && !p.is_empty() {
            // The noun before the particle: the whole compound and its
            // last part.
            let mut j = i - 1;
            while j > 0 && is_noun(toks[j - 1].1) {
                j -= 1;
            }
            if j == i - 1 {
                continue;
            }
            let compound: String = toks[j..i - 1].iter().map(|t| t.0).collect();
            if compound.chars().count() <= MAX_WORD {
                links.add(&compound, p, &next);
            }
            let last = toks[i - 2].0;
            if last != compound {
                links.add(last, p, &next);
            }
        } else if (pf.starts_with("形容詞,") || pf.starts_with("連体詞,")) && is_noun(f) {
            links.add(p, "", &next);
            // 厚い本 also says 本が厚い: an adjective before a noun can be
            // said of it.
            if let Some(adj) = pf.starts_with("形容詞,自立").then(|| base_key(pf)).flatten() {
                links.add(surface, "が", &adj);
            }
        }
    }
}

fn main() -> ExitCode {
    let mut dict: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut links_output: Option<PathBuf> = None;
    let mut windows_output: Option<PathBuf> = None;
    let mut min_count = 2;
    let mut max_live: usize = 6_000_000;
    let mut inputs = Vec::new();
    let mut args = std::env::args().skip(1);
    let usage = "usage: dll-starts -d system.dic -o OUTPUT [-l LINKS] [-w WORD_STARTS.txt] [-m MIN_COUNT] [--max-live N] TEXT...";
    while let Some(a) = args.next() {
        match a.as_str() {
            "-d" => dict = args.next().map(PathBuf::from),
            "-o" => output = args.next().map(PathBuf::from),
            "-l" => links_output = args.next().map(PathBuf::from),
            "-w" => windows_output = args.next().map(PathBuf::from),
            "--max-live" => max_live = args.next().and_then(|m| m.parse().ok()).unwrap_or(max_live),
            "-m" => min_count = args.next().and_then(|m| m.parse().ok()).unwrap_or(2),
            "-h" | "--help" => {
                println!("{usage}");
                return ExitCode::SUCCESS;
            }
            _ => inputs.push(a),
        }
    }
    let (Some(dict), Some(output), false) = (dict, output, inputs.is_empty()) else {
        eprintln!("{usage}");
        return ExitCode::FAILURE;
    };
    let dict = match std::fs::File::open(&dict).map_err(|e| e.to_string()).and_then(|f| {
        Dictionary::read(BufReader::new(f)).map_err(|e| e.to_string())
    }) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("dll-starts: {}: {e}", dict.display());
            return ExitCode::FAILURE;
        }
    };
    let tokenizer = Arc::new(Tokenizer::new(dict));
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let (tx, rx) = mpsc::sync_channel::<Vec<String>>(threads * 2);
    let rx = Arc::new(Mutex::new(rx));
    let windows_file = match &windows_output {
        Some(p) => match std::fs::File::create(p) {
            Ok(f) => Some(Arc::new(Mutex::new(std::io::BufWriter::new(f)))),
            Err(e) => {
                eprintln!("dll-starts: {}: {e}", p.display());
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };
    let workers: Vec<_> = (0..threads)
        .map(|_| {
            let windows_file = windows_file.clone();
            let tokenizer = Arc::clone(&tokenizer);
            let rx = Arc::clone(&rx);
            std::thread::spawn(move || {
                let mut worker = tokenizer.new_worker();
                let mut starts = StartCounter::default();
                let mut links = LinkCounter::default();
                let mut windows = windows_file.as_ref().map(|_| Vec::new());
                loop {
                    let batch = rx.lock().unwrap().recv();
                    let Ok(batch) = batch else { break };
                    for line in &batch {
                        count_line(&mut worker, line, &mut starts, &mut links, &mut windows);
                    }
                    if let (Some(f), Some(w)) = (&windows_file, windows.as_mut()) {
                        use std::io::Write;
                        let mut f = f.lock().unwrap();
                        for l in w.drain(..) {
                            writeln!(f, "{l}").unwrap();
                        }
                    }
                    // Each worker keeps at most max_live entries per table.
                    starts.trim(max_live);
                    links.trim(max_live);
                }
                (starts, links)
            })
        })
        .collect();
    for input in &inputs {
        let file = match std::fs::File::open(input) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("dll-starts: {input}: {e}");
                return ExitCode::FAILURE;
            }
        };
        let mut batch = Vec::new();
        for line in BufReader::new(file).lines().map_while(Result::ok) {
            // Vibrato works per sentence; split long lines at 。
            batch.extend(line.split_inclusive('。').filter(|s| !s.trim().is_empty()).map(str::to_string));
            if batch.len() >= 2000 {
                tx.send(std::mem::take(&mut batch)).unwrap();
            }
        }
        tx.send(batch).unwrap();
    }
    drop(tx);
    let mut counts = StartCounter::default();
    let mut links = LinkCounter::default();
    for w in workers {
        let (s, l) = w.join().unwrap();
        counts.merge(s);
        links.merge(l);
    }
    if let Some(path) = &links_output {
        let table = links.finish(min_count);
        if let Err(e) = table.save(path) {
            eprintln!("dll-starts: {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
        eprintln!("dll-starts: {} links -> {}", table.len(), path.display());
    }
    let table = counts.finish(min_count);
    if let Err(e) = table.save(&output) {
        eprintln!("dll-starts: {}: {e}", output.display());
        return ExitCode::FAILURE;
    }
    eprintln!("dll-starts: {} entries -> {}", table.len(), output.display());
    ExitCode::SUCCESS
}
