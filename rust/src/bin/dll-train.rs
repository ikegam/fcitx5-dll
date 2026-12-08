//! Build a DLL base model from UTF-8 text.
//!
//! ```text
//! dll-train -o base.ngram [--order 3] [--min-count 2] [--max-grams N]
//!           [--max-live N] [--text] corpus.txt...
//! ```
//!
//! Reads standard input when no file is given. Each line is counted as its
//! own piece of text: n-grams never span lines.
//!
//! The model is written in the compact binary format unless `--text` is
//! given. `--max-grams` caps the size of the result (all characters are
//! kept, then the most frequent grams). `--max-live` caps memory while
//! counting: when the table grows past it, rare grams are dropped early.

use dll::ngram::{NgramCounts, DEFAULT_ORDER};
use std::io::{self, BufRead, BufReader};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: dll-train -o OUTPUT [--order N] [--min-count N] [--max-grams N] [--max-live N] [--continuations] [--with-context] [--text] [FILE...]";

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dll-train: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let mut output: Option<PathBuf> = None;
    let mut order = DEFAULT_ORDER;
    let mut min_count = 2u32;
    let mut max_grams = 3_000_000usize;
    let mut max_live = 30_000_000usize;
    let mut text = false;
    let mut continuations = false;
    let mut with_context = false;
    let mut inputs = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = |name: &str| args.next().ok_or(format!("{name} needs a value\n{USAGE}"));
        match a.as_str() {
            "-o" | "--output" => output = Some(value("-o")?.into()),
            "--order" => {
                order = value("--order")?
                    .parse()
                    .map_err(|_| "bad --order".to_string())?;
                if !(1..=8).contains(&order) {
                    return Err("--order must be between 1 and 8".into());
                }
            }
            "--min-count" => {
                min_count = value("--min-count")?
                    .parse()
                    .map_err(|_| "bad --min-count".to_string())?
            }
            "--max-grams" => {
                max_grams = value("--max-grams")?
                    .parse()
                    .map_err(|_| "bad --max-grams".to_string())?
            }
            "--max-live" => {
                max_live = value("--max-live")?
                    .parse()
                    .map_err(|_| "bad --max-live".to_string())?
            }
            "--text" => text = true,
            "--continuations" => continuations = true,
            "--with-context" => with_context = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            _ if a.starts_with('-') && a != "-" => {
                return Err(format!("unknown option {a}\n{USAGE}"))
            }
            _ => inputs.push(a),
        }
    }
    let output = output.ok_or(USAGE.to_string())?;

    let mut model = NgramCounts::new(order);
    let mut lines = 0u64;
    let mut early_cut = 2u32;
    if inputs.is_empty() {
        inputs.push("-".into());
    }
    for input in &inputs {
        let reader: Box<dyn BufRead> = if input == "-" {
            Box::new(BufReader::new(io::stdin().lock()))
        } else {
            Box::new(BufReader::new(
                std::fs::File::open(input).map_err(|e| format!("{input}: {e}"))?,
            ))
        };
        for line in reader.split(b'\n') {
            let line = line.map_err(|e| format!("{input}: {e}"))?;
            let line = String::from_utf8_lossy(&line);
            // CONTEXT<TAB>TEXT: only grams ending in TEXT are counted.
            match line.split_once('\t').filter(|_| with_context) {
                Some((context, text)) => model.add_text(context, text),
                None => model.add_text("", &line),
            }
            lines += 1;
            if model.len() > max_live {
                model.prune(early_cut);
                eprintln!(
                    "dll-train: {lines} lines, dropped grams seen < {early_cut} times, {} left",
                    model.len()
                );
                if model.len() > max_live / 2 {
                    early_cut += 1;
                }
            }
        }
    }
    let before = model.len();
    model.prune(min_count);
    let follow = continuations.then(|| model.continuations());
    model.limit(max_grams);
    if let Some(follow) = &follow {
        model.set_continuations(follow);
    }
    let saved = if text {
        model.save(&output)
    } else {
        model.save_compact(&output)
    };
    saved.map_err(|e| format!("{}: {e}", output.display()))?;
    eprintln!(
        "dll-train: {lines} lines, {} characters, {} grams ({} kept) -> {}",
        model.total(),
        before,
        model.len(),
        output.display()
    );
    Ok(())
}
