//! Build a DLL base model from UTF-8 text.
//!
//! ```text
//! dll-train -o base.ngram [--order 3] [--min-count 2] corpus.txt...
//! ```
//!
//! Reads standard input when no file is given. Each line is counted as its
//! own piece of text: n-grams never span lines.

use dll::ngram::{NgramCounts, DEFAULT_ORDER};
use std::io::{self, BufRead, BufReader};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: dll-train -o OUTPUT [--order N] [--min-count N] [FILE...]";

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
            model.add_text("", &String::from_utf8_lossy(&line));
        }
    }
    let before = model.len();
    model.prune(min_count);
    model
        .save(&output)
        .map_err(|e| format!("{}: {e}", output.display()))?;
    eprintln!(
        "dll-train: {} characters, {} grams ({} after pruning) -> {}",
        model.total(),
        before,
        model.len(),
        output.display()
    );
    Ok(())
}
