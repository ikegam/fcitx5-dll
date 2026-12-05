//! Build DLL's word-cost table from the Mozc OSS dictionary.
//!
//! ```text
//! dll-words -o words.bin mozc/src/data/dictionary_oss/dictionary*.txt
//! ```

use dll::words::WordCosts;
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut output: Option<PathBuf> = None;
    let mut inputs = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "-o" | "--output" => output = args.next().map(PathBuf::from),
            "-h" | "--help" => {
                println!("usage: dll-words -o OUTPUT dictionary*.txt");
                return ExitCode::SUCCESS;
            }
            _ => inputs.push(a),
        }
    }
    let (Some(output), false) = (output, inputs.is_empty()) else {
        eprintln!("usage: dll-words -o OUTPUT dictionary*.txt");
        return ExitCode::FAILURE;
    };
    let mut text = String::new();
    for input in &inputs {
        match std::fs::read_to_string(input) {
            Ok(t) => text.push_str(&t),
            Err(e) => {
                eprintln!("dll-words: {input}: {e}");
                return ExitCode::FAILURE;
            }
        }
        text.push('\n');
    }
    let words = WordCosts::from_mozc_lines(text.lines());
    if let Err(e) = words.save(&output) {
        eprintln!("dll-words: {}: {e}", output.display());
        return ExitCode::FAILURE;
    }
    eprintln!("dll-words: {} words -> {}", words.len(), output.display());
    ExitCode::SUCCESS
}
