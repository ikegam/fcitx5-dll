//! Build DLL's table of word starts: which verb or adjective begins after
//! a few characters, from text analysed with Vibrato (IPADIC). Only this
//! tool needs Vibrato; conversion reads the finished table.
//!
//! ```text
//! dll-starts -d ipadic/system.dic -o starts.bin jawiki.txt
//! ```

use dll::starts::{stem, verb_key, StartCounter};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{mpsc, Arc, Mutex};
use vibrato::{Dictionary, Tokenizer};

fn count_line(worker: &mut vibrato::tokenizer::worker::Worker, line: &str, out: &mut StartCounter) {
    worker.reset_sentence(line);
    worker.tokenize();
    let n = worker.num_tokens();
    for i in 0..n {
        let t = worker.token(i);
        let f = t.feature();
        if !(f.starts_with("動詞,自立") || f.starts_with("形容詞,自立")) {
            continue;
        }
        // IPADIC: 品詞,細分類1,細分類2,細分類3,活用型,活用形,原形,…
        let Some(base) = f.split(',').nth(6) else {
            continue;
        };
        let s = stem(base);
        let Some(v) = verb_key(s, base[s.len()..].chars().next()) else {
            continue;
        };
        out.add(&line[..t.range_byte().start], &v);
    }
}

fn main() -> ExitCode {
    let mut dict: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut min_count = 2;
    let mut inputs = Vec::new();
    let mut args = std::env::args().skip(1);
    let usage = "usage: dll-starts -d system.dic -o OUTPUT [-m MIN_COUNT] TEXT...";
    while let Some(a) = args.next() {
        match a.as_str() {
            "-d" => dict = args.next().map(PathBuf::from),
            "-o" => output = args.next().map(PathBuf::from),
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
    let workers: Vec<_> = (0..threads)
        .map(|_| {
            let tokenizer = Arc::clone(&tokenizer);
            let rx = Arc::clone(&rx);
            std::thread::spawn(move || {
                let mut worker = tokenizer.new_worker();
                let mut counts = StartCounter::default();
                loop {
                    let batch = rx.lock().unwrap().recv();
                    let Ok(batch) = batch else { break };
                    for line in &batch {
                        count_line(&mut worker, line, &mut counts);
                    }
                }
                counts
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
    for w in workers {
        counts.merge(w.join().unwrap());
    }
    let table = counts.finish(min_count);
    if let Err(e) = table.save(&output) {
        eprintln!("dll-starts: {}: {e}", output.display());
        return ExitCode::FAILURE;
    }
    eprintln!("dll-starts: {} entries -> {}", table.len(), output.display());
    ExitCode::SUCCESS
}
