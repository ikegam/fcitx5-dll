//! Collect plain Japanese text for `dll-train`: one article per line,
//! whitespace collapsed.
//!
//! Text comes from a Wikipedia CirrusSearch content dump on standard input.
//! To keep only chosen articles, first list the titles of a category
//! through the MediaWiki API (a few requests), then filter the dump:
//!
//! ```text
//! dll-corpus --list-titles --category 秀逸な記事 --category 良質な記事 > titles.txt
//! curl -sL https://dumps.wikimedia.org/other/cirrussearch/DATE/jawiki-DATE-cirrussearch-content.json.gz \
//!   | gzip -dc | dll-corpus --titles titles.txt > corpus.txt
//! ```
//!
//! Without `--titles`, every article is kept. `--limit` stops after that
//! many bytes of output. Article bodies are never fetched through the API:
//! Wikimedia rate-limits that, and the dump is the intended way to get text
//! in bulk.

use serde_json::Value;
use std::collections::HashSet;
use std::io::{self, BufRead, BufWriter, Write};
use std::process::ExitCode;
use std::time::Duration;

const USAGE: &str =
    "usage: dll-corpus [--category NAME]... [--lang ja] [--limit BYTES[K|M|G]] > corpus.txt
       (without --category, reads a CirrusSearch dump on standard input)";

/// Wikimedia asks automated clients to say what they are.
const USER_AGENT: &str = concat!(
    "dll-corpus/",
    env!("CARGO_PKG_VERSION"),
    " (fcitx5 input method corpus builder)"
);

fn parse_size(s: &str) -> Option<u64> {
    let (num, mul) = match s.chars().last()? {
        'K' | 'k' => (&s[..s.len() - 1], 1 << 10),
        'M' | 'm' => (&s[..s.len() - 1], 1 << 20),
        'G' | 'g' => (&s[..s.len() - 1], 1 << 30),
        _ => (s, 1),
    };
    num.parse::<u64>().ok()?.checked_mul(mul)
}

struct Output<W: Write> {
    w: W,
    written: u64,
    articles: u64,
    limit: u64,
}

impl<W: Write> Output<W> {
    /// Writes one article; returns false once the limit is reached.
    fn article(&mut self, text: &str) -> io::Result<bool> {
        let mut first = true;
        for word in text.split_whitespace() {
            if !first {
                self.w.write_all(b" ")?;
                self.written += 1;
            }
            self.w.write_all(word.as_bytes())?;
            self.written += word.len() as u64;
            first = false;
        }
        if !first {
            self.w.write_all(b"\n")?;
            self.written += 1;
            self.articles += 1;
        }
        Ok(self.written < self.limit)
    }
}

fn main() -> ExitCode {
    let mut limit = u64::MAX;
    let mut categories = Vec::new();
    let mut lang = "ja".to_string();
    let mut list = false;
    let mut titles_file: Option<String> = None;
    let mut args = std::env::args().skip(1).peekable();
    while let Some(a) = args.next() {
        if a == "--list-titles" {
            list = true;
            continue;
        }
        let value = args.next();
        let ok = match (a.as_str(), value) {
            ("--titles", Some(v)) => {
                titles_file = Some(v);
                true
            }
            ("--limit", Some(v)) => parse_size(&v).map(|n| limit = n).is_some(),
            ("--category", Some(v)) => {
                categories.push(v.trim_start_matches("Category:").to_string());
                true
            }
            ("--lang", Some(v)) => {
                lang = v;
                true
            }
            ("-h" | "--help", _) => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            _ => false,
        };
        if !ok {
            eprintln!("dll-corpus: bad argument {a}\n{USAGE}");
            return ExitCode::FAILURE;
        }
    }
    if list {
        if categories.is_empty() {
            eprintln!("dll-corpus: --list-titles needs --category\n{USAGE}");
            return ExitCode::FAILURE;
        }
        return match list_titles(&lang, &categories) {
            Ok(n) => {
                eprintln!("dll-corpus: {n} titles");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("dll-corpus: {e}");
                ExitCode::FAILURE
            }
        };
    }
    let titles = match titles_file
        .as_deref()
        .map(std::fs::read_to_string)
        .transpose()
    {
        Ok(t) => t.map(|t| {
            t.lines()
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
                .collect::<HashSet<_>>()
        }),
        Err(e) => {
            eprintln!("dll-corpus: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut out = Output {
        w: BufWriter::new(io::stdout().lock()),
        written: 0,
        articles: 0,
        limit,
    };
    let result = from_dump(&mut out, titles.as_ref()).and_then(|()| out.w.flush());
    match result {
        Ok(()) => {
            eprintln!(
                "dll-corpus: {} articles, {} bytes",
                out.articles, out.written
            );
            ExitCode::SUCCESS
        }
        // The reader of our output went away (e.g. `head`): not an error.
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dll-corpus: {e}");
            ExitCode::FAILURE
        }
    }
}

fn from_dump<W: Write>(out: &mut Output<W>, titles: Option<&HashSet<String>>) -> io::Result<()> {
    let mut wanted = titles.map_or(usize::MAX, HashSet::len);
    for line in io::stdin().lock().split(b'\n') {
        let line = match line {
            Ok(l) => l,
            // A cut-short download ends mid-stream.
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        };
        // Index lines are short; skip them without parsing.
        if line.len() < 200 {
            continue;
        }
        let Ok(doc) = serde_json::from_slice::<Value>(&line) else {
            continue;
        };
        if doc.get("namespace").and_then(Value::as_i64).unwrap_or(0) != 0 {
            continue;
        }
        if let Some(titles) = titles {
            let title = doc.get("title").and_then(Value::as_str).unwrap_or("");
            if !titles.contains(title) {
                continue;
            }
            wanted -= 1;
        }
        if let Some(text) = doc.get("text").and_then(Value::as_str) {
            if !out.article(text)? {
                break;
            }
        }
        if wanted == 0 {
            // Every requested article found: no need to read further.
            break;
        }
    }
    Ok(())
}

struct Api {
    agent: ureq::Agent,
    url: String,
}

impl Api {
    fn get(&self, params: &[(&str, &str)]) -> io::Result<Value> {
        let mut delay = Duration::from_secs(2);
        for attempt in 0.. {
            let mut req = self
                .agent
                .get(&self.url)
                .query("format", "json")
                .query("formatversion", "2");
            for (k, v) in params {
                req = req.query(k, v);
            }
            match req.call() {
                Ok(resp) => {
                    let body = resp.into_string()?;
                    return serde_json::from_str(&body)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e));
                }
                // Back off when the server is busy, as the API etiquette asks.
                Err(ureq::Error::Status(code, _))
                    if (code == 429 || code >= 500) && attempt < 5 =>
                {
                    std::thread::sleep(delay);
                    delay *= 2;
                }
                Err(e) => return Err(io::Error::other(e.to_string())),
            }
        }
        unreachable!()
    }
}

/// Prints the article titles in the categories, one per line.
fn list_titles(lang: &str, categories: &[String]) -> io::Result<usize> {
    let api = Api {
        agent: ureq::AgentBuilder::new()
            .user_agent(USER_AGENT)
            .timeout(Duration::from_secs(60))
            .build(),
        url: format!("https://{lang}.wikipedia.org/w/api.php"),
    };
    let mut seen = HashSet::new();
    let mut out = io::stdout().lock();
    for cat in categories {
        let title = format!("Category:{cat}");
        let mut cont: Option<String> = None;
        loop {
            let mut params = vec![
                ("action", "query"),
                ("list", "categorymembers"),
                ("cmtitle", title.as_str()),
                ("cmnamespace", "0"),
                ("cmlimit", "max"),
            ];
            if let Some(c) = &cont {
                params.push(("cmcontinue", c));
            }
            let v = api.get(&params)?;
            for m in v["query"]["categorymembers"]
                .as_array()
                .into_iter()
                .flatten()
            {
                if let Some(t) = m["title"].as_str() {
                    if seen.insert(t.to_string()) {
                        writeln!(out, "{t}")?;
                    }
                }
            }
            match v["continue"]["cmcontinue"].as_str() {
                Some(c) => cont = Some(c.to_string()),
                None => break,
            }
            // Be gentle: one request a second is plenty for a title list.
            std::thread::sleep(Duration::from_secs(1));
        }
    }
    Ok(seen.len())
}
