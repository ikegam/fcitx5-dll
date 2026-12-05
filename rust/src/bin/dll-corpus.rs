//! Collect plain Japanese text for `dll-train`: one article per line,
//! whitespace collapsed.
//!
//! From Wikipedia categories, through the MediaWiki API (recommended: the
//! featured and good articles are carefully written and reviewed):
//!
//! ```text
//! dll-corpus --category 秀逸な記事 --category 良質な記事 > corpus.txt
//! ```
//!
//! From a CirrusSearch content dump on standard input:
//!
//! ```text
//! curl -sL https://dumps.wikimedia.org/other/cirrussearch/DATE/jawiki-DATE-cirrussearch-content.json.gz \
//!   | gzip -dc | dll-corpus --limit 400M > corpus.txt
//! ```
//!
//! `--limit` stops after that many bytes of output in either mode.

use serde_json::Value;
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
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let value = args.next();
        let ok = match (a.as_str(), value) {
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
    let mut out = Output {
        w: BufWriter::new(io::stdout().lock()),
        written: 0,
        articles: 0,
        limit,
    };
    let result = if categories.is_empty() {
        from_dump(&mut out)
    } else {
        from_categories(&mut out, &lang, &categories)
    }
    .and_then(|()| out.w.flush());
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

fn from_dump<W: Write>(out: &mut Output<W>) -> io::Result<()> {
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
        if let Some(text) = doc.get("text").and_then(Value::as_str) {
            if !out.article(text)? {
                break;
            }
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

fn from_categories<W: Write>(
    out: &mut Output<W>,
    lang: &str,
    categories: &[String],
) -> io::Result<()> {
    let api = Api {
        agent: ureq::AgentBuilder::new()
            .user_agent(USER_AGENT)
            .timeout(Duration::from_secs(60))
            .build(),
        url: format!("https://{lang}.wikipedia.org/w/api.php"),
    };
    // Collect titles first, so an article in both categories is fetched once.
    let mut titles: Vec<String> = Vec::new();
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
                    if !titles.iter().any(|x| x == t) {
                        titles.push(t.to_string());
                    }
                }
            }
            match v["continue"]["cmcontinue"].as_str() {
                Some(c) => cont = Some(c.to_string()),
                None => break,
            }
        }
        eprintln!("dll-corpus: {title}: {} articles so far", titles.len());
    }
    // Requests go one at a time, as Wikimedia asks of API clients.
    for (i, title) in titles.iter().enumerate() {
        let v = api.get(&[
            ("action", "query"),
            ("prop", "extracts"),
            ("explaintext", "1"),
            ("exsectionformat", "plain"),
            ("redirects", "1"),
            ("titles", title),
        ])?;
        let text = v["query"]["pages"][0]["extract"].as_str().unwrap_or("");
        if !out.article(text)? {
            break;
        }
        if (i + 1) % 100 == 0 {
            eprintln!(
                "dll-corpus: {}/{} articles, {} bytes",
                i + 1,
                titles.len(),
                out.written
            );
        }
    }
    Ok(())
}
