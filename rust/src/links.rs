//! Word links: which word follows a given word and particle.
//!
//! Characters cannot tell 本が厚い from 日本が暑い (both end in 本が), nor
//! see that 法律 goes with 施行 and オリンピック with 聖火. This table counts,
//! in morphologically analysed text, a word, the particle after it and the
//! word after that: 法律・を・施行, 本・が・厚い, よい・・文 (an adjective
//! right before a noun, with no particle).
//!
//! The first word is a noun (the whole compound and its last part) or an
//! adjective; the second a noun as written, or a verb or adjective by its
//! base-form key ([`crate::starts::verb_key`]).
//!
//! Keys, in the compact format of [`crate::ngram`]: `W\tP\tX`, `W\tP`,
//! `\tP\tX` and `\tP`.

use crate::ngram::NgramCounts;
use std::collections::HashMap;
use std::io;
use std::path::Path;

/// Particles that link two words, longest first. The empty particle (an
/// adjective right before a noun) is tried last.
pub const PARTICLES: [&str; 13] = ["から", "まで", "より", "の", "を", "が", "に", "で", "と", "へ", "は", "も", ""];
/// Longest first word looked up, in characters.
pub const MAX_WORD: usize = 8;

#[derive(Debug, Clone)]
pub struct WordLinks {
    table: NgramCounts,
}

/// Counts links while building the table.
#[derive(Default)]
pub struct LinkCounter {
    grams: HashMap<String, u32>,
}

impl LinkCounter {
    pub fn add(&mut self, word: &str, particle: &str, next: &str) {
        for k in [
            format!("{word}\t{particle}\t{next}"),
            format!("{word}\t{particle}"),
            format!("\t{particle}\t{next}"),
            format!("\t{particle}"),
        ] {
            *self.grams.entry(k).or_default() += 1;
        }
    }

    /// See [`crate::starts::trim_counts`].
    pub fn trim(&mut self, max: usize) {
        if self.grams.len() > max {
            crate::starts::trim_counts(&mut self.grams, max);
        }
    }

    pub fn merge(&mut self, other: LinkCounter) {
        for (k, n) in other.grams {
            *self.grams.entry(k).or_default() += n;
        }
    }

    /// Drop counts seen fewer than `min_count` times (the particle-only
    /// ones are kept).
    pub fn finish(self, min_count: u32) -> WordLinks {
        WordLinks {
            table: crate::starts::finish_counts(self.grams, min_count, 2),
        }
    }
}

impl WordLinks {
    pub fn load(path: &Path) -> io::Result<Self> {
        Ok(Self {
            table: NgramCounts::load(path)?,
        })
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        self.table.save_compact(path)
    }

    pub fn len(&self) -> usize {
        self.table.len()
    }

    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    fn count(&self, key: &str) -> f64 {
        f64::from(self.table.count(key))
    }

    fn count_any(&self, prefix: &str, next: &[String]) -> f64 {
        next.iter().map(|x| self.count(&format!("{prefix}\t{x}"))).sum()
    }

    /// The word and particle `left` ends with: the longest word the table
    /// knows before the particle it ends with (or none). Look it up once per
    /// conversion and pass it to [`WordLinks::evidence`].
    pub fn frame<'a>(&self, left: &'a str) -> Option<(&'a str, &'a str)> {
        let left = left.rsplit(['\n', '\r']).next().unwrap_or("");
        for particle in PARTICLES {
            let Some(before) = left.strip_suffix(particle) else {
                continue;
            };
            let starts: Vec<usize> = before.char_indices().map(|(i, _)| i).collect();
            let found = starts
                .iter()
                .rev()
                .take(MAX_WORD)
                .rev()
                .map(|&i| &before[i..])
                .find(|w| self.count(&format!("{w}\t{particle}")) > 0.0);
            if let Some(w) = found {
                return Some((w, particle));
            }
        }
        None
    }

    /// How much the word and particle of `frame` raise the next word, one
    /// of the keys `next`, in nats: log P(next | word, particle) − log
    /// P(next | particle), smoothed toward the latter. A word seen in the
    /// frame but never with any candidate moves all candidates alike.
    pub fn evidence(&self, (word, particle): (&str, &str), next: &[String]) -> f64 {
        let pc = self.count(&format!("\t{particle}"));
        let p_particle = (self.count_any(&format!("\t{particle}"), next) + 1.0) / (pc + 1.0);
        let wc = self.count(&format!("{word}\t{particle}"));
        // Witten-Bell: as many pseudo-counts as different words seen after
        // this word and particle.
        let types = self.count(&format!("{word}\t{particle}\t*")).max(1.0);
        let p = (self.count_any(&format!("{word}\t{particle}"), next) + types * p_particle) / (wc + types);
        p.ln() - p_particle.ln()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> WordLinks {
        let mut c = LinkCounter::default();
        for _ in 0..20 {
            c.add("法律", "を", "施行");
            c.add("日本", "が", "暑い");
            c.add("本", "が", "厚い");
            c.add("よい", "", "文");
            c.add("言い", "", "分");
        }
        c.add("法律", "を", "思考");
        c.finish(2)
    }

    fn ev(t: &WordLinks, left: &str, x: &str) -> Option<f64> {
        t.frame(left).map(|f| t.evidence(f, &[x.to_string()]))
    }

    #[test]
    fn the_word_decides() {
        let t = table();
        assert!(ev(&t, "法律を", "施行").unwrap() > ev(&t, "法律を", "思考").unwrap());
        assert!(ev(&t, "この本が", "厚い").unwrap() > ev(&t, "この本が", "暑い").unwrap());
        assert!(ev(&t, "日本が", "暑い").unwrap() > ev(&t, "日本が", "厚い").unwrap());
        assert!(ev(&t, "もっとよい", "文").unwrap() > ev(&t, "もっとよい", "分").unwrap());
        assert_eq!(ev(&t, "ねこ", "文"), None);
    }

    #[test]
    fn round_trips() {
        let t = table();
        let path = std::env::temp_dir().join(format!("dll-links-{}.bin", std::process::id()));
        t.save(&path).unwrap();
        let l = WordLinks::load(&path).unwrap();
        assert_eq!(ev(&l, "法律を", "施行"), ev(&t, "法律を", "施行"));
        std::fs::remove_file(path).ok();
    }
}
