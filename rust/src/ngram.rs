//! Character n-gram language model with stupid backoff.
//!
//! The model is tokenizer-free: it counts every character k-gram
//! (1 <= k <= order) in its training text. Scoring a string under a left
//! context gives the (unnormalized) log probability that the string follows
//! that context, which is what candidate ranking needs: candidates for the
//! same reading are compared by how naturally each one continues the text
//! before the cursor.
//!
//! On-disk format (UTF-8 text, one gram per line):
//!
//! ```text
//! DLLNGRAM 1
//! order 3
//! <gram>\t<count>
//! ```
//!
//! Grams containing tabs or newlines are never stored.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

pub const DEFAULT_ORDER: usize = 3;
const MAGIC: &str = "DLLNGRAM 1";
const BACKOFF: f64 = 0.4;

#[derive(Debug, Clone)]
pub struct NgramCounts {
    order: usize,
    grams: HashMap<Box<str>, u32>,
    /// Total number of characters counted (sum of unigram counts).
    total: u64,
}

impl NgramCounts {
    pub fn new(order: usize) -> Self {
        assert!(order >= 1, "n-gram order must be at least 1");
        Self {
            order,
            grams: HashMap::new(),
            total: 0,
        }
    }

    pub fn order(&self) -> usize {
        self.order
    }

    pub fn len(&self) -> usize {
        self.grams.len()
    }

    pub fn is_empty(&self) -> bool {
        self.grams.is_empty()
    }

    pub fn total(&self) -> u64 {
        self.total
    }

    pub fn count(&self, gram: &str) -> u32 {
        self.grams.get(gram).copied().unwrap_or(0)
    }

    /// Count the grams of `text`. `context` is text that came right before
    /// it: grams that start in the context and end in `text` are counted,
    /// grams entirely inside the context are not.
    pub fn add_text(&mut self, context: &str, text: &str) {
        let ctx: Vec<char> = context.chars().collect();
        let keep = ctx.len().saturating_sub(self.order - 1);
        let mut chars: Vec<char> = ctx[keep..].to_vec();
        let start = chars.len();
        chars.extend(text.chars());

        for end in start..chars.len() {
            if is_separator(chars[end]) {
                continue;
            }
            self.total += 1;
            let mut gram = String::new();
            for k in 1..=self.order.min(end + 1) {
                let c = chars[end + 1 - k];
                if is_separator(c) {
                    break;
                }
                gram.insert(0, c);
                *self.grams.entry(gram.as_str().into()).or_insert(0) += 1;
            }
        }
    }

    /// Drop grams seen fewer than `min_count` times (unigrams are kept so
    /// that the character inventory survives).
    pub fn prune(&mut self, min_count: u32) {
        self.grams
            .retain(|g, c| *c >= min_count || g.chars().nth(1).is_none());
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("tmp");
        {
            let mut w = BufWriter::new(File::create(&tmp)?);
            writeln!(w, "{MAGIC}")?;
            writeln!(w, "order {}", self.order)?;
            let mut grams: Vec<_> = self.grams.iter().collect();
            grams.sort();
            for (g, c) in grams {
                writeln!(w, "{g}\t{c}")?;
            }
            w.flush()?;
        }
        std::fs::rename(tmp, path)
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let r = BufReader::new(File::open(path)?);
        let mut lines = r.lines();
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        if lines.next().transpose()?.as_deref() != Some(MAGIC) {
            return Err(bad("not a DLL n-gram file"));
        }
        let order = lines
            .next()
            .transpose()?
            .and_then(|l| l.strip_prefix("order ").and_then(|n| n.parse().ok()))
            .filter(|&n: &usize| n >= 1)
            .ok_or_else(|| bad("missing order line"))?;
        let mut m = Self::new(order);
        for line in lines {
            let line = line?;
            let Some((g, c)) = line.rsplit_once('\t') else {
                continue;
            };
            let Ok(c) = c.parse::<u32>() else { continue };
            if g.is_empty() || g.chars().count() > order {
                continue;
            }
            if g.chars().nth(1).is_none() {
                m.total += u64::from(c);
            }
            m.grams.insert(g.into(), c);
        }
        Ok(m)
    }
}

fn is_separator(c: char) -> bool {
    c == '\n' || c == '\r' || c == '\t'
}

/// A base model (trained offline, read-only) combined with a user model
/// that learns from what the user commits. User counts are multiplied by
/// `user_weight` so personal habits win over the corpus.
#[derive(Debug, Clone)]
pub struct LanguageModel {
    pub base: NgramCounts,
    pub user: NgramCounts,
    pub user_weight: f64,
}

impl LanguageModel {
    pub fn new(base: NgramCounts, user: NgramCounts, user_weight: f64) -> Self {
        Self {
            base,
            user,
            user_weight,
        }
    }

    pub fn empty() -> Self {
        Self::new(
            NgramCounts::new(DEFAULT_ORDER),
            NgramCounts::new(DEFAULT_ORDER),
            4.0,
        )
    }

    pub fn order(&self) -> usize {
        self.base.order.max(self.user.order)
    }

    fn count(&self, gram: &str) -> f64 {
        f64::from(self.base.count(gram)) + self.user_weight * f64::from(self.user.count(gram))
    }

    fn total(&self) -> f64 {
        self.base.total as f64 + self.user_weight * self.user.total as f64
    }

    /// Log score of `c` after the history `h` (at most order-1 chars).
    fn char_score(&self, h: &[char], c: char) -> f64 {
        let mut penalty = 0.0;
        for skip in 0..h.len() {
            let hist: String = h[skip..].iter().collect();
            let mut gram = hist.clone();
            gram.push(c);
            let gc = self.count(&gram);
            if gc > 0.0 {
                // Learned text counts grams that cross from its context
                // into it, but not the context's own grams, so the history
                // can have a lower count than the gram.
                let hc = self.count(&hist).max(gc);
                return penalty + (gc / hc).ln();
            }
            penalty += BACKOFF.ln();
        }
        // Unigram with add-one smoothing; unseen characters get a floor.
        let mut buf = [0u8; 4];
        let uc = self.count(c.encode_utf8(&mut buf));
        let vocab = (self.base.len() + self.user.len()).max(1) as f64;
        penalty + ((uc + 1.0) / (self.total() + vocab)).ln()
    }

    /// Log score of `text` following `context`.
    pub fn score(&self, context: &str, text: &str) -> f64 {
        let n = self.order();
        let mut hist: Vec<char> = context.chars().filter(|c| !is_separator(*c)).collect();
        let keep = hist.len().saturating_sub(n - 1);
        hist.drain(..keep);
        let mut total = 0.0;
        for c in text.chars() {
            if is_separator(c) {
                hist.clear();
                continue;
            }
            total += self.char_score(&hist, c);
            hist.push(c);
            if hist.len() > n - 1 {
                hist.remove(0);
            }
        }
        total
    }

    pub fn learn(&mut self, context: &str, text: &str) {
        self.user.add_text(context, text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_grams_up_to_order() {
        let mut m = NgramCounts::new(3);
        m.add_text("", "あいう");
        for g in ["あ", "い", "う", "あい", "いう", "あいう"] {
            assert_eq!(m.count(g), 1, "{g}");
        }
        assert_eq!(m.total(), 3);
    }

    #[test]
    fn context_grams_span_boundary_only() {
        let mut m = NgramCounts::new(3);
        m.add_text("xyあ", "い");
        assert_eq!(m.count("あい"), 1);
        assert_eq!(m.count("yあい"), 1);
        assert_eq!(m.count("あ"), 0);
        assert_eq!(m.total(), 1);
    }

    #[test]
    fn newline_breaks_grams() {
        let mut m = NgramCounts::new(3);
        m.add_text("", "あ\nい");
        assert_eq!(m.count("あ\nい"), 0);
        assert_eq!(m.count("あい"), 0);
        assert_eq!(m.total(), 2);
    }

    #[test]
    fn context_decides_homophones() {
        let mut base = NgramCounts::new(3);
        base.add_text("", "喉が渇く。喉が渇いた。洗濯物が乾く。髪が乾いた。");
        let lm = LanguageModel::new(base, NgramCounts::new(3), 4.0);
        assert!(lm.score("喉が", "渇く") > lm.score("喉が", "乾く"));
        assert!(lm.score("濯物が", "乾く") > lm.score("濯物が", "渇く"));
    }

    #[test]
    fn user_model_overrides_base() {
        let mut base = NgramCounts::new(3);
        base.add_text("", "期間は長い。期間は長い。");
        let mut lm = LanguageModel::new(base, NgramCounts::new(3), 4.0);
        assert!(lm.score("", "期間") > lm.score("", "機関"));
        lm.learn("", "機関");
        lm.learn("", "機関");
        assert!(lm.score("", "機関") > lm.score("", "期間"));
    }

    #[test]
    fn save_and_load_round_trip() {
        let mut m = NgramCounts::new(3);
        m.add_text("", "今日は晴れ");
        let dir = std::env::temp_dir().join(format!("dll-ngram-{}", std::process::id()));
        let path = dir.join("m.ngram");
        m.save(&path).unwrap();
        let l = NgramCounts::load(&path).unwrap();
        assert_eq!(l.order(), 3);
        assert_eq!(l.total(), m.total());
        assert_eq!(l.count("日は晴"), 1);
        std::fs::remove_dir_all(dir).ok();
    }
}
