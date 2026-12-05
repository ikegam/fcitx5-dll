//! Where verbs start: which verb or adjective begins right after a few
//! characters of text.
//!
//! The character model cannot tell 電池を充電 from 電池を充てる: both give
//! 池を充. This table counts, in morphologically analysed text, only the
//! places where a verb or adjective really starts, keyed by the up to three
//! characters before it (池を, 電池を). 充電 is one noun there, so 池を充 is
//! not counted for 充てる. SKK knows where the word starts: the user marked
//! it. (Counting nouns the same way made the table ten times larger and
//! did not help.)
//! Verbs are counted by their base form, cut to the kanji stem and the
//! first kana after it (入れる → 入れ, 入る → 入る, 見る → 見る), which
//! tells 入れる from 入る. SKK gives the stem and the first kana typed after
//! it, in whatever form (渇い, 渇か); [`base_keys`] turns that into the base
//! forms it can belong to.
//!
//! Keys, in the compact format of [`crate::ngram`]: `H\tV` (history H, verb
//! V) and `H\t` (verbs after H), for every history of 0 to [`HISTORY`]
//! characters.

use crate::ngram::NgramCounts;
use std::collections::HashMap;
use std::io;
use std::path::Path;

/// Characters of history before a verb.
pub const HISTORY: usize = 3;

#[derive(Debug, Clone)]
pub struct WordStarts {
    table: NgramCounts,
}

/// The key of a verb or adjective: its kanji stem and the kana right after
/// it in the text (`next`), or `None` if either is missing.
pub fn verb_key(stem: &str, next: Option<char>) -> Option<String> {
    let next = next.filter(|c| matches!(c, '\u{3041}'..='\u{3096}'))?;
    (!stem.is_empty() && self::stem(stem) == stem).then(|| format!("{stem}{next}"))
}

/// The base-form keys a candidate `stem` with okurigana starting `next`
/// can belong to, by the conjugation rules: 渇+か gives 渇く, 渇か; 入+れ
/// gives 入れ, 入る; 見+て gives 見て, 見る.
pub fn base_keys(stem: &str, next: char) -> Vec<String> {
    const ROWS: [&str; 10] = ["かきくけこ", "がぎぐげご", "さしすせそ", "たちつてと", "なにぬねの", "ばびぶべぼ", "まみむめも", "らりるれろ", "わいうえお", "あいうえお"];
    let mut ends = vec![next, 'る'];
    for row in ROWS {
        if row.contains(next) {
            ends.push(row.chars().nth(2).unwrap());
        }
    }
    match next {
        'っ' => ends.extend(['う', 'つ', 'る']),
        'い' => ends.extend(['く', 'ぐ', 'い']),
        'ん' => ends.extend(['む', 'ぶ', 'ぬ']),
        'く' | 'か' | 'け' | 'さ' => ends.push('い'),
        _ => {}
    }
    let mut keys: Vec<String> = Vec::new();
    for e in ends {
        if let Some(k) = verb_key(stem, Some(e)) {
            if !keys.contains(&k) {
                keys.push(k);
            }
        }
    }
    keys
}

/// The kanji stem of a verb or adjective surface: 充て gives 充.
pub fn stem(surface: &str) -> &str {
    let end = surface
        .char_indices()
        .find(|(_, c)| !is_kanji(*c))
        .map_or(surface.len(), |(i, _)| i);
    &surface[..end]
}

fn is_kanji(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '々')
}

/// The last `n` characters of `s` (all of it if shorter).
fn tail(s: &str, n: usize) -> &str {
    if n == 0 {
        return "";
    }
    match s.char_indices().rev().nth(n - 1) {
        Some((i, _)) => &s[i..],
        None => s,
    }
}

/// Keep a count map under `max` entries while counting a large corpus:
/// drop the rarest entries (those seen once, then twice, …) until at most
/// half of `max` remain. Totals (keys starting with a tab) are kept.
pub fn trim_counts(grams: &mut HashMap<String, u32>, max: usize) {
    let mut floor = 1;
    while grams.len() > max / 2 {
        grams.retain(|k, n| *n > floor || k.starts_with('\t'));
        floor += 1;
    }
}

/// The finished table: counts seen at least `min_count` times (totals,
/// keys starting with a tab, always), plus for every context the number of
/// different words seen after it, as `context\t*`. A key is a context and
/// a word joined by tabs; the context is its first `context_fields`
/// fields. The number of types is the Witten-Bell smoothing weight: a
/// context followed by many different words often meets a new one.
pub(crate) fn finish_counts(grams: HashMap<String, u32>, min_count: u32, context_fields: usize) -> NgramCounts {
    let mut types: HashMap<String, u32> = HashMap::new();
    for k in grams.keys() {
        let fields: Vec<&str> = k.split('\t').collect();
        if fields.len() == context_fields + 1 && !fields[context_fields].is_empty() {
            *types.entry(fields[..context_fields].join("\t")).or_default() += 1;
        }
    }
    let mut table = NgramCounts::new(1);
    for (ctx, t) in types {
        if grams.get(&format!("{ctx}\t")).or(grams.get(&ctx)).is_some_and(|&n| n >= min_count) || ctx.starts_with('\t') || ctx.is_empty() {
            table.set(&format!("{ctx}\t*"), t);
        }
    }
    for (k, n) in grams {
        if n >= min_count || k.starts_with('\t') {
            table.set(&k, n);
        }
    }
    table
}

/// Counts verb starts while building the table.
#[derive(Default)]
pub struct StartCounter {
    grams: HashMap<String, u32>,
}

impl StartCounter {
    /// A verb with key `verb` starts right after `before`.
    pub fn add(&mut self, before: &str, verb: &str) {
        let have = before.chars().count();
        for n in 0..=HISTORY.min(have) {
            let h = tail(before, n);
            for k in [format!("{h}\t{verb}"), format!("{h}\t")] {
                *self.grams.entry(k).or_default() += 1;
            }
        }
    }

    /// See [`trim_counts`].
    pub fn trim(&mut self, max: usize) {
        if self.grams.len() > max {
            trim_counts(&mut self.grams, max);
        }
    }

    pub fn merge(&mut self, other: StartCounter) {
        for (k, n) in other.grams {
            *self.grams.entry(k).or_default() += n;
        }
    }

    /// Drop counts seen fewer than `min_count` times (those without history
    /// are kept).
    pub fn finish(self, min_count: u32) -> WordStarts {
        WordStarts {
            table: finish_counts(self.grams, min_count, 1),
        }
    }
}

impl WordStarts {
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

    /// Times any of `verbs` starts after history `h`.
    fn count_any(&self, h: &str, verbs: &[String]) -> f64 {
        verbs.iter().map(|v| self.count(&format!("{h}\t{v}"))).sum()
    }

    /// How much the text `left` raises a verb or adjective starting right
    /// after it, one of the base-form keys `verbs`, in nats: log P(verb |
    /// the last characters of left) − log P(verb), each longer history
    /// smoothed toward the one below. `None` when no history was ever seen
    /// before a verb (then there is nothing to say).
    pub fn evidence(&self, left: &str, verbs: &[String]) -> Option<f64> {
        let left = left.rsplit(['\n', '\r']).next().unwrap_or("");
        let total = self.count("\t");
        // A verb the table never saw is a rare one: it starts from the
        // floor and loses wherever the history is well known.
        let p_verb = (self.count_any("", verbs) + 1.0) / (total + 1.0);
        let mut p = p_verb;
        let mut seen = false;
        for n in 1..=HISTORY.min(left.chars().count()) {
            let h = tail(left, n);
            let hc = self.count(&format!("{h}\t"));
            if hc == 0.0 {
                break;
            }
            seen = true;
            // Witten-Bell: as many pseudo-counts as different verbs seen.
            let types = self.count(&format!("{h}\t*")).max(1.0);
            p = (self.count_any(h, verbs) + types * p) / (hc + types);
        }
        seen.then(|| p.ln() - p_verb.ln())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> WordStarts {
        let mut c = StartCounter::default();
        for _ in 0..20 {
            c.add("予算を", "充て");
            c.add("映画を", "見て");
            c.add("電池を", "替え");
        }
        for _ in 0..3 {
            c.add("乾電池を", "見て");
        }
        c.finish(2)
    }

    #[test]
    fn keys() {
        assert_eq!(stem("充て"), "充");
        assert_eq!(stem("みる"), "");
        assert_eq!(verb_key("入", Some('れ')).as_deref(), Some("入れ"));
        assert_eq!(verb_key("入", Some('。')), None);
        assert_eq!(verb_key("みる", Some('て')), None);
        assert_eq!(tail("電池を", 2), "池を");
        assert_eq!(tail("を", 3), "を");
        assert_eq!(tail("を", 0), "");
    }

    fn ev(t: &WordStarts, left: &str, v: &str) -> Option<f64> {
        t.evidence(left, &[v.to_string()])
    }

    #[test]
    fn the_history_decides() {
        let t = table();
        let see = ev(&t, "蓄電池を", "見て").unwrap();
        let fill = ev(&t, "蓄電池を", "充て").unwrap();
        assert!(see > fill, "{see} {fill}");
        assert!(ev(&t, "予算を", "充て").unwrap() > ev(&t, "予算を", "見て").unwrap());
        assert_eq!(ev(&t, "ねこ", "見て"), None);
    }

    #[test]
    fn base_forms() {
        assert!(base_keys("渇", 'か').contains(&"渇く".to_string()));
        assert!(base_keys("渇", 'い').contains(&"渇く".to_string()));
        assert!(base_keys("見", 'て').contains(&"見る".to_string()));
        assert!(base_keys("入", 'れ').contains(&"入れ".to_string()));
        assert!(base_keys("高", 'く').contains(&"高い".to_string()));
    }

    #[test]
    fn trimming_drops_the_rarest() {
        let mut m: HashMap<String, u32> =
            [("a\tx", 1), ("b\tx", 2), ("c\tx", 5), ("\tx", 1)].into_iter().map(|(k, n)| (k.to_string(), n)).collect();
        trim_counts(&mut m, 4);
        assert_eq!(m.len(), 2, "{m:?}");
        assert!(m.contains_key("c\tx") && m.contains_key("\tx"));
    }

    #[test]
    fn round_trips() {
        let t = table();
        let path = std::env::temp_dir().join(format!("dll-starts-{}.bin", std::process::id()));
        t.save(&path).unwrap();
        let l = WordStarts::load(&path).unwrap();
        assert_eq!(ev(&l, "電池を", "見て"), ev(&t, "電池を", "見て"));
        std::fs::remove_file(path).ok();
    }
}
