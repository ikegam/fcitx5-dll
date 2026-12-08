//! Character n-gram language model with stupid backoff.
//!
//! The model is tokenizer-free: it counts every character k-gram
//! (1 <= k <= order) in its training text. Scoring a string under a left
//! context gives the (unnormalized) log probability that the string follows
//! that context, which is what candidate ranking needs: candidates for the
//! same reading are compared by how naturally each one continues the text
//! before the cursor.
//!
//! Two on-disk formats:
//!
//! - Text, used for the learned user model (one gram per line):
//!
//!   ```text
//!   DLLNGRAM 1
//!   order 3
//!   <gram>\t<count>
//!   ```
//!
//! - Compact binary, written by `dll-train` for base models. It is read
//!   into memory as is and searched with binary search, so a model of
//!   millions of grams loads fast and takes about its file size in memory.
//!   All integers little-endian:
//!
//!   ```text
//!   "DLLNGRMB" | version u32 = 1 | order u32 | total u64 | n u64
//!   offsets [u32; n + 1]   start of each gram in the blob
//!   counts  [u32; n]
//!   blob    grams in UTF-8, concatenated, sorted bytewise
//!   ```
//!
//! Grams containing tabs or newlines are never stored.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

pub const DEFAULT_ORDER: usize = 3;
const MAGIC: &str = "DLLNGRAM 1";
const COMPACT_MAGIC: &[u8; 8] = b"DLLNGRMB";
const COMPACT_HEADER: usize = 8 + 4 + 4 + 8 + 8;
const BACKOFF: f64 = 0.4;

/// Pseudo-count that pulls a context's estimate toward the context-free one.
const SMOOTHING: f64 = 10.0;

/// Marks the keys that hold how many different characters follow a
/// history ([`NgramCounts::set_continuations`]). A control character: text
/// never has it.
pub const CONTINUATIONS: char = '\u{1}';

/// Marks where a word starts, in a table of word starts
/// (`dll-starts -w`, `dll-train --with-context`): the history before it
/// is what came before a word, and the characters after it begin one.
pub const BOUNDARY: char = '\u{2}';

/// Read-only counts in the compact binary layout.
#[derive(Debug, Clone)]
struct Compact {
    data: Vec<u8>,
    n: usize,
}

impl Compact {
    fn u32_at(&self, pos: usize) -> u32 {
        u32::from_le_bytes(self.data[pos..pos + 4].try_into().unwrap())
    }

    fn offset(&self, i: usize) -> usize {
        self.u32_at(COMPACT_HEADER + 4 * i) as usize
    }

    fn blob_start(&self) -> usize {
        COMPACT_HEADER + 4 * (self.n + 1) + 4 * self.n
    }

    fn gram(&self, i: usize) -> &[u8] {
        let b = self.blob_start();
        &self.data[b + self.offset(i)..b + self.offset(i + 1)]
    }

    fn count_at(&self, i: usize) -> u32 {
        self.u32_at(COMPACT_HEADER + 4 * (self.n + 1) + 4 * i)
    }

    fn count(&self, gram: &str) -> u32 {
        let key = gram.as_bytes();
        let (mut lo, mut hi) = (0, self.n);
        while lo < hi {
            let mid = (lo + hi) / 2;
            match self.gram(mid).cmp(key) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return self.count_at(mid),
            }
        }
        0
    }

    fn iter(&self) -> impl Iterator<Item = (&str, u32)> {
        (0..self.n).map(|i| {
            (
                std::str::from_utf8(self.gram(i)).unwrap_or(""),
                self.count_at(i),
            )
        })
    }

    /// Checks the layout so lookups cannot index out of bounds.
    fn parse(data: Vec<u8>) -> io::Result<(Self, usize, u64)> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        if data.len() < COMPACT_HEADER || &data[..8] != COMPACT_MAGIC {
            return Err(bad("not a compact DLL n-gram file"));
        }
        let rd32 = |p: usize| u32::from_le_bytes(data[p..p + 4].try_into().unwrap());
        let rd64 = |p: usize| u64::from_le_bytes(data[p..p + 8].try_into().unwrap());
        if rd32(8) != 1 {
            return Err(bad("unsupported compact model version"));
        }
        let order = rd32(12) as usize;
        let total = rd64(16);
        let n = usize::try_from(rd64(24)).map_err(|_| bad("bad gram count"))?;
        let blob = n
            .checked_mul(8)
            .and_then(|x| x.checked_add(4 + COMPACT_HEADER))
            .filter(|&b| b <= data.len())
            .ok_or_else(|| bad("truncated compact model"))?;
        let c = Compact { data, n };
        let blob_len = c.data.len() - blob;
        let mut prev = 0;
        for i in 0..=n {
            let off = c.offset(i);
            if off < prev || off > blob_len {
                return Err(bad("corrupt compact model offsets"));
            }
            prev = off;
        }
        if order == 0 {
            return Err(bad("bad order"));
        }
        Ok((c, order, total))
    }
}

#[derive(Debug, Clone)]
enum Store {
    Map(HashMap<Box<str>, u32>),
    Compact(Compact),
    /// Read-only, without keys ([`crate::packed`]), and the number of
    /// grams of the table it was packed from.
    Packed(crate::packed::Packed, usize),
}

#[derive(Debug, Clone)]
pub struct NgramCounts {
    order: usize,
    store: Store,
    /// Total number of characters counted (sum of unigram counts).
    total: u64,
}

impl NgramCounts {
    pub fn new(order: usize) -> Self {
        assert!(order >= 1, "n-gram order must be at least 1");
        Self {
            order,
            store: Store::Map(HashMap::new()),
            total: 0,
        }
    }

    pub fn order(&self) -> usize {
        self.order
    }

    pub fn len(&self) -> usize {
        match &self.store {
            Store::Map(m) => m.len(),
            Store::Compact(c) => c.n,
            Store::Packed(_, len) => *len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn total(&self) -> u64 {
        self.total
    }

    pub fn count(&self, gram: &str) -> u32 {
        match &self.store {
            Store::Map(m) => m.get(gram).copied().unwrap_or(0),
            Store::Compact(c) => c.count(gram),
            Store::Packed(p, _) => p.count(gram),
        }
    }

    /// The counts as a mutable map, converting a compact model if needed.
    /// A packed table has no keys to convert: it starts over empty.
    fn map_mut(&mut self) -> &mut HashMap<Box<str>, u32> {
        match &self.store {
            Store::Compact(c) => {
                let m = c.iter().map(|(g, n)| (g.into(), n)).collect();
                self.store = Store::Map(m);
            }
            Store::Packed(..) => {
                self.store = Store::Map(HashMap::new());
                self.total = 0;
            }
            Store::Map(_) => {}
        }
        match &mut self.store {
            Store::Map(m) => m,
            _ => unreachable!(),
        }
    }

    /// Whether the continuations of history `h` were dropped when the
    /// table was packed: then the table knows nothing of what follows `h`,
    /// and `h` must count as never seen as a history.
    pub fn pruned_after(&self, h: &str) -> bool {
        match &self.store {
            Store::Packed(p, _) => p.flagged(h),
            _ => false,
        }
    }

    /// Whether the table keeps its keys (packed tables do not, and cannot
    /// be saved or listed).
    pub fn has_keys(&self) -> bool {
        !matches!(self.store, Store::Packed(..))
    }

    /// Every gram and its count, sorted bytewise (none for a packed table).
    pub fn entries(&self) -> Vec<(&str, u32)> {
        self.sorted()
    }

    /// Count the grams of `text`. `context` is text that came right before
    /// it: grams that start in the context and end in `text` are counted,
    /// grams entirely inside the context are not.
    pub fn add_text(&mut self, context: &str, text: &str) {
        let order = self.order;
        let ctx: Vec<char> = context.chars().collect();
        let keep = ctx.len().saturating_sub(order - 1);
        let mut chars: Vec<char> = ctx[keep..].to_vec();
        let start = chars.len();
        chars.extend(text.chars());

        let mut added = 0;
        let grams = self.map_mut();
        let mut gram = String::new();
        for end in start..chars.len() {
            if is_separator(chars[end]) {
                continue;
            }
            added += 1;
            gram.clear();
            for k in 1..=order.min(end + 1) {
                let c = chars[end + 1 - k];
                if is_separator(c) {
                    break;
                }
                gram.insert(0, c);
                if let Some(n) = grams.get_mut(gram.as_str()) {
                    *n += 1;
                } else {
                    grams.insert(gram.as_str().into(), 1);
                }
            }
        }
        self.total += added;
    }

    /// Drop grams seen fewer than `min_count` times (unigrams are kept so
    /// that the character inventory survives).
    pub fn prune(&mut self, min_count: u32) {
        self.map_mut()
            .retain(|g, c| *c >= min_count || g.chars().nth(1).is_none());
    }

    /// Set the count of `key` directly (for tables that are not n-grams,
    /// such as word costs). Does not change `total`.
    pub fn set(&mut self, key: &str, value: u32) {
        self.map_mut().insert(key.into(), value);
    }

    /// How many different characters follow each history (a gram minus its
    /// last character), counting the grams kept now.
    pub fn continuations(&self) -> HashMap<String, u32> {
        let mut out: HashMap<String, u32> = HashMap::new();
        for (g, _) in self.sorted() {
            if g.starts_with(CONTINUATIONS) {
                continue;
            }
            if let Some((i, _)) = g.char_indices().last().filter(|&(i, _)| i > 0) {
                *out.entry(g[..i].to_string()).or_default() += 1;
            }
        }
        out
    }

    /// Store the number of different characters that follow each history
    /// still in the table, under [`CONTINUATIONS`] + the history.
    pub fn set_continuations(&mut self, counts: &HashMap<String, u32>) {
        let grams = self.map_mut();
        let keep: Vec<(String, u32)> = counts
            .iter()
            .filter(|(h, _)| grams.contains_key(h.as_str()))
            .map(|(h, &n)| (format!("{CONTINUATIONS}{h}"), n))
            .collect();
        for (k, n) in keep {
            grams.insert(k.into(), n);
        }
    }

    /// The number of different characters seen after `h`, when the table
    /// keeps it (0 when it does not).
    pub fn continuations_of(&self, h: &str) -> u32 {
        self.count(&format!("{CONTINUATIONS}{h}"))
    }

    /// Keep at most `max` grams: all unigrams, then the most frequent.
    pub fn limit(&mut self, max: usize) {
        let grams = self.map_mut();
        if grams.len() <= max {
            return;
        }
        let mut counts: Vec<u32> = grams
            .iter()
            .filter(|(g, _)| g.chars().nth(1).is_some())
            .map(|(_, &c)| c)
            .collect();
        let unigrams = grams.len() - counts.len();
        let room = max.saturating_sub(unigrams);
        if room >= counts.len() {
            return;
        }
        // Count of the room-th most frequent gram; ties at it are dropped
        // so the result never exceeds max.
        counts.sort_unstable_by(|a, b| b.cmp(a));
        let cut = counts[room];
        grams.retain(|g, c| *c > cut || g.chars().nth(1).is_none());
    }

    /// Write the text format (used for the learned model).
    pub fn save(&self, path: &Path) -> io::Result<()> {
        self.keys_needed()?;
        write_atomic(path, |w| {
            writeln!(w, "{MAGIC}")?;
            writeln!(w, "order {}", self.order)?;
            for (g, c) in self.sorted() {
                writeln!(w, "{g}\t{c}")?;
            }
            Ok(())
        })
    }

    /// Write the compact binary format (used for base models).
    pub fn save_compact(&self, path: &Path) -> io::Result<()> {
        self.keys_needed()?;
        let grams = self.sorted();
        let too_big = || io::Error::new(io::ErrorKind::InvalidInput, "model too large");
        write_atomic(path, |w| {
            w.write_all(COMPACT_MAGIC)?;
            w.write_all(&1u32.to_le_bytes())?;
            w.write_all(&(self.order as u32).to_le_bytes())?;
            w.write_all(&self.total.to_le_bytes())?;
            w.write_all(&(grams.len() as u64).to_le_bytes())?;
            let mut off: u32 = 0;
            w.write_all(&off.to_le_bytes())?;
            for (g, _) in &grams {
                off = off.checked_add(g.len() as u32).ok_or_else(too_big)?;
                w.write_all(&off.to_le_bytes())?;
            }
            for (_, c) in &grams {
                w.write_all(&c.to_le_bytes())?;
            }
            for (g, _) in &grams {
                w.write_all(g.as_bytes())?;
            }
            Ok(())
        })
    }

    fn keys_needed(&self) -> io::Result<()> {
        if self.has_keys() {
            Ok(())
        } else {
            Err(io::Error::new(io::ErrorKind::Unsupported, "a packed table has no keys to save"))
        }
    }

    /// Grams sorted bytewise.
    fn sorted(&self) -> Vec<(&str, u32)> {
        let mut v: Vec<(&str, u32)> = match &self.store {
            Store::Map(m) => m.iter().map(|(g, &c)| (&**g, c)).collect(),
            Store::Compact(c) => c.iter().collect(),
            Store::Packed(..) => Vec::new(),
        };
        v.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        v
    }

    /// Load either format.
    pub fn load(path: &Path) -> io::Result<Self> {
        let mut head = [0u8; 8];
        {
            use std::io::Read;
            let mut f = File::open(path)?;
            let n = f.read(&mut head)?;
            if n == 8 && &head == crate::packed::MAGIC {
                drop(f);
                let (p, order, total, len) = crate::packed::Packed::parse(crate::packed::Bytes::map(path)?)?;
                return Ok(Self {
                    order,
                    store: Store::Packed(p, len),
                    total,
                });
            }
            if n == 8 && &head == COMPACT_MAGIC {
                drop(f);
                let (c, order, total) = Compact::parse(std::fs::read(path)?)?;
                return Ok(Self {
                    order,
                    store: Store::Compact(c),
                    total,
                });
            }
        }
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
        let mut total = 0;
        let grams = m.map_mut();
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
                total += u64::from(c);
            }
            grams.insert(g.into(), c);
        }
        m.total = total;
        Ok(m)
    }
}

fn write_atomic(
    path: &Path,
    body: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let tmp = path.with_extension("tmp");
    {
        let mut w = BufWriter::new(File::create(&tmp)?);
        body(&mut w)?;
        w.flush()?;
    }
    std::fs::rename(tmp, path)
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

    /// Whether the base model knows how many different characters follow
    /// its histories (`dll-train --continuations`).
    pub fn has_continuations(&self) -> bool {
        self.base.continuations_of("の") > 0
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

    /// How much `left` raises the score of `text`: the evidence that the
    /// two belong together, in nats.
    ///
    /// For each character of `text`, its score with a history reaching
    /// into `left` is compared with its score using only the characters of
    /// `text` before it. When no n-gram crosses the boundary the result is
    /// exactly 0, whatever the lengths of `left` and `text`. Only text
    /// after the last line break of `left` is used.
    pub fn association(&self, left: &str, text: &str) -> f64 {
        let left = left.rsplit(['\n', '\r']).next().unwrap_or("");
        let n = self.order();
        let left: Vec<char> = left.chars().filter(|c| !is_separator(*c)).collect();
        let left = &left[left.len().saturating_sub(n - 1)..];
        let text: Vec<char> = text.chars().collect();
        let mut gain = 0.0;
        for (i, &c) in text.iter().enumerate() {
            if is_separator(c) {
                break;
            }
            let own = &text[i.saturating_sub(n - 1)..i];
            let from_left = (n - 1).saturating_sub(own.len()).min(left.len());
            if from_left == 0 {
                break;
            }
            let mut hist: Vec<char> = left[left.len() - from_left..].to_vec();
            hist.extend_from_slice(own);
            // Only histories that include a character of `left` count.
            // Backing off to a shorter one is charged as usual once a match
            // is found (a match on more context is stronger evidence), but
            // not when none is: then there is no evidence either way.
            // Interpolate from the context-free estimate up through ever
            // longer histories that reach into the left context: each level
            // is smoothed toward the one below, so a few sightings say
            // little, and a well-seen history that never continues with `c`
            // (で射 but no で射れ) counts against it. Unseen histories leave
            // the estimate as it is, so no context means no evidence.
            let own_score = self.char_score(own, c);
            let mut p = own_score.exp();
            for skip in (0..from_left).rev() {
                let h: String = hist[skip..].iter().collect();
                let mut gram = h.clone();
                gram.push(c);
                let gc = self.count(&gram);
                // A history whose continuations the packed base model
                // dropped says nothing: only learned counts are left.
                let hc = if self.base.pruned_after(&h) {
                    self.user_weight * f64::from(self.user.count(&h))
                } else {
                    self.count(&h)
                }
                .max(gc);
                if hc > 0.0 {
                    // How far to trust the history: a fixed pseudo-count
                    // treats every history alike, so a well-seen one that
                    // never continues with `c` looked like strong evidence
                    // against it even when it is followed by thousands of
                    // different characters (々: 48,000 times, 々情 never).
                    // With the number of different followers (Witten-Bell),
                    // never seeing `c` after such a history costs little.
                    let k = match self.base.continuations_of(&h) {
                        0 => SMOOTHING,
                        t => f64::from(t),
                    };
                    p = (gc + k * p) / (hc + k);
                }
            }
            gain += p.ln() - own_score;
        }
        gain
    }

    pub fn learn(&mut self, context: &str, text: &str) {
        self.user.add_text(context, text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_history_followed_by_many_characters_says_little_by_absence() {
        // 々 is followed by many different characters, never by 情.
        let mut base = NgramCounts::new(3);
        let followers = "なとにのはをもがでや人時日年月国城上下中";
        for (i, c) in followers.chars().enumerate() {
            for _ in 0..(5 + i * 3) {
                base.add_text("", &format!("色々{c}。"));
            }
        }
        base.add_text("", "情報。情報。情報。");
        let plain = LanguageModel::new(base.clone(), NgramCounts::new(3), 4.0);
        let follow = base.continuations();
        base.set_continuations(&follow);
        assert_eq!(base.continuations_of("々"), followers.chars().count() as u32);
        let wb = LanguageModel::new(base, NgramCounts::new(3), 4.0);
        assert!(!plain.has_continuations() && wb.has_continuations());
        let (fixed, diverse) = (plain.association("色々", "情報"), wb.association("色々", "情報"));
        assert!(fixed < diverse && diverse < 0.0, "{fixed} {diverse}");
        // What was seen still counts as before.
        assert!(wb.association("色々", "な") > 0.0);
    }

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
    fn association_is_zero_without_evidence() {
        let mut lm = LanguageModel::empty();
        lm.learn("", "今日は晴れ。");
        // Neither word was ever seen after 。, so both lose the same,
        // however long they are; with no context nothing changes at all.
        assert_eq!(lm.association("。", "頭"), lm.association("。", "神戸"));
        assert_eq!(lm.association("", "神戸"), 0.0);
        assert_eq!(lm.association("ゑ", "神戸"), 0.0);
    }

    #[test]
    fn association_rewards_seen_continuations() {
        let mut base = NgramCounts::new(3);
        base.add_text("", "喉が渇く。喉が渇いた。洗濯物が乾く。");
        let lm = LanguageModel::new(base, NgramCounts::new(3), 4.0);
        assert!(lm.association("喉が", "渇く") > lm.association("喉が", "乾く"));
        assert!(lm.association("物が", "乾く") > lm.association("物が", "渇く"));
        // Text before a line break is not context.
        assert_eq!(lm.association("喉が\n", "渇く"), 0.0);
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
    fn compact_round_trip() {
        let mut m = NgramCounts::new(3);
        m.add_text("", "今日は晴れ。明日も晴れ。");
        let dir = std::env::temp_dir().join(format!("dll-compact-{}", std::process::id()));
        let path = dir.join("m.bin");
        m.save_compact(&path).unwrap();
        let l = NgramCounts::load(&path).unwrap();
        assert!(matches!(l.store, Store::Compact(_)));
        assert_eq!(l.order(), 3);
        assert_eq!(l.total(), m.total());
        assert_eq!(l.len(), m.len());
        for g in ["晴", "晴れ", "は晴れ", "明日も", "。"] {
            assert_eq!(l.count(g), m.count(g), "{g}");
        }
        assert_eq!(l.count("雨"), 0);
        assert_eq!(l.count(""), 0);
        // Truncated files are rejected, not read out of bounds.
        let data = std::fs::read(&path).unwrap();
        std::fs::write(&path, &data[..data.len() / 2]).unwrap();
        assert!(NgramCounts::load(&path).is_err());
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn limit_keeps_unigrams_and_frequent_grams() {
        let mut m = NgramCounts::new(2);
        m.add_text("", "ああああいう");
        // Unigrams あ い う, bigrams ああ(3) あい(1) いう(1).
        m.limit(4);
        assert_eq!(m.count("ああ"), 3);
        assert_eq!(m.count("あい"), 0);
        assert_eq!(m.count("う"), 1);
        assert!(m.len() <= 4);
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

    #[test]
    fn a_packed_model_scores_as_the_original() {
        let mut m = NgramCounts::new(3);
        for _ in 0..3 {
            m.add_text("", "喉が渇く。喉が渇いた。洗濯物が乾く。髪が乾いた。期間は長い。");
        }
        let dir = std::env::temp_dir().join(format!("dll-ngram-packed-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.bin");
        let opts = crate::packed::Options { extra_bits: 20, ..Default::default() };
        crate::packed::write(&path, m.order(), m.total(), m.len(), &m.entries(), opts).unwrap();
        let p = NgramCounts::load(&path).unwrap();
        assert!(!p.has_keys());
        assert_eq!((p.order(), p.total(), p.len()), (m.order(), m.total(), m.len()));
        assert!(p.save(&dir.join("x")).is_err());
        let a = LanguageModel::new(m, NgramCounts::new(3), 4.0);
        let b = LanguageModel::new(p, NgramCounts::new(3), 4.0);
        for (left, text) in [("喉が", "渇く"), ("洗濯物が", "乾く"), ("髪が", "渇いた"), ("", "期間")] {
            assert_eq!(a.association(left, text), b.association(left, text), "{left}{text}");
            assert_eq!(a.score(left, text), b.score(left, text), "{left}{text}");
        }
        std::fs::remove_dir_all(dir).ok();
    }
}
