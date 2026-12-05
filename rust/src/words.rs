//! Word costs from the Mozc dictionary: how common each (reading, surface)
//! pair is, independent of context.
//!
//! Mozc gives every dictionary entry a cost, roughly a scaled negative log
//! probability: lower is more common. DLL uses it as a candidate's own
//! frequency, which a dictionary of words knows far better than counts of
//! characters do.
//!
//! The table is stored in the compact format of [`crate::ngram`], keyed by
//! `reading\tsurface`, with cost + 1 as the count (0 means "absent").

use crate::ngram::NgramCounts;
use std::io;
use std::path::Path;

/// Mozc costs per nat of log probability (about; tuned on conversions).
pub const DEFAULT_SCALE: f64 = 500.0;

#[derive(Debug, Clone)]
pub struct WordCosts {
    table: NgramCounts,
}

fn key(reading: &str, surface: &str) -> String {
    format!("{reading}\t{surface}")
}

/// The entry itself, plus every shorter form that keeps the kanji stem and
/// part of the trailing hiragana: 決まり (きまり) also gives 決ま (きま).
/// SKK knows only the okurigana typed so far, so an okuri-ari word is looked
/// up as its stem plus that start; this way it meets every inflected form.
fn okuri_prefixes(reading: &str, surface: &str) -> Vec<(String, String)> {
    let mut out = vec![(reading.to_string(), surface.to_string())];
    let tail: Vec<char> = surface
        .chars()
        .rev()
        .take_while(|c| matches!(c, '\u{3041}'..='\u{309F}'))
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let stem = &surface[..surface.len() - tail.iter().map(|c| c.len_utf8()).sum::<usize>()];
    let tail_str: String = tail.iter().collect();
    if stem.is_empty() || !reading.ends_with(&tail_str) {
        return out;
    }
    let stem_reading = &reading[..reading.len() - tail_str.len()];
    if stem_reading.is_empty() {
        return out;
    }
    for k in 1..tail.len() {
        let t: String = tail[..k].iter().collect();
        out.push((format!("{stem_reading}{t}"), format!("{stem}{t}")));
    }
    out
}

impl WordCosts {
    pub fn load(path: &Path) -> io::Result<Self> {
        Ok(Self {
            table: NgramCounts::load(path)?,
        })
    }

    pub fn len(&self) -> usize {
        self.table.len()
    }

    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    /// The lowest cost of any entry with this reading and surface.
    pub fn cost(&self, reading: &str, surface: &str) -> Option<u32> {
        match self.table.count(&key(reading, surface)) {
            0 => None,
            c => Some(c - 1),
        }
    }

    /// Builds the table from Mozc `dictionary*.txt` lines:
    /// `reading<TAB>left id<TAB>right id<TAB>cost<TAB>surface`.
    pub fn from_mozc_lines<'a>(lines: impl IntoIterator<Item = &'a str>) -> Self {
        let mut best = std::collections::HashMap::<String, u32>::new();
        for line in lines {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 5 {
                continue;
            }
            let Ok(cost) = f[3].parse::<u32>() else {
                continue;
            };
            for (reading, surface) in okuri_prefixes(f[0], f[4]) {
                best.entry(key(&reading, &surface))
                    .and_modify(|c| *c = (*c).min(cost))
                    .or_insert(cost);
            }
        }
        let mut table = NgramCounts::new(1);
        for (k, c) in best {
            table.set(&k, c.saturating_add(1));
        }
        Self { table }
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        self.table.save_compact(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_lowest_cost_and_round_trips() {
        let w = WordCosts::from_mozc_lines([
            "かわく\t723\t723\t2956\t乾く",
            "かわく\t723\t723\t4006\t渇く",
            "きかん\t1878\t1878\t0\t期間",
            "いし\t1949\t1949\t3432\t石",
            "いし\t1851\t1851\t4298\t石",
            "broken line",
        ]);
        assert_eq!(w.cost("かわく", "乾く"), Some(2956));
        assert_eq!(w.cost("きかん", "期間"), Some(0));
        assert_eq!(w.cost("いし", "石"), Some(3432));
        assert_eq!(w.cost("いし", "意思"), None);
        let path = std::env::temp_dir().join(format!("dll-words-{}.bin", std::process::id()));
        w.save(&path).unwrap();
        let l = WordCosts::load(&path).unwrap();
        assert_eq!(l.cost("かわく", "渇く"), Some(4006));
        assert_eq!(l.cost("きかん", "期間"), Some(0));
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn inflected_forms_give_their_okuri_start() {
        let w = WordCosts::from_mozc_lines([
            "きまり\t842\t842\t3008\t決まり",
            "きまる\t837\t837\t3049\t決まる",
            "きま\t577\t577\t9314\t決ま",
        ]);
        assert_eq!(w.cost("きま", "決ま"), Some(3008));
        assert_eq!(w.cost("きまる", "決まる"), Some(3049));
        assert_eq!(w.cost("き", "決"), None);
    }
}
