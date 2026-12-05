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
            let k = key(f[0], f[4]);
            best.entry(k)
                .and_modify(|c| *c = (*c).min(cost))
                .or_insert(cost);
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
}
