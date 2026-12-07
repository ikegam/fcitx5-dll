//! Packed tables: counts looked up by a hash of the key, without the keys.
//!
//! A table that is only ever asked "how many times did this key occur?"
//! does not need its keys, only a fingerprint long enough that a key it
//! never saw rarely matches one it did. The fingerprints (the top bits of
//! a 64-bit hash) are kept sorted in Elias-Fano form: the high bits, as
//! many as log2 of the entry count, are written in unary, about two bits
//! an entry; the low `low_bits` are stored with a short code for the
//! count. Codes index a small codebook of counts. An entry takes about
//! `low_bits + val_bits + 2` bits, under three bytes, where the compact
//! format of [`crate::ngram`] takes eight plus the key.
//!
//! A key that was not stored matches some stored one with probability
//! about `2^-extra_bits` (12 by default: once in 4,096 lookups), and then
//! reads that entry's count.
//!
//! All integers little-endian:
//!
//! ```text
//! "DLLNGRMH" | version u32 = 2 | order u32 | total u64 | len u64 | n u64
//! low_bits u8 | val_bits u8 | high_bits u8 | 0 u8 | codebook_len u32
//! codebook [u32; codebook_len]
//! unary    [u64; (n + 2^high_bits + 63) / 64]: for each high value in
//!          order, a 1 per entry with it, then a 0
//! entries  n × (low_bits of the fingerprint, then val_bits code), LSB
//!          first, sorted by fingerprint, padded with 8 zero bytes
//! ```
//!
//! `len` is the number of grams of the table it was made from (the
//! language model uses it for smoothing), `n` the number stored.
//!
//! A count may carry a flag ([`FLAG`], the top bit of its codebook
//! value): the character model sets it on a history whose continuations
//! were dropped.

use std::io::{self, Write};
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"DLLNGRMH";
const VERSION: u32 = 2;
/// The flag bit of a value.
pub const FLAG: u32 = 1 << 31;
const HEADER: usize = 8 + 4 + 4 + 8 + 8 + 8 + 4 + 4;
/// Every this many zeros of the unary part, its position is sampled.
const SAMPLE: usize = 256;

/// The stable 64-bit hash of a key (FNV-1a, then the SplitMix64 finalizer
/// to spread FNV's weak high bits).
pub fn hash(key: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in key {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// The bytes of a table: read into memory, or mapped from its file so
/// only the pages lookups touch are resident (and the kernel may drop them).
#[derive(Debug, Clone)]
pub enum Bytes {
    Owned(Vec<u8>),
    Mapped(std::sync::Arc<memmap2::Mmap>),
}

impl std::ops::Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Owned(v) => v,
            Bytes::Mapped(m) => m,
        }
    }
}

impl From<Vec<u8>> for Bytes {
    fn from(v: Vec<u8>) -> Self {
        Bytes::Owned(v)
    }
}

impl Bytes {
    /// Map `path` read-only. Tables are replaced by rename, never
    /// rewritten in place, so the mapping stays valid.
    pub fn map(path: &std::path::Path) -> io::Result<Self> {
        let f = std::fs::File::open(path)?;
        // SAFETY: the file is only ever replaced by rename (see `write`).
        let m = unsafe { memmap2::Mmap::map(&f)? };
        #[cfg(unix)]
        m.advise(memmap2::Advice::Random).ok();
        Ok(Bytes::Mapped(std::sync::Arc::new(m)))
    }
}

#[derive(Debug, Clone)]
pub struct Packed {
    data: Bytes,
    n: usize,
    low_bits: u32,
    val_bits: u32,
    high_bits: u32,
    codebook: Vec<u32>,
    unary_at: usize,
    entries_at: usize,
    /// Position of every SAMPLE-th zero of the unary part.
    samples: Vec<u32>,
}

fn bad(m: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.to_string())
}

impl Packed {
    /// Checks the layout; returns the table, its order, total and len.
    pub fn parse(data: impl Into<Bytes>) -> io::Result<(Self, usize, u64, usize)> {
        let data: Bytes = data.into();
        if data.len() < HEADER || &data[..8] != MAGIC {
            return Err(bad("not a packed DLL table"));
        }
        let rd32 = |p: usize| u32::from_le_bytes(data[p..p + 4].try_into().unwrap());
        let rd64 = |p: usize| u64::from_le_bytes(data[p..p + 8].try_into().unwrap());
        if rd32(8) != VERSION {
            return Err(bad("unsupported packed table version"));
        }
        let order = rd32(12) as usize;
        let total = rd64(16);
        let len = usize::try_from(rd64(24)).map_err(|_| bad("bad len"))?;
        let n = usize::try_from(rd64(32)).map_err(|_| bad("bad entry count"))?;
        let (low_bits, val_bits, high_bits) = (data[40] as u32, data[41] as u32, data[42] as u32);
        let k = rd32(44) as usize;
        if order == 0 || low_bits == 0 || low_bits + val_bits > 56 || high_bits > 32 || k > 1 << val_bits {
            return Err(bad("bad packed table header"));
        }
        let buckets = 1usize << high_bits;
        let unary_bits = n.checked_add(buckets).ok_or_else(|| bad("bad entry count"))?;
        let unary_words = unary_bits.div_ceil(64);
        let unary_at = HEADER + 4 * k;
        let entries_at = unary_at + 8 * unary_words;
        let bits = (n as u128) * u128::from(low_bits + val_bits);
        let need = entries_at as u128 + bits.div_ceil(8) + 8;
        if (data.len() as u128) < need {
            return Err(bad("truncated packed table"));
        }
        let codebook = (0..k).map(|i| rd32(HEADER + 4 * i)).collect();
        let mut p = Packed {
            data,
            n,
            low_bits,
            val_bits,
            high_bits,
            codebook,
            unary_at,
            entries_at,
            samples: Vec::new(),
        };
        // Sample the zeros, and check there is one per high value and a
        // one per entry, so lookups stay in bounds.
        let (mut zeros, mut ones) = (0usize, 0usize);
        for w in 0..unary_words {
            let valid = (unary_bits - 64 * w).min(64);
            let mask = if valid == 64 { !0 } else { (1u64 << valid) - 1 };
            let word = p.unary(w);
            ones += (word & mask).count_ones() as usize;
            let mut z = !word & mask;
            while z != 0 {
                if zeros % SAMPLE == 0 {
                    p.samples.push((64 * w) as u32 + z.trailing_zeros());
                }
                zeros += 1;
                z &= z - 1;
            }
        }
        if zeros != buckets || ones != n {
            return Err(bad("corrupt packed table index"));
        }
        Ok((p, order, total, len))
    }

    pub fn len(&self) -> usize {
        self.n
    }

    fn unary(&self, w: usize) -> u64 {
        let at = self.unary_at + 8 * w;
        u64::from_le_bytes(self.data[at..at + 8].try_into().unwrap())
    }

    /// Position of zero number `k` of the unary part (k < 2^high_bits).
    fn select0(&self, k: usize) -> usize {
        let mut pos = self.samples[k / SAMPLE] as usize;
        let mut need = k % SAMPLE;
        if need == 0 {
            return pos;
        }
        // Zeros after `pos`.
        let mut w = pos / 64;
        let bit = pos % 64;
        let mut z = !self.unary(w) & if bit == 63 { 0 } else { !0u64 << (bit + 1) };
        loop {
            let c = z.count_ones() as usize;
            if c >= need {
                for _ in 1..need {
                    z &= z - 1;
                }
                pos = 64 * w + z.trailing_zeros() as usize;
                return pos;
            }
            need -= c;
            w += 1;
            z = !self.unary(w);
        }
    }

    /// `width` bits at bit `pos` of the entries (width + 7 <= 64).
    fn bits(&self, pos: u64, width: u32) -> u64 {
        let at = self.entries_at + (pos / 8) as usize;
        let w = u64::from_le_bytes(self.data[at..at + 8].try_into().unwrap());
        (w >> (pos % 8)) & ((1u64 << width) - 1)
    }

    pub fn count(&self, key: &str) -> u32 {
        self.value(key) & !FLAG
    }

    /// Whether the key is stored with [`FLAG`].
    pub fn flagged(&self, key: &str) -> bool {
        self.value(key) & FLAG != 0
    }

    fn value(&self, key: &str) -> u32 {
        let fp = hash(key.as_bytes()) >> (64 - (self.high_bits + self.low_bits));
        let b = (fp >> self.low_bits) as usize;
        let low = fp & ((1u64 << self.low_bits) - 1);
        let width = u64::from(self.low_bits + self.val_bits);
        let mut hi = self.select0(b) - b;
        let mut lo = if b == 0 { 0 } else { self.select0(b - 1) - (b - 1) };
        while lo < hi {
            let mid = (lo + hi) / 2;
            let r = self.bits(mid as u64 * width, self.low_bits);
            match r.cmp(&low) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => {
                    let code = self.bits(mid as u64 * width + u64::from(self.low_bits), self.val_bits);
                    return self.codebook.get(code as usize).copied().unwrap_or(0);
                }
            }
        }
        0
    }
}

/// How counts are rounded to the codebook.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scale {
    /// Evenly in log(count): counts that are multiplied and divided.
    Log,
    /// Evenly in the value: costs that are added.
    Linear,
}

/// How to pack a table.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Fingerprint bits beyond log2 of the entry count.
    pub extra_bits: u32,
    /// Bits per count code.
    pub val_bits: u32,
    pub scale: Scale,
}

impl Default for Options {
    fn default() -> Self {
        Options { extra_bits: 12, val_bits: 8, scale: Scale::Log }
    }
}

/// What packing did.
#[derive(Debug, Default)]
pub struct Report {
    pub entries: usize,
    pub bytes: usize,
    /// Pairs of keys that got the same fingerprint (the larger count kept).
    pub collisions: usize,
    /// Distinct counts before rounding, and codes after.
    pub distinct: usize,
    pub codes: usize,
}

/// The codebook for `values` (any order) and a function from value to
/// code: exact when there are few enough distinct values, else even bins
/// in `scale`, each represented by the median value in it.
fn codebook(values: &[u32], val_bits: u32, scale: Scale) -> (Vec<u32>, std::collections::HashMap<u32, u32>) {
    let mut freq: std::collections::BTreeMap<u32, u64> = Default::default();
    for &v in values {
        *freq.entry(v).or_default() += 1;
    }
    let k = 1usize << val_bits;
    let mut book = Vec::new();
    let mut code = std::collections::HashMap::new();
    if freq.len() <= k {
        for (i, &v) in freq.keys().enumerate() {
            book.push(v);
            code.insert(v, i as u32);
        }
        return (book, code);
    }
    let f = |v: u32| match scale {
        Scale::Log => f64::from(v.max(1)).ln(),
        Scale::Linear => f64::from(v),
    };
    let (lo, hi) = (f(*freq.keys().next().unwrap()), f(*freq.keys().last().unwrap()));
    let bin = |v: u32| (((f(v) - lo) / (hi - lo) * k as f64) as usize).min(k - 1);
    let mut bins: Vec<Vec<(u32, u64)>> = vec![Vec::new(); k];
    for (&v, &c) in &freq {
        bins[bin(v)].push((v, c));
    }
    for members in bins.iter().filter(|m| !m.is_empty()) {
        let total: u64 = members.iter().map(|m| m.1).sum();
        let mut acc = 0;
        let median = members
            .iter()
            .find(|m| {
                acc += m.1;
                acc * 2 >= total
            })
            .unwrap()
            .0;
        let i = book.len() as u32;
        book.push(median);
        for m in members {
            code.insert(m.0, i);
        }
    }
    (book, code)
}

/// Write `entries` (key, count; counts of 0 are not stored) as a packed
/// table.
pub fn write(
    path: &Path,
    order: usize,
    total: u64,
    len: usize,
    entries: &[(&str, u32)],
    opts: Options,
) -> io::Result<Report> {
    let mut fps: Vec<(u64, u32)> = entries
        .iter()
        .filter(|e| e.1 > 0)
        .map(|&(k, v)| (hash(k.as_bytes()), v))
        .collect();
    let n0 = fps.len().max(1);
    let log_n = usize::BITS - (n0 - 1).leading_zeros();
    let high_bits = n0.ilog2();
    let fp_bits = (log_n + opts.extra_bits).clamp(high_bits + 1, 64);
    let low_bits = fp_bits - high_bits;
    if low_bits + opts.val_bits + 1 > 56 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "fingerprint too long"));
    }
    for e in &mut fps {
        e.0 >>= 64 - fp_bits;
    }
    fps.sort_unstable();
    let mut report = Report::default();
    fps.dedup_by(|b, a| {
        if a.0 == b.0 {
            a.1 = a.1.max(b.1);
            report.collisions += 1;
            true
        } else {
            false
        }
    });
    let values: Vec<u32> = fps.iter().map(|e| e.1 & !FLAG).collect();
    let (mut book, code) = codebook(&values, opts.val_bits, opts.scale);
    report.distinct = code.len();
    // Flagged values take a second set of codes, one bit more.
    let flags = fps.iter().any(|e| e.1 & FLAG != 0);
    let val_bits = opts.val_bits + u32::from(flags);
    let code_of = |v: u32| -> u32 {
        let c = code[&(v & !FLAG)];
        if flags { 2 * c + u32::from(v & FLAG != 0) } else { c }
    };
    if flags {
        book = book.iter().flat_map(|&v| [v, v | FLAG]).collect();
    }
    report.codes = book.len();
    report.entries = fps.len();

    // Unary high bits: per high value, a one per entry, then a zero.
    let nb = 1usize << high_bits;
    let mut unary = vec![0u64; (fps.len() + nb).div_ceil(64)];
    let mut pos = 0;
    let mut next = 0;
    for b in 0..nb {
        while next < fps.len() && (fps[next].0 >> low_bits) as usize == b {
            unary[pos / 64] |= 1 << (pos % 64);
            pos += 1;
            next += 1;
        }
        pos += 1;
    }
    let width = low_bits + val_bits;
    let mut bits: Vec<u8> = vec![0; (fps.len() * width as usize).div_ceil(8) + 8];
    for (i, e) in fps.iter().enumerate() {
        let low = e.0 & ((1u64 << low_bits) - 1);
        let v = low | (u64::from(code_of(e.1)) << low_bits);
        let pos = i * width as usize;
        let at = pos / 8;
        let mut w = u64::from_le_bytes(bits[at..at + 8].try_into().unwrap());
        w |= v << (pos % 8);
        bits[at..at + 8].copy_from_slice(&w.to_le_bytes());
    }
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(order as u32).to_le_bytes());
    out.extend_from_slice(&total.to_le_bytes());
    out.extend_from_slice(&(len as u64).to_le_bytes());
    out.extend_from_slice(&(fps.len() as u64).to_le_bytes());
    out.extend_from_slice(&[low_bits as u8, val_bits as u8, high_bits as u8, 0]);
    out.extend_from_slice(&(book.len() as u32).to_le_bytes());
    for v in &book {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for w in &unary {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(&bits);
    report.bytes = out.len();
    let tmp = path.with_extension("tmp");
    std::fs::File::create(&tmp)?.write_all(&out)?;
    std::fs::rename(tmp, path)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips() {
        let keys: Vec<String> = (0..5000).map(|i| format!("語{i}\tを")).collect();
        let entries: Vec<(&str, u32)> = keys.iter().enumerate().map(|(i, k)| (k.as_str(), (i % 300 + 1) as u32)).collect();
        let path = std::env::temp_dir().join(format!("dll-packed-{}.bin", std::process::id()));
        let r = write(&path, 1, 7, 9999, &entries, Options { val_bits: 10, extra_bits: 16, ..Options::default() }).unwrap();
        assert_eq!(r.entries, 5000);
        let (p, order, total, len) = Packed::parse(std::fs::read(&path).unwrap()).unwrap();
        assert_eq!((order, total, len), (1, 7, 9999));
        for (k, v) in &entries {
            assert_eq!(p.count(k), *v, "{k}");
        }
        let misses = (0..100_000).filter(|i| p.count(&format!("無{i}")) != 0).count();
        assert!(misses < 20, "{misses}");
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn small_tables() {
        let path = std::env::temp_dir().join(format!("dll-packed-small-{}.bin", std::process::id()));
        for n in [0usize, 1, 2, 3, 255, 256, 257, 1000] {
            let keys: Vec<String> = (0..n).map(|i| format!("k{i}")).collect();
            let entries: Vec<(&str, u32)> = keys.iter().map(|k| (k.as_str(), 3)).collect();
            let r = write(&path, 1, 0, n, &entries, Options::default()).unwrap();
            let (p, ..) = Packed::parse(std::fs::read(&path).unwrap()).unwrap();
            assert_eq!(p.len() + r.collisions, n);
            for k in &keys {
                assert_eq!(p.count(k), 3, "{n} {k}");
            }
            assert_eq!(p.count("absent"), 0);
        }
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn keeps_flags() {
        let entries = [("ab", 5 | FLAG), ("ac", 5), ("b", 1000)];
        let path = std::env::temp_dir().join(format!("dll-packed-flag-{}.bin", std::process::id()));
        write(&path, 3, 1, 3, &entries, Options::default()).unwrap();
        let (p, ..) = Packed::parse(std::fs::read(&path).unwrap()).unwrap();
        assert_eq!((p.count("ab"), p.flagged("ab")), (5, true));
        assert_eq!((p.count("ac"), p.flagged("ac")), (5, false));
        assert_eq!((p.count("b"), p.flagged("b")), (1000, false));
        assert!(!p.flagged("zz"));
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn rounds_counts_in_log_scale() {
        let values: Vec<u32> = (1..100_000).collect();
        let (book, code) = codebook(&values, 8, Scale::Log);
        assert!(book.len() <= 256);
        for v in [1, 2, 3, 10, 1000, 99_999] {
            let got = f64::from(book[code[&v] as usize]);
            assert!((got / f64::from(v)).ln().abs() < 0.05, "{v} -> {got}");
        }
    }
}
