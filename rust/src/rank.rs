//! Reorder SKK candidates by how well each one fits the surrounding text.

use crate::links::WordLinks;
use crate::starts::WordStarts;
use crate::ngram::LanguageModel;
use crate::words::{WordCosts, DEFAULT_SCALE};

#[derive(Debug, Clone, Copy)]
pub struct RankOptions {
    /// Weight of the dictionary's own order (which carries the user
    /// dictionary's recency). Score bonus is `-prior_weight * ln(1 + rank)`.
    pub prior_weight: f64,
    /// Characters of left context fed to the model.
    pub max_left: usize,
    /// Characters of right context (text after the cursor) fed to the model.
    pub max_right: usize,
    /// Reorder even when no left context is known. Off by default; with a
    /// word table, though, candidates are always ranked (how common a word
    /// is beats the dictionary's order at the start of a sentence).
    pub without_context: bool,
    /// How much of a candidate's own frequency to discount, from 0 (rank by
    /// `log P(cand | context)`) to 1 (rank by how much the context raises
    /// the candidate, `log P(cand | context) - log P(cand)`). At 1 rare
    /// words win too easily; at 0 a word's general frequency drowns the
    /// context.
    pub frequency_discount: f64,
    /// Mozc cost units per nat (see [`crate::words`]).
    pub word_scale: f64,
    /// Cost assumed for a candidate missing from the word table: a word
    /// Mozc does not know is probably rare.
    pub missing_word_cost: f64,
    /// Weight of the cache model. A candidate the user typed recently is
    /// lifted to the best frequency among the candidates and gets
    /// `cache_weight * ln(1 + times seen)` on top.
    pub cache_weight: f64,
    /// Shortest candidate (okurigana included, in characters) the cache
    /// counts: a lone kanji turns up inside too many other words.
    pub cache_min_chars: usize,
    /// The cache counts the last this many characters of the history in
    /// full; older ones only lift a word to the best frequency.
    pub cache_near_chars: usize,
    /// Bonus for the word the user chose last for this reading after the
    /// same word a few conversions back (skk-study's association).
    pub study_weight: f64,
    /// Weight of the neural model's log probability (zenz), relative to
    /// the most likely candidate.
    pub neural_weight: f64,
    /// Rank by the neural model alone (where it scored the candidates).
    pub neural_only: bool,
    /// The lowest evidence a candidate can get from the context, in nats.
    /// A sequence the base text never has after this context is weak
    /// evidence: 色々情報 is missing from Wikipedia (々情 never, 々 alone
    /// 48,000 times), 代々城主 is not (々城 9 times), and that alone gave
    /// 情報 -12 to 城宝's -4.6. Absence still counts down to the floor:
    /// 強い石 never occurs where 強い意志 does. At -4 the 5,000 conversions
    /// generated from Wikinews and Wikibooks gain 52 and the hand-checked
    /// ones lose none; at 0 and -1 the first gain more but those lose four.
    /// `None` is -4. It used to be -3 when the base model knows how many
    /// characters follow each history, on the theory that the evidence is
    /// better calibrated then; measured on held-out conversions from
    /// power-systems text and from Wikinews and Wikibooks, -4 was better
    /// on both, and the hand-checked conversions lose none either way.
    pub evidence_floor: Option<f64>,
    /// The most the word-link table can add, in nats. The link score is an
    /// association, log P(next | word, particle) - log P(next | particle),
    /// and for a next word that is rare after the particle in general but
    /// was seen once or twice after this word it explodes: エンドンさんは
    /// gave 刀自 +13.4 over 当時, コーナーで gave 選好 +11.2 over 先行.
    /// Beyond a few nats that is sparsity, not evidence, the same reason
    /// the context evidence has a floor.
    pub link_cap: f64,
    /// Power-systems terms in the context at which the strength is half:
    /// strength is hits / (hits + this).
    pub domain_hits: f64,
    /// What the frequency part is scaled by in full power-systems
    /// context, interpolated by the strength: general frequency (深,
    /// 自己, 家電) outvotes the technical word (負荷, 事故, 荷電) less
    /// there. 1 leaves frequency alone.
    pub domain_frequency: f64,
    /// How much a one-kanji candidate seen inside a compound nearby
    /// (巻 in 巻線, 銅 in 銅損, 問 in 問題) counts as the cache would:
    /// it gains this fraction of the lift to the best frequency among
    /// the candidates, plus `compound_cache * cache_weight * ln(1 +
    /// times seen)`. The cache's exact match needs two characters, so
    /// without this the halves of compounds are invisible to it, and
    /// their standalone frequency is low precisely because they live
    /// inside compounds (巻 against 巻き for まき, 銅 against 同 for
    /// どう). It does not apply once the user has chosen or study has
    /// recorded a word for this reading: then their word decides, and
    /// a compound in the context must not outvote it. At 0.5 the
    /// document-context held-out sets (5,000 each, six domains) gain
    /// 193 first places with no domain losing; at 1 the power set
    /// gains more but Linux and network lose, in replay too.
    pub compound_cache: f64,
    /// Bonus, in nats, for the word the user dictionary puts first for
    /// this reading: the last word committed for it, plain commits
    /// included (SKK's recency). `chosen` only records picks past
    /// DLL's proposal, so a word the user keeps committing plainly
    /// got no credit and SKK won those repeats. This is weaker than
    /// SKK's outright first place, and than recording plain commits
    /// in study: an accidental plain commit of a wrong word earns
    /// only this much, and replaying with 10% and 30% of wrong first
    /// candidates plain-committed anyway, it still wins. At 1 the
    /// six replay domains gain 382 first places and lose 432 extra
    /// presses; 0.5 gains about half that, 1.5 no more.
    pub latest_bonus: f64,
}

impl Default for RankOptions {
    fn default() -> Self {
        Self {
            prior_weight: 1.0,
            max_left: 16,
            max_right: 2,
            without_context: false,
            frequency_discount: 0.75,
            word_scale: DEFAULT_SCALE,
            missing_word_cost: 8000.0,
            cache_weight: 1.0,
            cache_min_chars: 2,
            cache_near_chars: 1000,
            study_weight: 2f64.ln(),
            neural_weight: 0.5,
            neural_only: false,
            evidence_floor: None,
            link_cap: 3.0,
            domain_hits: 4.0,
            domain_frequency: 0.85,
            compound_cache: 0.5,
            latest_bonus: 1.0,
        }
    }
}

/// What the model sees around the word being converted.
#[derive(Debug, Clone, Default)]
pub struct Context<'a> {
    /// Text before the conversion point.
    pub left: &'a str,
    /// Okurigana that follows the candidate (empty for okuri-nasi).
    pub okuri: &'a str,
    /// Text after the cursor.
    pub right: &'a str,
    /// Reading of the word being converted, okurigana included
    /// (`かわく`), for looking candidates up in the word table.
    pub reading: &'a str,
    /// What the user typed lately in this window, for the cache model.
    pub recent: &'a str,
    /// What the application reports before the cursor (up to the length
    /// set). The cache counts it in full, beside the last
    /// [`RankOptions::cache_near_chars`] of `recent`, and takes whichever
    /// saw a word more often.
    pub near: &'a str,
    /// What the user chose for this reading before, most recent first.
    pub chosen: &'a [String],
    /// The user dictionary's order for this reading, last committed
    /// first (plain commits included): see
    /// [`RankOptions::latest_bonus`].
    pub latest: &'a [String],
    /// What the user chose for this reading right after a word they
    /// committed a few conversions back (as skk-study keeps it), most
    /// recent first. Empty when nothing was kept for this context.
    pub study: &'a [String],
    /// The candidates in the system dictionaries' order (empty: use the
    /// list's own order).
    pub system: &'a [String],
    /// Where verbs start, for candidates with okurigana.
    pub starts: Option<&'a WordStarts>,
    /// Which word follows a word and a particle.
    pub links: Option<&'a WordLinks>,
    /// How words start after a few characters: counted only where a word
    /// starts, so 々城 from 代々城主 is not taken for 城 inside a word.
    pub heads: Option<&'a LanguageModel>,
    /// The neural model's `log P(candidate | context, reading)`, one per
    /// candidate in the list's order. Empty without a model.
    pub neural: &'a [f64],
    /// Candidates that make one word of the SKK dictionaries with the kana
    /// before the cursor (その + 後: そのご /その後/): the user split a word.
    pub split: &'a [String],
    /// The text the active window shows (AT-SPI): a word in it is in use
    /// there, as a word further back in the history is.
    pub window: &'a str,
}

fn tail(s: &str, n: usize) -> &str {
    let count = s.chars().count();
    if count <= n {
        return s;
    }
    let (i, _) = s.char_indices().nth(count - n).unwrap();
    &s[i..]
}

fn head(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((i, _)) => &s[..i],
        None => s,
    }
}

/// One candidate's score, by part.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Score {
    pub evidence: f64,
    /// How well the candidate goes with the word before the particle.
    pub link: f64,
    pub frequency: f64,
    pub cache: f64,
    pub chosen: f64,
    /// The user chose this word for this reading after the same word
    /// before (skk-study's association).
    pub study: f64,
    pub prior: f64,
    /// What the neural model says, against its favourite (0 for it).
    pub neural: f64,
}

impl Score {
    pub fn total(&self) -> f64 {
        self.weighted(&Weights::default())
    }

    pub fn weighted(&self, w: &Weights) -> f64 {
        w.evidence * self.evidence + w.link * self.link + w.frequency * self.frequency + self.cache + self.chosen + self.study + w.prior * self.prior + self.neural
    }
}

/// How much each part of the score counts: these defaults, or what
/// weights.txt sets.
///
/// They are not learned. A perceptron step at each pick past DLL's
/// proposal pulled every weight down toward its floor (the pick usually
/// lost on all of them), leaving the unweighted cache and choices to
/// decide; typing Wikinews and Wikibooks through (examples/replay, 20,000
/// conversions each), fixed weights put the right word first 95.67% and
/// 94.81% of the time against 94.78% and 94.03% learned.
///
/// The context evidence starts at half: at full weight it outvoted the
/// word costs and the dictionary order on text DLL was not built from
/// (Wikinews and Wikibooks: 4361 of 5000 first right at 1, 4442 at 0.5,
/// better on both halves; the hand-checked sets hold).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Weights {
    pub evidence: f64,
    pub link: f64,
    pub frequency: f64,
    pub prior: f64,
}

impl Default for Weights {
    fn default() -> Self {
        Self {
            evidence: 0.5,
            link: 1.0,
            frequency: 1.0,
            prior: 1.0,
        }
    }
}

/// Words that say the text is about power systems. Characteristic
/// compounds only: 電気 and 機械 turn up everywhere, 系統 and 継電器 do
/// not. The context counts each occurrence.
pub const POWER_TERMS: &[&str] = &[
    "系統", "発電", "送電", "変電", "配電", "電圧", "電流", "周波数", "負荷", "連系",
    "並列", "継電器", "遮断", "変圧器", "発電機", "電力", "停電", "受電", "需要家",
    "位相", "同期", "無効電力", "有効電力", "力率", "皮相", "短絡", "地絡", "絶縁",
    "導体", "潮流", "母線", "整流", "蓄電", "太陽光", "風力発電", "原子力", "火力",
    "水力", "揚水", "調相", "電線", "碍子", "避雷", "接地", "漏電", "荷電", "容量",
    "変圧", "開閉器", "断路器", "進相", "遅相", "電験", "主任技術者", "電気工事",
];

/// How much the context is power-systems text, from 0 to 1: the count of
/// [`POWER_TERMS`] in the text around the cursor (the history's end, the
/// text before the cursor, or what the window shows, whichever has most,
/// so the same text counted twice says no more), squashed by
/// hits / (hits + `half`).
pub fn power_strength(ctx: &Context<'_>, half: f64) -> f64 {
    let count = |text: &str| -> usize {
        POWER_TERMS
            .iter()
            .map(|t| text.matches(t).count().min(5))
            .sum()
    };
    let hits = count(tail(ctx.recent, 1000))
        .max(count(ctx.near))
        .max(count(ctx.window))
        .max(count(ctx.left));
    hits as f64 / (hits as f64 + half)
}

fn is_kanji(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c) || c == '\u{3005}'
}

/// Occurrences of `ch` in `text` with a kanji neighbour: the kanji
/// inside a compound (巻 in 巻線), not standing alone.
fn compound_count(text: &str, ch: char) -> usize {
    let chars: Vec<char> = text.chars().collect();
    chars
        .iter()
        .enumerate()
        .filter(|(i, &c)| {
            c == ch
                && (i.checked_sub(1).is_some_and(|j| is_kanji(chars[j]))
                    || chars.get(i + 1).is_some_and(|&n| is_kanji(n)))
        })
        .count()
}

/// The scores [`rank`] sorts by, or `None` when it would leave the order
/// alone (fewer than two candidates, or no context).
pub fn scores(
    lm: &LanguageModel,
    words: Option<&WordCosts>,
    candidates: &[String],
    ctx: &Context<'_>,
    opts: &RankOptions,
) -> Option<Vec<Score>> {
    let left = tail(ctx.left, opts.max_left);
    let seen = |cand: &String| {
        let word = format!("{cand}{}", ctx.okuri);
        if word.chars().count() < opts.cache_min_chars || ctx.recent.is_empty() {
            0
        } else {
            ctx.recent.matches(word.as_str()).count()
        }
    };
    let near_recent = tail(ctx.recent, opts.cache_near_chars);
    // The end of the history is what was typed last, wherever the cursor
    // went since; the text before the cursor is what is around it now,
    // typed here or not. Either says the word is in use; counted in both
    // (typing on at the end), it counts once.
    let seen_near = |cand: &String| {
        let word = format!("{cand}{}", ctx.okuri);
        if word.chars().count() < opts.cache_min_chars {
            0
        } else {
            near_recent
                .matches(word.as_str())
                .count()
                .max(ctx.near.matches(word.as_str()).count())
        }
    };
    // Seen only further back than the near window: older text has moved on
    // to other topics more often, so it only says the word is the user's.
    // The window's text says the same: a word it shows (a mail being
    // answered, a thread) is in use there, but was not typed lately.
    let shown = |cand: &String| {
        let word = format!("{cand}{}", ctx.okuri);
        word.chars().count() >= opts.cache_min_chars && ctx.window.contains(word.as_str())
    };
    let far: Vec<bool> = candidates
        .iter()
        .map(|c| seen_near(c) == 0 && (seen(c) > 0 || shown(c)))
        .collect();
    let cached: Vec<usize> = candidates.iter().map(seen_near).collect();
    // The system dictionary's order: the user dictionary also records every
    // plain commit, so its order says little about what the user wants
    // (that comes in through `chosen`).
    // A word the user chose ranks where they put it, as in SKK: the latest
    // choice first.
    let dict_rank = |i: usize| -> usize {
        let system = if ctx.system.is_empty() {
            i
        } else {
            ctx.system
                .iter()
                .position(|w| w == &candidates[i])
                .unwrap_or(ctx.system.len())
        };
        match ctx.chosen.iter().position(|w| w == &candidates[i]) {
            Some(j) => system.min(j),
            None => system,
        }
    };
    if candidates.len() < 2
        || (left.is_empty()
            && !opts.without_context
            && words.map_or(true, |w| w.is_empty())
            && cached.iter().all(|&n| n == 0)
            && !far.iter().any(|&f| f)
            && !candidates.iter().any(|c| ctx.chosen.contains(c) || ctx.study.contains(c))
            && ctx.neural.is_empty())
    {
        return None;
    }
    let best_neural = ctx.neural.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let right = head(ctx.right, opts.max_right);
    let floor = opts.evidence_floor.unwrap_or(-4.0);
    let weight = 1.0 - opts.frequency_discount;
    let words = words.filter(|w| !w.is_empty());
    let frequency = |word: &str| -> f64 {
        weight
            * match words {
                Some(w) => {
                    let mut cost = w.cost(ctx.reading, word);
                    // て, た, で, だ after a one-kana stem (見て, 着た) are
                    // particles and auxiliaries, not part of the verb: Mozc
                    // has the verb as its stem (見, み).
                    if ctx.okuri.starts_with(['て', 'た', 'で', 'だ']) {
                        let stem = &word[..word.len() - ctx.okuri.len()];
                        let stem_reading = &ctx.reading[..ctx.reading.len() - ctx.okuri.len()];
                        if let Some(c) = w.cost(stem_reading, stem) {
                            cost = Some(cost.map_or(c, |k| k.min(c)));
                        }
                    }
                    -cost.map_or(opts.missing_word_cost, f64::from) / opts.word_scale
                }
                None if !lm.base.is_empty() => lm.score("", word),
                None => 0.0,
            }
    };
    let words_with_okuri: Vec<String> = candidates
        .iter()
        .map(|c| format!("{c}{}", ctx.okuri))
        .collect();
    let frequencies: Vec<f64> = words_with_okuri.iter().map(|w| frequency(w)).collect();
    // One-kanji candidates seen inside compounds nearby (巻 in 巻線):
    // the cache's exact match misses them. Counted in the history's
    // tail and in the text before the cursor, whichever saw more, as
    // the cache counts.
    let compound_counts: Vec<usize> = if opts.compound_cache > 0.0 {
        candidates
            .iter()
            .map(|c| {
                let mut it = c.chars();
                match (it.next(), it.next()) {
                    (Some(ch), None) if is_kanji(ch) => {
                        compound_count(near_recent, ch).max(compound_count(ctx.near, ch))
                    }
                    _ => 0,
                }
            })
            .collect()
    } else {
        vec![0; candidates.len()]
    };
    let frame = ctx.links.and_then(|t| t.frame(left).map(|f| (t, f)));
    let power = if opts.domain_frequency < 1.0 {
        power_strength(ctx, opts.domain_hits)
    } else {
        0.0
    };
    let top = frequencies
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    Some(
        words_with_okuri
            .iter()
            .enumerate()
            .map(|(i, word)| {
                // A verb or adjective is judged by where verbs start after
                // the left context, when the table knows it: SKK marks where
                // it starts, and every character sequence would take 池を充
                // from 電池を充電 for 電池を充てる.
                let start = ctx
                    .starts
                    .zip(ctx.okuri.chars().next())
                    .and_then(|(t, k)| t.evidence(left, &crate::starts::base_keys(&candidates[i], k)));
                // On top: how well the candidate goes with the word before
                // the particle (法律を施行, 本が厚い), when that word is known.
                // The user split one word (その+ほか for その他, その+ご for
                // その後). The tables of word starts and of links were
                // counted from text cut into words, where that is one word:
                // they have no word start there, and say 他 or 後 hardly
                // starts a word after その.
                let split = ctx.split.contains(&candidates[i]) || split_word(words, left, ctx.reading, word);
                let link = frame.map_or(0.0, |(t, f)| {
                    let next = match ctx.okuri.chars().next() {
                        Some(k) => crate::starts::base_keys(&candidates[i], k),
                        None => vec![candidates[i].clone()],
                    };
                    t.evidence(f, &next)
                });
                let link = if split { link.max(0.0) } else { link };
                let link = link.min(opts.link_cap);
                // SKK marks where the word starts: ask how words start
                // after this context, when the table knows.
                let into = || match ctx.heads {
                    Some(h) if !left.is_empty() => {
                        // Against how words start anywhere: only what this
                        // context adds.
                        let b = crate::ngram::BOUNDARY;
                        let starts = h.association(&format!("{left}{b}"), word) - h.association(&b.to_string(), word);
                        // A split word: the text as characters decides.
                        if split {
                            starts.max(lm.association(left, word))
                        } else {
                            starts
                        }
                    }
                    _ => lm.association(left, word),
                };
                let evidence = start.unwrap_or_else(into) + lm.association(word, right);
                // A word the user picked for this reading, or typed lately,
                // is theirs. That the general text rarely has it after this
                // context (電設 after 電気工事の) says the text is not
                // theirs, not that the word is wrong: it costs nothing.
                // Evidence for another candidate still counts.
                let theirs = cached[i] > 0
                    || ctx.chosen.contains(&candidates[i])
                    || ctx.study.contains(&candidates[i]);
                let evidence = if theirs { evidence.max(0.0) } else { evidence };
                let evidence = evidence.max(floor);
                // A word the user typed lately is theirs, however rare it is
                // in general: it loses nothing on frequency, and gains a
                // little for each time it was seen.
                let cache = if cached[i] > 0 {
                    (top - frequencies[i]) + opts.cache_weight * (1.0 + cached[i] as f64).ln()
                } else if far[i] && !ctx.chosen.contains(&candidates[i]) {
                    top - frequencies[i]
                } else {
                    0.0
                };
                // A one-kanji candidate seen inside compounds nearby
                // counts as the cache would, scaled by compound_cache:
                // half the lift to the best frequency, and half the
                // per-sighting bonus. Not once the user has chosen (or
                // study has recorded) a word for this reading: their
                // word decides, and a compound in the context must not
                // outvote it (in replay that cost more first places
                // than the compound gained).
                let cache = if cached[i] == 0
                    && compound_counts[i] > 0
                    && !candidates
                        .iter()
                        .any(|c| ctx.chosen.contains(c) || ctx.study.contains(c))
                {
                    cache
                        + opts.compound_cache * (top - frequencies[i])
                        + opts.compound_cache
                            * opts.cache_weight
                            * (1.0 + compound_counts[i] as f64).ln()
                } else {
                    cache
                };
                // The user picked this word for this reading before (SKK's
                // user dictionary): it is their word, so it loses nothing
                // on general frequency either, and the latest pick gains
                // a little.
                // (A word both recent and chosen counts once.)
                let chosen = match ctx.chosen.iter().position(|c| c == &candidates[i]) {
                    Some(j) if cached[i] == 0 => {
                        let latest = if j == 0 {
                            opts.cache_weight * 2f64.ln()
                        } else {
                            0.0
                        };
                        (top - frequencies[i]) + latest
                    }
                    _ => 0.0,
                };
                // The last word committed for this reading, plain
                // commits included, gains a little (SKK's recency,
                // softened): a word the user keeps committing plainly
                // was getting no credit at all. Not on top of the
                // latest pick past DLL's proposal, which already has
                // its bonus.
                let chosen = if ctx.latest.first() == Some(&candidates[i])
                    && ctx.chosen.first() != Some(&candidates[i])
                {
                    chosen + opts.latest_bonus
                } else {
                    chosen
                };
                // The user chose this word for this reading after a word
                // they just committed (skk-study): it loses nothing on
                // frequency, and the latest such choice gains on top. What
                // the cache or the choices lifted already is not lifted
                // twice.
                let study = match ctx.study.iter().position(|c| c == &candidates[i]) {
                    Some(j) => {
                        let lifted = cached[i] > 0 || ctx.chosen.contains(&candidates[i]);
                        let lift = if lifted { 0.0 } else { top - frequencies[i] };
                        lift + if j == 0 { opts.study_weight } else { 0.0 }
                    }
                    None => 0.0,
                };
                let neural = match ctx.neural.get(i) {
                    Some(lp) => opts.neural_weight * (lp - best_neural),
                    None => 0.0,
                };
                if opts.neural_only && !ctx.neural.is_empty() {
                    return Score { neural, ..Score::default() };
                }
                Score {
                    evidence,
                    link,
                    frequency: frequencies[i] * (1.0 - (1.0 - opts.domain_frequency) * power),
                    cache,
                    chosen,
                    study,
                    prior: -opts.prior_weight * ((1 + dict_rank(i)) as f64).ln(),
                    neural,
                }
            })
            .collect(),
    )
}

/// Whether kana just before the cursor and the candidate make one word of
/// the word table (その and 他 for その他, read そのほか): the user put a
/// word boundary inside a word. Only kana, as only their reading is known.
fn split_word(words: Option<&WordCosts>, left: &str, reading: &str, word: &str) -> bool {
    let Some(w) = words else { return false };
    let kana: Vec<char> = left
        .chars()
        .rev()
        .take(3)
        .take_while(|c| ('ぁ'..='ゖ').contains(c))
        .collect();
    (1..=kana.len()).any(|k| {
        let tail: String = kana[..k].iter().rev().collect();
        w.cost(&format!("{tail}{reading}"), &format!("{tail}{word}")).is_some()
    })
}

/// Returns the new order as indices into `candidates`: `result[0]` is the
/// index of the candidate to show first. Ties keep dictionary order.
///
/// A candidate's score has five parts:
///
/// - evidence from the context: how much the text before the cursor raises
///   the candidate, and the candidate raises the text after it
///   ([`LanguageModel::association`]). Exactly 0 when no n-gram crosses the
///   boundary, so a context that says nothing changes nothing;
/// - the candidate's own frequency, weighted by `1 - frequency_discount`:
///   from the Mozc word table when there is one, else from the base
///   character model, and not at all with neither (learned counts alone
///   are too sparse to say how common a word is);
/// - the cache: whether the user typed the candidate lately, in any
///   application (a word just used is likely to come again). Such a word
///   also loses nothing on general frequency;
/// - what the user chose before: a candidate they picked over DLL's
///   proposal for this reading is treated like a recent word, the latest
///   pick most;
/// - the system dictionary's order.
pub fn rank(
    lm: &LanguageModel,
    words: Option<&WordCosts>,
    candidates: &[String],
    ctx: &Context<'_>,
    opts: &RankOptions,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    if let Some(scores) = scores(lm, words, candidates, ctx, opts) {
        order.sort_by(|&a, &b| scores[b].total().total_cmp(&scores[a].total()));
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::ngram::NgramCounts;

    fn lm(text: &str) -> LanguageModel {
        let mut base = NgramCounts::new(3);
        base.add_text("", text);
        LanguageModel::new(base, NgramCounts::new(3), 4.0)
    }

    fn c(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_pair_seen_only_inside_words_says_nothing_where_a_word_starts() {
        // 来図 is common, but only inside 未来図: a word that starts after
        // 未来 is 像 in the table of word starts.
        let m = lm(&"未来図。".repeat(20));
        let mut heads = NgramCounts::new(4);
        for _ in 0..50 {
            heads.add_text("未来", "\u{2}像");
            heads.add_text("地", "\u{2}図");
            heads.add_text("銅", "\u{2}像");
        }
        let heads = LanguageModel::new(heads, NgramCounts::new(4), 0.0);
        let cands = c(&["図", "像"]);
        let ctx = Context { left: "未来", ..Default::default() };
        let opts = RankOptions::default();
        assert_eq!(rank(&m, None, &cands, &ctx, &opts), vec![0, 1]);
        let ctx = Context { heads: Some(&heads), ..ctx };
        assert_eq!(rank(&m, None, &cands, &ctx, &opts), vec![1, 0]);
    }

    #[test]
    fn a_word_split_by_the_user_is_judged_as_characters() {
        // その他 is one word in the text the table of word starts was cut
        // from, so 他 never starts a word after その there; 外 does. Typed
        // as その + ほか, the word table knows その他: the characters decide.
        let m = lm(&format!("{}{}", "その他の件。".repeat(20), "外側。".repeat(2)));
        let mut heads = NgramCounts::new(4);
        for _ in 0..50 {
            heads.add_text("その", "\u{2}外側");
            heads.add_text("の", "\u{2}他人");
        }
        let heads = LanguageModel::new(heads, NgramCounts::new(4), 0.0);
        let cands = c(&["他", "外"]);
        let ctx = Context { left: "その", reading: "ほか", heads: Some(&heads), ..Default::default() };
        let opts = RankOptions::default();
        let empty = WordCosts::from_mozc_lines(["ほかの\t1\t1\t1000\t他の"]);
        assert_eq!(rank(&m, Some(&empty), &cands, &ctx, &opts)[0], 1);
        let words = WordCosts::from_mozc_lines(["そのほか\t1\t1\t1781\tその他"]);
        assert_eq!(rank(&m, Some(&words), &cands, &ctx, &opts)[0], 0);
    }

    #[test]
    fn a_word_split_inside_a_dictionary_word_is_judged_as_characters() {
        // その後 is in the SKK dictionaries (そのご /その後/), not in the
        // word table: the engine says so with `split`.
        let m = lm(&format!("{}{}", "その後の件。".repeat(20), "語学。".repeat(2)));
        let mut heads = NgramCounts::new(4);
        for _ in 0..50 {
            heads.add_text("その", "\u{2}語学");
            heads.add_text("の", "\u{2}後半");
        }
        let heads = LanguageModel::new(heads, NgramCounts::new(4), 0.0);
        let cands = c(&["後", "語"]);
        let ctx = Context { left: "その", reading: "ご", heads: Some(&heads), ..Default::default() };
        let opts = RankOptions::default();
        assert_eq!(rank(&m, None, &cands, &ctx, &opts)[0], 1);
        let split = vec!["後".to_string()];
        let ctx = Context { split: &split, ..ctx };
        assert_eq!(rank(&m, None, &cands, &ctx, &opts)[0], 0);
    }

    #[test]
    fn a_word_the_window_shows_loses_nothing_on_frequency() {
        // 期間 is everywhere, 器官 nowhere; a window that shows 器官 (a
        // mail about it being answered) lifts it to 期間's frequency.
        let m = lm(&"期間。期間中。この期間。".repeat(5));
        let words = WordCosts::from_mozc_lines(["きかん\t1\t1\t3000\t期間", "きかん\t1\t1\t6000\t器官"]);
        let cands = c(&["期間", "器官"]);
        let opts = RankOptions::default();
        let ctx = Context { left: "その", reading: "きかん", ..Default::default() };
        let plain = scores(&m, Some(&words), &cands, &ctx, &opts).unwrap();
        assert_eq!(plain[1].cache, 0.0);
        let ctx = Context { window: "呼吸器の器官について", ..ctx };
        let s = scores(&m, Some(&words), &cands, &ctx, &opts).unwrap();
        assert!((s[1].cache - (s[0].frequency - s[1].frequency)).abs() < 1e-9, "{s:?}");
        assert_eq!(s[0].cache, 0.0);
    }

    #[test]
    fn power_context_scales_frequency_down() {
        // No power-systems words around: no strength, frequency untouched.
        let ctx = Context { left: "今日は", near: "今日はいい天気ですね。", ..Default::default() };
        assert_eq!(power_strength(&ctx, 4.0), 0.0);
        // A window of power-systems text: strength near 1, and the
        // frequency part is scaled toward domain_frequency.
        let m = lm(&"系統の負荷。".repeat(5));
        let words = WordCosts::from_mozc_lines(["ふか\t1\t1\t3000\t深", "ふか\t1\t1\t6000\t負荷"]);
        let cands = c(&["深", "負荷"]);
        let opts = RankOptions::default();
        let plain = scores(&m, Some(&words), &cands, &ctx, &opts).unwrap();
        let ctx = Context {
            left: "系統の",
            near: "発電機を系統に並列運転し、送電線の電圧と周波数を監視する。系統の",
            reading: "ふか",
            ..Default::default()
        };
        assert!(power_strength(&ctx, opts.domain_hits) > 0.5);
        let s = scores(&m, Some(&words), &cands, &ctx, &opts).unwrap();
        assert!(s[0].frequency > plain[0].frequency, "{s:?} vs {plain:?}");
        assert!(s[1].frequency > plain[1].frequency, "{s:?} vs {plain:?}");
    }

    #[test]
    fn picks_candidate_that_fits_left_context() {
        let m = lm(&"喉が渇く。喉が渇いた。喉が渇く。洗濯物が乾く。洗濯物が乾いた。".repeat(4));
        let cands = c(&["乾", "渇"]);
        let ctx = Context {
            left: "喉が",
            okuri: "く",
            right: "",
            ..Default::default()
        };
        assert_eq!(
            rank(&m, None, &cands, &ctx, &RankOptions::default()),
            vec![1, 0]
        );
        let ctx = Context {
            left: "洗濯物が",
            okuri: "く",
            right: "",
            ..Default::default()
        };
        assert_eq!(
            rank(&m, None, &cands, &ctx, &RankOptions::default()),
            vec![0, 1]
        );
    }

    #[test]
    fn the_neural_model_counts_against_its_favourite() {
        // zenz's log probabilities count relative to the candidate it likes
        // best, at half weight; alone, they decide.
        let m = lm("研究機関の発表。呼吸器官。");
        let cands = c(&["機関", "器官"]);
        let neural = [-5.0, -1.0];
        let ctx = Context { left: "の", neural: &neural, ..Default::default() };
        let s = scores(&m, None, &cands, &ctx, &RankOptions::default()).unwrap();
        assert_eq!(s[1].neural, 0.0);
        assert!((s[0].neural + 2.0).abs() < 1e-9, "{s:?}");
        let alone = RankOptions { neural_only: true, ..RankOptions::default() };
        let s = scores(&m, None, &cands, &ctx, &alone).unwrap();
        assert_eq!(s[0], Score { neural: -2.0, ..Score::default() });
        assert_eq!(rank(&m, None, &cands, &Context { left: "の", neural: &[], ..Default::default() }, &alone)[0], 0);
    }

    #[test]
    fn older_history_only_lifts_a_word() {
        // In the last few characters, a word gets the cache's bonus; further
        // back it only loses nothing on frequency.
        let m = lm("研究機関の発表。研究機関の予算。呼吸器官。");
        let cands = c(&["機関", "器官"]);
        let opts = RankOptions { cache_near_chars: 5, ..RankOptions::default() };
        let cache = |recent: &str| {
            let ctx = Context { left: "の", recent, ..Default::default() };
            scores(&m, None, &cands, &ctx, &opts).unwrap()[1]
        };
        let near = cache("あいう器官");
        let far = cache("器官あいうえおかき");
        assert!(near.cache > far.cache, "{near:?} {far:?}");
        assert!((far.frequency + far.cache - near.frequency - near.cache + (2f64).ln()).abs() < 1e-9);
        assert_eq!(cache("あいうえおかき").cache, 0.0);
    }

    #[test]
    fn the_users_own_word_loses_nothing_on_rare_context() {
        // の is followed by many things, never by 電設: the general text
        // counts against it, unless it is the user's word.
        let m = lm("工事の現場。工事の資格。工事の費用。工事の日程。電設会社。電設業。");
        let cands = c(&["伝説", "電設"]);
        let evidence = |chosen: &[String]| {
            let ctx = Context {
                left: "工事の",
                chosen,
                ..Default::default()
            };
            scores(&m, None, &cands, &ctx, &RankOptions::default()).unwrap()[1].evidence
        };
        assert!(evidence(&[]) < 0.0);
        assert_eq!(evidence(&c(&["電設"])), 0.0);
    }

    #[test]
    fn a_sequence_never_seen_costs_at_most_the_floor() {
        // 々 is followed by many things, by 城 now and then (代々城主),
        // never by 情: that alone must not sink 情報 below a rare word.
        let text = "代々城主。".to_string() + &"色々な話。人々の声。".repeat(500) + "情報。情報。情報。城宝。";
        let m = lm(&text);
        let cands = c(&["城宝", "情報"]);
        let ctx = Context { left: "色々", ..Default::default() };
        let unbounded = RankOptions { evidence_floor: Some(f64::NEG_INFINITY), ..Default::default() };
        let s = scores(&m, None, &cands, &ctx, &unbounded).unwrap();
        assert!(s[1].evidence < -4.0, "{s:?}");
        let s = scores(&m, None, &cands, &ctx, &RankOptions::default()).unwrap();
        assert_eq!(s[1].evidence, -4.0, "{s:?}");
    }

    #[test]
    fn keeps_dictionary_order_without_context() {
        let m = lm("革の財布。革の靴。");
        let cands = c(&["川", "革"]);
        let ctx = Context::default();
        assert_eq!(
            rank(&m, None, &cands, &ctx, &RankOptions::default()),
            vec![0, 1]
        );
        let opts = RankOptions {
            without_context: true,
            ..Default::default()
        };
        assert_eq!(
            rank(
                &m,
                None,
                &cands,
                &Context {
                    right: "の財布",
                    ..ctx
                },
                &opts
            ),
            vec![1, 0]
        );
    }

    #[test]
    fn right_context_helps() {
        let m = lm("川の流れ。川の水。皮をむく。皮をむいた。");
        let cands = c(&["川", "皮"]);
        let ctx = Context {
            left: "りんごの",
            okuri: "",
            right: "をむく",
            ..Default::default()
        };
        assert_eq!(rank(&m, None, &cands, &ctx, &RankOptions::default())[0], 1);
    }

    #[test]
    fn character_frequency_alone_does_not_reorder() {
        // Regression: 時 typed once pulled 異時 (7th in SKK-JISYO.L) above
        // 意地 when converting いじ, though nothing in the context
        // pointed to it.
        let mut lm = LanguageModel::empty();
        lm.learn("", "時");
        let cands = c(&["維持", "意地", "医事", "遺児", "異字", "位次", "異時"]);
        for left in ["の", "現状を", "時"] {
            let ctx = Context {
                left,
                okuri: "",
                right: "",
                ..Default::default()
            };
            assert_eq!(
                rank(&lm, None, &cands, &ctx, &RankOptions::default()),
                (0..cands.len()).collect::<Vec<_>>(),
                "left={left}"
            );
        }
    }

    #[test]
    fn learned_phrase_wins_in_its_context() {
        let mut lm = LanguageModel::empty();
        lm.learn("現状", "維持");
        lm.learn("現状", "維持");
        lm.learn("", "意地を張る");
        let cands = c(&["意地", "維持"]);
        let ctx = Context {
            left: "現状",
            okuri: "",
            right: "",
            ..Default::default()
        };
        assert_eq!(
            rank(&lm, None, &cands, &ctx, &RankOptions::default()),
            vec![1, 0]
        );
        let ctx = Context {
            left: "変な",
            okuri: "",
            right: "を張る",
            ..Default::default()
        };
        assert_eq!(
            rank(&lm, None, &cands, &ctx, &RankOptions::default()),
            vec![0, 1]
        );
    }

    #[test]
    fn no_evidence_keeps_order_whatever_the_length() {
        // Regression: at the start of a sentence こうべ gave 頭 before 神戸
        // because one-character candidates were penalized less when
        // nothing matched.
        let mut lm = LanguageModel::empty();
        lm.learn("", "今日は晴れ。明日は雨。");
        let cands = c(&["神戸", "頭", "首"]);
        for left in ["。", "今日は", "雨。\n"] {
            let ctx = Context {
                left,
                ..Default::default()
            };
            assert_eq!(
                rank(&lm, None, &cands, &ctx, &RankOptions::default()),
                vec![0, 1, 2],
                "{left}"
            );
        }
    }

    #[test]
    fn word_costs_decide_frequency() {
        let mut base = NgramCounts::new(3);
        base.add_text("", "これは文章です。");
        let lm = LanguageModel::new(base, NgramCounts::new(3), 4.0);
        let words = WordCosts::from_mozc_lines(["いし\t1\t1\t2500\t医師", "いし\t1\t1\t3432\t石"]);
        let cands = c(&["石", "医師"]);
        let ctx = Context {
            left: "それは",
            reading: "いし",
            ..Default::default()
        };
        // Weight 0.25 * (3432 - 2500) / 500 = 0.47 nats < ln 2: the
        // dictionary order still wins on frequency alone...
        assert_eq!(
            rank(&lm, Some(&words), &cands, &ctx, &RankOptions::default()),
            vec![0, 1]
        );
        // ...and frequency wins when it is weighted fully.
        let opts = RankOptions {
            frequency_discount: 0.0,
            ..Default::default()
        };
        assert_eq!(rank(&lm, Some(&words), &cands, &ctx, &opts), vec![1, 0]);
    }

    #[test]
    fn unknown_text_keeps_order() {
        let m = lm("");
        let cands = c(&["一", "二", "三"]);
        let ctx = Context {
            left: "これは",
            okuri: "",
            right: "",
            ..Default::default()
        };
        assert_eq!(
            rank(&m, None, &cands, &ctx, &RankOptions::default()),
            vec![0, 1, 2]
        );
    }

    #[test]
    fn a_kanji_seen_inside_a_compound_counts_as_the_cache_would() {
        // 巻線 is in the text before the cursor; converting まき after
        // 制動, the lone 巻 (inside 巻線) gains half the cache's lift
        // and bonus. 巻き, never seen, gains nothing.
        let m = lm(&"制動巻線。".repeat(5));
        let words = WordCosts::from_mozc_lines(["まき\t1\t1\t3000\t巻き", "まき\t1\t1\t6000\t巻"]);
        let cands = c(&["巻き", "巻"]);
        let opts = RankOptions::default();
        let ctx = Context { left: "制動", reading: "まき", ..Default::default() };
        let plain = scores(&m, Some(&words), &cands, &ctx, &opts).unwrap();
        assert_eq!(plain[1].cache, 0.0);
        let ctx = Context { near: "制動巻線の電流と制動巻線の抵抗。制動", ..ctx };
        let s = scores(&m, Some(&words), &cands, &ctx, &opts).unwrap();
        // The lift is on the unscaled frequencies (`plain` has no
        // power-systems context scaling them).
        let want = 0.5 * (plain[0].frequency - plain[1].frequency) + 0.5 * 3f64.ln();
        assert!((s[1].cache - want).abs() < 1e-9, "{s:?}");
        assert_eq!(s[0].cache, 0.0);
        // Once the user has chosen a word for this reading, the compound
        // no longer counts: their word decides.
        let chosen = c(&["巻き"]);
        let ctx = Context { chosen: &chosen, ..ctx };
        let s = scores(&m, Some(&words), &cands, &ctx, &opts).unwrap();
        assert_eq!(s[1].cache, 0.0);
    }

    #[test]
    fn the_last_word_committed_for_a_reading_gains_a_little() {
        // The user dictionary puts 電機 first for でんき (last committed,
        // plainly or not): it gains latest_bonus, no more. The latest
        // pick past DLL's proposal already has its bonus and gains no
        // second one.
        let m = lm(&"電気。".repeat(5));
        let words = WordCosts::from_mozc_lines(["でんき\t1\t1\t3000\t電気", "でんき\t1\t1\t6000\t電機"]);
        let cands = c(&["電気", "電機"]);
        let opts = RankOptions::default();
        let latest = c(&["電機", "電気"]);
        let ctx = Context { left: "その", reading: "でんき", latest: &latest, ..Default::default() };
        let s = scores(&m, Some(&words), &cands, &ctx, &opts).unwrap();
        assert_eq!(s[1].chosen, opts.latest_bonus);
        assert_eq!(s[0].chosen, 0.0);
        let chosen = c(&["電機"]);
        let ctx = Context { chosen: &chosen, ..ctx };
        let s = scores(&m, Some(&words), &cands, &ctx, &opts).unwrap();
        let lift = s[0].frequency - s[1].frequency;
        assert!((s[1].chosen - (lift + 2f64.ln())).abs() < 1e-9, "{s:?}");
    }
}
