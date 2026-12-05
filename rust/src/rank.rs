//! Reorder SKK candidates by how well each one fits the surrounding text.

use crate::ngram::LanguageModel;

#[derive(Debug, Clone, Copy)]
pub struct RankOptions {
    /// Weight of the dictionary's own order (which carries the user
    /// dictionary's recency). Score bonus is `-prior_weight * ln(1 + rank)`.
    pub prior_weight: f64,
    /// Characters of left context fed to the model.
    pub max_left: usize,
    /// Characters of right context (text after the cursor) fed to the model.
    pub max_right: usize,
    /// Reorder even when no left context is known. Off by default: with no
    /// context, the dictionary order (recently used first) is the better
    /// guess.
    pub without_context: bool,
    /// How much of a candidate's own frequency to discount, from 0 (rank by
    /// `log P(cand | context)`) to 1 (rank by how much the context raises
    /// the candidate, `log P(cand | context) - log P(cand)`). At 1 rare
    /// words win too easily; at 0 a word's general frequency drowns the
    /// context.
    pub frequency_discount: f64,
}

impl Default for RankOptions {
    fn default() -> Self {
        Self {
            prior_weight: 1.0,
            max_left: 16,
            max_right: 2,
            without_context: false,
            frequency_discount: 0.75,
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

/// Returns the new order as indices into `candidates`: `result[0]` is the
/// index of the candidate to show first. Ties keep dictionary order.
///
/// Each candidate is scored by how much the context raises its likelihood
/// (`log P(cand | context) - log P(cand)`), not by its likelihood alone.
/// How common a word is in general is the dictionary's business: its order
/// already reflects that, and the user dictionary's recency on top. The
/// model only gets a say when the text around the cursor actually points
/// to one candidate.
pub fn rank(
    lm: &LanguageModel,
    candidates: &[String],
    ctx: &Context<'_>,
    opts: &RankOptions,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    let left = tail(ctx.left, opts.max_left);
    if candidates.len() < 2 || (left.is_empty() && !opts.without_context) {
        return order;
    }
    let right = head(ctx.right, opts.max_right);
    // Without a base model the only counts are the few learned from the
    // user's own text: too sparse to say how common a word is.
    let discount = if lm.base.is_empty() {
        1.0
    } else {
        opts.frequency_discount
    };
    let scores: Vec<f64> = candidates
        .iter()
        .enumerate()
        .map(|(i, cand)| {
            let word = format!("{cand}{}", ctx.okuri);
            let in_context = lm.score(left, &format!("{word}{right}"));
            // `right` is the same for every candidate, so leaving it out
            // here only shifts all scores by the same amount.
            let alone = lm.score("", &word);
            in_context - discount * alone - opts.prior_weight * ((1 + i) as f64).ln()
        })
        .collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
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
    fn picks_candidate_that_fits_left_context() {
        let m = lm("喉が渇く。喉が渇いた。洗濯物が乾く。");
        let cands = c(&["乾", "渇"]);
        let ctx = Context {
            left: "喉が",
            okuri: "く",
            right: "",
        };
        assert_eq!(rank(&m, &cands, &ctx, &RankOptions::default()), vec![1, 0]);
        let ctx = Context {
            left: "洗濯物が",
            okuri: "く",
            right: "",
        };
        assert_eq!(rank(&m, &cands, &ctx, &RankOptions::default()), vec![0, 1]);
    }

    #[test]
    fn keeps_dictionary_order_without_context() {
        let m = lm("革の財布。革の靴。");
        let cands = c(&["川", "革"]);
        let ctx = Context::default();
        assert_eq!(rank(&m, &cands, &ctx, &RankOptions::default()), vec![0, 1]);
        let opts = RankOptions {
            without_context: true,
            ..Default::default()
        };
        assert_eq!(
            rank(
                &m,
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
        };
        assert_eq!(rank(&m, &cands, &ctx, &RankOptions::default())[0], 1);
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
            };
            assert_eq!(
                rank(&lm, &cands, &ctx, &RankOptions::default()),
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
        };
        assert_eq!(rank(&lm, &cands, &ctx, &RankOptions::default()), vec![1, 0]);
        let ctx = Context {
            left: "変な",
            okuri: "",
            right: "を張る",
        };
        assert_eq!(rank(&lm, &cands, &ctx, &RankOptions::default()), vec![0, 1]);
    }

    #[test]
    fn unknown_text_keeps_order() {
        let m = lm("");
        let cands = c(&["一", "二", "三"]);
        let ctx = Context {
            left: "これは",
            okuri: "",
            right: "",
        };
        assert_eq!(
            rank(&m, &cands, &ctx, &RankOptions::default()),
            vec![0, 1, 2]
        );
    }
}
