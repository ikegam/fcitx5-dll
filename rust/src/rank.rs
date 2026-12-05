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
}

impl Default for RankOptions {
    fn default() -> Self {
        Self {
            prior_weight: 1.0,
            max_left: 16,
            max_right: 2,
            without_context: false,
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
    let scores: Vec<f64> = candidates
        .iter()
        .enumerate()
        .map(|(i, cand)| {
            let mut s = String::with_capacity(cand.len() + ctx.okuri.len() + right.len());
            s.push_str(cand);
            s.push_str(ctx.okuri);
            s.push_str(right);
            lm.score(left, &s) - opts.prior_weight * ((1 + i) as f64).ln()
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
