//! Score candidates with zenz, a small GPT-2 trained for kana-kanji
//! conversion (Miwa Keita's zenz-v3, made for azooKey's Zenzai), run with
//! llama.cpp.
//!
//! zenz reads `[EE02 left context] EE00 reading-in-katakana EE01` and
//! writes the conversion. DLL does not let it write: SKK's dictionaries
//! give the candidates, and zenz says how likely each is as what follows,
//! `log P(candidate + okurigana, end | prompt)`. The left context is
//! decoded once and kept in the KV cache while typing goes on; each
//! candidate adds only its own few tokens.

use llama_cpp_2::context::params::{KvCacheType, LlamaContextParams};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::kv_overrides::ParamOverrideValue;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::token::LlamaToken;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::OnceLock;

const CONTEXT_TAG: char = '\u{EE02}';
const INPUT_TAG: char = '\u{EE00}';
const OUTPUT_TAG: char = '\u{EE01}';

/// Most characters of left context given to the model (Zenzai gives 40 by
/// default; zenz was trained with longer).
pub const LEFT_CHARS: usize = 100;

/// Most candidates scored at once (each takes a sequence in the cache).
const MAX_SEQS: usize = 32;

const N_CTX: u32 = 512;

/// Tokens computed in one step. The compute buffer is sized for it: 64
/// (as Zenzai has it) instead of 512 keeps about 5MB less, and a long
/// prompt only takes a few steps more.
const N_UBATCH: u32 = 64;

static BACKEND: OnceLock<Option<LlamaBackend>> = OnceLock::new();

fn backend() -> Option<&'static LlamaBackend> {
    BACKEND
        .get_or_init(|| {
            let mut b = LlamaBackend::init().ok()?;
            if std::env::var_os("DLL_ZENZ_LOG").is_none() {
                b.void_logs();
            }
            Some(b)
        })
        .as_ref()
}

pub struct Zenz {
    model: &'static LlamaModel,
    ctx: LlamaContext<'static>,
    /// Tokens of the prompt in sequence 0 of the cache.
    cached: Vec<LlamaToken>,
    /// The left context given last time.
    window: String,
    last_keep: usize,
    eos: LlamaToken,
}

impl Zenz {
    pub fn load(path: &Path, threads: i32) -> Result<Self, String> {
        let backend = backend().ok_or("llama.cpp did not start")?;
        // zenz's GGUF names its own pre-tokenizer (gpt2-small-japanese-char),
        // which only azooKey's llama.cpp knows: it splits as GPT-2 does.
        let model = LlamaModel::load_from_file(backend, path, &LlamaModelParams::default())
            .or_else(|_| {
                let mut params = std::pin::pin!(LlamaModelParams::default());
                let mut value = [0 as std::os::raw::c_char; 128];
                for (v, b) in value.iter_mut().zip(b"gpt-2") {
                    *v = *b as std::os::raw::c_char;
                }
                params.as_mut().append_kv_override(c"tokenizer.ggml.pre", ParamOverrideValue::Str(value));
                LlamaModel::load_from_file(backend, path, &params)
            })
            .map_err(|e| format!("{}: {e}", path.display()))?;
        // Lives as long as the process: the context borrows it.
        let model: &'static LlamaModel = Box::leak(Box::new(model));
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(N_CTX))
            .with_n_batch(N_CTX)
            .with_n_ubatch(N_UBATCH)
            .with_n_seq_max(MAX_SEQS as u32)
            .with_kv_unified(true)
            // The cache at 8 bits instead of 16: about 4MB less. The order
            // of the candidates did not change (examples/replay).
            .with_type_k(KvCacheType::Q8_0)
            .with_type_v(KvCacheType::Q8_0)
            .with_n_threads(threads)
            .with_n_threads_batch(threads);
        let ctx = model
            .new_context(backend, params)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let eos = model.vocab().eos();
        Ok(Self {
            model,
            ctx,
            cached: Vec::new(),
            window: String::new(),
            last_keep: 0,
            eos,
        })
    }

    fn tokenize(&self, text: &str) -> Vec<LlamaToken> {
        self.model.vocab().tokenize(text.as_bytes(), false, true)
    }

    /// `log P(candidate + okuri, end | left, reading)` for each candidate,
    /// in nats. `reading` is the whole reading typed (okurigana included),
    /// in hiragana. None when the model failed.
    pub fn scores(&mut self, left: &str, reading: &str, okuri: &str, candidates: &[String]) -> Option<Vec<f64>> {
        let t0 = std::time::Instant::now();
        let out = self.scores_inner(left, reading, okuri, candidates);
        if std::env::var_os("DLL_ZENZ_TIME").is_some() {
            eprintln!("zenz {:.1} ms {} candidates, {} cached of {}", t0.elapsed().as_secs_f64() * 1e3, candidates.len(), self.last_keep, self.cached.len());
        }
        out
    }

    fn scores_inner(&mut self, left: &str, reading: &str, okuri: &str, candidates: &[String]) -> Option<Vec<f64>> {
        let left = self.window_for(&left.replace('\n', ""));
        let mut prompt = String::new();
        if !left.is_empty() {
            prompt.push(CONTEXT_TAG);
            prompt.push_str(&left);
        }
        prompt.push(INPUT_TAG);
        prompt.push_str(&katakana(reading));
        prompt.push(OUTPUT_TAG);
        let tokens = self.tokenize(&prompt);
        let outs: Vec<Vec<LlamaToken>> = candidates
            .iter()
            .take(MAX_SEQS - 1)
            .map(|c| {
                let mut t = self.tokenize(&format!("{c}{okuri}"));
                t.push(self.eos);
                t
            })
            .collect();
        if tokens.is_empty() || tokens.len() + outs.iter().map(Vec::len).max().unwrap_or(0) >= N_CTX as usize {
            return None;
        }
        // Keep what the cache already holds of this prompt (the left
        // context, mostly) and decode the rest.
        let keep = self
            .cached
            .iter()
            .zip(&tokens)
            .take_while(|(a, b)| a == b)
            .count()
            .min(tokens.len() - 1);
        let mut keep = keep;
        if !self.ctx.clear_kv_cache_seq(Some(0), Some(keep as u32), None).ok()? {
            self.ctx.clear_kv_cache();
            keep = 0;
        }
        self.last_keep = keep;
        let rest = &tokens[keep..];
        let mut batch = LlamaBatch::new(N_CTX as usize, MAX_SEQS as i32);
        for (i, t) in rest.iter().enumerate() {
            batch.add(*t, (keep + i) as i32, &[0], i + 1 == rest.len()).ok()?;
        }
        self.ctx.decode(&mut batch).ok()?;
        self.cached = tokens.clone();
        let first = log_softmax(self.ctx.get_logits_ith(batch.n_tokens() - 1));
        // Each candidate in its own sequence, sharing the prompt.
        let base = tokens.len() as i32;
        batch.clear();
        let mut at = Vec::new();
        for (s, out) in outs.iter().enumerate() {
            let seq = s as i32 + 1;
            self.ctx.copy_kv_cache_seq(0, seq, None, None).ok()?;
            let mut idx = Vec::new();
            // The last token (the end) predicts nothing we need.
            for (i, t) in out[..out.len() - 1].iter().enumerate() {
                idx.push(batch.n_tokens());
                batch.add(*t, base + i as i32, &[seq], true).ok()?;
            }
            at.push(idx);
        }
        if batch.n_tokens() > 0 {
            self.ctx.decode(&mut batch).ok()?;
        }
        let mut scores: Vec<f64> = outs
            .iter()
            .zip(&at)
            .map(|(out, idx)| {
                let mut lp = first[out[0].0 as usize] as f64;
                for (k, &i) in idx.iter().enumerate() {
                    let l = log_softmax(self.ctx.get_logits_ith(i));
                    lp += l[out[k + 1].0 as usize] as f64;
                }
                lp
            })
            .collect();
        for s in 1..=outs.len() {
            self.ctx.clear_kv_cache_seq(Some(s as u32), None, None).ok()?;
        }
        // Past MAX_SEQS: as unlikely as the least likely scored.
        let floor = scores.iter().copied().fold(f64::INFINITY, f64::min);
        scores.resize(candidates.len(), floor);
        Some(scores)
    }
}

impl Zenz {
    /// The left context to give: where typing went on from last time, the
    /// same start as then, so the cache still holds it; otherwise the
    /// last [`LEFT_CHARS`].
    fn window_for(&mut self, left: &str) -> String {
        let w = &self.window;
        let window = match left.rfind(w.as_str()) {
            Some(i) if !w.is_empty() && left[i..].chars().count() <= LEFT_CHARS * 3 / 2 => left[i..].to_string(),
            _ => tail(left, LEFT_CHARS).to_string(),
        };
        self.window = window.clone();
        window
    }
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|&l| (l - max).exp()).sum();
    let z = max + sum.ln();
    logits.iter().map(|&l| l - z).collect()
}

fn tail(s: &str, n: usize) -> &str {
    let count = s.chars().count();
    if count <= n {
        return s;
    }
    let (i, _) = s.char_indices().nth(count - n).unwrap();
    &s[i..]
}

/// Hiragana to katakana (the rest as it is).
pub fn katakana(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\u{3041}'..='\u{3096}' => char::from_u32(c as u32 + 0x60).unwrap(),
            _ => c,
        })
        .collect()
}
