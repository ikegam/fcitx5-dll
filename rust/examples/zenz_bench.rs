//! Time zenz decodes: `cargo run --release --features zenz --example zenz_bench -- MODEL.gguf`
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use std::num::NonZeroU32;
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let mut backend = LlamaBackend::init().unwrap();
    backend.void_logs();
    let model = LlamaModel::load_from_file(&backend, &path, &LlamaModelParams::default()).unwrap();
    for (threads, seqs, n_ctx) in [(1, 1, 512), (2, 1, 512), (2, 32, 512), (4, 1, 512)] {
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(n_ctx))
            .with_n_batch(n_ctx)
            .with_n_seq_max(seqs)
            .with_kv_unified(true)
            .with_n_threads(threads)
            .with_n_threads_batch(threads);
        let mut ctx = model.new_context(&backend, params).unwrap();
        let toks = model.vocab().tokenize("今日は良い天気なので、公園へ散歩に行きました。".repeat(4).as_bytes(), false, true);
        let mut batch = LlamaBatch::new(512, 1);
        for (i, t) in toks.iter().enumerate() {
            batch.add(*t, i as i32, &[0], i + 1 == toks.len()).unwrap();
        }
        let t = Instant::now();
        ctx.decode(&mut batch).unwrap();
        let prompt = t.elapsed();
        let mut pos = toks.len() as i32;
        let t = Instant::now();
        for k in 0..20 {
            batch.clear();
            batch.add(toks[k], pos, &[0], true).unwrap();
            pos += 1;
            ctx.decode(&mut batch).unwrap();
        }
        let one = t.elapsed() / 20;
        let t = Instant::now();
        for k in 0..10 {
            batch.clear();
            for j in 0..10 {
                batch.add(toks[k + j], pos, &[0], j == 9).unwrap();
                pos += 1;
            }
            ctx.decode(&mut batch).unwrap();
        }
        let ten = t.elapsed() / 10;
        println!("threads {threads} seqs {seqs}: prompt {} tokens {:.1} ms, 1 token {:.2} ms, 10 tokens {:.2} ms", toks.len(), prompt.as_secs_f64() * 1e3, one.as_secs_f64() * 1e3, ten.as_secs_f64() * 1e3);
    }
}
