//! Per-token cost of turning an answer's tokens into text, on a real
//! tokenizer (no model needed):
//!
//!   cargo run --release -p streammoe-chat-core --example decode_bench -- ~/models/qwen3-6-35b-a3b
//!
//! Times tokenizers' `get_vocab_size(true)` alone (it builds the whole
//! vocabulary map), then [`Tok::decode`] of a growing 120-token answer,
//! once per token as `Answer::next` calls it. Medians in ms.

use std::path::PathBuf;
use std::time::Instant;

use streammoe_chat_core::template::Kind;
use streammoe_chat_core::tok::Tok;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn main() {
    let model = PathBuf::from(std::env::args().nth(1).expect("model folder"));
    let tok = Tok::load(&model, Kind::Think).expect("tokenizer");
    let vocab: Vec<f64> = (0..50)
        .map(|_| {
            let t = Instant::now();
            std::hint::black_box(tok.tok.get_vocab_size(true));
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    let ids = tok.encode(
        "Photosynthesis is how plants make their own food. They take in sunlight, water from the soil and \
         carbon dioxide from the air, and turn them into sugar, which gives them energy to grow. Oxygen is \
         left over, and plants let it out into the air, which is lucky for us, because we need it to breathe. \
         The green stuff in leaves, called chlorophyll, is what catches the sunlight.",
    );
    let n = ids.len().min(120);
    let mut per_token = Vec::new();
    for _ in 0..5 {
        for k in 1..=n {
            let t = Instant::now();
            std::hint::black_box(tok.decode(&ids[..k]));
            per_token.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    println!(
        "vocab {} entries: get_vocab_size(true) {:.3} ms; Tok::decode per token ({n}-token answer) {:.3} ms",
        tok.tok.get_vocab_size(true),
        median(vocab),
        median(per_token)
    );
}
