//! Decode chain (prototype B): decode with `STREAMMOE_CHAIN` against
//! decode without it, on the same model, prompt and fed tokens.
//!
//! Three contexts, one at a time: chain off (the reference), `linear`
//! (linear-attention layers chained) and `all`. Each prefills the same
//! prompt and is fed the reference's greedy tokens, so every step
//! compares the same input (teacher forcing). The chained routes differ
//! from the CPU's only in the router weights' last bits (the GPU
//! softmax sums in another order; `tests/chain_route.rs`), so the
//! logits must agree closely and the greedy token must not change,
//! except at a near tie in the reference.
//!
//! Under a cap the hot tier must hold whole layers for any to chain:
//! the test seeds the first `STREAMMOE_HOT_SEED_LAYERS` layers whole
//! (default 8; as many as fit), the same in all three runs, and sets
//! `STREAMMOE_CHAIN_PARTIAL=1` so those chain without the rest. At
//! 20 GiB or uncapped (mmap) every layer chains.
//!
//! ```text
//! STREAMMOE_TEST_CAP_GIB=4 cargo test --release --features model-qwen3-6-35b-a3b \
//!     --test chain_decode -- --ignored --nocapture
//! ```
#![cfg(feature = "model-qwen3-6-35b-a3b")]

mod common;

use common::diff_helpers::{argmax, cosine_sim, default_a3b_paths, open_model};

const PROMPT_TOKENS: usize = 160;
const STEPS: usize = 24;

struct Run {
    logits: Vec<Vec<f32>>,
    chained: Vec<usize>,
}

fn run(chain: Option<&str>, prompt: &[i32], fed: Option<&[i32]>) -> Run {
    // SAFETY: set before the context (and its threads) exist; the
    // previous context is dropped.
    unsafe {
        match chain {
            Some(m) => std::env::set_var("STREAMMOE_CHAIN", m),
            None => std::env::remove_var("STREAMMOE_CHAIN"),
        }
    }
    let p = default_a3b_paths();
    let mut ctx = open_model(&p.weights, &p.manifest, &p.vocab, &p.root, false).expect("Ctx::open");
    let mut logits = vec![0.0f32; ctx.n_vocab()];
    ctx.eval_prompt(prompt, 0, 0, &mut logits).expect("eval_prompt");
    let mut out = Run { logits: vec![logits.clone()], chained: Vec::new() };
    for step in 0..STEPS {
        let tok = match fed {
            Some(f) => f[step],
            None => argmax(&logits),
        };
        ctx.eval_token(tok, prompt.len() + step, 0, &mut logits).expect("eval_token");
        out.logits.push(logits.clone());
        out.chained.push(ctx.decode_chained_layers());
    }
    out
}

#[test]
#[ignore = "loads the a3b model; run one test binary at a time"]
fn chained_decode_matches_unchained() {
    // Chain the resident layers even when others are not (the
    // default chains only a fully resident model).
    // SAFETY: before any context exists.
    unsafe { std::env::set_var("STREAMMOE_CHAIN_PARTIAL", "1") };
    if std::env::var_os("STREAMMOE_HOT_SEED_LAYERS").is_none() {
        // SAFETY: before any context exists.
        unsafe { std::env::set_var("STREAMMOE_HOT_SEED_LAYERS", "8") };
    }
    // A fixed, text-like prompt: ids from the common range, repeating
    // with a period so attention has something to find.
    let prompt: Vec<i32> = (0..PROMPT_TOKENS as i32).map(|i| 300 + (i * 37) % 4000 + (i / 50) * 11).collect();

    let reference = run(None, &prompt, None);
    let fed: Vec<i32> = reference.logits[..STEPS].iter().map(|l| argmax(l)).collect();
    let mut failures = Vec::new();
    for mode in ["linear", "all"] {
        let r = run(Some(mode), &prompt, Some(&fed));
        let mut worst_cos = 1.0f32;
        let mut worst_abs = 0.0f32;
        for (step, (a, b)) in reference.logits.iter().zip(&r.logits).enumerate() {
            let cos = cosine_sim(a, b);
            let abs = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            worst_cos = worst_cos.min(cos);
            worst_abs = worst_abs.max(abs);
            let (ra, rb) = (argmax(a), argmax(b));
            let mut sorted = a.clone();
            sorted.sort_by(|x, y| y.total_cmp(x));
            let tie = sorted[0] - sorted[1] < 0.05;
            let chained = if step == 0 { 0 } else { r.chained[step - 1] };
            eprintln!(
                "[chain {mode}] step {step:2}  chained layers {chained:2}  argmax {ra} vs {rb}{}  cos {cos:.7}  max |d| {abs:.2e}",
                if tie { " (near tie)" } else { "" }
            );
            if (ra != rb && !tie) || cos < 0.9999 {
                failures.push(format!("{mode} step {step}"));
            }
        }
        let chained = r.chained.iter().copied().max().unwrap_or(0);
        eprintln!("[chain {mode}] {STEPS} steps: up to {chained} layers chained, lowest cos {worst_cos:.7}, max |d| {worst_abs:.2e}");
        assert!(chained > 0, "[chain {mode}] no layer chained: is the hot tier seeded whole?");
    }
    assert!(failures.is_empty(), "chained decode differs: {failures:?}");
}
