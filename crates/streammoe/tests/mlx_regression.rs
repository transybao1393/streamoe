//! MLX regression test — streammoe vs a pre-captured MLX reference.
//!
//! MLX is the trusted source-of-truth for this codebase's output
//! (higher confidence than llama.cpp). This test asserts that
//! streammoe's top-K logits on a fixed prompt agree with MLX's to
//! within a tight threshold. It's the regression test that would
//! have caught the A3B gate_proj-offset bug immediately (streammoe
//! commit 925f7a0) — pre-fix, argmax wouldn't match; post-fix,
//! top-20 overlap is 20/20.
//!
//! ## Regenerating fixtures
//!
//! When a new variant is added, or when streammoe's numerical
//! behavior is intentionally changed (e.g. bf16 migration), regen
//! the goldens via:
//!
//! ```text
//! uv run --with mlx --with mlx-lm python3 \
//!   tools/mlx_reference/generate_goldens.py \
//!   --model <mlx-model-dir> --variant <slug> \
//!   --out crates/streammoe/tests/fixtures/mlx_golden_<slug>.txt
//! ```
//!
//! ## Running
//!
//! ```text
//! # A3B (18 GB model)
//! cargo test -p streammoe --features model-qwen3-6-35b-a3b \
//!   mlx_regression_a3b -- --ignored
//!
//! # A17B (~220 GB model)
//! cargo test -p streammoe --features model-qwen3-5-a17b \
//!   mlx_regression_a17b -- --ignored
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashSet;
use std::path::{Path, PathBuf};

mod common;
use common::diff_helpers::open_model;

/// "The quick brown fox" per the Qwen3 tokenizer. Shared across all
/// qwen3_5_moe variants (same vocab).
const PROMPT_TOKENS: [i32; 4] = [760, 3841, 13477, 37550];

/// Top-K overlap threshold. streammoe's post-fix result is 20/20;
/// threshold is 19/20 (95%) to allow one cosmetic swap between
/// adjacent logits that differ by < 0.1.
const TOP_K: usize = 20;
const MIN_OVERLAP: usize = 19;

struct Golden {
    argmax: u32,
    top: Vec<(u32, f32)>, // (token_id, logit), sorted desc by logit
}

fn parse_golden(path: &Path) -> Option<Golden> {
    let text = std::fs::read_to_string(path).ok()?;
    Some(parse_golden_text(&text))
}

fn parse_golden_text(text: &str) -> Golden {
    let mut argmax = None;
    let mut top = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("# variant=") {
            // "variant=<slug> prompt=<...> argmax=<N> vocab=<...> top=<...>"
            for field in rest.split_whitespace() {
                if let Some(v) = field.strip_prefix("argmax=") {
                    argmax = Some(v.parse::<u32>().expect("argmax parse"));
                }
            }
            continue;
        }
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let mut parts = line.split('|');
        let _rank = parts.next().expect("rank");
        let tok: u32 = parts.next().expect("tok").parse().expect("tok int");
        let logit: f32 = parts.next().expect("logit").parse().expect("logit f32");
        top.push((tok, logit));
    }
    Golden {
        argmax: argmax.expect("golden header missing argmax"),
        top,
    }
}

fn load_golden_or_skip(path: &Path, variant: &str) -> Golden {
    // Skip ONLY when the fixture is genuinely absent (e.g. a host that
    // never regenerated the MLX golden). On a dev machine the file is
    // always present, so the test actually runs. A present-but-
    // unreadable/unparseable fixture is a real failure, not a skip — it
    // must surface loudly rather than masquerade as a clean pass (see
    // `parse_golden_text`, which panics on malformed content).
    if !path.exists() {
        eprintln!(
            "[{variant}] SKIP  fixture not found at {path:?} — \
             regenerate with tools/mlx_reference/generate_goldens.py"
        );
        std::process::exit(0);
    }
    parse_golden(path).unwrap_or_else(|| {
        panic!("[{variant}] golden present at {path:?} but could not be read")
    })
}

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
}

fn run_streammoe(art: &Path, root: &Path) -> Vec<f32> {
    let mut ctx = open_model(
        &art.join("model_weights.bin"),
        &art.join("model_weights.json"),
        &art.join("vocab.bin"),
        root,
        /* use_2bit */ false,
    )
    .expect("Ctx::open");
    let mut logits = vec![0.0f32; ctx.n_vocab()];
    ctx.eval_prompt(&PROMPT_TOKENS, 0usize, 0, &mut logits)
        .expect("eval_prompt");
    logits
}

fn argmax_of(logits: &[f32]) -> u32 {
    let (idx, _) =
        logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            });
    idx as u32
}

fn top_k_set(logits: &[f32], k: usize) -> HashSet<u32> {
    let mut pairs: Vec<(f32, u32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i as u32))
        .collect();
    pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    pairs.into_iter().take(k).map(|(_, i)| i).collect()
}

fn assert_matches_golden(logits: &[f32], golden: &Golden, variant: &str) {
    let mf_argmax = argmax_of(logits);
    assert_eq!(
        mf_argmax, golden.argmax,
        "[{variant}] streammoe argmax {} != MLX argmax {}",
        mf_argmax, golden.argmax
    );

    let mf_top: HashSet<u32> = top_k_set(logits, TOP_K);
    let mx_top: HashSet<u32> = golden.top.iter().take(TOP_K).map(|(id, _)| *id).collect();
    let overlap = mf_top.intersection(&mx_top).count();
    assert!(
        overlap >= MIN_OVERLAP,
        "[{variant}] top-{TOP_K} overlap {overlap}/{TOP_K} below threshold {MIN_OVERLAP}.\n  \
         streammoe: {:?}\n  mlx:     {:?}\n  mf-only: {:?}\n  mx-only: {:?}",
        {
            let mut v: Vec<u32> = mf_top.iter().copied().collect();
            v.sort();
            v
        },
        {
            let mut v: Vec<u32> = mx_top.iter().copied().collect();
            v.sort();
            v
        },
        {
            let mut v: Vec<u32> = mf_top.difference(&mx_top).copied().collect();
            v.sort();
            v
        },
        {
            let mut v: Vec<u32> = mx_top.difference(&mf_top).copied().collect();
            v.sort();
            v
        },
    );

    // Diagnostic (always emitted on pass — useful for noticing drift
    // before it crosses the threshold).
    let mf_top_logit = logits[mf_argmax as usize];
    let mx_top_logit = golden.top[0].1;
    eprintln!(
        "[{variant}] PASS  argmax={mf_argmax}  overlap={overlap}/{TOP_K}  \
         top-1 logit streammoe={mf_top_logit:.4} mlx={mx_top_logit:.4}"
    );
}

#[cfg(feature = "model-qwen3-6-35b-a3b")]
#[test]
#[ignore]
fn mlx_regression_a3b() {
    let art = PathBuf::from(
        std::env::var("STREAMMOE_SMOKE_ARTIFACTS")
            .unwrap_or("/Volumes/Temp Backup/models/moeflux/qwen3-6-35b-a3b-artifacts".into()),
    );
    let root = PathBuf::from(
        std::env::var("STREAMMOE_SMOKE_ROOT")
            .unwrap_or("/Volumes/Temp Backup/models/moeflux/qwen3-6-35b-a3b-root".into()),
    );
    let golden = load_golden_or_skip(
        &fixtures_dir().join("mlx_golden_qwen3-6-35b-a3b.txt"),
        "qwen3-6-35b-a3b",
    );
    let logits = run_streammoe(&art, &root);
    assert_matches_golden(&logits, &golden, "qwen3-6-35b-a3b");
}

/// MLX's top-K over a decode run (`generate_decode_goldens.py`): the
/// prompt, the tokens fed one at a time after it, and per step the
/// top-K as (token, logit), step 0 being the prompt's last row.
struct DecodeGolden {
    prompt: Vec<i32>,
    fed: Vec<i32>,
    steps: Vec<Vec<(u32, f32)>>,
}

#[cfg(feature = "model-qwen3-6-35b-a3b")]
fn parse_decode_golden(text: &str) -> DecodeGolden {
    let ids = |v: &str| -> Vec<i32> { v.split(',').map(|t| t.parse().expect("token id")).collect() };
    let (mut prompt, mut fed, mut steps) = (None, None, Vec::<Vec<(u32, f32)>>::new());
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("# prompt=") {
            prompt = Some(ids(v));
        } else if let Some(v) = line.strip_prefix("# fed=") {
            fed = Some(ids(v));
        } else if !line.starts_with('#') && !line.is_empty() {
            let f: Vec<&str> = line.split('|').collect();
            let step: usize = f[0].parse().expect("step");
            if steps.len() <= step {
                steps.resize(step + 1, Vec::new());
            }
            steps[step].push((f[2].parse().expect("token"), f[3].parse().expect("logit")));
        }
    }
    let g = DecodeGolden { prompt: prompt.expect("# prompt="), fed: fed.expect("# fed="), steps };
    assert_eq!(g.steps.len(), g.fed.len() + 1, "one top-K per fed token plus the prompt's");
    g
}

/// Decode against MLX: the same tokens fed one at a time after a prompt
/// of over 1,000 tokens, so the decode attention runs over 1,100+ rows
/// (`mlx_regression_a3b` covers the prompt pass only). Every step must
/// have MLX's argmax (unless MLX's top two are within 0.1, a near tie)
/// and at least 19 of its top 20. The CPU decode attention is forced
/// (`STREAMMOE_DECODE_SDPA=cpu`) unless the variable is set, e.g. to
/// `gpu` to check the other path.
#[cfg(feature = "model-qwen3-6-35b-a3b")]
#[test]
#[ignore]
fn mlx_decode_regression_a3b() {
    if std::env::var_os("STREAMMOE_DECODE_SDPA").is_none() {
        // SAFETY: set before any engine thread starts.
        unsafe { std::env::set_var("STREAMMOE_DECODE_SDPA", "cpu") };
    }
    let path = fixtures_dir().join("mlx_decode_golden_qwen3-6-35b-a3b.txt");
    if !path.exists() {
        eprintln!("[decode] SKIP  fixture not found at {path:?} — regenerate with tools/mlx_reference/generate_decode_goldens.py");
        return;
    }
    let g = parse_decode_golden(&std::fs::read_to_string(&path).expect("read the decode fixture"));
    let paths = common::diff_helpers::default_a3b_paths();
    let mut ctx = open_model(&paths.weights, &paths.manifest, &paths.vocab, &paths.root, false).expect("Ctx::open");
    let mut logits = vec![0.0f32; ctx.n_vocab()];
    ctx.eval_prompt(&g.prompt, 0, 0, &mut logits).expect("eval_prompt");
    let mut failed = Vec::new();
    let mut min_overlap = TOP_K;
    for (step, mx) in g.steps.iter().enumerate() {
        if step > 0 {
            let pos = g.prompt.len() + step - 1;
            ctx.eval_token(g.fed[step - 1], pos, 0, &mut logits).expect("eval_token");
        }
        let am = argmax_of(&logits);
        let tie = mx[0].1 - mx[1].1 < 0.1;
        let ours = top_k_set(&logits, TOP_K);
        let theirs: HashSet<u32> = mx.iter().take(TOP_K).map(|(t, _)| *t).collect();
        let overlap = ours.intersection(&theirs).count();
        min_overlap = min_overlap.min(overlap);
        eprintln!(
            "[decode] step {step:2} rows {:4}  argmax {am} mlx {}{}  overlap {overlap}/{TOP_K}  top-1 logit {:.4} mlx {:.4}",
            g.prompt.len() + step,
            mx[0].0,
            if tie { " (near tie)" } else { "" },
            logits[mx[0].0 as usize],
            mx[0].1,
        );
        if (am != mx[0].0 && !tie) || overlap < MIN_OVERLAP {
            failed.push(step);
        }
    }
    eprintln!("[decode] {} steps, lowest top-{TOP_K} overlap {min_overlap}", g.steps.len());
    assert!(failed.is_empty(), "[decode] steps off MLX: {failed:?}");
}

#[cfg(feature = "model-qwen3-5-a17b")]
#[test]
#[ignore]
fn mlx_regression_a17b() {
    let art = PathBuf::from(
        std::env::var("STREAMMOE_SMOKE_ARTIFACTS")
            .unwrap_or("/Volumes/Temp Backup/models/moeflux/qwen3-5-a17b-artifacts".into()),
    );
    let root = PathBuf::from(
        std::env::var("STREAMMOE_SMOKE_ROOT")
            .unwrap_or("/Volumes/Temp Backup/models/moeflux/qwen3-5-a17b-root".into()),
    );
    let golden = load_golden_or_skip(
        &fixtures_dir().join("mlx_golden_qwen3-5-a17b.txt"),
        "qwen3-5-a17b",
    );
    // A17B routes top-10 (`num_experts_per_tok=10`, well under MAX_K=16) —
    // now variant-driven, no runtime knob. streammoe runs the full 10 via the
    // `streammoe_mm_id_map0_k10` gather-id instantiation, matching MLX's
    // top-10 selection exactly.
    let logits = run_streammoe(&art, &root);
    assert_matches_golden(&logits, &golden, "qwen3-5-a17b");
}
