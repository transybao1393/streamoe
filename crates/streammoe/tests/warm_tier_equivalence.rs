//! Warm-tier equivalence: experts read from a warm tier
//! (`OpenConfig::fast_experts_dir`, `warm_experts/`) must give the
//! same output as reading them from the layer files. Run A reads
//! everything from the model's disk and records which experts it read;
//! the most-read ones are copied into a warm tier in a temp dir; run B
//! reads those from the copy. Logits must be **bit-identical** and the
//! greedy tokens equal, and run B must have read from the copy.
//!
//! Both runs are under a memory cap (the warm tier is used only by the
//! pread path a cap selects) with the RAM hot tier off, so every expert
//! comes from disk. The copy is 32 experts (~54 MiB for a3b 4-bit).
//!
//! Needs the a3b model; check the host first:
//! ```text
//! scripts/check_test_host.sh
//! cargo test -p streammoe --features model-qwen3-6-35b-a3b \
//!     --test warm_tier_equivalence -- --include-ignored --test-threads=1
//! ```

#![cfg(all(target_os = "macos", feature = "model-qwen3-6-35b-a3b"))]

#[allow(dead_code)]
mod common;

use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use common::diff_helpers::default_a3b_paths;
use streammoe::riir::io::expert_io::{declared_stride, layout_and_stride};
use streammoe::riir::io::warm_tier::{DATA_FILE, INDEX_FILE, INDEX_VERSION, WARM_DIR, WarmIndex};
use streammoe::riir::variants::VARIANT;
use streammoe::{Ctx, OpenConfig};

const GIB: u64 = 1 << 30;
const N_CTX: usize = 1024;
const DECODE: usize = 12;
const WARM: usize = 32;

fn cfg(fast: Option<PathBuf>) -> OpenConfig {
    OpenConfig {
        n_ctx: N_CTX,
        mem_cap: Some(4 * GIB),
        hot_tier_bytes: Some(0),
        max_checkpoints: 0,
        fast_experts_dir: fast,
        ..OpenConfig::default()
    }
}

fn open(cfg: &OpenConfig) -> Ctx {
    let p = default_a3b_paths();
    Ctx::open_with(&p.weights, &p.manifest, &p.vocab, &p.root, false, cfg).expect("open")
}

/// Prefill a fixed prompt, then greedy-decode: every step's logits and
/// the chosen tokens.
fn run(ctx: &mut Ctx) -> (Vec<Vec<f32>>, Vec<i32>) {
    let prompt: Vec<i32> = (0..40).map(|i| 1000 + 7 * i).collect();
    let mut logits = vec![0f32; ctx.n_vocab()];
    ctx.eval_prompt(&prompt, 0, 0, &mut logits).expect("prefill");
    let mut all = vec![logits.clone()];
    let mut toks = Vec::new();
    for pos in prompt.len()..prompt.len() + DECODE {
        let tok = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as i32).unwrap();
        toks.push(tok);
        ctx.eval_token(tok, pos, 0, &mut logits).expect("decode");
        all.push(logits.clone());
    }
    (all, toks)
}

/// Copy the `WARM` most-read experts of `counts` from `root` into a
/// warm tier under `fast`, as `tools/warm_experts.py build` does.
fn build_warm_tier(root: &Path, fast: &Path, counts: &[u32]) -> usize {
    let v = VARIANT;
    let sub = root.join("packed_experts");
    let declared = declared_stride(&sub);
    let layer_bytes: Vec<Option<u64>> = (0..v.num_layers)
        .map(|l| std::fs::metadata(sub.join(format!("layer_{l:02}.bin"))).ok().map(|m| m.len()))
        .collect();
    let (layout, stride) = layout_and_stride(layer_bytes[0].expect("layer 0"), declared);
    let es = layout.expert_size();
    let mut ids: Vec<usize> = (0..counts.len()).filter(|&i| counts[i] > 0).collect();
    ids.sort_by_key(|&i| (std::cmp::Reverse(counts[i]), i));
    ids.truncate(WARM);
    ids.sort();
    let dir = fast.join(WARM_DIR);
    std::fs::create_dir_all(&dir).unwrap();
    let mut data = Vec::with_capacity(ids.len() * es);
    let mut blob = vec![0u8; es];
    for &i in &ids {
        let (l, e) = (i / v.num_experts, i % v.num_experts);
        let f = std::fs::File::open(sub.join(format!("layer_{l:02}.bin"))).unwrap();
        f.read_exact_at(&mut blob, e as u64 * stride).unwrap();
        data.extend_from_slice(&blob);
    }
    std::fs::write(dir.join(DATA_FILE), &data).unwrap();
    let idx = WarmIndex {
        version: INDEX_VERSION,
        num_layers: v.num_layers,
        num_experts: v.num_experts,
        expert_size: es,
        slot_stride: es,
        layer_bytes,
        slots: ids.iter().map(|&i| [(i / v.num_experts) as u32, (i % v.num_experts) as u32]).collect(),
    };
    std::fs::write(dir.join(INDEX_FILE), serde_json::to_vec(&idx).unwrap()).unwrap();
    ids.len()
}

#[test]
#[ignore = "needs a3b weights; run scripts/check_test_host.sh first"]
fn warm_tier_matches_reading_from_the_layer_files() {
    let mut a = open(&cfg(None));
    let base = run(&mut a);
    let counts = a.disk_read_counts();
    assert!(counts.iter().any(|&c| c > 0), "run A read nothing from disk");
    drop(a);

    let fast = std::env::temp_dir().join(format!("streammoe-warm-equiv-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&fast);
    let n = build_warm_tier(&default_a3b_paths().root, &fast, &counts);

    let mut b = open(&cfg(Some(fast.clone())));
    assert_eq!(b.warm_experts(), n);
    let got = run(&mut b);
    let st = b.expert_io_stats();
    eprintln!("[warm-equiv] {n} warm experts; fast-dir bytes {} of {}", st.fast_dir_bytes, st.disk_bytes);
    drop(b);
    let _ = std::fs::remove_dir_all(&fast);

    assert!(st.fast_dir_bytes > 0, "run B read nothing from the warm tier");
    assert_eq!(base.1, got.1, "greedy tokens differ");
    for (step, (x, y)) in base.0.iter().zip(&got.0).enumerate() {
        assert!(x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()), "logits differ at step {step}");
    }
}
