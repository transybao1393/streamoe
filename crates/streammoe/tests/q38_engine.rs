//! Qwen3.8-Flash-Next through the public context: `Ctx::open_with`
//! under a memory cap, `eval_prompt` / `eval_token`, checkpoints,
//! against the reference goldens of the tiny random-weight model.
//!
//! Needs `--features model-qwen3-8-flash-next-tiny` and
//! `STREAMMOE_Q38_TINY` = the `tiny/` directory written by
//! `tools/model_layer/qwen3_8_flash_next/make_tiny.py --shapes engine`
//! (with `streammoe/` converted by `convert.py`). Skips when unset.
//!
//! ```text
//! STREAMMOE_Q38_TINY=…/tiny cargo test -p streammoe \
//!     --features model-qwen3-8-flash-next-tiny --test q38_engine
//! ```

#![cfg(all(target_os = "macos", feature = "model-qwen3-8-flash-next-tiny"))]

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use streammoe::{Ctx, OpenConfig};

/// `max |Δ| ≤ TOL · max |golden|` per logits row (the reference runs
/// the same 4-bit weights in f32; measured ~6e-5).
const TOL: f32 = 2e-3;
const GIB: u64 = 1 << 30;

fn tiny_dir() -> Option<PathBuf> {
    let d = PathBuf::from(std::env::var_os("STREAMMOE_Q38_TINY")?);
    d.join("goldens.safetensors").is_file().then_some(d)
}

struct Golden {
    ids: Vec<i32>,
    rows: Vec<Vec<f32>>,
    decode: Vec<i32>,
}

fn goldens(dir: &Path) -> Vec<Golden> {
    let bytes = std::fs::read(dir.join("goldens.safetensors")).unwrap();
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let data = &bytes[8 + n..];
    let mut t: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
    for (k, v) in header.as_object().unwrap() {
        let Some(dtype) = v.get("dtype").and_then(|d| d.as_str()) else { continue };
        let shape: Vec<usize> = v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let o = v["data_offsets"].as_array().unwrap();
        let s = &data[o[0].as_u64().unwrap() as usize..o[1].as_u64().unwrap() as usize];
        let vals: Vec<f32> = match dtype {
            "F32" => s.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "I64" => s.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
            _ => continue,
        };
        t.insert(k.clone(), (shape, vals));
    }
    let mut out = Vec::new();
    for i in 0.. {
        let k = |f: &str| format!("q4.p{i}.{f}");
        let Some((_, ids)) = t.get(&k("input_ids")) else { break };
        let (ps, pl) = &t[&k("prefill_logits")];
        let (_, dl) = &t[&k("decode_logits")];
        let v = ps[1];
        out.push(Golden {
            ids: ids.iter().map(|&x| x as i32).collect(),
            rows: pl.chunks(v).chain(dl.chunks(v)).map(|r| r.to_vec()).collect(),
            decode: t[&k("decode_tokens")].1.iter().map(|&x| x as i32).collect(),
        });
    }
    assert!(!out.is_empty());
    out
}

fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    let scale = b.iter().fold(0.0f32, |m, &x| m.max(x.abs())).max(1e-6);
    a.iter().zip(b).fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs())) / scale
}

fn open(dir: &Path, cap: Option<u64>) -> Ctx {
    let m = dir.join("streammoe");
    let a = m.join("artifacts");
    let cfg = OpenConfig { n_ctx: 64, mem_cap: cap, ..OpenConfig::default() };
    Ctx::open_with(
        &a.join("model_weights.bin"),
        &a.join("model_weights.json"),
        &a.join("vocab.bin"),
        &m.join("root"),
        false,
        &cfg,
    )
    .expect("open the tiny model")
}

/// Every golden prompt: `eval_token` row by row (prefill positions,
/// then the golden decode tokens), and `eval_prompt` over the whole
/// prompt for its last row. Under a 2 GiB cap.
#[test]
fn ctx_matches_goldens_under_cap() {
    let Some(dir) = tiny_dir() else {
        eprintln!("[q38_engine] STREAMMOE_Q38_TINY unset: skipped");
        return;
    };
    let gs = goldens(&dir);
    let mut ctx = open(&dir, Some(2 * GIB));
    let v = ctx.n_vocab();
    let mut logits = vec![0.0f32; v];
    let mut worst = 0.0f32;
    for (pi, g) in gs.iter().enumerate() {
        ctx.memory_clear();
        for (r, &tok) in g.ids.iter().chain(&g.decode).enumerate() {
            ctx.eval_token(tok, r, 0, &mut logits).unwrap();
            let e = rel_err(&logits, &g.rows[r]);
            worst = worst.max(e);
            assert!(e <= TOL, "prompt {pi} row {r}: rel err {e}");
        }
        assert_eq!(ctx.memory_seq_pos_max(0), (g.ids.len() + g.decode.len()) as i32 - 1);
        // The prompt path.
        ctx.memory_clear();
        ctx.eval_prompt(&g.ids, 0, 0, &mut logits).unwrap();
        let e = rel_err(&logits, &g.rows[g.ids.len() - 1]);
        assert!(e <= TOL, "prompt {pi} eval_prompt: rel err {e}");
        // Decode continues from the prompt.
        ctx.eval_token(g.decode[0], g.ids.len(), 0, &mut logits).unwrap();
        assert!(rel_err(&logits, &g.rows[g.ids.len()]) <= TOL);
    }
    // A position that does not continue the sequence is refused.
    assert!(ctx.eval_token(1, 3, 0, &mut logits).is_err());
    eprintln!("[q38_engine] worst rel err vs goldens {worst:.3e}");
}

/// `checkpoint_pos` / `restore_to` and `state_save` / `state_load`
/// reproduce the continuation exactly; `memory_seq_rm` refuses a
/// middle truncation.
#[test]
fn ctx_checkpoints_round_trip() {
    let Some(dir) = tiny_dir() else {
        eprintln!("[q38_engine] STREAMMOE_Q38_TINY unset: skipped");
        return;
    };
    let gs = goldens(&dir);
    let g = &gs[0];
    let mut ctx = open(&dir, Some(2 * GIB));
    let v = ctx.n_vocab();
    let mut logits = vec![0.0f32; v];
    let cut = g.ids.len() - 2;
    ctx.memory_clear();
    ctx.eval_prompt(&g.ids[..cut], 0, 0, &mut logits).unwrap();
    ctx.checkpoint_pos(cut as i32).unwrap();
    let mut snap = vec![0u8; ctx.state_size()];
    ctx.state_save(&mut snap).unwrap();
    let tail: Vec<i32> = g.ids[cut..].iter().chain(&g.decode).copied().collect();
    let mut run = |ctx: &mut Ctx| -> Vec<Vec<f32>> {
        tail.iter()
            .enumerate()
            .map(|(i, &t)| {
                let mut l = vec![0.0f32; v];
                ctx.eval_token(t, cut + i, 0, &mut l).unwrap();
                l
            })
            .collect()
    };
    let first = run(&mut ctx);
    for (i, row) in first.iter().enumerate() {
        assert!(rel_err(row, &g.rows[cut + i]) <= TOL);
    }
    assert!(!ctx.memory_seq_rm(0, 5, -1), "middle truncation must be refused");
    ctx.restore_to(cut as i32).unwrap();
    assert_eq!(ctx.memory_seq_pos_max(0), cut as i32 - 1);
    assert_eq!(run(&mut ctx), first, "restore_to");
    ctx.state_load(&snap).unwrap();
    assert_eq!(run(&mut ctx), first, "state_load");
    assert!(ctx.memory_seq_rm(0, 0, -1));
    assert_eq!(ctx.memory_seq_pos_max(0), -1);
}

/// The default prefill settings through the context under a cap: a
/// 560-token prompt runs as one layer-major window of a 512-token chunk
/// plus 48 (prefill staging at the padded stride, whole-layer reads,
/// reads overlapping the GPU),
/// matches `eval_token` row by row on its last row within the Metal
/// tolerance, and the footprint stays under the cap; with the hot
/// tier, bit for bit the same logits as without.
#[test]
fn ctx_long_prompt_default_prefill_under_cap() {
    let Some(dir) = tiny_dir() else {
        eprintln!("[q38_engine] STREAMMOE_Q38_TINY unset: skipped");
        return;
    };
    let m = dir.join("streammoe");
    let a = m.join("artifacts");
    let cap = 2 * GIB;
    let open = |hot: Option<u64>| {
        let cfg = OpenConfig { n_ctx: 576, mem_cap: Some(cap), hot_tier_bytes: hot, ..OpenConfig::default() };
        Ctx::open_with(
            &a.join("model_weights.bin"),
            &a.join("model_weights.json"),
            &a.join("vocab.bin"),
            &m.join("root"),
            false,
            &cfg,
        )
        .expect("open the tiny model")
    };
    let mut ctx = open(Some(0));
    let v = ctx.n_vocab();
    let prompt: Vec<i32> = (0..560).map(|i| ((i * 37 + 5) % v) as i32).collect();
    let mut per_token = vec![0.0f32; v];
    for (i, &t) in prompt.iter().enumerate() {
        ctx.eval_token(t, i, 0, &mut per_token).unwrap();
    }
    ctx.memory_clear();
    let mut batched = vec![0.0f32; v];
    ctx.eval_prompt(&prompt, 0, 0, &mut batched).unwrap();
    let e = rel_err(&batched, &per_token);
    let st = ctx.expert_io_stats();
    let fp = ctx.footprint().expect("footprint");
    eprintln!(
        "[q38_engine] 560-token prompt: eval_prompt vs eval_token rel err {e:.3e}; prefill reads {} ({} B); \
         footprint {:.1} MiB of cap {} MiB",
        st.prefill.reads,
        st.prefill.bytes,
        fp.current as f64 / (1u64 << 20) as f64,
        cap >> 20
    );
    assert!(e <= 1e-3, "eval_prompt vs eval_token: {e}");
    assert!(st.prefill.reads > 0, "the prompt read its experts as prefill");
    assert!(fp.current <= cap, "footprint over the cap");
    // The hot tier takes the rest of the cap: same logits.
    let mut ctx = open(None);
    let mut hot = vec![0.0f32; v];
    ctx.eval_prompt(&prompt, 0, 0, &mut hot).unwrap();
    ctx.memory_clear();
    ctx.eval_prompt(&prompt, 0, 0, &mut hot).unwrap();
    assert!(ctx.expert_io_stats().hot.unwrap_or_default().hits > 0, "no hot-tier hits");
    assert!(hot.iter().zip(&batched).all(|(x, y)| x.to_bits() == y.to_bits()), "hot tier changed the logits");
    assert!(ctx.footprint().expect("footprint").current <= cap);
}

/// Packed 3-bit experts through the context: `tools/requant_experts.py`
/// and `tools/pack_experts.py` (needs `python3` with NumPy) write
/// 3-bit copies of the tiny experts under `CARGO_TARGET_TMPDIR`; the
/// context detects each layout at open and, under a cap, gives the
/// packed copy the nibble copy's logits bit for bit — a 560-token
/// `eval_prompt` (prefill staging at the padded stride), then decode
/// steps.
#[test]
fn ctx_packed_3bit_matches_nibbles_under_cap() {
    let Some(dir) = tiny_dir() else {
        eprintln!("[q38_engine] STREAMMOE_Q38_TINY unset: skipped");
        return;
    };
    let m = dir.join("streammoe");
    let a = m.join("artifacts");
    let tools = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools");
    let tmp = Path::new(env!("CARGO_TARGET_TMPDIR")).join("q38_packed_3bit");
    let (nib, packed) = (tmp.join("root-3nib"), tmp.join("root-3bit"));
    let _ = std::fs::remove_dir_all(&tmp);
    let py = |args: &[&std::ffi::OsStr]| {
        let st = std::process::Command::new("python3").arg("-I").args(args).status().expect("python3");
        assert!(st.success(), "{args:?}");
    };
    let out = format!("3={}", nib.display());
    py(&[tools.join("requant_experts.py").as_os_str(), m.join("root").as_os_str(), "--out".as_ref(), out.as_ref()]);
    py(&[tools.join("pack_experts.py").as_os_str(), nib.as_os_str(), packed.as_os_str()]);
    for d in [&nib, &packed] {
        std::fs::copy(m.join("root/ngram.mfng"), d.join("ngram.mfng")).unwrap();
    }
    let cap = 2 * GIB;
    // Qwen4 (group 64): the family's gathered GEMM has packed 3-bit at
    // group 32 only, so the packed copy is refused at open.
    #[cfg(feature = "model-qwen4-35b-a3b")]
    {
        let cfg = OpenConfig { n_ctx: 576, mem_cap: Some(cap), ..OpenConfig::default() };
        let open = |root: &Path| {
            Ctx::open_with(&a.join("model_weights.bin"), &a.join("model_weights.json"), &a.join("vocab.bin"), root,
                false, &cfg)
        };
        assert!(open(&packed).is_err(), "packed 3-bit at group 64 must be refused");
        assert!(open(&nib).is_ok(), "3-bit codes in the 4-bit layout open");
        eprintln!("[q38_engine] group 64: packed 3-bit refused at open");
        let _ = std::fs::remove_dir_all(&tmp);
        return;
    }
    #[allow(unreachable_code)]
    let run = |root: &Path| {
        let cfg = OpenConfig { n_ctx: 576, mem_cap: Some(cap), ..OpenConfig::default() };
        let mut ctx = Ctx::open_with(
            &a.join("model_weights.bin"),
            &a.join("model_weights.json"),
            &a.join("vocab.bin"),
            root,
            false,
            &cfg,
        )
        .expect("open the tiny model");
        let v = ctx.n_vocab();
        let prompt: Vec<i32> = (0..560).map(|i| ((i * 37 + 5) % v) as i32).collect();
        let mut rows = vec![vec![0.0f32; v]];
        ctx.eval_prompt(&prompt, 0, 0, &mut rows[0]).unwrap();
        for (i, t) in [5, 17, 300].into_iter().enumerate() {
            let mut l = vec![0.0f32; v];
            ctx.eval_token(t, prompt.len() + i, 0, &mut l).unwrap();
            rows.push(l);
        }
        assert!(ctx.footprint().expect("footprint").current <= cap);
        rows
    };
    let (a3, p3) = (run(&nib), run(&packed));
    // The prompt row: bit-identical (both run the gather GEMM). Decode
    // rows: nibble 3-bit runs the 4-bit per-bucket matvecs there,
    // packed 3-bit the gather GEMM, so f32 rounding only.
    let same = a3[0].iter().zip(&p3[0]).all(|(p, q)| p.to_bits() == q.to_bits());
    assert!(same, "packed 3-bit prompt logits differ from nibble 3-bit");
    let dec = a3[1..].iter().zip(&p3[1..]).map(|(x, y)| rel_err(y, x)).fold(0.0f32, f32::max);
    assert!(dec <= 1e-4, "packed 3-bit decode logits vs nibble 3-bit: rel err {dec}");
    let q4 = run(&m.join("root"));
    eprintln!(
        "[q38_engine] packed 3-bit vs nibble 3-bit over {} rows: prompt bit-identical, decode rel err {dec:.3e}; \
         vs 4-bit rel err {:.3e}",
        a3.len(),
        p3.iter().zip(&q4).map(|(x, y)| rel_err(x, y)).fold(0.0f32, f32::max)
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

/// What the family does not support is refused at open.
#[test]
fn ctx_rejects_unsupported_config() {
    let Some(dir) = tiny_dir() else {
        eprintln!("[q38_engine] STREAMMOE_Q38_TINY unset: skipped");
        return;
    };
    let m = dir.join("streammoe");
    let a = m.join("artifacts");
    for cfg in [
        OpenConfig { n_ctx: 64, layer_range: Some(0..2), ..OpenConfig::default() },
        OpenConfig { n_ctx: 64, max_decode_tokens: 4, ..OpenConfig::default() },
    ] {
        let r = Ctx::open_with(
            &a.join("model_weights.bin"),
            &a.join("model_weights.json"),
            &a.join("vocab.bin"),
            &m.join("root"),
            false,
            &cfg,
        );
        assert!(r.is_err());
    }
}

/// Speculative prefetch and the hot tier through the context, under a
/// cap: the logits of every arm equal prefetch-off / no-tier bit for
/// bit, the counters move, and the footprint stays under the cap.
#[test]
fn ctx_prefetch_and_hot_tier_under_cap() {
    let Some(dir) = tiny_dir() else {
        eprintln!("[q38_engine] STREAMMOE_Q38_TINY unset: skipped");
        return;
    };
    let gs = goldens(&dir);
    let m = dir.join("streammoe");
    let a = m.join("artifacts");
    let es = 30720u64; // the tiny model's expert size (layout.json)
    let cap = 2 * GIB;
    // (label, prefetch_experts, lookahead, hot_tier_bytes)
    let arms: [(&str, Option<usize>, bool, Option<u64>); 4] = [
        ("off", Some(0), false, Some(0)),
        ("default prefetch (capped)", None, false, Some(0)),
        ("prefetch 1 + lookahead, 8-expert tier", Some(1), true, Some(8 * es)),
        ("default prefetch, tier takes the rest", None, false, None),
    ];
    let mut base: Option<Vec<Vec<f32>>> = None;
    for (label, n, ahead, hot) in arms {
        let cfg = OpenConfig {
            n_ctx: 64,
            mem_cap: Some(cap),
            prefetch_experts: n,
            prefetch_lookahead: ahead,
            hot_tier_bytes: hot,
            ..OpenConfig::default()
        };
        let mut ctx = Ctx::open_with(
            &a.join("model_weights.bin"),
            &a.join("model_weights.json"),
            &a.join("vocab.bin"),
            &m.join("root"),
            false,
            &cfg,
        )
        .expect("open the tiny model");
        let v = ctx.n_vocab();
        let mut rows = Vec::new();
        for g in &gs {
            ctx.memory_clear();
            for (r, &tok) in g.ids.iter().chain(&g.decode).enumerate() {
                let mut l = vec![0.0f32; v];
                ctx.eval_token(tok, r, 0, &mut l).unwrap();
                rows.push(l);
            }
        }
        let (hits, misses) = ctx.prefetch_stats();
        let st = ctx.expert_io_stats();
        let h = st.hot.unwrap_or_default();
        let fp = ctx.footprint().expect("footprint");
        eprintln!(
            "[q38_engine] {label}: prefetch hits {hits} misses {misses}, prefetch reads {}, demand reads {}, \
             hot hits {} / misses {}, tier {} slots; footprint {:.1} MiB of cap {} MiB",
            st.prefetch.reads,
            st.demand.reads,
            h.hits,
            h.misses,
            h.capacity,
            fp.current as f64 / (1u64 << 20) as f64,
            cap >> 20
        );
        assert!(fp.current <= cap, "{label}: footprint over the cap");
        match n {
            Some(0) => assert_eq!((hits, st.prefetch.reads), (0, 0), "{label}"),
            _ if hot.is_none() => {} // every expert fits the tier: little left to prefetch
            _ => assert!(hits > 0, "{label}: no prefetch hits"),
        }
        if hot != Some(0) {
            assert!(h.hits > 0, "{label}: no hot-tier hits");
        }
        match &base {
            None => base = Some(rows),
            Some(want) => {
                let same = rows.iter().zip(want).all(|(x, y)| x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()));
                assert!(same, "{label}: logits differ from prefetch off / no tier");
            }
        }
    }
}
