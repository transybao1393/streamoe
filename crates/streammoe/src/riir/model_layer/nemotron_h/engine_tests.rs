//! [`super::engine::NhEngine`] against the MLX reference: the converted
//! tiny model of `tools/model_layer/nemotron_h/make_tiny.py` and its
//! goldens.
//!
//! Needs the `model-nemotron-h-tiny` feature and `STREAMMOE_NH_TINY`
//! pointing at the `make_tiny.py --out` directory's `tiny/` (with
//! `streammoe/` converted by `convert.py` and `goldens.safetensors`).
//! Skips with a message when it is unset.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::engine::{NhEngine, NH_STATE_MAGIC};
use super::engine_exec::NhExec;
use crate::riir::backend::cpu::CpuBackend;
use crate::riir::backend::gpu::MetalBackend;
use crate::riir::io::expert_io::ExpertFiles;
use crate::riir::io::weight_file::WeightFile;
use crate::riir::variants::VARIANT;
use crate::riir::{MetalContext, MtlWeightBuf};

/// Logits against the goldens: `max |Δ| ≤ TOL · max |golden|` per row.
/// The reference runs the same 4-bit weights in f32 (MLX); the engine
/// differs in accumulation order, the Metal kernels' fast math and
/// MLX's chunked (SSD) prefill.
pub const TOL_GOLDEN: f32 = 1e-4;
/// CPU backend vs Metal backend, same metric.
pub const TOL_CPU_METAL: f32 = 5e-5;

pub fn tiny_dir() -> Option<PathBuf> {
    let d = PathBuf::from(std::env::var_os("STREAMMOE_NH_TINY")?);
    if d.join("goldens.safetensors").is_file() && d.join("streammoe/artifacts/model_weights.bin").is_file() {
        Some(d)
    } else {
        eprintln!("[nh engine] STREAMMOE_NH_TINY={} lacks goldens / converted model", d.display());
        None
    }
}

struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

fn read_safetensors(path: &Path) -> HashMap<String, Tensor> {
    let bytes = std::fs::read(path).expect("read goldens");
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + n]).expect("header");
    let data = &bytes[8 + n..];
    let mut out = HashMap::new();
    for (k, v) in header.as_object().unwrap() {
        if k == "__metadata__" {
            continue;
        }
        let shape: Vec<usize> = v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let off = v["data_offsets"].as_array().unwrap();
        let s = &data[off[0].as_u64().unwrap() as usize..off[1].as_u64().unwrap() as usize];
        let data: Vec<f32> = match v["dtype"].as_str().unwrap() {
            "F32" => s.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "I64" => s.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
            _ => continue,
        };
        out.insert(k.clone(), Tensor { shape, data });
    }
    out
}

struct Golden {
    ids: Vec<i32>,
    decode: Vec<i32>,
    /// Prefill rows, then one row per decode token.
    rows: Vec<Vec<f32>>,
}

fn goldens(dir: &Path) -> Vec<Golden> {
    let t = read_safetensors(&dir.join("goldens.safetensors"));
    let v = VARIANT.vocab_size;
    let mut out = Vec::new();
    for i in 0.. {
        let k = |f: &str| format!("q4.p{i}.{f}");
        let Some(ids) = t.get(&k("input_ids")) else { break };
        assert_eq!(t[&k("prefill_logits")].shape[1], v);
        let ints = |x: &Tensor| x.data.iter().map(|&v| v as i32).collect::<Vec<_>>();
        out.push(Golden {
            ids: ints(ids),
            decode: ints(&t[&k("decode_tokens")]),
            rows: t[&k("prefill_logits")]
                .data
                .chunks(v)
                .chain(t[&k("decode_logits")].data.chunks(v))
                .map(|r| r.to_vec())
                .collect(),
        });
    }
    assert!(!out.is_empty(), "no q4 goldens");
    out
}

fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    let scale = b.iter().fold(0.0f32, |m, &x| m.max(x.abs())).max(1e-6);
    a.iter().zip(b).fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs())) / scale
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold(0, |bi, (i, &x)| if x > v[bi] { i } else { bi })
}

fn io_pool() -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap()
}

fn open_wf(dir: &Path) -> WeightFile {
    let a = dir.join("streammoe/artifacts");
    WeightFile::open(&a.join("model_weights.bin"), &a.join("model_weights.json")).expect("weights")
}

struct Model {
    wf: WeightFile,
    experts: ExpertFiles,
}

fn open_model(dir: &Path) -> Model {
    Model {
        wf: open_wf(dir),
        experts: ExpertFiles::open_with(&dir.join("streammoe/root"), false, false).expect("experts"),
    }
}

fn metal(dir: &Path) -> MetalBackend {
    let wf = open_wf(dir);
    let metal = MetalContext::new().expect("MetalContext::new");
    let buf = MtlWeightBuf::wrap(&wf, metal.device());
    MetalBackend::new(metal, buf).expect("MetalBackend::new")
}

fn cpu(dir: &Path) -> CpuBackend {
    CpuBackend::new(open_wf(dir))
}

fn engine<B: NhExec>(b: &mut B, m: &Model, chunk: usize, slots: usize) -> NhEngine<B> {
    NhEngine::with_options(b, &m.wf, 512, m.experts.expert_size(), chunk, slots).expect("engine")
}

/// Every row of `g` token by token: the prompt, then the decode tokens.
fn per_token<B: NhExec>(e: &mut NhEngine<B>, b: &mut B, m: &Model, pool: &rayon::ThreadPool, g: &Golden) -> Vec<Vec<f32>> {
    e.reset(b).unwrap();
    let v = VARIANT.vocab_size;
    g.ids
        .iter()
        .chain(&g.decode)
        .map(|&tok| {
            let mut l = vec![0.0f32; v];
            e.step(b, &m.wf, &m.experts, pool, tok, Some(&mut l)).unwrap();
            l
        })
        .collect()
}

/// Metal, token by token, vs the goldens at every position of every
/// prompt (MLX prefills these through its chunked SSD form, so this is
/// the step form against the chunked one end to end); the CPU backend
/// vs Metal op for op.
#[test]
fn engine_matches_goldens_cpu_and_metal() {
    let Some(dir) = tiny_dir() else {
        eprintln!("[nh engine] STREAMMOE_NH_TINY unset: skipped");
        return;
    };
    let gs = goldens(&dir);
    let m = open_model(&dir);
    let pool = io_pool();
    let mut gb = metal(&dir);
    let mut ge = engine(&mut gb, &m, 64, 16);
    let mut cb = cpu(&dir);
    let mut ce = engine(&mut cb, &m, 64, 16);
    let (mut worst_g, mut worst_c) = (0.0f32, 0.0f32);
    for (pi, g) in gs.iter().enumerate() {
        let got = per_token(&mut ge, &mut gb, &m, &pool, g);
        let gotc = per_token(&mut ce, &mut cb, &m, &pool, g);
        for (r, w) in g.rows.iter().enumerate() {
            let eg = rel_err(&got[r], w);
            let ec = rel_err(&gotc[r], &got[r]);
            worst_g = worst_g.max(eg);
            worst_c = worst_c.max(ec);
            assert!(eg <= TOL_GOLDEN, "prompt {pi} row {r}: metal vs golden rel err {eg}");
            assert!(ec <= TOL_CPU_METAL, "prompt {pi} row {r}: cpu vs metal rel err {ec}");
            assert_eq!(argmax(&got[r]), argmax(w), "prompt {pi} row {r}: argmax");
        }
    }
    eprintln!("[nh engine] worst rel err: metal vs golden {worst_g:.3e}, cpu vs metal {worst_c:.3e}");
}

/// Batched prefill (`eval` in chunks) vs token by token on Metal: the
/// last prompt row and the decode rows after it, against the goldens
/// and against the per-token run, over chunk sizes that do and do not
/// divide the 300-token prompt and staging slots below the experts a
/// chunk routes to (several expert batches per layer).
#[test]
fn chunked_prefill_matches_per_token() {
    let Some(dir) = tiny_dir() else {
        eprintln!("[nh engine] STREAMMOE_NH_TINY unset: skipped");
        return;
    };
    let gs = goldens(&dir);
    let m = open_model(&dir);
    let pool = io_pool();
    let mut b = metal(&dir);
    let v = VARIANT.vocab_size;
    let g = gs.iter().max_by_key(|g| g.ids.len()).unwrap();
    let mut base = engine(&mut b, &m, 64, 16);
    let want = per_token(&mut base, &mut b, &m, &pool, g);
    drop(base);
    for (chunk, slots) in [(256, 16), (64, 6), (37, 7), (1, 16)] {
        let mut e = engine(&mut b, &m, chunk, slots);
        let mut l = vec![0.0f32; v];
        e.eval(&mut b, &m.wf, &m.experts, &pool, &g.ids, Some(&mut l)).unwrap();
        let last = g.ids.len() - 1;
        let (eg, ep) = (rel_err(&l, &g.rows[last]), rel_err(&l, &want[last]));
        let mut worst = (eg, ep);
        for (k, &tok) in g.decode.iter().enumerate() {
            e.step(&mut b, &m.wf, &m.experts, &pool, tok, Some(&mut l)).unwrap();
            let r = g.ids.len() + k;
            worst.0 = worst.0.max(rel_err(&l, &g.rows[r]));
            worst.1 = worst.1.max(rel_err(&l, &want[r]));
        }
        eprintln!("[nh engine] chunk {chunk}, {slots} slots: vs golden {:.3e}, vs per-token {:.3e}", worst.0, worst.1);
        assert!(worst.0 <= TOL_GOLDEN, "chunk {chunk}: vs golden {}", worst.0);
        assert!(worst.1 <= TOL_CPU_METAL, "chunk {chunk}: vs per-token {}", worst.1);
    }
}

/// `state_save` mid-prompt, run on, `state_load` into the reset
/// engine, the same tokens again: identical logits (the Mamba conv and
/// scan state and the K / V rows all come back). A bad magic is
/// refused without touching the state.
#[test]
fn state_save_load_round_trip() {
    let Some(dir) = tiny_dir() else {
        eprintln!("[nh engine] STREAMMOE_NH_TINY unset: skipped");
        return;
    };
    let gs = goldens(&dir);
    let m = open_model(&dir);
    let pool = io_pool();
    let mut b = metal(&dir);
    let v = VARIANT.vocab_size;
    let g = &gs[1];
    let mut e = engine(&mut b, &m, 64, 16);
    let cut = 23;
    let mut l = vec![0.0f32; v];
    e.eval(&mut b, &m.wf, &m.experts, &pool, &g.ids[..cut], Some(&mut l)).unwrap();
    assert!(rel_err(&l, &g.rows[cut - 1]) <= TOL_GOLDEN);
    let mut snap = vec![0u8; e.state_size()];
    assert_eq!(e.state_save(&b, &mut snap).unwrap(), snap.len());
    assert_eq!(u32::from_le_bytes(snap[..4].try_into().unwrap()), NH_STATE_MAGIC);
    let tail: Vec<i32> = g.ids[cut..].iter().chain(&g.decode).copied().collect();
    let mut run = |e: &mut NhEngine<MetalBackend>, b: &mut MetalBackend| -> Vec<Vec<f32>> {
        tail.iter()
            .map(|&tok| {
                let mut l = vec![0.0f32; v];
                e.step(b, &m.wf, &m.experts, &pool, tok, Some(&mut l)).unwrap();
                l
            })
            .collect()
    };
    let first = run(&mut e, &mut b);
    for (i, row) in first.iter().enumerate() {
        assert!(rel_err(row, &g.rows[cut + i]) <= TOL_GOLDEN, "row {}", cut + i);
    }
    let end = e.pos();
    e.reset(&mut b).unwrap();
    let mut bad = snap.clone();
    bad[0] ^= 0xff;
    assert!(e.state_load(&mut b, &bad).is_err());
    assert_eq!(e.pos(), 0);
    e.state_load(&mut b, &snap).unwrap();
    assert_eq!(e.pos(), cut);
    assert_eq!(run(&mut e, &mut b), first, "state_load");
    assert_eq!(e.pos(), end);
}

/// Decode's cross-layer read ahead on both backends (asynchronous on
/// Metal, waited at issue on the CPU): per-token logits identical to
/// prefetch off, for 1 guess and all of them per layer.
#[test]
fn prefetch_is_bit_identical() {
    let Some(dir) = tiny_dir() else {
        eprintln!("[nh engine] STREAMMOE_NH_TINY unset: skipped");
        return;
    };
    let gs = goldens(&dir);
    let m = open_model(&dir);
    let pool = io_pool();
    let g = &gs[1];
    let mut gb = metal(&dir);
    let mut cb = cpu(&dir);
    let slots = 3 * VARIANT.num_experts_per_tok;
    let mut ge = engine(&mut gb, &m, 64, slots);
    let mut ce = engine(&mut cb, &m, 64, slots);
    let (want_g, want_c) = (per_token(&mut ge, &mut gb, &m, &pool, g), per_token(&mut ce, &mut cb, &m, &pool, g));
    for n in [1, VARIANT.num_experts_per_tok] {
        // At most top-k, and two sets after the demand slots.
        let want = n.min((ge.staging_slots() - VARIANT.num_experts_per_tok) / 2);
        assert!(want >= 1);
        assert_eq!(ge.set_prefetch(n), want);
        assert_eq!(ce.set_prefetch(n), want);
        let before = m.experts.io_stats().prefetch_hits;
        assert_eq!(per_token(&mut ge, &mut gb, &m, &pool, g), want_g, "metal, prefetch {n}");
        assert_eq!(per_token(&mut ce, &mut cb, &m, &pool, g), want_c, "cpu, prefetch {n}");
        let st = m.experts.io_stats();
        eprintln!("[nh engine] prefetch {n}: {} used of {} read, guess {:?}", st.prefetch_hits - before, st.prefetch.reads, st.guess_cross.accuracy());
        assert!(st.prefetch_hits > before, "prefetch {n}: nothing used");
    }
    // Staging too small for two read-ahead sets: off.
    let mut small = engine(&mut gb, &m, 64, VARIANT.num_experts_per_tok + 1);
    assert_eq!(small.set_prefetch(4), 0);
}
