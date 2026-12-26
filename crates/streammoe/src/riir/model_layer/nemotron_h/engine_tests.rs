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
use crate::riir::{KvFormat, MetalContext, MtlWeightBuf};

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

fn engine_fmt<B: NhExec>(b: &mut B, m: &Model, chunk: usize, slots: usize, fmt: KvFormat) -> NhEngine<B> {
    NhEngine::with_kv_format(b, &m.wf, 512, m.experts.expert_size(), chunk, slots, fmt).expect("engine")
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        ab += x as f64 * y as f64;
        aa += x as f64 * x as f64;
        bb += y as f64 * y as f64;
    }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
}

/// Bounds of one compact KV format against the f32 engine.
struct FmtBounds {
    /// Worst row's `max |Δ| / max |f32|` (the goldens' metric).
    rel_f32: f32,
    /// Worst row's logits cosine with f32.
    cos_f32: f64,
    /// CPU backend vs Metal, same format.
    cpu: f32,
    /// Chunked prefill vs token by token, same format.
    chunk: f32,
}

/// Measured on the tiny model (2026-12-26), worst row over 365:
/// F16 rel 1.4e-4, cosine 1.000000, CPU 4.5e-5, chunked 3.7e-6; Turbo4
/// rel 0.31, cosine 0.963, CPU 3.4e-6, chunked 6.8e-5; Turbo3 rel
/// 0.40, cosine 0.921, CPU 3.1e-6, chunked 2.2e-6. F16 rounds each
/// K / V value once; the Turbo formats are lossy by design, more so on
/// random weights than on a real model (the qwen3_5_moe path's logits
/// cosine on OLMoE is 0.993 / 0.978), and a batched prefill's slightly
/// different K / V can put a coordinate on the other side of a level.
fn fmt_bounds(fmt: KvFormat) -> FmtBounds {
    match fmt {
        KvFormat::F16 => FmtBounds { rel_f32: 5e-4, cos_f32: 0.99999, cpu: 1e-4, chunk: TOL_CPU_METAL },
        KvFormat::Turbo4 => FmtBounds { rel_f32: 0.6, cos_f32: 0.94, cpu: 1e-4, chunk: 1e-3 },
        KvFormat::Turbo3 => FmtBounds { rel_f32: 0.8, cos_f32: 0.88, cpu: 1e-4, chunk: 1e-3 },
        KvFormat::F32 => FmtBounds { rel_f32: 0.0, cos_f32: 1.0, cpu: TOL_CPU_METAL, chunk: TOL_CPU_METAL },
    }
}

/// Each compact KV format against the f32 engine, token by token on
/// Metal over every golden prompt and decode row; the CPU backend vs
/// Metal in the same format; chunked prefill (chunks 64 and 37) vs
/// token by token in the same format. Bounds in [`fmt_bounds`];
/// greedy agreement with f32 is printed, asserted for F16 only.
#[test]
fn kv_formats_match_f32_within_bounds() {
    let Some(dir) = tiny_dir() else {
        eprintln!("[nh engine] STREAMMOE_NH_TINY unset: skipped");
        return;
    };
    let gs = goldens(&dir);
    let m = open_model(&dir);
    let pool = io_pool();
    let mut gb = metal(&dir);
    let mut cb = cpu(&dir);
    let v = VARIANT.vocab_size;
    let mut base = engine(&mut gb, &m, 64, 16);
    let want: Vec<Vec<Vec<f32>>> = gs.iter().map(|g| per_token(&mut base, &mut gb, &m, &pool, g)).collect();
    drop(base);
    for fmt in [KvFormat::F16, KvFormat::Turbo4, KvFormat::Turbo3] {
        let bd = fmt_bounds(fmt);
        let mut ge = engine_fmt(&mut gb, &m, 64, 16, fmt);
        let mut ce = engine_fmt(&mut cb, &m, 64, 16, fmt);
        let (mut w_f32, mut w_cpu, mut min_cos) = (0.0f32, 0.0f32, 1.0f64);
        let (mut agree, mut rows) = (0usize, 0usize);
        let mut pts = Vec::new();
        for (pi, g) in gs.iter().enumerate() {
            let got = per_token(&mut ge, &mut gb, &m, &pool, g);
            let gotc = per_token(&mut ce, &mut cb, &m, &pool, g);
            for r in 0..got.len() {
                w_f32 = w_f32.max(rel_err(&got[r], &want[pi][r]));
                w_cpu = w_cpu.max(rel_err(&gotc[r], &got[r]));
                min_cos = min_cos.min(cosine(&got[r], &want[pi][r]));
                agree += (argmax(&got[r]) == argmax(&want[pi][r])) as usize;
                rows += 1;
            }
            pts.push(got);
        }
        // Chunked prefill of the longest prompt, then its decode rows.
        let (pi, g) = gs.iter().enumerate().max_by_key(|(_, g)| g.ids.len()).unwrap();
        let pt = &pts[pi];
        let mut w_chunk = 0.0f32;
        for chunk in [64, 37] {
            ge.set_prefill_chunk(chunk);
            ge.reset(&mut gb).unwrap();
            let mut l = vec![0.0f32; v];
            ge.eval(&mut gb, &m.wf, &m.experts, &pool, &g.ids, Some(&mut l)).unwrap();
            w_chunk = w_chunk.max(rel_err(&l, &pt[g.ids.len() - 1]));
            for (k, &tok) in g.decode.iter().enumerate() {
                ge.step(&mut gb, &m.wf, &m.experts, &pool, tok, Some(&mut l)).unwrap();
                w_chunk = w_chunk.max(rel_err(&l, &pt[g.ids.len() + k]));
            }
        }
        eprintln!(
            "[nh engine] kv {fmt:?}: vs f32 rel {w_f32:.3e} (min cosine {min_cos:.6}, argmax {agree}/{rows}), \
             cpu vs metal {w_cpu:.3e}, chunked vs per-token {w_chunk:.3e}"
        );
        assert!(w_f32 <= bd.rel_f32, "{fmt:?}: vs f32 {w_f32}");
        assert!(min_cos >= bd.cos_f32, "{fmt:?}: cosine vs f32 {min_cos}");
        assert!(w_cpu <= bd.cpu, "{fmt:?}: cpu vs metal {w_cpu}");
        assert!(w_chunk <= bd.chunk, "{fmt:?}: chunked vs per-token {w_chunk}");
        if fmt == KvFormat::F16 {
            assert_eq!(agree, rows, "F16 greedy picks");
        }
    }
}

/// A compact format's snapshot (`NHS1` v2): its K / V part smaller by
/// the format's ratio, bit-identical after a load, refused by an engine
/// of another format (and an f32 snapshot by a compact engine).
#[test]
fn kv_format_state_round_trip() {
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
    let cut = 23;
    let mut f32e = engine(&mut b, &m, 64, 16);
    let mut l = vec![0.0f32; v];
    f32e.eval(&mut b, &m.wf, &m.experts, &pool, &g.ids[..cut], Some(&mut l)).unwrap();
    let mut f32snap = vec![0u8; f32e.state_size()];
    f32e.state_save(&b, &mut f32snap).unwrap();
    drop(f32e);
    let f32_kv = f32snap.len() - super::engine::state_size_at(0);
    for fmt in [KvFormat::F16, KvFormat::Turbo4, KvFormat::Turbo3] {
        let mut e = engine_fmt(&mut b, &m, 64, 16, fmt);
        assert!(e.state_load(&mut b, &f32snap).is_err(), "{fmt:?} loaded an f32 snapshot");
        e.eval(&mut b, &m.wf, &m.experts, &pool, &g.ids[..cut], Some(&mut l)).unwrap();
        let mut snap = vec![0u8; e.state_size()];
        assert_eq!(e.state_save(&b, &mut snap).unwrap(), snap.len());
        // The prompt cache's file: the same bytes, and an f32 one refused.
        let mut file = Vec::new();
        assert_eq!(e.state_write(&mut b, &mut file).unwrap(), snap.len() as u64);
        assert_eq!(file, snap, "{fmt:?} state_write bytes");
        assert!(e.state_read(&mut b, &mut &f32snap[..]).is_err(), "{fmt:?} read an f32 file");
        e.state_read(&mut b, &mut &file[..]).unwrap();
        let kv = snap.len() - super::engine::state_size_fmt(0, fmt);
        assert_eq!(kv * 4 * VARIANT.head_dim, f32_kv * fmt.head_bytes(VARIANT.head_dim), "{fmt:?} K / V bytes");
        let tail: Vec<i32> = g.ids[cut..].iter().chain(&g.decode).copied().collect();
        let run = |e: &mut NhEngine<MetalBackend>, b: &mut MetalBackend| -> Vec<Vec<f32>> {
            tail.iter()
                .map(|&tok| {
                    let mut l = vec![0.0f32; v];
                    e.step(b, &m.wf, &m.experts, &pool, tok, Some(&mut l)).unwrap();
                    l
                })
                .collect()
        };
        let first = run(&mut e, &mut b);
        e.reset(&mut b).unwrap();
        e.state_load(&mut b, &snap).unwrap();
        assert_eq!(e.pos(), cut);
        assert_eq!(run(&mut e, &mut b), first, "{fmt:?} state_load");
        drop(e);
        let other = if fmt == KvFormat::F16 { KvFormat::Turbo4 } else { KvFormat::F16 };
        let mut o = engine_fmt(&mut b, &m, 64, 16, other);
        assert!(o.state_load(&mut b, &snap).is_err(), "{other:?} loaded a {fmt:?} snapshot");
    }
}

/// Layer-major prefill (`NhEngine::with_window`) vs chunk by chunk over
/// the same chunks, on Metal and on the CPU backend: the last prompt
/// row and the decode rows after it bit-identical (the same GEMMs and
/// the same sum order), over windows that hold the whole prompt or cut
/// it (a short last window, one of a single chunk), and staging slots
/// that split each layer's experts into many groups (odd, and fewer
/// than a chunk routes to).
#[test]
fn layer_major_window_matches_chunked_bit_for_bit() {
    let Some(dir) = tiny_dir() else {
        eprintln!("[nh engine] STREAMMOE_NH_TINY unset: skipped");
        return;
    };
    let gs = goldens(&dir);
    let m = open_model(&dir);
    let pool = io_pool();
    let g = gs.iter().max_by_key(|g| g.ids.len()).unwrap();
    #[allow(clippy::too_many_arguments)]
    fn rows<B: NhExec>(b: &mut B, m: &Model, pool: &rayon::ThreadPool, g: &Golden, chunk: usize, slots: usize, window: usize, fmt: KvFormat) -> Vec<Vec<f32>> {
        let v = VARIANT.vocab_size;
        let mut e = NhEngine::with_layout(b, &m.wf, 512, m.experts.expert_size(), chunk, slots, fmt, window).expect("engine");
        assert_eq!(e.prefill_window() > 0, window > chunk, "window {window}, chunk {chunk}");
        let mut l = vec![0.0f32; v];
        e.eval(b, &m.wf, &m.experts, pool, &g.ids, Some(&mut l)).unwrap();
        let mut out = vec![l.clone()];
        for &tok in &g.decode {
            e.step(b, &m.wf, &m.experts, pool, tok, Some(&mut l)).unwrap();
            out.push(l.clone());
        }
        assert_eq!(e.pos(), g.ids.len() + g.decode.len());
        out
    }
    let mut gb = metal(&dir);
    let mut cb = cpu(&dir);
    let last = g.ids.len() - 1;
    let f32 = KvFormat::F32;
    for (chunk, slots, window) in [(64, 16, 512), (64, 6, 192), (37, 7, 74), (128, 3, 256), (100, 16, 200)] {
        let want = rows(&mut gb, &m, &pool, g, chunk, slots, 0, f32);
        let got = rows(&mut gb, &m, &pool, g, chunk, slots, window, f32);
        assert_eq!(got, want, "metal: chunk {chunk}, {slots} slots, window {window}");
        assert!(rel_err(&got[0], &g.rows[last]) <= TOL_GOLDEN);
        let wantc = rows(&mut cb, &m, &pool, g, chunk, slots, 0, f32);
        let gotc = rows(&mut cb, &m, &pool, g, chunk, slots, window, f32);
        assert_eq!(gotc, wantc, "cpu: chunk {chunk}, {slots} slots, window {window}");
        let ec = got.iter().zip(&gotc).fold(0.0f32, |w, (a, b)| w.max(rel_err(b, a)));
        assert!(ec <= TOL_CPU_METAL, "cpu vs metal {ec}");
        eprintln!("[nh engine] window {window}, chunk {chunk}, {slots} slots: bit-identical to chunked; vs golden {:.3e}, cpu vs metal {ec:.3e}",
                  rel_err(&got[0], &g.rows[last]));
    }
    for fmt in [KvFormat::F16, KvFormat::Turbo4] {
        let want = rows(&mut gb, &m, &pool, g, 64, 6, 0, fmt);
        let got = rows(&mut gb, &m, &pool, g, 64, 6, 192, fmt);
        assert_eq!(got, want, "metal {fmt:?}: window 192");
        eprintln!("[nh engine] window 192, chunk 64, 6 slots, kv {fmt:?}: bit-identical to chunked");
    }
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
