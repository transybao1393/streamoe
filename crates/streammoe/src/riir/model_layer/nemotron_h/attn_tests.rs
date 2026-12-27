//! `nh_attn` against an f64 reference and the graph's SDPA kernel, on
//! random Q / K / V at Nemotron-H's attention shape (32 query heads, 2
//! KV heads, `head_dim` 128). No model files.
//!
//! ```bash
//! cargo test -p streammoe --release --features model-nemotron-h-30b-a3b --lib attn_tests -- --nocapture
//! # timings, old kernel vs new (`--ignored`):
//! cargo test -p streammoe --release --features model-nemotron-h-30b-a3b --lib attn_tests -- --ignored --nocapture --test-threads=1
//! ```

use std::time::Instant;

use metal::{Buffer, Device, MTLResourceOptions};
use streammoe_metal::{Kernels, SdpaCall};

use super::engine_exec::{attn_plan, AttnPlan, NhKernels, ATTN_PART_FLOATS};
use crate::riir::KvFormat;

const HEADS: u32 = 32;
const HPK: u32 = 16;
const D: u32 = 128;
const KV_DIM: u32 = (HEADS / HPK) * D;

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn fill(&mut self, n: usize, amp: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * amp).collect()
    }
}

fn buf(dev: &Device, v: &[f32]) -> Buffer {
    dev.new_buffer_with_data(v.as_ptr().cast(), (v.len() * 4) as u64, MTLResourceOptions::StorageModeShared)
}

fn zeros(dev: &Device, n: usize) -> Buffer {
    dev.new_buffer((n * 4) as u64, MTLResourceOptions::StorageModeShared)
}

fn read(b: &Buffer, n: usize) -> Vec<f32> {
    unsafe { std::slice::from_raw_parts(b.contents() as *const f32, n) }.to_vec()
}

/// Causal attention in f64: token `t` over keys `[0, start + t]`.
fn reference(q: &[f32], k: &[f32], v: &[f32], n: usize, start: usize) -> Vec<f32> {
    let (d, kvd, heads) = (D as usize, KV_DIM as usize, HEADS as usize);
    let scale = 1.0 / (d as f64).sqrt();
    let mut out = vec![0.0f32; n * heads * d];
    for t in 0..n {
        let len = start + t + 1;
        for h in 0..heads {
            let kvh = h / HPK as usize;
            let qr = &q[(t * heads + h) * d..][..d];
            let s: Vec<f64> = (0..len)
                .map(|j| {
                    let kr = &k[j * kvd + kvh * d..][..d];
                    qr.iter().zip(kr).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() * scale
                })
                .collect();
            let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let p: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
            let z: f64 = p.iter().sum();
            for c in 0..d {
                let o: f64 = (0..len).map(|j| p[j] * v[j * kvd + kvh * d + c] as f64).sum();
                out[(t * heads + h) * d + c] = (o / z) as f32;
            }
        }
    }
    out
}

struct Case {
    dev: Device,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    out: Buffer,
    part: Buffer,
    n: u32,
    start: u32,
}

/// Random Q / K / V for `n` tokens at `start`; the K / V buffers hold
/// exactly the filled rows (`nh_attn` must not read past them).
fn case(n: u32, start: u32, seed: u64) -> (Case, Vec<f32>, Vec<f32>, Vec<f32>) {
    let dev = Device::system_default().expect("no Metal device");
    let mut r = Rng(seed);
    let rows = (start + n) as usize;
    let q = r.fill((n * HEADS * D) as usize, 1.0);
    // Wide K so some rows' softmax is peaked (online max updates).
    let k = r.fill(rows * KV_DIM as usize, 2.0);
    let v = r.fill(rows * KV_DIM as usize, 1.0);
    let c = Case {
        q: buf(&dev, &q),
        k: buf(&dev, &k),
        v: buf(&dev, &v),
        out: zeros(&dev, (n * HEADS * D) as usize),
        part: zeros(&dev, ATTN_PART_FLOATS),
        dev,
        n,
        start,
    };
    (c, q, k, v)
}

/// The plan for `c`, on the staged kernel or the rows one.
fn plan(c: &Case, staged: bool) -> AttnPlan {
    AttnPlan { staged, ..attn_plan(c.n, HEADS, HPK, c.start + c.n, ATTN_PART_FLOATS) }
}

fn run_new(fam: &NhKernels, plan: AttnPlan, c: &Case, reps: u32) -> f64 {
    let queue = c.dev.new_command_queue();
    let cmd = queue.new_command_buffer();
    let t0 = Instant::now();
    for _ in 0..reps {
        let scale = 1.0 / (D as f32).sqrt();
        fam.encode_attn_with(plan, cmd, &c.q, &c.k, &c.v, KvFormat::F32, &c.out, &c.part, c.n, HEADS, HPK, KV_DIM, c.start, scale);
    }
    cmd.commit();
    cmd.wait_until_completed();
    t0.elapsed().as_secs_f64() * 1e3 / reps as f64
}

fn run_old(kern: &Kernels, c: &Case, reps: u32) -> f64 {
    let queue = c.dev.new_command_queue();
    let cmd = queue.new_command_buffer();
    let t0 = Instant::now();
    for _ in 0..reps {
        kern.encode(
            cmd,
            &SdpaCall {
                q: &c.q,
                k_cache: &c.k,
                v_cache: &c.v,
                out: &c.out,
                n_tokens: c.n,
                num_heads: HEADS,
                heads_per_kv: HPK,
                head_dim: D,
                kv_dim: KV_DIM,
                start_pos: c.start,
                kv_len: c.start + c.n,
                softmax_scale: 1.0 / (D as f32).sqrt(),
                fold: 1,
                vb: false,
            },
        );
    }
    cmd.commit();
    cmd.wait_until_completed();
    t0.elapsed().as_secs_f64() * 1e3 / reps as f64
}

fn max_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn nh_attn_matches_reference() {
    let dev = Device::system_default().expect("no Metal device");
    let fam = NhKernels::new(&dev).unwrap();
    let kern = Kernels::new(&dev).unwrap();
    // (tokens, start): one-token decode (split keys), tails off the
    // 8 / 32-key tiles, a pass from 0 (rows with fewer than 8 keys), a
    // short pass with splits, a multi-tile pass.
    for (i, &(n, start)) in [(1, 7), (1, 100), (1, 5000), (3, 40), (37, 0), (8, 4000), (64, 1000), (200, 300)].iter().enumerate() {
        let (c, q, k, v) = case(n, start, 0x9E37_79B9 + i as u64);
        let want = reference(&q, &k, &v, n as usize, start as usize);
        let len = want.len();
        run_old(&kern, &c, 1);
        let e_old = max_err(&read(&c.out, len), &want);
        for staged in [true, false] {
            let p = plan(&c, staged);
            run_new(&fam, p, &c, 1);
            let got = read(&c.out, len);
            let e_new = max_err(&got, &want);
            eprintln!("n {n:4} start {start:5} {p:?}: max err new {e_new:.2e}, old {e_old:.2e}");
            assert!(got.iter().all(|x| x.is_finite()), "n {n} start {start} {p:?}: non-finite output");
            assert!(e_new < 2e-5, "n {n} start {start} {p:?}: max err {e_new}");
        }
    }
}

/// The f16 kernels on f16 rows give exactly what the f32 kernels give on
/// the same values widened to f32 (the F16 cache read in place vs its
/// dequantized copy), on both kernels and with split keys.
#[test]
fn nh_attn_f16_rows_match_f32_rows_bitwise() {
    use crate::riir::attn::kv_quant::{f16_to_f32, f32_to_f16};
    let dev = Device::system_default().expect("no Metal device");
    let fam = NhKernels::new(&dev).unwrap();
    for (i, &(n, start)) in [(1, 7), (1, 100), (1, 5000), (3, 40), (37, 0), (64, 1000), (200, 300)].iter().enumerate() {
        let (c, _, k, v) = case(n, start, 0x51ED_2701 + i as u64);
        let half = |x: &[f32]| -> (Vec<u16>, Vec<f32>) {
            let h: Vec<u16> = x.iter().map(|&a| f32_to_f16(a)).collect();
            let w = h.iter().map(|&b| f16_to_f32(b)).collect();
            (h, w)
        };
        let ((kh, kw), (vh, vw)) = (half(&k), half(&v));
        let hbuf = |h: &[u16]| dev.new_buffer_with_data(h.as_ptr().cast(), (h.len() * 2) as u64, MTLResourceOptions::StorageModeShared);
        let (k16, v16) = (hbuf(&kh), hbuf(&vh));
        let (k32, v32) = (buf(&dev, &kw), buf(&dev, &vw));
        let len = (n * HEADS * D) as usize;
        let scale = 1.0 / (D as f32).sqrt();
        for staged in [true, false] {
            let p = plan(&c, staged);
            let mut outs = Vec::new();
            for (kb, vb, kv) in [(&k32, &v32, KvFormat::F32), (&k16, &v16, KvFormat::F16)] {
                let queue = c.dev.new_command_queue();
                let cmd = queue.new_command_buffer();
                fam.encode_attn_with(p, cmd, &c.q, kb, vb, kv, &c.out, &c.part, c.n, HEADS, HPK, KV_DIM, c.start, scale);
                cmd.commit();
                cmd.wait_until_completed();
                outs.push(read(&c.out, len));
            }
            let same = outs[0].iter().zip(&outs[1]).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
            assert_eq!(same, len, "n {n} start {start} {p:?}: {} of {len} values differ", len - same);
        }
    }
}

/// The Turbo kernels on Turbo records against the f32 kernels on the
/// records dequantized (`kv_quant::dequantize_head`): the same
/// attention, Q rotated and the output unrotated instead of each key,
/// so within f32 rounding, on both kernels and with split keys.
#[test]
fn nh_attn_turbo_records_match_dequantized_rows() {
    use crate::riir::attn::kv_quant::{dequantize_head, quantize_head};
    let dev = Device::system_default().expect("no Metal device");
    let fam = NhKernels::new(&dev).unwrap();
    let d = D as usize;
    for fmt in [KvFormat::Turbo4, KvFormat::Turbo3] {
        let hb = fmt.head_bytes(d);
        for (i, &(n, start)) in [(1, 7), (1, 100), (1, 5000), (3, 40), (37, 0), (64, 1000), (200, 300)].iter().enumerate() {
            let (c, q, k, v) = case(n, start, 0x7A0B_0000 + i as u64);
            // Records per head, and their dequantized f32 rows.
            let pack = |x: &[f32]| -> (Vec<u8>, Vec<f32>) {
                let heads = x.len() / d;
                let (mut rec, mut deq, mut sc) = (vec![0u8; heads * hb], vec![0f32; x.len()], vec![0f32; d]);
                for h in 0..heads {
                    quantize_head(fmt, &x[h * d..][..d], &mut rec[h * hb..][..hb], &mut sc);
                    dequantize_head(fmt, &rec[h * hb..][..hb], &mut deq[h * d..][..d]);
                }
                (rec, deq)
            };
            let ((kr, kd), (vr, vd)) = (pack(&k), pack(&v));
            let bytes = |b: &[u8]| dev.new_buffer_with_data(b.as_ptr().cast(), b.len() as u64, MTLResourceOptions::StorageModeShared);
            let (kt, vt) = (bytes(&kr), bytes(&vr));
            let (k32, v32) = (buf(&dev, &kd), buf(&dev, &vd));
            let len = (n * HEADS * D) as usize;
            let scale = 1.0 / (D as f32).sqrt();
            for staged in [true, false] {
                let p = plan(&c, staged);
                let mut outs = Vec::new();
                for (kb, vb, kv) in [(&k32, &v32, KvFormat::F32), (&kt, &vt, fmt)] {
                    // The Turbo pass rotates Q in place: a fresh copy each run.
                    let qb = buf(&dev, &q);
                    let queue = c.dev.new_command_queue();
                    let cmd = queue.new_command_buffer();
                    fam.encode_attn_with(p, cmd, &qb, kb, vb, kv, &c.out, &c.part, c.n, HEADS, HPK, KV_DIM, c.start, scale);
                    cmd.commit();
                    cmd.wait_until_completed();
                    outs.push(read(&c.out, len));
                }
                let amax = outs[0].iter().fold(0f32, |m, x| m.max(x.abs()));
                let e = max_err(&outs[1], &outs[0]);
                eprintln!("{fmt:?} n {n:4} start {start:5} staged {staged}: max err {e:.2e} (max |out| {amax:.2})");
                assert!(outs[1].iter().all(|x| x.is_finite()), "{fmt:?} n {n} start {start} {p:?}: non-finite output");
                assert!(e <= 2e-5 * amax.max(1.0), "{fmt:?} n {n} start {start} {p:?}: max err {e}");
            }
        }
    }
}

#[test]
fn attn_plan_splits_only_small_grids() {
    // Decode at 128K: one row tile of 2 simdgroups per KV head, the
    // keys split to fill the GPU within the scratch.
    let p = attn_plan(1, HEADS, HPK, 131_072, ATTN_PART_FLOATS);
    assert_eq!((p.staged, p.nsg, p.tiles), (false, 2, 1));
    assert!(p.splits > 100 && (p.splits as usize) * 32 * (D as usize + 2) <= ATTN_PART_FLOATS, "{p:?}");
    assert!(p.split_len % 32 == 0 && p.splits * p.split_len >= 131_072);
    // A prefill chunk: enough threadgroups, no split.
    let p = attn_plan(1024, HEADS, HPK, 32_768, ATTN_PART_FLOATS);
    assert_eq!((p.staged, p.nsg, p.tiles, p.splits), (true, 8, 256, 1));
}

/// Old kernel vs `nh_attn` at prefill and decode shapes (ms per call).
#[test]
#[ignore]
fn nh_attn_bench() {
    let dev = Device::system_default().expect("no Metal device");
    let fam = NhKernels::new(&dev).unwrap();
    let kern = Kernels::new(&dev).unwrap();
    for &(n, start, reps) in &[
        (1u32, 8191u32, 50u32),
        (1, 32_767, 20),
        (1, 131_071, 10),
        (1024, 7168, 3),
        (1024, 31_744, 2),
        (4096, 126_976, 1),
    ] {
        let (c, ..) = case(n, start, 7);
        run_old(&kern, &c, 1);
        let old = run_old(&kern, &c, reps);
        for staged in [true, false] {
            let p = plan(&c, staged);
            run_new(&fam, p, &c, 1);
            let new = run_new(&fam, p, &c, reps);
            let name = if staged { "staged" } else { "rows" };
            eprintln!(
                "n {n:5} ctx {:6}: old {old:9.3} ms, {name:6} {new:9.3} ms, x{:.2}  ({} splits)",
                start + n,
                old / new,
                p.splits
            );
        }
    }
}

/// `nh_attn` by K / V format at prefill and decode shapes (ms per call;
/// a Turbo call includes rotating Q and the output).
#[test]
#[ignore]
fn nh_attn_kv_bench() {
    use crate::riir::attn::kv_quant::{f32_to_f16, quantize_head};
    let dev = Device::system_default().expect("no Metal device");
    let fam = NhKernels::new(&dev).unwrap();
    let d = D as usize;
    for &(n, start, reps) in &[(1u32, 32_767u32, 20u32), (1, 131_071, 10), (1024, 31_744, 2), (1024, 126_976, 1)] {
        let (c, q, k, v) = case(n, start, 7);
        let mut line = format!("n {n:5} ctx {:6}:", start + n);
        for fmt in [KvFormat::F32, KvFormat::F16, KvFormat::Turbo4, KvFormat::Turbo3] {
            let store = |x: &[f32]| -> Buffer {
                match fmt {
                    KvFormat::F32 => buf(&dev, x),
                    KvFormat::F16 => {
                        let h: Vec<u16> = x.iter().map(|&a| f32_to_f16(a)).collect();
                        dev.new_buffer_with_data(h.as_ptr().cast(), (h.len() * 2) as u64, MTLResourceOptions::StorageModeShared)
                    }
                    _ => {
                        let hb = fmt.head_bytes(d);
                        let (mut rec, mut sc) = (vec![0u8; x.len() / d * hb], vec![0f32; d]);
                        for (h, xs) in x.chunks(d).enumerate() {
                            quantize_head(fmt, xs, &mut rec[h * hb..][..hb], &mut sc);
                        }
                        dev.new_buffer_with_data(rec.as_ptr().cast(), rec.len() as u64, MTLResourceOptions::StorageModeShared)
                    }
                }
            };
            let (kb, vb) = (store(&k), store(&v));
            let qb = buf(&dev, &q);
            let p = attn_plan(c.n, HEADS, HPK, c.start + c.n, ATTN_PART_FLOATS);
            let run = |reps: u32| {
                let queue = c.dev.new_command_queue();
                let cmd = queue.new_command_buffer();
                let t0 = Instant::now();
                for _ in 0..reps {
                    fam.encode_attn_with(p, cmd, &qb, &kb, &vb, fmt, &c.out, &c.part, c.n, HEADS, HPK, KV_DIM, c.start, 0.1);
                }
                cmd.commit();
                cmd.wait_until_completed();
                t0.elapsed().as_secs_f64() * 1e3 / reps as f64
            };
            run(1);
            line += &format!(" {fmt:?} {:8.3}", run(reps));
        }
        eprintln!("{line} ms");
    }
}
