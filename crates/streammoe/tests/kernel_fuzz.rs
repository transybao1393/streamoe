//! Kernel fuzzing: the decode-path Metal kernels on random shapes and
//! values, against the CPU dequant reference.
//!
//! `group32_kernels` checks fixed model shapes. Here every case draws
//! its own: rows 1..=600 (so tiles of 8 end part-full), columns a
//! multiple of the group up to 4096, group 32 or 64, 1–4 tokens, 1–8
//! experts with a shared or a per-expert input, inputs that mix small
//! values, exact zeros and large ones. Every output buffer carries a
//! sentinel tail, so a kernel that writes past its rows fails. Packed
//! 3-bit experts must be bit-identical to the same codes in 4-bit
//! nibbles. Sums run in another order on the GPU, so the 4-bit
//! contract is a relative error (see `REL_TOL`).
//!
//! No model files; runs under any variant feature. More cases or
//! another seed:
//! ```bash
//! STREAMMOE_FUZZ_CASES=500 STREAMMOE_FUZZ_SEED=7 \
//!     cargo test -p streammoe --features model-qwen3-6-35b-a3b --release --test kernel_fuzz
//! ```
//! A failure prints the case's seed and shape; rerun with that seed and
//! `STREAMMOE_FUZZ_CASES=1` to reproduce it alone.

#![cfg(target_os = "macos")]

use metal::{Buffer, ComputePipelineState, MTLResourceOptions, MTLSize, NSUInteger};
use streammoe::riir::MetalContext;
use streammoe::riir::backend::cpu::cpu_matvec::{dequant_matvec_4bit_gs_cpu, dequant_matvec_8bit_gs_cpu};

/// Max |gpu - cpu| relative to the largest |cpu| output of the case.
const REL_TOL: f64 = 2e-5;
/// f32 words after each output, set to [`SENTINEL`] and checked.
const GUARD: usize = 64;
const SENTINEL: u32 = 0x7fc0_dead;

/// xorshift64*, deterministic.
struct Rng(u64);
impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.u64() % n as u64) as usize
    }
    fn f32(&mut self) -> f32 {
        (self.u64() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
    /// Input values: mostly in -1..1, some exact zeros, some up to ±1000.
    fn x(&mut self) -> f32 {
        match self.below(16) {
            0 => 0.0,
            1 => self.f32() * 1000.0,
            _ => self.f32(),
        }
    }
}

fn cases() -> usize {
    std::env::var("STREAMMOE_FUZZ_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(40)
}

fn seed() -> u64 {
    std::env::var("STREAMMOE_FUZZ_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(0x5eed_f022)
}

fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    (b.wrapping_add(((b >> 16) & 1) + 0x7fff) >> 16) as u16
}

fn shared_buf(metal: &MetalContext, bytes: usize) -> Buffer {
    metal.device().new_buffer(bytes.max(16) as NSUInteger, MTLResourceOptions::StorageModeShared)
}

fn slice_mut<T>(buf: &Buffer, off: usize, n: usize) -> &mut [T] {
    unsafe { std::slice::from_raw_parts_mut((buf.contents() as *mut u8).add(off) as *mut T, n) }
}

fn slice<T>(buf: &Buffer, off: usize, n: usize) -> &[T] {
    unsafe { std::slice::from_raw_parts((buf.contents() as *const u8).add(off) as *const T, n) }
}

/// An output buffer of `n` floats plus a sentinel tail.
fn out_buf(metal: &MetalContext, n: usize) -> Buffer {
    let b = shared_buf(metal, (n + GUARD) * 4);
    slice_mut::<u32>(&b, 0, n + GUARD).fill(SENTINEL);
    b
}

fn guard_intact(b: &Buffer, n: usize) -> bool {
    slice::<u32>(b, n * 4, GUARD).iter().all(|&w| w == SENTINEL)
}

fn run(metal: &MetalContext, f: impl FnOnce(&metal::CommandBufferRef)) {
    let cmd = metal.queue().new_command_buffer();
    f(cmd);
    cmd.commit();
    cmd.wait_until_completed();
}

fn rel_err(got: &[f32], want: &[f32]) -> f64 {
    let scale = want.iter().fold(1e-6f64, |m, &v| m.max(v.abs() as f64));
    let diff = got.iter().zip(want).fold(0f64, |m, (&g, &w)| m.max((g as f64 - w as f64).abs()));
    if got.iter().any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    diff / scale
}

/// `[out_dim, in_dim]` affine matrix, weight-file layout: packed u32
/// words, then bf16 scales, then bf16 biases, 16-byte aligned.
struct Mat {
    out_dim: usize,
    in_dim: usize,
    bits: u32,
    gs: usize,
    buf: Buffer,
    s_off: usize,
    b_off: usize,
}

impl Mat {
    fn new(metal: &MetalContext, rng: &mut Rng, out_dim: usize, in_dim: usize, bits: u32, gs: usize) -> Self {
        let words = out_dim * in_dim * bits as usize / 32;
        let groups = out_dim * (in_dim / gs);
        let s_off = (words * 4).next_multiple_of(16);
        let b_off = (s_off + groups * 2).next_multiple_of(16);
        let buf = shared_buf(metal, b_off + groups * 2);
        for w in slice_mut::<u32>(&buf, 0, words) {
            *w = rng.u64() as u32;
        }
        for s in slice_mut::<u16>(&buf, s_off, groups) {
            *s = bf16(rng.f32() * 0.05);
        }
        for b in slice_mut::<u16>(&buf, b_off, groups) {
            *b = bf16(rng.f32() * 0.02);
        }
        Mat { out_dim, in_dim, bits, gs, buf, s_off, b_off }
    }

    fn reference(&self, x: &[f32]) -> Vec<f32> {
        let words = self.out_dim * self.in_dim * self.bits as usize / 32;
        let groups = self.out_dim * (self.in_dim / self.gs);
        let (p, s, b) = (slice(&self.buf, 0, words), slice(&self.buf, self.s_off, groups), slice(&self.buf, self.b_off, groups));
        let mut out = vec![0f32; self.out_dim];
        if self.bits == 4 {
            dequant_matvec_4bit_gs_cpu(p, s, b, self.in_dim, self.out_dim, self.gs, x, &mut out).unwrap();
        } else {
            dequant_matvec_8bit_gs_cpu(p, s, b, self.in_dim, self.out_dim, self.gs, x, &mut out).unwrap();
        }
        out
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    /// 256 threads, 8 rows per threadgroup; stages x in 4096 floats.
    V3,
    /// 64 threads, one row per threadgroup.
    Fast,
    /// 64 threads, 8 rows per threadgroup.
    Qmv,
    /// `*_n_tokens`, v3 layout.
    V3N,
    /// `*_n_tokens`, fast layout.
    FastN,
}

fn encode(cmd: &metal::CommandBufferRef, pso: &ComputePipelineState, kind: Kind, m: &Mat, x: &Buffer, out: &Buffer, n_tokens: u32) {
    let (o, i, g) = (m.out_dim as u32, m.in_dim as u32, m.gs as u32);
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(pso);
    enc.set_buffer(0, Some(&m.buf), 0);
    enc.set_buffer(1, Some(&m.buf), m.s_off as u64);
    enc.set_buffer(2, Some(&m.buf), m.b_off as u64);
    enc.set_buffer(3, Some(x), 0);
    enc.set_buffer(4, Some(out), 0);
    enc.set_bytes(5, 4, (&o as *const u32).cast());
    enc.set_bytes(6, 4, (&i as *const u32).cast());
    enc.set_bytes(7, 4, (&g as *const u32).cast());
    let tiles = o.div_ceil(8);
    enc.set_bytes(8, 4, (&n_tokens as *const u32).cast());
    enc.set_bytes(9, 4, (&tiles as *const u32).cast());
    let (tgs, threads) = match kind {
        Kind::V3 => (tiles, 256),
        Kind::Fast => (o, 64),
        Kind::Qmv => (tiles, 64),
        Kind::V3N => (tiles * n_tokens, 256),
        Kind::FastN => (o * n_tokens, 64),
    };
    enc.dispatch_thread_groups(MTLSize::new(tgs as u64, 1, 1), MTLSize::new(threads, 1, 1));
    enc.end_encoding();
}

/// A random `(out_dim, in_dim, gs)` within the kernels' preconditions:
/// `in_dim` a multiple of the group (and so of the 8 values per word).
fn shape(rng: &mut Rng, max_in: usize) -> (usize, usize, usize) {
    let gs = [32, 64][rng.below(2)];
    let out_dim = 1 + rng.below(600);
    let in_dim = gs * (1 + rng.below(max_in / gs));
    (out_dim, in_dim, gs)
}

fn matvec_fuzz(bits: u32, kernels: &[(&'static str, Kind)]) {
    let mut metal = MetalContext::new().expect("Metal");
    let psos: Vec<ComputePipelineState> =
        kernels.iter().map(|(n, _)| metal.pipeline(n).expect(n).to_owned()).collect();
    let base = seed();
    for case in 0..cases() {
        let case_seed = base ^ (case as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut rng = Rng(case_seed);
        let (out_dim, in_dim, gs) = shape(&mut rng, 4096);
        let n_tok = 1 + rng.below(4);
        let m = Mat::new(&metal, &mut rng, out_dim, in_dim, bits, gs);
        let xv: Vec<f32> = (0..n_tok * in_dim).map(|_| rng.x()).collect();
        let x = shared_buf(&metal, xv.len() * 4);
        slice_mut::<f32>(&x, 0, xv.len()).copy_from_slice(&xv);
        let want: Vec<Vec<f32>> = (0..n_tok).map(|t| m.reference(&xv[t * in_dim..][..in_dim])).collect();
        for (pso, &(name, kind)) in psos.iter().zip(kernels) {
            let n = if matches!(kind, Kind::V3N | Kind::FastN) { n_tok } else { 1 };
            let out = out_buf(&metal, n * out_dim);
            run(&metal, |cmd| encode(cmd, pso, kind, &m, &x, &out, n as u32));
            let tag = format!("{name} seed {case_seed} ({out_dim} x {in_dim}, group {gs}, {n} token(s))");
            assert!(guard_intact(&out, n * out_dim), "{tag}: wrote past its output");
            for (t, want) in want.iter().enumerate().take(n) {
                let err = rel_err(slice::<f32>(&out, t * out_dim * 4, out_dim), want);
                assert!(err < REL_TOL, "{tag} token {t}: rel err {err:.3e}");
            }
        }
    }
    eprintln!("[kernel_fuzz] {bits}-bit matvec: {} cases x {} kernels match the CPU", cases(), kernels.len());
}

#[test]
fn matvec_4bit_kernels_random_shapes() {
    matvec_fuzz(4, &[
        ("dequant_matvec_4bit_v3", Kind::V3),
        ("dequant_matvec_4bit_fast", Kind::Fast),
        ("dequant_matvec_4bit_qmv", Kind::Qmv),
        ("dequant_matvec_4bit_v3_n_tokens", Kind::V3N),
        ("dequant_matvec_4bit_fast_n_tokens", Kind::FastN),
    ]);
}

#[test]
fn matvec_8bit_kernels_random_shapes() {
    matvec_fuzz(8, &[("dequant_matvec_8bit_v3", Kind::V3)]);
}

/// `k` experts of `[gate | up | down]` blocks at `(inter, hidden, gs)`,
/// as 4-bit nibbles and (all codes 0..7) packed 3-bit.
struct Experts {
    blobs4: Vec<Buffer>,
    blobs3: Vec<Buffer>,
    w4: usize,
    w3: usize,
    s: usize,
    gs: usize,
}

impl Experts {
    fn new(metal: &MetalContext, rng: &mut Rng, k: usize, inter: usize, hidden: usize, gs: usize) -> Self {
        let (w4, w3, s) = (inter * hidden / 2, inter * hidden * 3 / 8, inter * (hidden / gs) * 2);
        let mut e = Experts { blobs4: vec![], blobs3: vec![], w4, w3, s, gs };
        for _ in 0..k {
            let b4 = shared_buf(metal, 3 * e.block(4));
            let b3 = shared_buf(metal, 3 * e.block(3));
            for blk in 0..3 {
                let (w, so, bo) = e.offs(4, blk);
                let (w3o, s3o, b3o) = e.offs(3, blk);
                for word in slice_mut::<u32>(&b4, w, w4 / 4) {
                    *word = rng.u64() as u32 & 0x7777_7777;
                }
                let scales: Vec<u16> = (0..s / 2).map(|_| bf16(rng.f32() * 0.05)).collect();
                let biases: Vec<u16> = (0..s / 2).map(|_| bf16(rng.f32() * 0.02)).collect();
                for (off, v) in [(so, &scales), (bo, &biases)] {
                    slice_mut::<u16>(&b4, off, s / 2).copy_from_slice(v);
                }
                for (off, v) in [(s3o, &scales), (b3o, &biases)] {
                    slice_mut::<u16>(&b3, off, s / 2).copy_from_slice(v);
                }
                let packed = slice_mut::<u8>(&b3, w3o, w3);
                for (i, &word) in slice::<u32>(&b4, w, w4 / 4).iter().enumerate() {
                    let mut p = 0u32;
                    for j in 0..8 {
                        p |= ((word >> (4 * j)) & 0x7) << (3 * j);
                    }
                    packed[3 * i..3 * i + 3].copy_from_slice(&p.to_le_bytes()[..3]);
                }
            }
            e.blobs4.push(b4);
            e.blobs3.push(b3);
        }
        e
    }

    fn block(&self, bits: u32) -> usize {
        (if bits == 4 { self.w4 } else { self.w3 }) + 2 * self.s
    }

    fn offs(&self, bits: u32, i: usize) -> (usize, usize, usize) {
        let wb = if bits == 4 { self.w4 } else { self.w3 };
        let w = i * self.block(bits);
        (w, w + wb, w + wb + self.s)
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_experts(
    cmd: &metal::CommandBufferRef,
    pso: &ComputePipelineState,
    e: &Experts,
    bits: u32,
    blk: usize,
    x: &Buffer,
    out: &Buffer,
    out_dim: u32,
    in_dim: u32,
    input_stride: u32,
) {
    let blobs = if bits == 4 { &e.blobs4 } else { &e.blobs3 };
    let k = blobs.len() as u32;
    let (w, s, b) = e.offs(bits, blk);
    let (w, s, b, gs, tiles, base) = (w as u32, s as u32, b as u32, e.gs as u32, out_dim.div_ceil(8), 0u32);
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(pso);
    for i in 0..8 {
        enc.set_buffer(i, Some(&blobs[(i as usize).min(blobs.len() - 1)]), 0);
    }
    enc.set_buffer(8, Some(x), 0);
    enc.set_buffer(9, Some(out), 0);
    for (idx, v) in [(10u64, out_dim), (11, in_dim), (12, gs), (13, w), (14, s), (15, b), (16, tiles), (17, k), (18, input_stride), (19, base)] {
        enc.set_bytes(idx, 4, (&v as *const u32).cast());
    }
    enc.dispatch_thread_groups(MTLSize::new((tiles * k) as u64, 1, 1), MTLSize::new(256, 1, 1));
    enc.end_encoding();
}

fn expert_reference(e: &Experts, ei: usize, blk: usize, out_dim: usize, in_dim: usize, x: &[f32]) -> Vec<f32> {
    let (w, s, b) = e.offs(4, blk);
    let blob = &e.blobs4[ei];
    let groups = out_dim * (in_dim / e.gs);
    let mut out = vec![0f32; out_dim];
    dequant_matvec_4bit_gs_cpu(
        slice(blob, w, out_dim * in_dim / 8),
        slice(blob, s, groups),
        slice(blob, b, groups),
        in_dim,
        out_dim,
        e.gs,
        x,
        &mut out,
    )
    .unwrap();
    out
}

/// The decode expert kernels (`dequant_matvec_{4,3}bit_v3_experts`) on
/// random expert shapes, expert counts and input layouts: the gate
/// block (`inter x hidden`, input shared by every expert) and the down
/// block (`hidden x inter`, one input row per expert).
#[test]
fn expert_kernels_random_shapes() {
    let mut metal = MetalContext::new().expect("Metal");
    let k4 = metal.pipeline("dequant_matvec_4bit_v3_experts").expect("v3 experts").to_owned();
    let k3 = metal.pipeline("dequant_matvec_3bit_v3_experts").expect("3bit experts").to_owned();
    let base = seed() ^ 0xe4e7;
    for case in 0..cases() {
        let case_seed = base ^ (case as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut rng = Rng(case_seed);
        let gs = [32, 64][rng.below(2)];
        // v3 stages the input row in 4096 floats: both dims stay within it.
        let hidden = gs * (1 + rng.below(4096 / gs));
        let inter = gs * (1 + rng.below(1024 / gs));
        let k = 1 + rng.below(8);
        let e = Experts::new(&metal, &mut rng, k, inter, hidden, gs);
        for (blk, out_dim, in_dim, stride) in [(0usize, inter, hidden, 0usize), (2, hidden, inter, inter)] {
            let rows = if stride == 0 { 1 } else { k };
            let xv: Vec<f32> = (0..rows * in_dim).map(|_| rng.x()).collect();
            let x = shared_buf(&metal, xv.len() * 4);
            slice_mut::<f32>(&x, 0, xv.len()).copy_from_slice(&xv);
            let tag = format!("seed {case_seed} block {blk} ({out_dim} x {in_dim}, group {gs}, {k} experts)");
            let out4 = out_buf(&metal, k * out_dim);
            run(&metal, |cmd| encode_experts(cmd, &k4, &e, 4, blk, &x, &out4, out_dim as u32, in_dim as u32, stride as u32));
            assert!(guard_intact(&out4, k * out_dim), "4-bit experts {tag}: wrote past its output");
            for ei in 0..k {
                let want = expert_reference(&e, ei, blk, out_dim, in_dim, &xv[ei * stride..][..in_dim]);
                let err = rel_err(slice::<f32>(&out4, ei * out_dim * 4, out_dim), &want);
                assert!(err < REL_TOL, "4-bit experts {tag} expert {ei}: rel err {err:.3e}");
            }
            let out3 = out_buf(&metal, k * out_dim);
            run(&metal, |cmd| encode_experts(cmd, &k3, &e, 3, blk, &x, &out3, out_dim as u32, in_dim as u32, stride as u32));
            assert!(guard_intact(&out3, k * out_dim), "3-bit experts {tag}: wrote past its output");
            let differ = slice::<u32>(&out4, 0, k * out_dim).iter().zip(slice::<u32>(&out3, 0, k * out_dim)).filter(|(a, b)| a != b).count();
            assert_eq!(differ, 0, "3-bit experts {tag}: {differ} outputs differ from 4-bit");
        }
    }
    eprintln!("[kernel_fuzz] expert kernels: {} cases, 4-bit match the CPU, packed 3-bit bit-identical", cases());
}
