//! Scaled dot-product attention — Rust port of `infer.m`'s
//! `cpu_sdpa` helper (extracted from `full_attention_forward`).
//!
//! Per-head, GQA: each group of `num_attn_heads / num_kv_heads` query
//! heads shares one KV head. Single query position against a
//! `kv_len`-position cache.
//!
//! ```text
//! scores[h, p] = dot(Q[h], K[p, h/heads_per_kv]) / sqrt(head_dim)
//! weights[h]   = softmax(scores[h])
//! out[h]       = sum_p weights[h, p] * V[p, h/heads_per_kv]
//! out         *= sigmoid(q_gate)
//! ```
//!
//! ## Tolerance contract — ULP-bounded, not bit-exact
//!
//! Two libm-precision calls per element: `expf` inside the softmax
//! (one per kv position per head) and `expf` again in the sigmoid
//! gate. Both sit in the same compiler-choice territory as the
//! `cosf` / `sinf` / `powf` calls in RoPE: clang at `-O3` is free to
//! auto-vectorize through Apple libm vector variants while Rust
//! `extern "C"` calls don't. On top of that, multiple sequential
//! reductions accumulate per element (Q·K dot, softmax sum, weighted
//! sum of V), each of which can be vectorized differently.
//!
//! The tolerance budget is wider than RoPE's: drift compounds across
//! kv_len and head_dim. Per-element ULP drift is typically a few
//! hundred ULPs at small kv_len, growing modestly with longer
//! contexts. We don't assert a tight bound at the kernel level —
//! the attention output enters a 4-bit-quantized `o_proj` matvec
//! immediately after, which floors precision well before any of this
//! drift would matter for downstream behavior.

use crate::riir::variants::VARIANT;

unsafe extern "C" {
    fn expf(x: f32) -> f32;
}

/// Rows per block of the decode SDPA: at least 64, and at most 16
/// blocks per KV head. A function of `kv_len` only, so the result does
/// not depend on the thread count.
pub fn sdpa_block_rows(kv_len: usize) -> usize {
    kv_len.div_ceil(16).max(64)
}

/// `a · b`, the reference for the kernels below: 8 lanes (lane `i`
/// takes dims `i, i + 8, ...` in order, by fused multiply-add), summed
/// as `((l0 + l4) + (l1 + l5)) + ((l2 + l6) + (l3 + l7))`. A strict
/// scalar sum (`dot += a[d] * b[d]`) is one serial chain of adds that
/// LLVM may not reorder, so it stays scalar.
#[inline(always)]
fn dot8(a: &[f32], b: &[f32]) -> f32 {
    let mut l = [0.0f32; 8];
    for (d, (x, y)) in a.iter().zip(b).enumerate() {
        l[d % 8] = x.mul_add(*y, l[d % 8]);
    }
    let t = [l[0] + l[4], l[1] + l[5], l[2] + l[6], l[3] + l[7]];
    (t[0] + t[1]) + (t[2] + t[3])
}

/// Sum of `x` over 16 lanes, summed pairwise at the end.
#[inline(always)]
fn lane_sum(x: &[f32]) -> f32 {
    let mut a = [0.0f32; 16];
    for (i, y) in x.iter().enumerate() {
        a[i % 16] += y;
    }
    let b: [f32; 8] = std::array::from_fn(|i| a[i] + a[i + 8]);
    let c: [f32; 4] = std::array::from_fn(|i| b[i] + b[i + 4]);
    (c[0] + c[2]) + (c[1] + c[3])
}

/// Scores of a row block: `scores[j * rows + i] = scale * (q_j · K_i)`
/// for the heads `q_j` in `q_g` (`head_dim` each), row `K_i` at
/// `k[i * stride..][..head_dim]`. Each dot is [`dot8`]'s, bit for bit.
fn qk_block(q_g: &[f32], head_dim: usize, k: &[f32], stride: usize, rows: usize, scale: f32, scores: &mut [f32]) {
    let heads = q_g.len() / head_dim;
    assert!(rows == 0 || k.len() >= (rows - 1) * stride + head_dim);
    assert!(scores.len() >= heads * rows);
    #[cfg(target_arch = "aarch64")]
    if head_dim % 8 == 0 {
        // SAFETY: rows and heads in bounds (asserted above).
        unsafe { neon::qk_block(q_g.as_ptr(), heads, head_dim, k.as_ptr(), stride, rows, scale, scores.as_mut_ptr()) };
        return;
    }
    qk_block_ref(q_g, head_dim, k, stride, rows, scale, scores);
}

fn qk_block_ref(q_g: &[f32], head_dim: usize, k: &[f32], stride: usize, rows: usize, scale: f32, scores: &mut [f32]) {
    for i in 0..rows {
        let kp = &k[i * stride..][..head_dim];
        for (j, qh) in q_g.chunks_exact(head_dim).enumerate() {
            scores[j * rows + i] = dot8(qh, kp) * scale;
        }
    }
}

/// `outs[j * head_dim + d] += w[j * rows + i] * V_i[d]` for the rows
/// `V_i` at `v[i * stride..][..head_dim]`, `i` in order, by fused
/// multiply-add: each output is a plain sum over the rows, whatever
/// the kernel's blocking.
fn pv_block(w: &[f32], head_dim: usize, v: &[f32], stride: usize, rows: usize, outs: &mut [f32]) {
    let heads = outs.len() / head_dim;
    assert!(rows == 0 || v.len() >= (rows - 1) * stride + head_dim);
    assert!(w.len() >= heads * rows);
    #[cfg(target_arch = "aarch64")]
    if head_dim % 8 == 0 {
        // SAFETY: rows and heads in bounds (asserted above).
        unsafe { neon::pv_block(w.as_ptr(), heads, head_dim, v.as_ptr(), stride, rows, outs.as_mut_ptr()) };
        return;
    }
    pv_block_ref(w, head_dim, v, stride, rows, outs);
}

fn pv_block_ref(w: &[f32], head_dim: usize, v: &[f32], stride: usize, rows: usize, outs: &mut [f32]) {
    for i in 0..rows {
        let vp = &v[i * stride..][..head_dim];
        for (j, oh) in outs.chunks_exact_mut(head_dim).enumerate() {
            let wj = w[j * rows + i];
            for (o, &x) in oh.iter_mut().zip(vp) {
                *o = wj.mul_add(x, *o);
            }
        }
    }
}

/// NEON forms of [`qk_block`] / [`pv_block`] (the same arithmetic in the
/// same order): 4 heads against 2 K rows per pass, so each load serves
/// several FMAs; V in sub-blocks of 32 rows (32 KiB at a3b's shape, in
/// L1) with 4 heads x 8 dims of output held in registers.
#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    /// `R` rows x `H` heads of [`super::dot8`]: lanes 0-3 in `lo`, 4-7
    /// in `hi`; `vaddvq_f32` adds pairwise, `(t0 + t1) + (t2 + t3)`.
    #[inline(always)]
    unsafe fn dots<const H: usize, const R: usize>(q: [*const f32; H], k: [*const f32; R], hd: usize) -> [[f32; H]; R] {
        unsafe {
            let z = vdupq_n_f32(0.0);
            let (mut lo, mut hi) = ([[z; H]; R], [[z; H]; R]);
            let mut d = 0;
            while d < hd {
                let (mut k0, mut k1) = ([z; R], [z; R]);
                for r in 0..R {
                    k0[r] = vld1q_f32(k[r].add(d));
                    k1[r] = vld1q_f32(k[r].add(d + 4));
                }
                for h in 0..H {
                    let q0 = vld1q_f32(q[h].add(d));
                    let q1 = vld1q_f32(q[h].add(d + 4));
                    for r in 0..R {
                        lo[r][h] = vfmaq_f32(lo[r][h], q0, k0[r]);
                        hi[r][h] = vfmaq_f32(hi[r][h], q1, k1[r]);
                    }
                }
                d += 8;
            }
            let mut out = [[0.0f32; H]; R];
            for r in 0..R {
                for h in 0..H {
                    out[r][h] = vaddvq_f32(vaddq_f32(lo[r][h], hi[r][h]));
                }
            }
            out
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn qk_block(
        q: *const f32,
        heads: usize,
        hd: usize,
        k: *const f32,
        stride: usize,
        rows: usize,
        scale: f32,
        scores: *mut f32,
    ) {
        unsafe {
            let mut j = 0;
            while j < heads {
                let h4 = heads - j >= 4;
                let mut i = 0;
                while i < rows {
                    let two = rows - i >= 2;
                    let kr = [k.add(i * stride), k.add((i + 1).min(rows - 1) * stride)];
                    if h4 {
                        let qs = [q.add(j * hd), q.add((j + 1) * hd), q.add((j + 2) * hd), q.add((j + 3) * hd)];
                        if two {
                            let o = dots::<4, 2>(qs, kr, hd);
                            for (r, orow) in o.iter().enumerate() {
                                for (h, &x) in orow.iter().enumerate() {
                                    *scores.add((j + h) * rows + i + r) = x * scale;
                                }
                            }
                        } else {
                            let o = dots::<4, 1>(qs, [kr[0]], hd);
                            for (h, &x) in o[0].iter().enumerate() {
                                *scores.add((j + h) * rows + i) = x * scale;
                            }
                        }
                    } else {
                        let o = dots::<1, 1>([q.add(j * hd)], [kr[0]], hd);
                        *scores.add(j * rows + i) = o[0][0] * scale;
                        i += 1;
                        continue;
                    }
                    i += if two { 2 } else { 1 };
                }
                j += if h4 { 4 } else { 1 };
            }
        }
    }

    /// Output dims `d..d + 8` of `H` heads over rows `i0..i1`.
    #[inline(always)]
    unsafe fn pv_tile<const H: usize>(
        w: [*const f32; H],
        o: [*mut f32; H],
        v: *const f32,
        stride: usize,
        i0: usize,
        i1: usize,
        d: usize,
    ) {
        unsafe {
            let mut a0 = [vdupq_n_f32(0.0); H];
            let mut a1 = a0;
            for h in 0..H {
                a0[h] = vld1q_f32(o[h].add(d));
                a1[h] = vld1q_f32(o[h].add(d + 4));
            }
            for i in i0..i1 {
                let vp = v.add(i * stride + d);
                let (v0, v1) = (vld1q_f32(vp), vld1q_f32(vp.add(4)));
                for h in 0..H {
                    let wh = *w[h].add(i);
                    a0[h] = vfmaq_n_f32(a0[h], v0, wh);
                    a1[h] = vfmaq_n_f32(a1[h], v1, wh);
                }
            }
            for h in 0..H {
                vst1q_f32(o[h].add(d), a0[h]);
                vst1q_f32(o[h].add(d + 4), a1[h]);
            }
        }
    }

    pub(super) unsafe fn pv_block(
        w: *const f32,
        heads: usize,
        hd: usize,
        v: *const f32,
        stride: usize,
        rows: usize,
        outs: *mut f32,
    ) {
        const SUB: usize = 32;
        unsafe {
            let mut i0 = 0;
            while i0 < rows {
                let i1 = (i0 + SUB).min(rows);
                let mut j = 0;
                while j < heads {
                    if heads - j >= 4 {
                        let ws = [w.add(j * rows), w.add((j + 1) * rows), w.add((j + 2) * rows), w.add((j + 3) * rows)];
                        let os = [outs.add(j * hd), outs.add((j + 1) * hd), outs.add((j + 2) * hd), outs.add((j + 3) * hd)];
                        for d in (0..hd).step_by(8) {
                            pv_tile::<4>(ws, os, v, stride, i0, i1, d);
                        }
                        j += 4;
                    } else {
                        for d in (0..hd).step_by(8) {
                            pv_tile::<1>([w.add(j * rows)], [outs.add(j * hd)], v, stride, i0, i1, d);
                        }
                        j += 1;
                    }
                }
                i0 = i1;
            }
        }
    }
}

/// `e^x` for the softmax (`x <= 0`), branch-free so a loop over it
/// vectorizes: `x = n ln 2 + r` with `|r| <= ln 2 / 2` (ln 2 split in
/// two for the reduction), `e^r` by its degree-7 Taylor polynomial
/// (truncation error < 6e-9 relative), times `2^n` built in the
/// exponent bits. Within ~2 ULP of libm `expf` on `[-87, 0]`; below
/// -87 it returns `e^-87` (~1.6e-38) instead of a smaller number,
/// which is no difference next to a softmax sum of at least 1.
#[inline(always)]
pub fn exp_poly(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_359_375;
    const LN2_LO: f32 = -2.121_944_4e-4;
    let x = x.clamp(-87.0, 88.0);
    let n = (x * LOG2E).round();
    let r = (x - n * LN2_HI) - n * LN2_LO;
    let p = 1.0
        + r * (1.0
            + r * (1.0 / 2.0
                + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0 + r * (1.0 / 5040.0)))))));
    p * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

/// Errors specific to the SDPA port.
#[derive(Debug, thiserror::Error)]
pub enum SdpaError {
    #[error("kv_len must be > 0 (got {kv_len})")]
    EmptyCache { kv_len: i32 },
    #[error("Q buffer length {got} != num_attn_heads * head_dim ({expected})")]
    QLen { got: usize, expected: usize },
    #[error("q_gate buffer length {got} != num_attn_heads * head_dim ({expected})")]
    QGateLen { got: usize, expected: usize },
    #[error("K cache length {got} != kv_len * num_kv_heads * head_dim ({expected})")]
    KCacheLen { got: usize, expected: usize },
    #[error("V cache length {got} != kv_len * num_kv_heads * head_dim ({expected})")]
    VCacheLen { got: usize, expected: usize },
    #[error("output buffer length {got} != num_attn_heads * head_dim ({expected})")]
    OutLen { got: usize, expected: usize },
}

/// Compute scaled dot-product attention with sigmoid-gated output for
/// one query position against a `kv_len`-position cache. Mirrors
/// `cpu_sdpa` in `infer.m`. Shape comes from the active [`VARIANT`].
///
/// `out` is overwritten (not accumulated). `q`, `q_gate`, `k_cache`,
/// `v_cache` are read-only. None of the buffers may alias `out`.
pub fn sdpa_cpu(
    kv_len: i32,
    q: &[f32],
    q_gate: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
) -> Result<(), SdpaError> {
    sdpa_cpu_with(kv_len, q, Some(q_gate), k_cache, v_cache, out)
}

/// [`sdpa_cpu`] with the output gate optional: `None` (variants
/// without an attention output gate, e.g. OLMoE) returns the plain
/// softmax-weighted values.
pub fn sdpa_cpu_with(
    kv_len: i32,
    q: &[f32],
    q_gate: Option<&[f32]>,
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
) -> Result<(), SdpaError> {
    sdpa_cpu_pool(None, kv_len, q, q_gate, k_cache, v_cache, out)
}

/// [`sdpa_cpu_with`] with the work split across `pool` (decode
/// attention threads, [`crate::riir::OpenConfig::attn_threads`]): KV
/// heads by row blocks ([`sdpa_block_rows`]). The same output for any
/// thread count and the serial path.
pub fn sdpa_cpu_pool(
    pool: Option<&rayon::ThreadPool>,
    kv_len: i32,
    q: &[f32],
    q_gate: Option<&[f32]>,
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
) -> Result<(), SdpaError> {
    if kv_len <= 0 {
        return Err(SdpaError::EmptyCache { kv_len });
    }
    let kv_len_u = kv_len as usize;
    let num_attn_heads = VARIANT.num_attn_heads;
    let num_kv_heads = VARIANT.num_kv_heads;
    let head_dim = VARIANT.head_dim;

    let q_dim = num_attn_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let kv_total = kv_len_u * kv_dim;

    if q.len() != q_dim {
        return Err(SdpaError::QLen {
            got: q.len(),
            expected: q_dim,
        });
    }
    if let Some(q_gate) = q_gate {
        if q_gate.len() != q_dim {
            return Err(SdpaError::QGateLen {
                got: q_gate.len(),
                expected: q_dim,
            });
        }
    }
    if k_cache.len() != kv_total {
        return Err(SdpaError::KCacheLen {
            got: k_cache.len(),
            expected: kv_total,
        });
    }
    if v_cache.len() != kv_total {
        return Err(SdpaError::VCacheLen {
            got: v_cache.len(),
            expected: kv_total,
        });
    }
    if out.len() != q_dim {
        return Err(SdpaError::OutLen {
            got: out.len(),
            expected: q_dim,
        });
    }

    let heads_per_kv = num_attn_heads / num_kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    // One task per (KV head, row block): it reads each K and V row of
    // its block once for all `heads_per_kv` query heads and leaves, per
    // head, the block's max score, its sum of exp(score - max) and its
    // unnormalized output (`head_dim` + 2 floats). The blocks depend on
    // `kv_len` only, and they merge serially in block order below, so
    // the output is the same for any thread count.
    let block = sdpa_block_rows(kv_len_u);
    let n_blocks = kv_len_u.div_ceil(block);
    let part = heads_per_kv * (head_dim + 2);
    let mut parts = vec![0.0f32; num_kv_heads * n_blocks * part];
    let task = |t: usize, pt: &mut [f32], scores: &mut Vec<f32>| {
        let (kv_h, b) = (t / n_blocks, t % n_blocks);
        let (r0, r1) = (b * block, ((b + 1) * block).min(kv_len_u));
        let rows = r1 - r0;
        scores.resize(heads_per_kv * rows, 0.0);
        let q_g = &q[kv_h * heads_per_kv * head_dim..(kv_h + 1) * heads_per_kv * head_dim];
        let at = r0 * kv_dim + kv_h * head_dim;
        qk_block(q_g, head_dim, &k_cache[at..], kv_dim, rows, scale, scores);
        let (stats, outs) = pt.split_at_mut(2 * heads_per_kv);
        for j in 0..heads_per_kv {
            let sj = &mut scores[j * rows..(j + 1) * rows];
            let max = sj.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for s in sj.iter_mut() {
                *s = exp_poly(*s - max);
            }
            stats[2 * j] = max;
            stats[2 * j + 1] = lane_sum(sj);
        }
        outs.fill(0.0);
        pv_block(scores, head_dim, &v_cache[at..], kv_dim, rows, outs);
    };
    match pool {
        Some(pool) => pool.install(|| {
            use rayon::prelude::*;
            parts
                .par_chunks_mut(part)
                .enumerate()
                .for_each_init(Vec::new, |scores, (t, pt)| task(t, pt, scores));
        }),
        None => {
            let mut scores = Vec::new();
            for (t, pt) in parts.chunks_mut(part).enumerate() {
                task(t, pt, &mut scores);
            }
        }
    }

    // Merge each head's blocks in order: rescale every block to the
    // head's max score, add, divide by the total.
    for (h, oh) in out.chunks_exact_mut(head_dim).enumerate() {
        let (kv_h, j) = (h / heads_per_kv, h % heads_per_kv);
        let block_part = |b: usize| {
            let pt = &parts[(kv_h * n_blocks + b) * part..][..part];
            (pt[2 * j], pt[2 * j + 1], &pt[2 * heads_per_kv + j * head_dim..][..head_dim])
        };
        let max = (0..n_blocks).map(|b| block_part(b).0).fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        oh.fill(0.0);
        for b in 0..n_blocks {
            let (m, l, o) = block_part(b);
            let f = exp_poly(m - max);
            sum += l * f;
            for (a, &x) in oh.iter_mut().zip(o) {
                *a += f * x;
            }
        }
        let inv_sum = 1.0f32 / sum;
        for a in oh.iter_mut() {
            *a *= inv_sum;
        }
    }

    if let Some(q_gate) = q_gate {
        for i in 0..q_dim {
            // SAFETY: scalar libm `expf` — well-formed f32 input.
            let g = 1.0f32 / (1.0f32 + unsafe { expf(-q_gate[i]) });
            out[i] *= g;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernel before 2026-12-30 (head by head, scalar dot, libm
    /// `expf`), kept to check the new one against and to time it.
    fn sdpa_old(pool: Option<&rayon::ThreadPool>, kv_len: usize, q: &[f32], k: &[f32], v: &[f32], out: &mut [f32]) {
        let (hd, kv_dim) = (VARIANT.head_dim, VARIANT.num_kv_heads * VARIANT.head_dim);
        let heads_per_kv = VARIANT.num_attn_heads / VARIANT.num_kv_heads;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let head = |h: usize, oh: &mut [f32], scores: &mut [f32]| {
            let kv_h = h / heads_per_kv;
            let qh = &q[h * hd..(h + 1) * hd];
            for p in 0..kv_len {
                let kp = &k[p * kv_dim + kv_h * hd..][..hd];
                let mut dot: f32 = 0.0;
                for d in 0..hd {
                    dot += qh[d] * kp[d];
                }
                scores[p] = dot * scale;
            }
            let max = scores[..kv_len].iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in scores[..kv_len].iter_mut() {
                *s = unsafe { expf(*s - max) };
                sum += *s;
            }
            for s in scores[..kv_len].iter_mut() {
                *s *= 1.0 / sum;
            }
            oh.fill(0.0);
            for p in 0..kv_len {
                let vp = &v[p * kv_dim + kv_h * hd..][..hd];
                for d in 0..hd {
                    oh[d] += scores[p] * vp[d];
                }
            }
        };
        match pool {
            Some(pool) => pool.install(|| {
                use rayon::prelude::*;
                out.par_chunks_mut(hd).enumerate().for_each_init(|| vec![0.0f32; kv_len], |s, (h, oh)| head(h, oh, s));
            }),
            None => {
                let mut s = vec![0.0f32; kv_len];
                for (h, oh) in out.chunks_mut(hd).enumerate() {
                    head(h, oh, &mut s);
                }
            }
        }
    }

    /// The same attention in f64 with libm `exp`.
    fn sdpa_f64(kv_len: usize, q: &[f32], k: &[f32], v: &[f32]) -> Vec<f64> {
        let (hd, kv_dim) = (VARIANT.head_dim, VARIANT.num_kv_heads * VARIANT.head_dim);
        let heads_per_kv = VARIANT.num_attn_heads / VARIANT.num_kv_heads;
        let scale = 1.0 / (hd as f64).sqrt();
        let mut out = vec![0.0f64; VARIANT.num_attn_heads * hd];
        for h in 0..VARIANT.num_attn_heads {
            let kv_h = h / heads_per_kv;
            let s: Vec<f64> = (0..kv_len)
                .map(|p| (0..hd).map(|d| q[h * hd + d] as f64 * k[p * kv_dim + kv_h * hd + d] as f64).sum::<f64>() * scale)
                .collect();
            let max = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = s.iter().map(|x| (x - max).exp()).collect();
            let sum: f64 = e.iter().sum();
            for p in 0..kv_len {
                for d in 0..hd {
                    out[h * hd + d] += e[p] / sum * v[p * kv_dim + kv_h * hd + d] as f64;
                }
            }
        }
        out
    }

    /// Scores spread like a trained model's (a few rows stand out), so
    /// the softmax is not flat.
    fn inputs(kv_len: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut g = move || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        let kv_dim = VARIANT.num_kv_heads * VARIANT.head_dim;
        let q: Vec<f32> = (0..VARIANT.num_attn_heads * VARIANT.head_dim).map(|_| 3.0 * g()).collect();
        let k: Vec<f32> = (0..kv_len * kv_dim).map(|_| g()).collect();
        let v: Vec<f32> = (0..kv_len * kv_dim).map(|_| g()).collect();
        (q, k, v)
    }

    #[test]
    fn exp_poly_is_within_2_ulp_of_libm() {
        let mut worst = 0u32;
        let mut x = -87.0f32;
        while x <= 0.0 {
            let (a, b) = (exp_poly(x), unsafe { expf(x) });
            worst = worst.max((a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs() as u32);
            x += 1.0e-3;
        }
        assert!(worst <= 2, "worst {worst} ULP");
        assert_eq!(exp_poly(0.0), 1.0);
        assert!(exp_poly(-1000.0) < 1e-37);
    }

    #[test]
    fn neon_kernels_match_the_portable_ones_bitwise() {
        let hd = VARIANT.head_dim;
        let stride = 2 * hd + 8;
        for heads in [1usize, 3, 4, 5, 8, 16] {
            for rows in [1usize, 2, 3, 31, 32, 33, 100] {
                let (q, k, _) = inputs(rows * 3, (heads * 1000 + rows) as u64);
                let q = &q[..heads * hd.min(q.len() / heads.max(1))];
                if q.len() < heads * hd {
                    continue;
                }
                let k: Vec<f32> = k.iter().cycle().take((rows - 1) * stride + hd).copied().collect();
                let (mut a, mut b) = (vec![0.0f32; heads * rows], vec![0.0f32; heads * rows]);
                qk_block(q, hd, &k, stride, rows, 0.0625, &mut a);
                qk_block_ref(q, hd, &k, stride, rows, 0.0625, &mut b);
                assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "qk: {heads} heads, {rows} rows");
                let (mut a, mut b) = (vec![0.5f32; heads * hd], vec![0.5f32; heads * hd]);
                let w: Vec<f32> = q.iter().cycle().take(heads * rows).copied().collect();
                pv_block(&w, hd, &k, stride, rows, &mut a);
                pv_block_ref(&w, hd, &k, stride, rows, &mut b);
                assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "pv: {heads} heads, {rows} rows");
            }
        }
    }

    #[test]
    fn same_output_for_any_thread_count() {
        let pools: Vec<rayon::ThreadPool> =
            [1, 2, 3, 4, 7].iter().map(|&n| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap()).collect();
        let q_dim = VARIANT.num_attn_heads * VARIANT.head_dim;
        for kv_len in [1usize, 5, 63, 64, 65, 300, 1025, 1500, 4097] {
            let (q, k, v) = inputs(kv_len, kv_len as u64);
            let mut want = vec![0.0f32; q_dim];
            sdpa_cpu_pool(None, kv_len as i32, &q, None, &k, &v, &mut want).unwrap();
            for pool in &pools {
                let mut got = vec![0.0f32; q_dim];
                sdpa_cpu_pool(Some(pool), kv_len as i32, &q, None, &k, &v, &mut got).unwrap();
                let same = got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "kv_len {kv_len}, {} threads", pool.current_num_threads());
            }
        }
    }

    #[test]
    fn matches_f64_attention_as_closely_as_the_old_kernel() {
        let q_dim = VARIANT.num_attn_heads * VARIANT.head_dim;
        for kv_len in [1usize, 37, 64, 65, 700, 3000] {
            let (q, k, v) = inputs(kv_len, 7 + kv_len as u64);
            let want = sdpa_f64(kv_len, &q, &k, &v);
            let (mut new, mut old) = (vec![0.0f32; q_dim], vec![0.0f32; q_dim]);
            sdpa_cpu_pool(None, kv_len as i32, &q, None, &k, &v, &mut new).unwrap();
            sdpa_old(None, kv_len, &q, &k, &v, &mut old);
            let err = |o: &[f32]| o.iter().zip(&want).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0, f64::max);
            let scale = want.iter().map(|x| x.abs()).fold(0.0, f64::max);
            let (en, eo) = (err(&new) / scale, err(&old) / scale);
            eprintln!("kv_len {kv_len}: max error / max |out|: new {en:.2e}, old {eo:.2e}");
            assert!(en < 1e-5 && en <= 2.0 * eo + 1e-7, "kv_len {kv_len}: new {en:e}, old {eo:e}");
        }
    }

    /// Per-layer time, old vs new, serial and on the decode default of
    /// 4 threads: `cargo test --release --features model-qwen3-6-35b-a3b
    /// --lib sdpa::tests::timing -- --ignored --nocapture`
    #[test]
    #[ignore = "timing only"]
    fn timing() {
        let q_dim = VARIANT.num_attn_heads * VARIANT.head_dim;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(crate::riir::config::DEFAULT_ATTN_THREADS).build().unwrap();
        for kv_len in [256usize, 1024, 4096, 8192, 32768] {
            let (q, k, v) = inputs(kv_len, 3);
            let reps = (200_000 / kv_len).clamp(10, 400);
            let mut out = vec![0.0f32; q_dim];
            let mut line = format!("rows {kv_len:>5}:");
            for (name, p) in [("serial", None), ("4 threads", Some(&pool))] {
                let t = std::time::Instant::now();
                for _ in 0..reps {
                    sdpa_old(p, kv_len, &q, &k, &v, &mut out);
                }
                let old = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
                let t = std::time::Instant::now();
                for _ in 0..reps {
                    sdpa_cpu_pool(p, kv_len as i32, &q, None, &k, &v, &mut out).unwrap();
                }
                let new = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
                line += &format!("  {name} old {old:.3} ms, new {new:.3} ms ({:.1}x)", old / new);
            }
            eprintln!("{line}");
        }
    }
}
