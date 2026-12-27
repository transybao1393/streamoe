//! The family's ops between graph [`Op`]s, on both backends.
//!
//! The engine ([`super::engine`]) runs what it can as existing graph
//! ops — RMSNorm, the quantized and BF16 matvecs, the KV append, the
//! zeroing — so the CPU backend checks the Metal one op for op. What no
//! op covers is a [`FamOp`]:
//!
//! - causal attention (NoPE: no RoPE op) with the 16 query heads of a
//!   KV head together ([`FamOp::Attn`]: `nh_attn_tg` for prefill,
//!   `nh_attn_rows` with the keys split for decode; the CPU arm, and
//!   other shapes on Metal, run the graph's `SdpaCausalTiled`);
//! - the Mamba-2 conv (depthwise, 4 taps, bias, SiLU, state moved on)
//!   and the selective scan, token by token ([`FamOp::Conv`],
//!   [`FamOp::Ssm`]; the host math is [`super::mamba`]);
//! - the gated group norm `rms_norm_groups(silu(z) · y) · w`
//!   ([`FamOp::GatedNorm`]; qwen3_5_moe's gated norm normalizes per
//!   head and gates after);
//! - ReLU² ([`FamOp::Relu2`]), `dst += src` ([`FamOp::Add`]);
//! - the routed experts: rows gathered per expert
//!   ([`FamOp::GatherRows`]), a 4-bit matvec whose weights sit in the
//!   expert staging buffer, not the weight file
//!   ([`FamOp::ExpertMatvec`]; a bucket of several rows — prefill — is
//!   one `qmm_t` GEMM on Metal, which reads the weights once, where the
//!   matvec read them once per row), and the weighted scatter-add back to
//!   the token rows ([`FamOp::ScatterAdd`]; one thread per column
//!   walks the rows in order, so the sum order is fixed). An expert's
//!   weights are bound where they are ([`ExpertSrc`]): the staging, or
//!   in place in a hot-tier slot on Metal ([`NhExec::fam_ext`]). The graph's
//!   `MoeBatchedPermuteFuse` is SwiGLU-only and its gather-id GEMM has
//!   top-8 / top-10 instances only.
//!
//! Every op takes a row count: a prefill chunk of `T` tokens is the
//! same ops at `T` rows. Weight offsets are byte offsets into the
//! weight file (F32 conv / scan parameters, BF16 norm gains).

use std::cell::RefCell;

use metal::{BufferRef, CommandBufferRef, CompileOptions, ComputePipelineState, Device, MTLSize, NSUInteger};

use super::mamba::{self, MambaShape};
use crate::riir::backend::buftype::{Buf, HiddenBuf};
use crate::riir::backend::gpu::gpu_matvec::{encode_dense_matmul_n_tokens, encode_matvec_n_tokens};
use crate::riir::backend::{Backend, BufId, BufferPool, CpuBackend, GraphError, MetalBackend, Op};
use crate::riir::io::embedding::bf16_to_f32;
use crate::riir::variants::GROUP_SIZE;
use crate::riir::KvFormat;

/// Every family buffer carries the `HiddenBuf` tag; [`retag`] gives it
/// the tag an [`Op`] field wants (labels here, not a check).
pub type FBuf = BufId<HiddenBuf>;

#[inline]
pub fn retag<A: Buf, B: Buf>(id: BufId<A>) -> BufId<B> {
    BufId::from_raw(id.raw())
}

/// A family op (see the module docs).
#[derive(Debug, Clone, Copy)]
pub enum FamOp {
    /// `out[t, c] = silu(b[c] + Σ_k w[c, k] · win_t[k])` over `n_tokens`
    /// rows of `channels`, the window being the 3 state rows then the
    /// inputs `src[t · src_stride + src_off + c]`; the state moves on
    /// (last 3 inputs). `w` F32 `[channels, 4]`, `b` F32 `[channels]`.
    Conv { src: FBuf, src_off: u32, src_stride: u32, state: FBuf, w_off: u64, b_off: u64, out: FBuf, channels: u32, n_tokens: u32 },
    /// The selective scan, token by token: `xbc` `[n, conv_dim]`, raw dt
    /// at `dt_src[t · dt_stride + dt_off + h]`, `state` `[heads,
    /// head_dim, state]` moved on, `y` `[n, heads · head_dim]`. A_log,
    /// D, dt_bias F32 `[heads]`.
    Ssm {
        xbc: FBuf,
        dt_src: FBuf,
        dt_off: u32,
        dt_stride: u32,
        state: FBuf,
        a_log_off: u64,
        d_off: u64,
        dt_bias_off: u64,
        y: FBuf,
        heads: u32,
        head_dim: u32,
        groups: u32,
        state_dim: u32,
        n_tokens: u32,
    },
    /// `out = rms_norm_groups(silu(z) · y) · w` over `n_tokens` rows of
    /// `dim` (groups of `group`); `z` row `t` at `z[t · z_stride ..]`;
    /// `w` BF16 `[dim]`.
    GatedNorm { y: FBuf, z: FBuf, z_stride: u32, w_off: u64, out: FBuf, dim: u32, group: u32, n_tokens: u32, eps: f32 },
    /// `v = max(v, 0)²`, `n` values from value `off`.
    Relu2 { v: FBuf, off: u32, n: u32 },
    /// `dst[i] += src[i]`, `n` values.
    Add { dst: FBuf, src: FBuf, n: u32 },
    /// `dst[r, :] = src[idx[r], :]`, `n_rows` rows of `width` (`idx` i32).
    GatherRows { src: FBuf, idx: FBuf, dst: FBuf, width: u32, n_rows: u32 },
    /// `dst[idx[r], :] += wts[r] · src[r, :]` for `r` in order, `n_rows`
    /// rows of `width`.
    ScatterAdd { src: FBuf, idx: FBuf, wts: FBuf, dst: FBuf, width: u32, n_rows: u32 },
    /// [`Self::GatherRows`] with the indices from entry `idx_off` of
    /// `idx` (layer-major prefill: one window's index table).
    GatherRowsAt { src: FBuf, idx: FBuf, idx_off: u32, dst: FBuf, width: u32, n_rows: u32 },
    /// [`Self::ScatterAdd`] with the indices and weights from entry
    /// `idx_off` and the token rows from row `dst_row` of `dst`.
    ScatterAddAt { src: FBuf, idx: FBuf, wts: FBuf, idx_off: u32, dst: FBuf, dst_row: u32, width: u32, n_rows: u32 },
    /// `dst[dst_off + i] = src[src_off + i]`, `n` values (offsets in
    /// values).
    Copy { dst: FBuf, dst_off: u32, src: FBuf, src_off: u32, n: u32 },
    /// A 4-bit (group [`GROUP_SIZE`]) matvec over `n_tokens` rows whose
    /// packed weights / scales / biases are at byte offsets of `base`
    /// (the expert staging, or a hot-tier buffer); input / output byte
    /// offsets as `Op::MatvecNTokens`.
    ExpertMatvec {
        base: ExpertSrc,
        w_off: u64,
        s_off: u64,
        b_off: u64,
        input: FBuf,
        input_off: u64,
        output: FBuf,
        output_off: u64,
        in_dim: u32,
        out_dim: u32,
        n_tokens: u32,
    },
    /// Causal attention of `n_tokens` query rows at positions
    /// `kv_start ..` over K / V rows `[0, kv_start + n_tokens)`: the
    /// graph's `SdpaCausalTiled` (its CPU arm here), on Metal `nh_attn`
    /// when `head_dim` is 128, `heads_per_kv` a multiple of 8 and at
    /// least 8 rows are filled (`STREAMMOE_NH_ATTN=sdpa` keeps the graph
    /// kernel). `part`: [`ATTN_PART_FLOATS`] floats for split keys.
    /// `kv`: what `k` / `v` hold — f32 rows, or a compact cache read in
    /// place (Metal `nh_attn` only, see [`attn_reads_compact`]).
    Attn {
        q: FBuf,
        k: FBuf,
        v: FBuf,
        kv: KvFormat,
        out: FBuf,
        part: FBuf,
        n_tokens: u32,
        num_heads: u32,
        heads_per_kv: u32,
        head_dim: u32,
        kv_dim: u32,
        kv_start: u32,
        scale: f32,
    },
}

impl FamOp {
    /// The graph op [`Self::Attn`] stands for.
    fn attn_as_sdpa(&self) -> Op {
        let FamOp::Attn { q, k, v, out, n_tokens, num_heads, heads_per_kv, head_dim, kv_dim, kv_start, scale, .. } = *self else {
            unreachable!("not FamOp::Attn")
        };
        Op::SdpaCausalTiled {
            label: "nh.attn.sdpa",
            q: retag(q),
            k: retag(k),
            v: retag(v),
            attn_out: retag(out),
            n_tokens,
            num_heads,
            heads_per_kv,
            head_dim,
            kv_dim,
            kv_start,
            kv_len_total: kv_start + n_tokens,
            softmax_scale: scale,
        }
    }
}

/// Whether Metal's [`FamOp::Attn`] reads a compact cache in place
/// (`kv`) for a pass ending at `kv_end` rows: `nh_attn` only (the
/// shapes it runs, at least 8 rows; a backend without compact reads,
/// [`NhExec::READS_COMPACT_KV`], never does); otherwise the engine
/// dequantizes the cache into the f32 scratch first.
/// `STREAMMOE_NH_KV_DIRECT=0` keeps the dequantized copy (A/B).
pub fn attn_reads_compact(head_dim: u32, heads_per_kv: u32, kv_end: u32) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("STREAMMOE_NH_KV_DIRECT").is_ok_and(|v| v == "0"))
        && attn_nh_kernel(head_dim, heads_per_kv, kv_end)
}

/// Whether Metal runs [`FamOp::Attn`] with `nh_attn` (else the graph's
/// SDPA).
fn attn_nh_kernel(head_dim: u32, heads_per_kv: u32, kv_end: u32) -> bool {
    head_dim == ATTN_HEAD_DIM && heads_per_kv % 8 == 0 && kv_end >= 8 && !attn_graph_sdpa()
}

/// `STREAMMOE_NH_ATTN=sdpa`: attention through the graph's SDPA kernel,
/// not `nh_attn` (A/B only).
fn attn_graph_sdpa() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("STREAMMOE_NH_ATTN").is_ok_and(|v| v == "sdpa"))
}

/// The buffer an [`FamOp::ExpertMatvec`] reads its weights from.
#[derive(Debug, Clone, Copy)]
pub enum ExpertSrc {
    /// A pool buffer (the expert staging).
    Pool(FBuf),
    /// Entry `i` of the family's table of outside buffers
    /// ([`NhExec::fam_ext`]): a hot-tier chunk, bound in place.
    Ext(u32),
}

/// One entry of a pass.
#[derive(Debug)]
pub enum Step {
    G(Op),
    F(FamOp),
}

/// A backend that also runs [`FamOp`]s.
pub trait NhExec: Backend<Error = GraphError> {
    /// Compiled family kernels (Metal), nothing (CPU).
    type Fam;
    fn fam_new(&self) -> Result<Self::Fam, String>;
    fn encode_fam(&self, fam: &Self::Fam, op: &FamOp, ctx: &mut Self::EncodeCtx);
    /// Whether [`Self::fam_ext`] binds hot-tier buffers in place (Metal);
    /// the CPU backend copies hot experts into the staging instead.
    const BINDS_EXT: bool;
    /// Whether [`FamOp::Attn`] can read a compact cache in place
    /// ([`attn_reads_compact`]).
    const READS_COMPACT_KV: bool;
    /// The [`ExpertSrc::Ext`] index of `buf` (a hot-tier chunk), added
    /// to the family's table on first use. Only called when
    /// [`Self::BINDS_EXT`].
    fn fam_ext(&self, fam: &Self::Fam, buf: &metal::Buffer) -> u32;
}

/// Encode `steps` into one command buffer and wait for it.
pub fn run_steps<B: NhExec>(b: &B, fam: &B::Fam, steps: &[Step], label: &'static str) -> Result<(), GraphError> {
    let mut ctx = b.begin_encoding();
    for s in steps {
        match s {
            Step::G(op) => b.encode_op(op, &mut ctx),
            Step::F(f) => b.encode_fam(fam, f, &mut ctx),
        }
    }
    b.submit_and_wait(ctx, label)
}

/// [`run_steps`] without waiting: committed behind every earlier
/// command buffer (Metal; [`Backend::wait_pending`] waits), run inline
/// on the CPU backend.
pub fn run_steps_nowait<B: NhExec>(b: &B, fam: &B::Fam, steps: &[Step], label: &'static str) -> Result<(), GraphError> {
    let mut ctx = b.begin_encoding();
    for s in steps {
        match s {
            Step::G(op) => b.encode_op(op, &mut ctx),
            Step::F(f) => b.encode_fam(fam, f, &mut ctx),
        }
    }
    b.submit_nowait(ctx, label)
}

// --- Metal -------------------------------------------------------------

/// `STREAMMOE_NH_EXPERT_MATVEC=1`: run every expert bucket as per-row
/// matvecs (the decode kernel), not the prefill GEMM (A/B only).
fn expert_matvec_rows() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("STREAMMOE_NH_EXPERT_MATVEC").is_ok_and(|v| v == "1"))
}

/// The family kernels.
pub const NH_SHADERS: &str = r#"
#include <metal_stdlib>
using namespace metal;

inline float nh_bf16(ushort b) { return as_type<float>(uint(b) << 16); }
inline float nh_silu(float x) { return x / (1.0f + exp(-x)); }
// log(1 + e^x), as MLX's logaddexp(x, 0).
inline float nh_softplus(float x) { return max(x, 0.0f) + log(1.0f + exp(-fabs(x))); }

inline float nh_tg_sum(float v, threadgroup float* sh, uint lid, uint tg) {
    float s = simd_sum(v);
    if ((lid % 32) == 0) sh[lid / 32] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 32) {
        float t = (lid < (tg + 31) / 32) ? sh[lid] : 0.0f;
        t = simd_sum(t);
        if (lid == 0) sh[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sh[0];
}

// One thread per channel; the rows in order.
kernel void nh_conv(
    device const float* src    [[buffer(0)]],
    device float*       state  [[buffer(1)]],
    device const float* w      [[buffer(2)]],
    device const float* bias   [[buffer(3)]],
    device float*       out    [[buffer(4)]],
    constant uint&      src_off    [[buffer(5)]],
    constant uint&      src_stride [[buffer(6)]],
    constant uint&      C          [[buffer(7)]],
    constant uint&      n          [[buffer(8)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= C) return;
    float s0 = state[c], s1 = state[C + c], s2 = state[2 * C + c];
    float k0 = w[4 * c], k1 = w[4 * c + 1], k2 = w[4 * c + 2], k3 = w[4 * c + 3];
    float b = bias[c];
    for (uint t = 0; t < n; t++) {
        float x = src[(ulong)t * src_stride + src_off + c];
        float acc = b + s0 * k0 + s1 * k1 + s2 * k2 + x * k3;
        out[(ulong)t * C + c] = nh_silu(acc);
        s0 = s1; s1 = s2; s2 = x;
    }
    state[c] = s0; state[C + c] = s1; state[2 * C + c] = s2;
}

struct NhSsmArgs {
    uint heads;
    uint head_dim;
    uint groups;
    uint state_dim;
    uint n_tokens;
    uint dt_off;
    uint dt_stride;
};

// One simdgroup per (channel p, head h); lane l keeps state values
// l * (N / 32) .. + N / 32 in registers across the tokens.
kernel void nh_ssm(
    device const float* xbc     [[buffer(0)]],
    device const float* dts     [[buffer(1)]],
    device float*       state   [[buffer(2)]],
    device const float* a_log   [[buffer(3)]],
    device const float* Dp      [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device float*       y       [[buffer(6)]],
    constant NhSsmArgs& a       [[buffer(7)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint p = tg.x, h = tg.y;
    const uint g = h / (a.heads / a.groups);
    const uint I = a.heads * a.head_dim;
    const uint gn = a.groups * a.state_dim;
    const uint C = I + 2 * gn;
    const uint per = a.state_dim / 32;
    float st[8];
    const ulong base = (ulong)(h * a.head_dim + p) * a.state_dim + lane * per;
    for (uint i = 0; i < per; i++) st[i] = state[base + i];
    const float A = -exp(a_log[h]);
    const float D = Dp[h];
    const float db = dt_bias[h];
    for (uint t = 0; t < a.n_tokens; t++) {
        float dt = nh_softplus(dts[(ulong)t * a.dt_stride + a.dt_off + h] + db);
        float dA = exp(A * dt);
        device const float* row = xbc + (ulong)t * C;
        float x = row[h * a.head_dim + p];
        device const float* B = row + I + g * a.state_dim + lane * per;
        device const float* Cv = row + I + gn + g * a.state_dim + lane * per;
        float acc = 0.0f;
        for (uint i = 0; i < per; i++) {
            st[i] = dA * st[i] + x * dt * B[i];
            acc += st[i] * Cv[i];
        }
        acc = simd_sum(acc);
        if (lane == 0) y[(ulong)t * I + h * a.head_dim + p] = acc + x * D;
    }
    for (uint i = 0; i < per; i++) state[base + i] = st[i];
}

// One threadgroup per (group g, token t).
kernel void nh_gated_norm(
    device const float*  y      [[buffer(0)]],
    device const float*  z      [[buffer(1)]],
    device const ushort* w      [[buffer(2)]],
    device float*        out    [[buffer(3)]],
    constant uint&       dim    [[buffer(4)]],
    constant uint&       group  [[buffer(5)]],
    constant uint&       z_stride [[buffer(6)]],
    constant float&      eps    [[buffer(7)]],
    uint2 gid  [[threadgroup_position_in_grid]],
    uint2 lid2 [[thread_position_in_threadgroup]],
    uint2 tgs2 [[threads_per_threadgroup]])
{
    const uint lid = lid2.x, tgs = tgs2.x;
    threadgroup float sh[32];
    const uint g = gid.x, t = gid.y;
    const ulong base = (ulong)t * dim + g * group;
    const ulong zb = (ulong)t * z_stride + g * group;
    float acc = 0.0f;
    for (uint i = lid; i < group; i += tgs) {
        float v = y[base + i] * nh_silu(z[zb + i]);
        acc += v * v;
    }
    float s = nh_tg_sum(acc, sh, lid, tgs);
    float inv = 1.0f / sqrt(s / float(group) + eps);
    for (uint i = lid; i < group; i += tgs) {
        float v = y[base + i] * nh_silu(z[zb + i]);
        out[base + i] = v * inv * nh_bf16(w[g * group + i]);
    }
}

kernel void nh_relu2(
    device float*  v [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    if (i < n) { float x = max(v[i], 0.0f); v[i] = x * x; }
}

kernel void nh_add(
    device float*       dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant uint&      n   [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < n) dst[i] += src[i];
}

kernel void nh_copy(
    device float*       dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant uint&      n   [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < n) dst[i] = src[i];
}

kernel void nh_gather_rows(
    device const float* src   [[buffer(0)]],
    device const int*   idx   [[buffer(1)]],
    device float*       dst   [[buffer(2)]],
    constant uint&      width [[buffer(3)]],
    constant uint&      total [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= total) return;
    uint r = i / width;
    dst[i] = src[(ulong)idx[r] * width + (i - r * width)];
}

// Causal attention, head_dim 128, the query heads of a KV head together
// (Nemotron-H: 16 per KV head). Rows are (token, query head) pairs; a
// tile of 8 rows is 8 query heads of one token (heads_per_kv is a
// multiple of 8), so its rows share the causal mask and every K / V
// fragment. Two kernels: nh_attn_tg (prefill) stages each K / V block in
// threadgroup memory for 8 simdgroups; nh_attn_rows (decode) reads K / V
// from the device, the simdgroups apart (no threadgroup barrier). The O
// accumulators stay in registers, Q is read from the cache. Grid: (row
// tiles, KV heads, splits); split z attends keys [z · split_len,
// +split_len). One split writes `out`; several write unnormalized O, M
// and S to `part` for nh_attn_reduce. Scores are in log2 units (scale ·
// log2 e).
constant uint NA_D = 128;
constant uint NA_C = 32;   // keys per block: 4 tiles of 8

struct NhAttnArgs {
    uint n_tokens;
    uint num_heads;
    uint hpk;
    uint kv_dim;
    uint start_pos;
    uint split_len;
    uint splits;
    float log2_scale;
    uint kv_fmt;         // Turbo records: 2 = 4-bit, 3 = 3-bit
    uint kv_row_bytes;   // bytes a token's row of Turbo records takes
    uint kv_head_bytes;  // bytes one head's record takes
};

// O = diag(v) · O, v one value per row (lanes 4r .. 4r+3 hold row r's).
inline void nh_scale_rows(thread simdgroup_float8x8* mo, float v, threadgroup float* dg, uint lane) {
    dg[lane] = 0.0f;
    dg[lane + 32] = 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane % 4 == 0) dg[(lane / 4) * 9] = v;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 md;
    simdgroup_load(md, dg, 8);
    for (uint k = 0; k < NA_D / 8; k++) {
        simdgroup_float8x8 t;
        simdgroup_multiply(t, md, mo[k]);
        mo[k] = t;
    }
}

// K / V sources: f32 rows, f16 rows (widened to f32 as they load:
// exact, the f16 cache's values as its f32 dequantized copy holds them),
// or TurboQuant records (attn::kv_quant: `[f32 scale][codes]` a head, in
// the rotated space; the caller rotates Q and unrotates the output with
// nh_rot_rows, so the kernels use scale · level(code) as stored).
struct NhTurbo {
    device const uchar* p;
    uint row_bytes;
    uint head_bytes;
    uint fmt;
    threadgroup const float* lut;  // level of each code (nh_fill_lut)
};

constant float NH_LEVELS3[4] = {0.2450942f, 0.7560053f, 1.3439093f, 2.1519457f};
constant float NH_LEVELS4[8] = {0.1283950f, 0.3880483f, 0.6567591f, 0.9423405f,
                                1.2562312f, 1.6180464f, 2.0690172f, 2.7325896f};

inline device const float* nh_src(device const float* p, constant NhAttnArgs&, threadgroup const float*) { return p; }
inline device const half* nh_src(device const half* p, constant NhAttnArgs&, threadgroup const float*) { return p; }
inline NhTurbo nh_src(device const uchar* p, constant NhAttnArgs& a, threadgroup const float* lut) {
    return NhTurbo{p, a.kv_row_bytes, a.kv_head_bytes, a.kv_fmt, lut};
}

// A Turbo kernel's level table, in threadgroup memory: lanes reading
// different entries of a `constant` table are served one address at a
// time (4-bit decode ran at 2.4x f32 from it, 3-bit at 1.3x).
inline void nh_fill_lut(device const float*, threadgroup float*, constant NhAttnArgs&, uint) {}
inline void nh_fill_lut(device const half*, threadgroup float*, constant NhAttnArgs&, uint) {}
inline void nh_fill_lut(device const uchar*, threadgroup float* lut, constant NhAttnArgs& a, uint lid) {
    const uint n = a.kv_fmt == 2u ? 8u : 4u;
    constant float* lv = a.kv_fmt == 2u ? NH_LEVELS4 : NH_LEVELS3;
    if (lid < 2u * n) lut[lid] = lid < n ? -lv[n - 1u - lid] : lv[lid - n];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// KV head `kvh` of a source.
inline device const float* nh_head(device const float* p, uint kvh) { return p + kvh * NA_D; }
inline device const half* nh_head(device const half* p, uint kvh) { return p + kvh * NA_D; }
inline NhTurbo nh_head(NhTurbo t, uint kvh) {
    t.p += kvh * t.head_bytes;
    return t;
}

// Dims j0 .. j0 + 8 of key `key`'s record (j0 a multiple of 8): one
// scale and one code read for the eight.
inline void nh_turbo8(NhTurbo t, uint key, uint j0, threadgroup float* o) {
    device const uchar* rec = t.p + (ulong)key * t.row_bytes;
    const float scale = *((device const float*)rec);
    device const uchar* cb = rec + 4;
    if (t.fmt == 2u) {
        const uint w = *((device const uint*)(cb + j0 / 2u));
        for (uint e = 0; e < 8; e++) o[e] = scale * t.lut[(w >> (4u * e)) & 0xfu];
    } else {
        device const uchar* b = cb + 3u * (j0 / 8u);
        const uint w = uint(b[0]) | (uint(b[1]) << 8) | (uint(b[2]) << 16);
        for (uint e = 0; e < 8; e++) o[e] = scale * t.lut[(w >> (3u * e)) & 7u];
    }
}

// A block's four 8-key tiles (keys base[i] .. base[i] + 8) by dims
// j0 .. j0 + 8: nh_kv_block readies them, nh_kv_tile loads tile i as
// a fragment, keys along columns when `tr` (K: element (r, c) is key
// base[i] + c, dim j0 + r), along rows otherwise (V). Rows load from the
// device; Turbo records are decoded once into `tile` (256 floats of the
// simdgroup's threadgroup memory, key-major), a key a lane.
inline void nh_kv_block(device const float*, thread const uint*, uint, threadgroup float*, uint) {}
inline void nh_kv_block(device const half*, thread const uint*, uint, threadgroup float*, uint) {}
inline void nh_kv_block(NhTurbo t, thread const uint* base, uint j0, threadgroup float* tile, uint lane) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    nh_turbo8(t, base[lane / 8] + lane % 8, j0, tile + lane * 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

inline void nh_kv_tile(thread simdgroup_float8x8& m, device const float* p, uint key0, uint j0, uint ld, bool tr,
                       threadgroup float*, uint) {
    simdgroup_load(m, p + (ulong)key0 * ld + j0, ld, ulong2(0, 0), tr);
}
inline void nh_kv_tile(thread simdgroup_float8x8& m, device const half* p, uint key0, uint j0, uint ld, bool tr,
                       threadgroup float*, uint) {
    simdgroup_half8x8 h;
    simdgroup_load(h, p + (ulong)key0 * ld + j0, ld, ulong2(0, 0), tr);
    // A lane holds two values of the fragment, at the same places in
    // either type (MLX's frag_type cast).
    reinterpret_cast<thread float2&>(m.thread_elements()) = float2(reinterpret_cast<thread half2&>(h.thread_elements()));
}
inline void nh_kv_tile(thread simdgroup_float8x8& m, NhTurbo, uint, uint, uint, bool tr,
                       threadgroup float* tile, uint i) {
    simdgroup_load(m, tile + 64 * i, 8, ulong2(0, 0), tr);
}

// Dims j .. j + 4 of key `key` (j a multiple of 4), for staging.
inline float4 nh_row4(device const float* p, uint key, uint j, uint ld) {
    return *((device const float4*)(p + (ulong)key * ld + j));
}
inline float4 nh_row4(device const half* p, uint key, uint j, uint ld) {
    return float4(*((device const half4*)(p + (ulong)key * ld + j)));
}
inline float4 nh_row4(NhTurbo t, uint key, uint j, uint) {
    device const uchar* rec = t.p + (ulong)key * t.row_bytes;
    const float scale = *((device const float*)rec);
    device const uchar* cb = rec + 4;
    uint w, bits, mask;
    if (t.fmt == 2u) {
        w = *((device const ushort*)(cb + j / 2u));
        bits = 4u;
        mask = 0xfu;
    } else {
        const uint bit = 3u * j;  // a multiple of 4: 12 bits from a 0 or 4 bit offset
        device const uchar* b = cb + bit / 8u;
        w = (uint(b[0]) | (uint(b[1]) << 8)) >> (bit % 8u);
        bits = 3u;
        mask = 7u;
    }
    return scale * float4(t.lut[w & mask], t.lut[(w >> bits) & mask], t.lut[(w >> (2u * bits)) & mask],
                          t.lut[(w >> (3u * bits)) & mask]);
}

// RT tiles a simdgroup share its K / V loads; RT = 2 spills registers
// (twice slower on an M3 Pro), so only RT = 1 is built. Src: the K / V
// source (nh_src).
template <uint RT, typename Src>
inline void nh_attn_impl(
    device const float* Q, Src K, Src V,
    device float* out, device float* part, constant NhAttnArgs& a,
    threadgroup float* ss, threadgroup float* dg, threadgroup float* tile,
    uint3 tg, uint sg, uint nsg, uint lane)
{
    const uint kvh = tg.y, z = tg.z;
    const uint nrows = a.n_tokens * a.hpk;
    const uint g0 = (tg.x * nsg + sg) * 8 * RT;   // first row of this KV head's
    if (g0 >= nrows) return;
    const uint lo = z * a.split_len;
    bool tv[RT];
    ulong row0[RT];
    uint end[RT];
    uint hi = lo;
    for (uint rt = 0; rt < RT; rt++) {
        const uint g = g0 + 8 * rt;
        tv[rt] = g < nrows;
        const uint t = tv[rt] ? g / a.hpk : 0;
        row0[rt] = (ulong)t * a.num_heads + kvh * a.hpk + g % a.hpk;
        end[rt] = tv[rt] ? min(lo + a.split_len, a.start_pos + t + 1) : lo;
        hi = max(hi, end[rt]);
    }
    const Src Kh = nh_head(K, kvh);
    const Src Vh = nh_head(V, kvh);

    simdgroup_float8x8 mo[RT][NA_D / 8];
    float M[RT], S[RT];
    for (uint rt = 0; rt < RT; rt++) {
        for (uint k = 0; k < NA_D / 8; k++) mo[rt][k] = simdgroup_float8x8(0.0f);
        M[rt] = -INFINITY;
        S[rt] = 0.0f;
    }
    // Lane: row r, columns c8 .. c8 + 8 of a block (key tile lane % 4).
    const uint r = lane / 4, ti = lane % 4, c8 = ti * 8;
    for (uint c0 = lo; c0 < hi; c0 += NA_C) {
        // Key tile i holds keys [c0 + 8i, +8). The tile across `hi` reads
        // rows [hi - 8, hi) instead (never past the filled rows) and
        // drops the keys before c0 + 8i.
        const uint ntile = min((hi - c0 + 7) / 8, 4u);
        uint base[4];
        for (uint i = 0; i < 4; i++) {
            uint b = c0 + 8 * i;
            if (b + 8 > hi) b = hi >= 8 ? hi - 8 : 0;
            base[i] = b;
        }
        simdgroup_float8x8 acc[RT][4];
        for (uint rt = 0; rt < RT; rt++)
            for (uint i = 0; i < 4; i++) acc[rt][i] = simdgroup_float8x8(0.0f);
        for (uint k = 0; k < NA_D / 8; k++) {
            simdgroup_float8x8 mq[RT];
            for (uint rt = 0; rt < RT; rt++)
                if (tv[rt]) simdgroup_load(mq[rt], Q + row0[rt] * NA_D + k * 8, NA_D);
            nh_kv_block(Kh, base, k * 8, tile, lane);
            for (uint i = 0; i < 4; i++) {
                if (i >= ntile) break;
                simdgroup_float8x8 mk;
                nh_kv_tile(mk, Kh, base[i], k * 8, a.kv_dim, true, tile, i);
                for (uint rt = 0; rt < RT; rt++)
                    if (tv[rt]) simdgroup_multiply_accumulate(acc[rt][i], mq[rt], mk, acc[rt][i]);
            }
        }
        for (uint rt = 0; rt < RT; rt++)
            for (uint i = 0; i < 4; i++)
                if (i < ntile) simdgroup_store(acc[rt][i], ss + rt * 8 * NA_C + 8 * i, NA_C);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rt = 0; rt < RT; rt++) {
            if (!tv[rt]) continue;
            threadgroup float* sr = ss + rt * 8 * NA_C + r * NA_C + c8;
            float s[8];
            float bm = -INFINITY;
            for (uint j = 0; j < 8; j++) {
                const uint key = base[ti] + j;
                const bool ok = ti < ntile && key >= c0 + c8 && key < end[rt];
                s[j] = ok ? sr[j] * a.log2_scale : -INFINITY;
                bm = max(bm, s[j]);
            }
            bm = max(bm, simd_shuffle_xor(bm, 1));
            bm = max(bm, simd_shuffle_xor(bm, 2));
            const float mn = max(M[rt], bm);
            const float corr = (M[rt] == -INFINITY) ? 0.0f : fast::exp2(M[rt] - mn);
            float ls = 0.0f;
            for (uint j = 0; j < 8; j++) {
                const float p = (s[j] == -INFINITY) ? 0.0f : fast::exp2(s[j] - mn);
                sr[j] = p;
                ls += p;
            }
            ls += simd_shuffle_xor(ls, 1);
            ls += simd_shuffle_xor(ls, 2);
            S[rt] = S[rt] * corr + ls;
            const bool rescale = simd_any(M[rt] != -INFINITY && corr != 1.0f);
            M[rt] = mn;
            if (rescale) nh_scale_rows(mo[rt], corr, dg, lane);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Dims outer, tiles inner: each O fragment still sums the tiles
        // in order, and a Turbo block is decoded once per dims.
        simdgroup_float8x8 mp[RT][4];
        for (uint i = 0; i < 4; i++)
            for (uint rt = 0; rt < RT; rt++)
                if (i < ntile && tv[rt]) simdgroup_load(mp[rt][i], ss + rt * 8 * NA_C + 8 * i, NA_C);
        for (uint k = 0; k < NA_D / 8; k++) {
            nh_kv_block(Vh, base, k * 8, tile, lane);
            for (uint i = 0; i < 4; i++) {
                if (i >= ntile) break;
                simdgroup_float8x8 mv;
                nh_kv_tile(mv, Vh, base[i], k * 8, a.kv_dim, false, tile, i);
                for (uint rt = 0; rt < RT; rt++)
                    if (tv[rt]) simdgroup_multiply_accumulate(mo[rt][k], mp[rt][i], mv, mo[rt][k]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong rows = (ulong)a.n_tokens * a.num_heads;
    for (uint rt = 0; rt < RT; rt++) {
        if (!tv[rt]) continue;
        if (a.splits == 1) {
            nh_scale_rows(mo[rt], S[rt] > 0.0f ? 1.0f / S[rt] : 0.0f, dg, lane);
            for (uint k = 0; k < NA_D / 8; k++) simdgroup_store(mo[rt][k], out + row0[rt] * NA_D + k * 8, NA_D);
            continue;
        }
        device float* po = part + ((ulong)z * rows + row0[rt]) * NA_D;
        for (uint k = 0; k < NA_D / 8; k++) simdgroup_store(mo[rt][k], po + k * 8, NA_D);
        if (lane % 4 == 0) {
            device float* pms = part + (ulong)a.splits * rows * NA_D + ((ulong)z * rows + row0[rt] + r) * 2;
            pms[0] = M[rt];
            pms[1] = S[rt];
        }
    }
}

// TILE: floats of Turbo decode tile a simdgroup (1 when unused).
#define NH_ATTN_ENTRY(NAME, RT, T, TILE)                                      \
kernel void NAME(                                                             \
    device const float* Q    [[buffer(0)]],                                   \
    device const T*     K    [[buffer(1)]],                                   \
    device const T*     V    [[buffer(2)]],                                   \
    device float*       out  [[buffer(3)]],                                   \
    device float*       part [[buffer(4)]],                                   \
    constant NhAttnArgs& a   [[buffer(5)]],                                   \
    uint3 tg   [[threadgroup_position_in_grid]],                              \
    uint  sg   [[simdgroup_index_in_threadgroup]],                            \
    uint  nsg  [[simdgroups_per_threadgroup]],                                \
    uint  lane [[thread_index_in_simdgroup]])                                 \
{                                                                             \
    threadgroup float ss_all[8 * RT * 8 * NA_C];                              \
    threadgroup float dg_all[8 * 64];                                         \
    threadgroup float tl_all[8 * TILE];                                       \
    threadgroup float lut[16];                                                \
    nh_fill_lut(K, lut, a, sg * 32 + lane);                                   \
    nh_attn_impl<RT>(Q, nh_src(K, a, lut), nh_src(V, a, lut), out, part, a,   \
                     ss_all + sg * RT * 8 * NA_C,                             \
                     dg_all + sg * 64, tl_all + sg * TILE, tg, sg, nsg, lane);\
}

NH_ATTN_ENTRY(nh_attn_rows, 1, float, 1)
NH_ATTN_ENTRY(nh_attn_rows_h, 1, half, 1)
NH_ATTN_ENTRY(nh_attn_rows_t, 1, uchar, 4 * 8 * 8)

// Each K / V block staged once per threadgroup: the threads load it into
// threadgroup memory together (rows past the threadgroup's last key
// zeroed), then each simdgroup runs its 8 rows on it. Every simdgroup
// walks the threadgroup's keys (its own past its token's end masked),
// so a threadgroup barrier per stage. 16 keys a block keep the
// threadgroup at 22 KB (more memory a threadgroup, fewer resident:
// 8 simdgroups beat 4 and 16).
constant uint NS_C = 16;   // keys per staged block: 2 tiles of 8

template <typename Src>
inline void nh_attn_tg_impl(
    device const float* Q, Src K, Src V,
    device float* out, device float* part, constant NhAttnArgs& a,
    threadgroup float4* ks4, threadgroup float4* vs4,
    threadgroup float* ss_all, threadgroup float* dg_all,
    uint3 tg, uint sg, uint nsg, uint lane, uint lid)
{
    threadgroup const float* ks = (threadgroup const float*)ks4;
    threadgroup const float* vs = (threadgroup const float*)vs4;
    threadgroup float* ss = ss_all + sg * 8 * NS_C;
    threadgroup float* dg = dg_all + sg * 64;
    const uint kvh = tg.y, z = tg.z;
    const uint nrows = a.n_tokens * a.hpk;
    const uint tg0 = tg.x * nsg * 8;
    const uint g0 = tg0 + sg * 8;
    const bool on = g0 < nrows;
    const uint t = on ? g0 / a.hpk : 0;
    const ulong row0 = (ulong)t * a.num_heads + kvh * a.hpk + g0 % a.hpk;
    const uint lo = z * a.split_len;
    const uint end = on ? min(lo + a.split_len, a.start_pos + t + 1) : lo;
    // The threadgroup's last token bounds its keys.
    const uint t_last = (min(tg0 + nsg * 8, nrows) - 1) / a.hpk;
    const uint hi = min(lo + a.split_len, a.start_pos + t_last + 1);
    const Src Kh = nh_head(K, kvh);
    const Src Vh = nh_head(V, kvh);
    const uint nthr = nsg * 32;

    simdgroup_float8x8 mo[NA_D / 8];
    for (uint k = 0; k < NA_D / 8; k++) mo[k] = simdgroup_float8x8(0.0f);
    float M = -INFINITY, S = 0.0f;
    // Lane: row r, columns c4 .. c4 + 4 of a block.
    const uint r = lane / 4, c4 = (lane % 4) * 4;
    for (uint c0 = lo; c0 < hi; c0 += NS_C) {
        for (uint e = lid; e < NS_C * NA_D / 4; e += nthr) {
            const uint row = e / (NA_D / 4), col = e % (NA_D / 4);
            float4 kv = float4(0.0f), vv = float4(0.0f);
            if (c0 + row < hi) {
                kv = nh_row4(Kh, c0 + row, 4 * col, a.kv_dim);
                vv = nh_row4(Vh, c0 + row, 4 * col, a.kv_dim);
            }
            ks4[e] = kv;
            vs4[e] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (on && c0 < end) {
            simdgroup_float8x8 acc[2] = {simdgroup_float8x8(0.0f), simdgroup_float8x8(0.0f)};
            for (uint k = 0; k < NA_D / 8; k++) {
                simdgroup_float8x8 mq;
                simdgroup_load(mq, Q + row0 * NA_D + k * 8, NA_D);
                for (uint i = 0; i < 2; i++) {
                    simdgroup_float8x8 mk;
                    simdgroup_load(mk, ks + 8 * i * NA_D + k * 8, NA_D, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[i], mq, mk, acc[i]);
                }
            }
            for (uint i = 0; i < 2; i++) simdgroup_store(acc[i], ss + 8 * i, NS_C);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float* sr = ss + r * NS_C + c4;
            float s[4];
            float bm = -INFINITY;
            for (uint j = 0; j < 4; j++) {
                s[j] = (c0 + c4 + j < end) ? sr[j] * a.log2_scale : -INFINITY;
                bm = max(bm, s[j]);
            }
            bm = max(bm, simd_shuffle_xor(bm, 1));
            bm = max(bm, simd_shuffle_xor(bm, 2));
            const float mn = max(M, bm);
            const float corr = (M == -INFINITY) ? 0.0f : fast::exp2(M - mn);
            float ls = 0.0f;
            for (uint j = 0; j < 4; j++) {
                const float p = (s[j] == -INFINITY) ? 0.0f : fast::exp2(s[j] - mn);
                sr[j] = p;
                ls += p;
            }
            ls += simd_shuffle_xor(ls, 1);
            ls += simd_shuffle_xor(ls, 2);
            S = S * corr + ls;
            const bool rescale = simd_any(M != -INFINITY && corr != 1.0f);
            M = mn;
            if (rescale) nh_scale_rows(mo, corr, dg, lane);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < 2; i++) {
                simdgroup_float8x8 mp;
                simdgroup_load(mp, ss + 8 * i, NS_C);
                for (uint k = 0; k < NA_D / 8; k++) {
                    simdgroup_float8x8 mv;
                    simdgroup_load(mv, vs + 8 * i * NA_D + k * 8, NA_D);
                    simdgroup_multiply_accumulate(mo[k], mp, mv, mo[k]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!on) return;

    if (a.splits == 1) {
        nh_scale_rows(mo, S > 0.0f ? 1.0f / S : 0.0f, dg, lane);
        for (uint k = 0; k < NA_D / 8; k++) simdgroup_store(mo[k], out + row0 * NA_D + k * 8, NA_D);
        return;
    }
    const ulong rows = (ulong)a.n_tokens * a.num_heads;
    device float* po = part + ((ulong)z * rows + row0) * NA_D;
    for (uint k = 0; k < NA_D / 8; k++) simdgroup_store(mo[k], po + k * 8, NA_D);
    if (lane % 4 == 0) {
        device float* pms = part + (ulong)a.splits * rows * NA_D + ((ulong)z * rows + row0 + r) * 2;
        pms[0] = M;
        pms[1] = S;
    }
}

#define NH_ATTN_TG_ENTRY(NAME, T)                                             \
kernel void NAME(                                                             \
    device const float* Q    [[buffer(0)]],                                   \
    device const T*     K    [[buffer(1)]],                                   \
    device const T*     V    [[buffer(2)]],                                   \
    device float*       out  [[buffer(3)]],                                   \
    device float*       part [[buffer(4)]],                                   \
    constant NhAttnArgs& a   [[buffer(5)]],                                   \
    uint3 tg   [[threadgroup_position_in_grid]],                              \
    uint  sg   [[simdgroup_index_in_threadgroup]],                            \
    uint  nsg  [[simdgroups_per_threadgroup]],                                \
    uint  lane [[thread_index_in_simdgroup]],                                 \
    uint  lid  [[thread_index_in_threadgroup]])                               \
{                                                                             \
    threadgroup float4 ks4[NS_C * NA_D / 4];                                  \
    threadgroup float4 vs4[NS_C * NA_D / 4];                                  \
    threadgroup float ss_all[8 * 8 * NS_C];                                   \
    threadgroup float dg_all[8 * 64];                                         \
    threadgroup float lut[16];                                                \
    nh_fill_lut(K, lut, a, lid);                                              \
    nh_attn_tg_impl(Q, nh_src(K, a, lut), nh_src(V, a, lut), out, part, a,    \
                    ks4, vs4,                                                 \
                    ss_all, dg_all,                                           \
                       tg, sg, nsg, lane, lid);                               \
}

NH_ATTN_TG_ENTRY(nh_attn_tg, float)
NH_ATTN_TG_ENTRY(nh_attn_tg_h, half)
NH_ATTN_TG_ENTRY(nh_attn_tg_t, uchar)

// Rows of 128 into the Turbo cache's rotated space, y = H·D·x / √d
// (`inverse` 0: the queries), or back, x = D·H·y / √d (1: the output).
// H, D and the butterflies as kv_quant_rows / kv_dequant_rows. One
// threadgroup a row, a thread a value.
static inline float nh_kv_sign(uint i) {
    uint h = i * 0x9E3779B1u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (h & 1u) == 0u ? 1.0f : -1.0f;
}

kernel void nh_rot_rows(
    device float*  x       [[buffer(0)]],
    constant uint& inverse [[buffer(1)]],
    uint row [[threadgroup_position_in_grid]],
    uint j   [[thread_position_in_threadgroup]])
{
    threadgroup float y[NA_D];
    device float* r = x + (ulong)row * NA_D;
    y[j] = inverse != 0u ? r[j] : r[j] * nh_kv_sign(j);
    for (uint h = 1; h < NA_D; h <<= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((j & h) == 0u) {
            const float p = y[j], q = y[j + h];
            y[j] = p + q;
            y[j + h] = p - q;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sqrt_d = 1.0f / sqrt(float(NA_D));
    r[j] = inverse != 0u ? y[j] * (inv_sqrt_d * nh_kv_sign(j)) : y[j] * inv_sqrt_d;
}

// The splits of nh_attn merged: one threadgroup per row, a thread per
// value; splits in order.
kernel void nh_attn_reduce(
    device const float* part [[buffer(0)]],
    device float*       out  [[buffer(1)]],
    constant NhAttnArgs& a   [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint d   [[thread_position_in_threadgroup]])
{
    const ulong rows = (ulong)a.n_tokens * a.num_heads;
    device const float* ms = part + (ulong)a.splits * rows * NA_D;
    float m = -INFINITY;
    for (uint z = 0; z < a.splits; z++) m = max(m, ms[((ulong)z * rows + row) * 2]);
    float s = 0.0f, o = 0.0f;
    for (uint z = 0; z < a.splits; z++) {
        const float mz = ms[((ulong)z * rows + row) * 2];
        if (mz == -INFINITY) continue;
        const float w = fast::exp2(mz - m);
        s += ms[((ulong)z * rows + row) * 2 + 1] * w;
        o += part[((ulong)z * rows + row) * NA_D + d] * w;
    }
    out[(ulong)row * NA_D + d] = s > 0.0f ? o / s : 0.0f;
}

// One thread per column; rows in order (a token may be in several).
kernel void nh_scatter_add(
    device const float* src   [[buffer(0)]],
    device const int*   idx   [[buffer(1)]],
    device const float* wts   [[buffer(2)]],
    device float*       dst   [[buffer(3)]],
    constant uint&      width [[buffer(4)]],
    constant uint&      rows  [[buffer(5)]],
    uint j [[thread_position_in_grid]])
{
    if (j >= width) return;
    for (uint r = 0; r < rows; r++) {
        ulong o = (ulong)idx[r] * width + j;
        dst[o] = dst[o] + wts[r] * src[(ulong)r * width + j];
    }
}
"#;

/// Arguments of `nh_ssm` (the kernel's `NhSsmArgs`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct SsmArgs {
    heads: u32,
    head_dim: u32,
    groups: u32,
    state_dim: u32,
    n_tokens: u32,
    dt_off: u32,
    dt_stride: u32,
}

/// Arguments of `nh_attn` / `nh_attn_reduce` (the kernels' `NhAttnArgs`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct AttnArgs {
    n_tokens: u32,
    num_heads: u32,
    hpk: u32,
    kv_dim: u32,
    start_pos: u32,
    split_len: u32,
    splits: u32,
    log2_scale: f32,
    kv_fmt: u32,
    kv_row_bytes: u32,
    kv_head_bytes: u32,
}

/// `head_dim` of `nh_attn`.
pub const ATTN_HEAD_DIM: u32 = 128;

/// Floats of the split scratch ([`FamOp::Attn`]'s `part`): O, M and S
/// of each split's rows.
pub const ATTN_PART_FLOATS: usize = 1 << 20;

/// How a pass runs: the kernel (`staged`: `nh_attn_tg`, else
/// `nh_attn_rows`), simdgroups per threadgroup, threadgroups per KV
/// head, the KV splits and keys per split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttnPlan {
    pub staged: bool,
    pub nsg: u32,
    pub tiles: u32,
    pub splits: u32,
    pub split_len: u32,
}

/// A simdgroup per 8 rows, up to 8 a threadgroup. Split the keys only
/// while the grid is small (decode and short passes): about 512
/// threadgroups, at least 256 keys a split, within `part_floats` of
/// scratch.
pub fn attn_plan(n_tokens: u32, num_heads: u32, hpk: u32, kv_end: u32, part_floats: usize) -> AttnPlan {
    let rows_kv = n_tokens * hpk;
    let nsg = rows_kv.div_ceil(8).clamp(1, 8);
    let tiles = rows_kv.div_ceil(nsg * 8);
    let base = tiles * (num_heads / hpk);
    let rows = (n_tokens * num_heads) as usize;
    let fit = (part_floats / (rows * (ATTN_HEAD_DIM as usize + 2))) as u32;
    let mut splits = if base >= 256 { 1 } else { 512u32.div_ceil(base).min(kv_end.div_ceil(256)).min(fit).max(1) };
    let split_len = kv_end.div_ceil(splits).next_multiple_of(32);
    splits = kv_end.div_ceil(split_len);
    AttnPlan { staged: n_tokens > ATTN_ROWS_MAX_TOKENS, nsg, tiles, splits, split_len }
}

/// Passes of more than this many tokens run `nh_attn_tg`, shorter ones
/// (decode) `nh_attn_rows`.
pub const ATTN_ROWS_MAX_TOKENS: u32 = 4;

/// The family's Metal pipelines and their encoders (the one place
/// that binds each kernel's arguments).
pub struct NhKernels {
    conv: ComputePipelineState,
    ssm: ComputePipelineState,
    gated_norm: ComputePipelineState,
    relu2: ComputePipelineState,
    add: ComputePipelineState,
    copy: ComputePipelineState,
    gather_rows: ComputePipelineState,
    scatter_add: ComputePipelineState,
    attn_rows: ComputePipelineState,
    attn_tg: ComputePipelineState,
    attn_rows_h: ComputePipelineState,
    attn_tg_h: ComputePipelineState,
    attn_rows_t: ComputePipelineState,
    attn_tg_t: ComputePipelineState,
    rot_rows: ComputePipelineState,
    attn_reduce: ComputePipelineState,
    /// Outside buffers [`ExpertSrc::Ext`] indexes (hot-tier chunks: a
    /// handful, fixed for the tier's life).
    ext: RefCell<Vec<metal::Buffer>>,
}

fn grid1(n: u32, tg: u32) -> (MTLSize, MTLSize) {
    (MTLSize::new(n.div_ceil(tg) as NSUInteger, 1, 1), MTLSize::new(tg as NSUInteger, 1, 1))
}

fn set_u32(enc: &metal::ComputeCommandEncoderRef, i: u64, v: u32) {
    enc.set_bytes(i, 4, (&v as *const u32).cast());
}

fn set_f32(enc: &metal::ComputeCommandEncoderRef, i: u64, v: f32) {
    enc.set_bytes(i, 4, (&v as *const f32).cast());
}

impl NhKernels {
    pub fn new(device: &Device) -> Result<Self, String> {
        let lib = device
            .new_library_with_source(NH_SHADERS, &CompileOptions::new())
            .map_err(|e| format!("nemotron_h shaders: {e}"))?;
        let p = |name: &str| -> Result<ComputePipelineState, String> {
            let f = lib.get_function(name, None).map_err(|e| format!("{name}: {e}"))?;
            device.new_compute_pipeline_state_with_function(&f).map_err(|e| format!("{name}: {e}"))
        };
        Ok(Self {
            conv: p("nh_conv")?,
            ssm: p("nh_ssm")?,
            gated_norm: p("nh_gated_norm")?,
            relu2: p("nh_relu2")?,
            add: p("nh_add")?,
            copy: p("nh_copy")?,
            gather_rows: p("nh_gather_rows")?,
            scatter_add: p("nh_scatter_add")?,
            attn_rows: p("nh_attn_rows")?,
            attn_tg: p("nh_attn_tg")?,
            attn_rows_h: p("nh_attn_rows_h")?,
            attn_tg_h: p("nh_attn_tg_h")?,
            attn_rows_t: p("nh_attn_rows_t")?,
            attn_tg_t: p("nh_attn_tg_t")?,
            rot_rows: p("nh_rot_rows")?,
            attn_reduce: p("nh_attn_reduce")?,
            ext: RefCell::new(Vec::new()),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_conv(
        &self,
        cmd: &CommandBufferRef,
        src: &BufferRef,
        src_off: u32,
        src_stride: u32,
        state: &BufferRef,
        wbuf: &BufferRef,
        w_off: u64,
        b_off: u64,
        out: &BufferRef,
        channels: u32,
        n: u32,
    ) {
        if n == 0 {
            return;
        }
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.conv);
        enc.set_buffer(0, Some(src), 0);
        enc.set_buffer(1, Some(state), 0);
        enc.set_buffer(2, Some(wbuf), w_off as NSUInteger);
        enc.set_buffer(3, Some(wbuf), b_off as NSUInteger);
        enc.set_buffer(4, Some(out), 0);
        set_u32(enc, 5, src_off);
        set_u32(enc, 6, src_stride);
        set_u32(enc, 7, channels);
        set_u32(enc, 8, n);
        let (g, t) = grid1(channels, 64);
        enc.dispatch_thread_groups(g, t);
        enc.end_encoding();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_ssm(
        &self,
        cmd: &CommandBufferRef,
        xbc: &BufferRef,
        dts: &BufferRef,
        state: &BufferRef,
        wbuf: &BufferRef,
        offs: [u64; 3],
        y: &BufferRef,
        args: [u32; 7],
    ) {
        let [heads, head_dim, groups, state_dim, n_tokens, dt_off, dt_stride] = args;
        if n_tokens == 0 {
            return;
        }
        assert!(state_dim % 32 == 0 && state_dim <= 256, "nh_ssm: state {state_dim}");
        let a = SsmArgs { heads, head_dim, groups, state_dim, n_tokens, dt_off, dt_stride };
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.ssm);
        enc.set_buffer(0, Some(xbc), 0);
        enc.set_buffer(1, Some(dts), 0);
        enc.set_buffer(2, Some(state), 0);
        enc.set_buffer(3, Some(wbuf), offs[0] as NSUInteger);
        enc.set_buffer(4, Some(wbuf), offs[1] as NSUInteger);
        enc.set_buffer(5, Some(wbuf), offs[2] as NSUInteger);
        enc.set_buffer(6, Some(y), 0);
        enc.set_bytes(7, std::mem::size_of::<SsmArgs>() as u64, (&a as *const SsmArgs).cast());
        enc.dispatch_thread_groups(
            MTLSize::new(head_dim as NSUInteger, heads as NSUInteger, 1),
            MTLSize::new(32, 1, 1),
        );
        enc.end_encoding();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_gated_norm(
        &self,
        cmd: &CommandBufferRef,
        y: &BufferRef,
        z: &BufferRef,
        z_stride: u32,
        wbuf: &BufferRef,
        w_off: u64,
        out: &BufferRef,
        dim: u32,
        group: u32,
        n: u32,
        eps: f32,
    ) {
        if n == 0 {
            return;
        }
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.gated_norm);
        enc.set_buffer(0, Some(y), 0);
        enc.set_buffer(1, Some(z), 0);
        enc.set_buffer(2, Some(wbuf), w_off as NSUInteger);
        enc.set_buffer(3, Some(out), 0);
        set_u32(enc, 4, dim);
        set_u32(enc, 5, group);
        set_u32(enc, 6, z_stride);
        set_f32(enc, 7, eps);
        enc.dispatch_thread_groups(
            MTLSize::new((dim / group) as NSUInteger, n as NSUInteger, 1),
            MTLSize::new(256, 1, 1),
        );
        enc.end_encoding();
    }

    fn encode_flat(&self, cmd: &CommandBufferRef, pso: &ComputePipelineState, bufs: &[(&BufferRef, u64)], n: u32) {
        if n == 0 {
            return;
        }
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pso);
        for (i, &(b, off)) in bufs.iter().enumerate() {
            enc.set_buffer(i as u64, Some(b), off as NSUInteger);
        }
        set_u32(enc, bufs.len() as u64, n);
        let (g, t) = grid1(n, 256);
        enc.dispatch_thread_groups(g, t);
        enc.end_encoding();
    }

    /// ReLU² of `n` values from value `off` of `v`.
    pub fn encode_relu2(&self, cmd: &CommandBufferRef, v: &BufferRef, off: u32, n: u32) {
        self.encode_flat(cmd, &self.relu2, &[(v, off as u64 * 4)], n);
    }

    pub fn encode_add(&self, cmd: &CommandBufferRef, dst: &BufferRef, src: &BufferRef, n: u32) {
        self.encode_flat(cmd, &self.add, &[(dst, 0), (src, 0)], n);
    }

    /// `n` values from value `src_off` of `src` to value `dst_off` of `dst`.
    pub fn encode_copy(&self, cmd: &CommandBufferRef, dst: &BufferRef, dst_off: u32, src: &BufferRef, src_off: u32, n: u32) {
        self.encode_flat(cmd, &self.copy, &[(dst, dst_off as u64 * 4), (src, src_off as u64 * 4)], n);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_gather_rows(
        &self,
        cmd: &CommandBufferRef,
        src: &BufferRef,
        idx: &BufferRef,
        idx_off: u32,
        dst: &BufferRef,
        width: u32,
        n_rows: u32,
    ) {
        let total = width * n_rows;
        if total == 0 {
            return;
        }
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.gather_rows);
        enc.set_buffer(0, Some(src), 0);
        enc.set_buffer(1, Some(idx), idx_off as NSUInteger * 4);
        enc.set_buffer(2, Some(dst), 0);
        set_u32(enc, 3, width);
        set_u32(enc, 4, total);
        let (g, t) = grid1(total, 256);
        enc.dispatch_thread_groups(g, t);
        enc.end_encoding();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_scatter_add(
        &self,
        cmd: &CommandBufferRef,
        src: &BufferRef,
        idx: &BufferRef,
        wts: &BufferRef,
        idx_off: u32,
        dst: &BufferRef,
        dst_off: u64,
        width: u32,
        n_rows: u32,
    ) {
        if width == 0 || n_rows == 0 {
            return;
        }
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.scatter_add);
        enc.set_buffer(0, Some(src), 0);
        enc.set_buffer(1, Some(idx), idx_off as NSUInteger * 4);
        enc.set_buffer(2, Some(wts), idx_off as NSUInteger * 4);
        enc.set_buffer(3, Some(dst), dst_off as NSUInteger);
        set_u32(enc, 4, width);
        set_u32(enc, 5, n_rows);
        let (g, t) = grid1(width, 256);
        enc.dispatch_thread_groups(g, t);
        enc.end_encoding();
    }

    /// `nh_attn_tg` or `nh_attn_rows` (and `nh_attn_reduce` when the plan
    /// splits the keys): `q` / `out` `[n_tokens, num_heads, 128]`, `k` /
    /// `v` `[.., kv_dim]` with rows `[0, start_pos + n_tokens)` filled
    /// (at least 8) in `kv` (f32 rows, or a compact cache: a Turbo one's
    /// queries are rotated in `q` and the output unrotated, in place),
    /// `part` [`ATTN_PART_FLOATS`] floats.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_attn(
        &self,
        cmd: &CommandBufferRef,
        q: &BufferRef,
        k: &BufferRef,
        v: &BufferRef,
        kv: KvFormat,
        out: &BufferRef,
        part: &BufferRef,
        n_tokens: u32,
        num_heads: u32,
        hpk: u32,
        kv_dim: u32,
        start_pos: u32,
        scale: f32,
    ) -> AttnPlan {
        let plan = attn_plan(n_tokens, num_heads, hpk, start_pos + n_tokens, ATTN_PART_FLOATS);
        self.encode_attn_with(plan, cmd, q, k, v, kv, out, part, n_tokens, num_heads, hpk, kv_dim, start_pos, scale);
        plan
    }

    /// [`Self::encode_attn`] on a given plan (tests run both kernels).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_attn_with(
        &self,
        plan: AttnPlan,
        cmd: &CommandBufferRef,
        q: &BufferRef,
        k: &BufferRef,
        v: &BufferRef,
        kv: KvFormat,
        out: &BufferRef,
        part: &BufferRef,
        n_tokens: u32,
        num_heads: u32,
        hpk: u32,
        kv_dim: u32,
        start_pos: u32,
        scale: f32,
    ) {
        if n_tokens == 0 {
            return;
        }
        let a = AttnArgs {
            n_tokens,
            num_heads,
            hpk,
            kv_dim,
            start_pos,
            split_len: plan.split_len,
            splits: plan.splits,
            log2_scale: scale * std::f32::consts::LOG2_E,
            kv_fmt: kv.code(),
            kv_row_bytes: (kv_dim / ATTN_HEAD_DIM) * kv.head_bytes(ATTN_HEAD_DIM as usize) as u32,
            kv_head_bytes: kv.head_bytes(ATTN_HEAD_DIM as usize) as u32,
        };
        let args = (&a as *const AttnArgs).cast();
        let asz = std::mem::size_of::<AttnArgs>() as u64;
        let turbo = kv.turbo_bits().is_some();
        if turbo {
            self.encode_rot_rows(cmd, q, n_tokens * num_heads, false);
        }
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(match (plan.staged, kv) {
            (true, KvFormat::F32) => &self.attn_tg,
            (false, KvFormat::F32) => &self.attn_rows,
            (true, KvFormat::F16) => &self.attn_tg_h,
            (false, KvFormat::F16) => &self.attn_rows_h,
            (true, KvFormat::Turbo4 | KvFormat::Turbo3) => &self.attn_tg_t,
            (false, KvFormat::Turbo4 | KvFormat::Turbo3) => &self.attn_rows_t,
        });
        enc.set_buffer(0, Some(q), 0);
        enc.set_buffer(1, Some(k), 0);
        enc.set_buffer(2, Some(v), 0);
        enc.set_buffer(3, Some(out), 0);
        enc.set_buffer(4, Some(part), 0);
        enc.set_bytes(5, asz, args);
        enc.dispatch_thread_groups(
            MTLSize::new(plan.tiles as NSUInteger, (num_heads / hpk) as NSUInteger, plan.splits as NSUInteger),
            MTLSize::new(32 * plan.nsg as NSUInteger, 1, 1),
        );
        enc.end_encoding();
        if plan.splits > 1 {
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.attn_reduce);
            enc.set_buffer(0, Some(part), 0);
            enc.set_buffer(1, Some(out), 0);
            enc.set_bytes(2, asz, args);
            enc.dispatch_thread_groups(
                MTLSize::new((n_tokens * num_heads) as NSUInteger, 1, 1),
                MTLSize::new(ATTN_HEAD_DIM as NSUInteger, 1, 1),
            );
            enc.end_encoding();
        }
        if turbo {
            self.encode_rot_rows(cmd, out, n_tokens * num_heads, true);
        }
    }

    /// `nh_rot_rows`: `rows` rows of 128 of `x` into the Turbo cache's
    /// rotated space, or back (`inverse`), in place.
    pub(crate) fn encode_rot_rows(&self, cmd: &CommandBufferRef, x: &BufferRef, rows: u32, inverse: bool) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.rot_rows);
        enc.set_buffer(0, Some(x), 0);
        set_u32(enc, 1, inverse as u32);
        enc.dispatch_thread_groups(
            MTLSize::new(rows as NSUInteger, 1, 1),
            MTLSize::new(ATTN_HEAD_DIM as NSUInteger, 1, 1),
        );
        enc.end_encoding();
    }
}

impl NhExec for MetalBackend {
    type Fam = NhKernels;

    fn fam_new(&self) -> Result<NhKernels, String> {
        NhKernels::new(self.metal().device())
    }

    const BINDS_EXT: bool = true;
    const READS_COMPACT_KV: bool = true;

    fn fam_ext(&self, k: &NhKernels, buf: &metal::Buffer) -> u32 {
        let mut ext = k.ext.borrow_mut();
        let i = match ext.iter().position(|b| std::ptr::eq::<BufferRef>(&**b, &**buf)) {
            Some(i) => i,
            None => {
                ext.push(buf.to_owned());
                ext.len() - 1
            }
        };
        i as u32
    }

    fn encode_fam(&self, k: &NhKernels, op: &FamOp, ctx: &mut Self::EncodeCtx) {
        let cmd = ctx.cmdbuf();
        let pool = self.pool();
        let h = |id: FBuf| -> &BufferRef { pool.handle(id) };
        let wbuf = self.weight_buf().buffer();
        match *op {
            FamOp::Conv { src, src_off, src_stride, state, w_off, b_off, out, channels, n_tokens } => {
                k.encode_conv(cmd, h(src), src_off, src_stride, h(state), wbuf, w_off, b_off, h(out), channels, n_tokens)
            }
            FamOp::Ssm {
                xbc,
                dt_src,
                dt_off,
                dt_stride,
                state,
                a_log_off,
                d_off,
                dt_bias_off,
                y,
                heads,
                head_dim,
                groups,
                state_dim,
                n_tokens,
            } => k.encode_ssm(
                cmd,
                h(xbc),
                h(dt_src),
                h(state),
                wbuf,
                [a_log_off, d_off, dt_bias_off],
                h(y),
                [heads, head_dim, groups, state_dim, n_tokens, dt_off, dt_stride],
            ),
            FamOp::GatedNorm { y, z, z_stride, w_off, out, dim, group, n_tokens, eps } => {
                k.encode_gated_norm(cmd, h(y), h(z), z_stride, wbuf, w_off, h(out), dim, group, n_tokens, eps)
            }
            FamOp::Relu2 { v, off, n } => k.encode_relu2(cmd, h(v), off, n),
            FamOp::Add { dst, src, n } => k.encode_add(cmd, h(dst), h(src), n),
            FamOp::GatherRows { src, idx, dst, width, n_rows } => {
                k.encode_gather_rows(cmd, h(src), h(idx), 0, h(dst), width, n_rows)
            }
            FamOp::ScatterAdd { src, idx, wts, dst, width, n_rows } => {
                k.encode_scatter_add(cmd, h(src), h(idx), h(wts), 0, h(dst), 0, width, n_rows)
            }
            FamOp::GatherRowsAt { src, idx, idx_off, dst, width, n_rows } => {
                k.encode_gather_rows(cmd, h(src), h(idx), idx_off, h(dst), width, n_rows)
            }
            FamOp::ScatterAddAt { src, idx, wts, idx_off, dst, dst_row, width, n_rows } => {
                let dst_off = dst_row as u64 * width as u64 * 4;
                k.encode_scatter_add(cmd, h(src), h(idx), h(wts), idx_off, h(dst), dst_off, width, n_rows)
            }
            FamOp::Copy { dst, dst_off, src, src_off, n } => k.encode_copy(cmd, h(dst), dst_off, h(src), src_off, n),
            FamOp::Attn { q, k: kb, v, kv, out, part, n_tokens, num_heads, heads_per_kv, head_dim, kv_dim, kv_start, scale } => {
                if !attn_nh_kernel(head_dim, heads_per_kv, kv_start + n_tokens) {
                    assert_eq!(kv, KvFormat::F32, "compact K / V rows need nh_attn (attn_reads_compact)");
                    return self.encode_op(&op.attn_as_sdpa(), ctx);
                }
                k.encode_attn(cmd, h(q), h(kb), h(v), kv, h(out), h(part), n_tokens, num_heads, heads_per_kv, kv_dim, kv_start, scale);
            }
            FamOp::ExpertMatvec { base, w_off, s_off, b_off, input, input_off, output, output_off, in_dim, out_dim, n_tokens } => {
                let ext = k.ext.borrow();
                let wb: &metal::Buffer = match base {
                    ExpertSrc::Pool(id) => pool.handle(id),
                    ExpertSrc::Ext(i) => &ext[i as usize],
                };
                if n_tokens > 1 && !expert_matvec_rows() {
                    // A prefill bucket: one GEMM reads the expert's weights
                    // once for all its rows (the matvec reads them per row).
                    return encode_dense_matmul_n_tokens(
                        cmd,
                        self.metal().kernels(),
                        self.matvec_pipes(),
                        wb,
                        w_off,
                        s_off,
                        b_off,
                        pool.handle(input),
                        input_off,
                        pool.handle(output),
                        output_off,
                        in_dim,
                        out_dim,
                        n_tokens,
                        4,
                    );
                }
                encode_matvec_n_tokens(
                    cmd,
                    self.matvec_pipes(),
                    wb,
                    w_off,
                    s_off,
                    b_off,
                    pool.handle(input),
                    input_off,
                    pool.handle(output),
                    output_off,
                    in_dim,
                    out_dim,
                    n_tokens,
                    4,
                )
            }
        }
    }
}

// --- CPU ---------------------------------------------------------------

fn f32s(c: &RefCell<Vec<u8>>) -> std::cell::Ref<'_, [f32]> {
    std::cell::Ref::map(c.borrow(), |v| bytemuck::cast_slice(v.as_slice()))
}

fn f32s_mut(c: &RefCell<Vec<u8>>) -> std::cell::RefMut<'_, [f32]> {
    std::cell::RefMut::map(c.borrow_mut(), |v| bytemuck::cast_slice_mut(v.as_mut_slice()))
}

fn i32s(c: &RefCell<Vec<u8>>) -> std::cell::Ref<'_, [i32]> {
    std::cell::Ref::map(c.borrow(), |v| bytemuck::cast_slice(v.as_slice()))
}

/// `n` F32 values at byte `off` of the CPU backend's weight file.
fn wf_f32(b: &CpuBackend, off: u64, n: usize) -> Vec<f32> {
    let bytes = b.weight_file().bytes_at(off, 4 * n).expect("nemotron_h: f32 offset out of the weight file");
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// `n` BF16 values at byte `off` of the CPU backend's weight file, as f32.
fn wf_bf16(b: &CpuBackend, off: u64, n: usize) -> Vec<f32> {
    let bytes = b.weight_file().bytes_at(off, 2 * n).expect("nemotron_h: bf16 offset out of the weight file");
    bytes.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
}

/// `out[t, r] = Σ_c dequant(W[r, c]) · x[t, c]` for a 4-bit matrix at
/// byte offsets of `bytes` (copied out: the pool's bytes carry no
/// alignment guarantee).
#[allow(clippy::too_many_arguments)]
fn matvec_bytes(bytes: &[u8], w_off: u64, s_off: u64, b_off: u64, x: &[f32], out: &mut [f32], in_dim: usize, out_dim: usize) {
    let groups = in_dim / GROUP_SIZE;
    let wn = out_dim * in_dim / 8;
    let sn = out_dim * groups;
    let w: Vec<u32> = bytes[w_off as usize..w_off as usize + 4 * wn]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let u16s = |off: u64| -> Vec<u16> {
        bytes[off as usize..off as usize + 2 * sn].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
    };
    let (s, bi) = (u16s(s_off), u16s(b_off));
    crate::riir::backend::cpu::cpu_matvec::dequant_matvec_4bit_gs_cpu(&w, &s, &bi, in_dim, out_dim, GROUP_SIZE, x, out)
        .expect("nemotron_h: expert matvec shapes");
}

impl NhExec for CpuBackend {
    type Fam = ();

    fn fam_new(&self) -> Result<(), String> {
        Ok(())
    }

    const BINDS_EXT: bool = false;
    const READS_COMPACT_KV: bool = false;

    fn fam_ext(&self, _fam: &(), _buf: &metal::Buffer) -> u32 {
        unreachable!("the CPU backend copies hot experts into the staging")
    }

    fn encode_fam(&self, _fam: &(), op: &FamOp, _ctx: &mut ()) {
        let pool = self.pool();
        match *op {
            FamOp::Conv { src, src_off, src_stride, state, w_off, b_off, out, channels, n_tokens } => {
                let c = channels as usize;
                let (w, bias) = (wf_f32(self, w_off, 4 * c), wf_f32(self, b_off, c));
                let sv = f32s(pool.handle(src));
                let mut st = f32s_mut(pool.handle(state));
                let mut ov = f32s_mut(pool.handle(out));
                mamba::conv_step(&sv, src_off as usize, src_stride as usize, &mut st, &w, &bias, &mut ov, c, n_tokens as usize);
            }
            FamOp::Ssm {
                xbc,
                dt_src,
                dt_off,
                dt_stride,
                state,
                a_log_off,
                d_off,
                dt_bias_off,
                y,
                heads,
                head_dim,
                groups,
                state_dim,
                n_tokens,
            } => {
                let s = MambaShape {
                    heads: heads as usize,
                    head_dim: head_dim as usize,
                    groups: groups as usize,
                    state: state_dim as usize,
                };
                let nh = s.heads;
                let (a, d, db) = (wf_f32(self, a_log_off, nh), wf_f32(self, d_off, nh), wf_f32(self, dt_bias_off, nh));
                let xv = f32s(pool.handle(xbc));
                let dv = f32s(pool.handle(dt_src));
                let mut st = f32s_mut(pool.handle(state));
                let mut yv = f32s_mut(pool.handle(y));
                mamba::ssm_step(&s, &xv, &dv, dt_off as usize, dt_stride as usize, &a, &d, &db, &mut st, &mut yv, n_tokens as usize);
            }
            FamOp::GatedNorm { y, z, z_stride, w_off, out, dim, group, n_tokens, eps } => {
                let w = wf_bf16(self, w_off, dim as usize);
                let (yv, zv) = (f32s(pool.handle(y)), f32s(pool.handle(z)));
                let mut ov = f32s_mut(pool.handle(out));
                mamba::gated_norm(&yv, &zv, z_stride as usize, &w, &mut ov, dim as usize, group as usize, n_tokens as usize, eps);
            }
            FamOp::Relu2 { v, off, n } => {
                let mut vv = f32s_mut(pool.handle(v));
                for x in vv[off as usize..(off + n) as usize].iter_mut() {
                    let r = x.max(0.0);
                    *x = r * r;
                }
            }
            FamOp::Add { dst, src, n } => {
                let sv = f32s(pool.handle(src))[..n as usize].to_vec();
                let mut dv = f32s_mut(pool.handle(dst));
                for (d, s) in dv.iter_mut().zip(&sv) {
                    *d += s;
                }
            }
            FamOp::GatherRows { src, idx, dst, width, n_rows } => {
                self.encode_fam(_fam, &FamOp::GatherRowsAt { src, idx, idx_off: 0, dst, width, n_rows }, _ctx)
            }
            FamOp::ScatterAdd { src, idx, wts, dst, width, n_rows } => {
                self.encode_fam(_fam, &FamOp::ScatterAddAt { src, idx, wts, idx_off: 0, dst, dst_row: 0, width, n_rows }, _ctx)
            }
            FamOp::GatherRowsAt { src, idx, idx_off, dst, width, n_rows } => {
                let w = width as usize;
                let sv = f32s(pool.handle(src));
                let iv = i32s(pool.handle(idx));
                let iv = &iv[idx_off as usize..];
                let mut dv = f32s_mut(pool.handle(dst));
                for (r, row) in dv[..w * n_rows as usize].chunks_mut(w).enumerate() {
                    let s = iv[r] as usize;
                    row.copy_from_slice(&sv[s * w..(s + 1) * w]);
                }
            }
            FamOp::Copy { dst, dst_off, src, src_off, n } => {
                let (so, d0, n) = (src_off as usize, dst_off as usize, n as usize);
                if src.raw() == dst.raw() {
                    f32s_mut(pool.handle(dst)).copy_within(so..so + n, d0);
                } else {
                    let sv = f32s(pool.handle(src));
                    f32s_mut(pool.handle(dst))[d0..d0 + n].copy_from_slice(&sv[so..so + n]);
                }
            }
            FamOp::ScatterAddAt { src, idx, wts, idx_off, dst, dst_row, width, n_rows } => {
                let w = width as usize;
                let (sv, iv, wv) = (f32s(pool.handle(src)), i32s(pool.handle(idx)), f32s(pool.handle(wts)));
                let (iv, wv) = (&iv[idx_off as usize..], &wv[idx_off as usize..]);
                let mut dv = f32s_mut(pool.handle(dst));
                for r in 0..n_rows as usize {
                    let o = (dst_row as usize + iv[r] as usize) * w;
                    for j in 0..w {
                        dv[o + j] += wv[r] * sv[r * w + j];
                    }
                }
            }
            FamOp::Attn { kv, .. } => {
                assert_eq!(kv, KvFormat::F32, "the CPU backend reads f32 K / V rows");
                self.encode_op(&op.attn_as_sdpa(), _ctx)
            }
            FamOp::ExpertMatvec { base, w_off, s_off, b_off, input, input_off, output, output_off, in_dim, out_dim, n_tokens } => {
                let (id, od, n) = (in_dim as usize, out_dim as usize, n_tokens as usize);
                let ExpertSrc::Pool(base) = base else { unreachable!("the CPU backend binds the staging only") };
                let bytes = pool.handle(base).borrow();
                let xv = f32s(pool.handle(input));
                let mut ov = f32s_mut(pool.handle(output));
                let (i0, o0) = (input_off as usize / 4, output_off as usize / 4);
                for t in 0..n {
                    matvec_bytes(
                        &bytes,
                        w_off,
                        s_off,
                        b_off,
                        &xv[i0 + t * id..i0 + (t + 1) * id],
                        &mut ov[o0 + t * od..o0 + (t + 1) * od],
                        id,
                        od,
                    );
                }
            }
        }
    }
}
