//! The family's ops between graph [`Op`]s, on both backends.
//!
//! The engine ([`super::engine`]) runs what it can as existing graph
//! ops — RMSNorm, the quantized and BF16 matvecs, the KV append and
//! causal SDPA (NoPE: no RoPE op), the zeroing — so the CPU backend
//! checks the Metal one op for op. What no op covers is a [`FamOp`]:
//!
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
}

impl NhExec for MetalBackend {
    type Fam = NhKernels;

    fn fam_new(&self) -> Result<NhKernels, String> {
        NhKernels::new(self.metal().device())
    }

    const BINDS_EXT: bool = true;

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
