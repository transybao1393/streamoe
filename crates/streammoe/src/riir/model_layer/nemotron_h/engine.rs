//! [`NhEngine`]: the Nemotron-H forward on a backend (Metal, or the CPU
//! backend running the same steps op for op).
//!
//! A pass takes `T` tokens (a prefill chunk, or one decode token) at
//! the next positions:
//!
//! ```text
//! h = embed(tokens)                                  host lookup, [T, H]
//! per layer l:  x = rms_norm(h) · w_l
//!   M: p = in_proj(x) [T, z | xBC | dt]; xBC = silu(conv(xBC)); y = scan(x, B, C, dt)
//!      h += out_proj(gated_norm(y, z))
//!   *: q, k, v = proj(x); cache k, v; h += o_proj(sdpa_causal(q, K, V))     (no RoPE)
//!   E: router logits = x · Wᵀ (BF16); shared = down(relu²(up(x)))
//!      host: sigmoid, + correction bias → top-k; weights = sigmoid / Σ · 2.5
//!      experts by bucket: down(relu²(up(rows)))  scattered into out_sum
//!      h += out_sum + shared
//! logits = lm_head(rms_norm(h_last) · w_f)
//! ```
//!
//! A MoE layer waits once, for the router logits (read back and routed
//! on the host); the shared expert and the experts the hot tier holds
//! (bound in place) then run on the GPU while the rest are read into
//! the staging, and those run with the next layer's command buffer
//! ([`NhEngine::moe_layer`]). The staging holds [`staging_slots`]
//! experts; a prefill chunk that misses more waits once per extra
//! batch. The Mamba conv / scan state and
//! the attention K / V caches are the sequence state
//! ([`NhEngine::state_save`], format `NHS1`).

use std::path::Path;

use rayon::prelude::*;

use super::config::{nh_config, NhConfig, NhLayer};
use super::engine_exec::{retag, run_steps, run_steps_nowait, ExpertSrc, FBuf, FamOp, NhExec, Step, ATTN_PART_FLOATS};
use super::prefetch::{Ahead, NhPrefetch};
use crate::riir::backend::buftype::Buf;
use crate::riir::backend::{BufId, BufferPool, GraphError, Op, WeightRef};
use crate::riir::io::embedding::embed_lookup;
use crate::riir::io::expert_io::{ExpertFiles, ExpertIoError};
use crate::riir::io::io_stats::{guess_overlap, Guesser, ReadKind};
use crate::riir::io::weight_file::WeightFile;
use crate::riir::moe::moe_router::build_expert_buckets;
use crate::riir::snapshot::state_snapshot::StateSnapshotError as SnapErr;
use crate::riir::KvFormat;
use crate::riir::variants::ExpertLayout;

/// Errors of the family engine.
#[derive(Debug, thiserror::Error)]
pub enum NhEngineError {
    #[error("graph: {0}")]
    Graph(#[from] GraphError),
    #[error("weights: tensor {0} missing from the manifest")]
    Missing(String),
    #[error("weights: {0}")]
    BadTensor(String),
    #[error("experts: {0}")]
    Experts(#[from] ExpertIoError),
    #[error("kernels: {0}")]
    Kernels(String),
    #[error("snapshot: {0}")]
    Snapshot(#[from] SnapErr),
    #[error("{0}")]
    Other(String),
}

type Result<T> = std::result::Result<T, NhEngineError>;

#[path = "engine_window.rs"]
mod window;

/// Snapshot magic `NHS1` and version: v1 is the f32 KV layout; v2
/// (any other [`KvFormat`]) adds the format's code after the 16-byte
/// header and stores the K / V rows as the cache holds them.
pub const NH_STATE_MAGIC: u32 = u32::from_le_bytes(*b"NHS1");
pub const NH_STATE_VERSION: u32 = 1;
pub const NH_STATE_VERSION_FMT: u32 = 2;
const HEADER: usize = 16;

/// Snapshot header bytes for `fmt` (v1 f32: 16, v2: 20).
fn state_header(fmt: KvFormat) -> usize {
    if fmt == KvFormat::F32 { HEADER } else { HEADER + 4 }
}

/// Bytes one token's K or V row takes in the cache for `fmt`
/// (`kv_heads` head vectors; f32: `4 · kv_dim`).
pub fn kv_row_bytes(fmt: KvFormat) -> usize {
    let c = nh_config();
    c.kv_heads * fmt.head_bytes(c.head_dim)
}

/// K + V cache bytes per token over the attention layers (30B-A3B:
/// f32 12 KiB, F16 6 KiB, Turbo4 1.6 KiB, Turbo3 1.2 KiB), without the
/// shared f32 scratch of a compact format ([`NhPlanBytes::kv_scratch`]).
pub fn kv_bytes_per_token(fmt: KvFormat) -> usize {
    2 * nh_config().count(NhLayer::Attn) * kv_row_bytes(fmt)
}

/// Default prefill chunk (tokens per pass); `STREAMMOE_NH_CHUNK`
/// overrides it. At most `n_ctx`; the budget plan halves it while it
/// does not fit the cap. A pass reads nearly every expert of every MoE
/// layer, so prefill is disk-bound and the chunk sets the reads per
/// token: 1,058 tokens at 5 GiB prefill at 51 / 73 / 102 tok/s with
/// chunks of 256 / 512 / 1024 (pass buffers 0.09 / 0.18 / 0.36 GiB,
/// taken from the hot tier).
pub const DEFAULT_CHUNK: usize = 1024;

pub fn prefill_chunk(n_ctx: usize) -> usize {
    let c = std::env::var("STREAMMOE_NH_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(DEFAULT_CHUNK);
    c.clamp(1, n_ctx.max(1))
}

/// Default layer-major prefill window (tokens); `STREAMMOE_NH_WINDOW`
/// overrides it, `0` turns layer-major prefill off.
pub const DEFAULT_WINDOW: usize = 8192;

/// The layer-major window for `n_ctx` and a prefill chunk of `chunk`:
/// whole chunks, at most `n_ctx`; `0` (off) unless it holds more than
/// one chunk.
pub fn prefill_window(n_ctx: usize, chunk: usize) -> usize {
    let w = std::env::var("STREAMMOE_NH_WINDOW").ok().and_then(|v| v.parse().ok()).unwrap_or(DEFAULT_WINDOW);
    fit_window(w, n_ctx, chunk)
}

/// `window` cut to whole chunks of at most `n_ctx` tokens; `0` when
/// that is one chunk or less.
pub fn fit_window(window: usize, n_ctx: usize, chunk: usize) -> usize {
    let chunk = chunk.max(1);
    let w = window.min(n_ctx.max(1).div_ceil(chunk) * chunk) / chunk * chunk;
    if w > chunk {
        w
    } else {
        0
    }
}

/// Bytes the layer-major window adds (GPU and host): the window's
/// residual rows and expert sums (`[W, H]` each), its router logits
/// (`[W, E]`, on the GPU and read back), its routing table on the GPU
/// and the host's routing and bucket arrays. `0` when off.
pub fn window_bytes(window: usize) -> u64 {
    if window == 0 {
        return 0;
    }
    let c = nh_config();
    let (w, h, e, k) = (window as u64, c.hidden as u64, c.num_experts as u64, c.top_k as u64);
    let gpu = 4 * (2 * w * h + w * e + 2 * w * k);
    // Host: the router logits read back, the routes (idx + weight),
    // the per-chunk buckets (token, weight, expert-id bookkeeping).
    let host = 4 * (w * e + 2 * w * k + 3 * w * k);
    gpu + host
}

/// Expert staging slots: `STREAMMOE_NH_STAGING_EXPERTS`, default every
/// expert of a layer up to 32 (the 30B-A3B: 32 × 5.4 MiB), at least
/// top-k (one decode token's experts).
pub fn staging_slots() -> usize {
    let c = nh_config();
    let want = std::env::var("STREAMMOE_NH_STAGING_EXPERTS").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    want.clamp(c.top_k, c.num_experts)
}

/// `STREAMMOE_NH_STAGE_SPLIT=1`: each MoE layer's experts run in their
/// own waited command buffer (`nh.moe.experts`), so
/// `STREAMMOE_GPU_TIMING` shows their GPU time apart from the next
/// layer's. Instrumentation only: the extra wait slows decode.
fn stage_split() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("STREAMMOE_NH_STAGE_SPLIT").is_ok_and(|v| v == "1"))
}

/// Host mark on the `STREAMMOE_GPU_TIMING` timeline (no-op when off).
fn tmark(label: &str) {
    crate::riir::backend::gpu::gpu_timing::mark(label);
}

// --- Weights ---------------------------------------------------------------

fn info<'a>(wf: &'a WeightFile, name: &str) -> Result<&'a crate::riir::io::weight_file::TensorInfo> {
    wf.tensor_info(name).ok_or_else(|| NhEngineError::Missing(name.to_string()))
}

/// `WeightRef` of the 4-bit triple `base.{weight,scales,biases}`.
fn qref(wf: &WeightFile, base: &str) -> Result<WeightRef> {
    let w = info(wf, &format!("{base}.weight"))?;
    let s = info(wf, &format!("{base}.scales"))?;
    let b = info(wf, &format!("{base}.biases"))?;
    let bits = if w.bits > 0 { w.bits as u32 } else { 4 };
    if bits != 4 {
        return Err(NhEngineError::BadTensor(format!("{base}: {bits}-bit, the engine reads 4-bit")));
    }
    Ok(WeightRef { w_off: w.offset, s_off: s.offset, b_off: b.offset, bits })
}

/// Offset of an unquantized tensor of `dtype` and `len` values.
fn plain(wf: &WeightFile, name: &str, dtype: &str, len: usize) -> Result<u64> {
    let t = info(wf, name)?;
    let n: usize = t.shape.iter().product();
    if t.dtype != dtype || n != len {
        return Err(NhEngineError::BadTensor(format!("{name}: {} {:?}, expected {dtype} of {len}", t.dtype, t.shape)));
    }
    Ok(t.offset)
}

struct MambaW {
    in_proj: WeightRef,
    conv_w: u64,
    conv_b: u64,
    a_log: u64,
    d: u64,
    dt_bias: u64,
    norm: u64,
    out_proj: WeightRef,
}

struct AttnW {
    q: WeightRef,
    k: WeightRef,
    v: WeightRef,
    o: WeightRef,
}

struct MoeW {
    router: WeightRef,
    bias: Vec<f32>,
    up: WeightRef,
    down: WeightRef,
}

enum Mixer {
    Mamba(MambaW),
    Attn(AttnW),
    Moe(MoeW),
}

struct LayerW {
    norm: u64,
    mixer: Mixer,
}

/// Where every tensor the engine reads sits in the weight file.
pub struct NhWeights {
    final_norm: u64,
    lm_head: WeightRef,
    layers: Vec<LayerW>,
}

impl NhWeights {
    pub fn load(wf: &WeightFile, c: &NhConfig) -> Result<Self> {
        let mut layers = Vec::with_capacity(c.layers.len());
        for (l, kind) in c.layers.iter().enumerate() {
            let p = format!("model.layers.{l}.");
            let m = format!("{p}mixer.");
            let norm = plain(wf, &format!("{p}input_layernorm.weight"), "BF16", c.hidden)?;
            let mixer = match kind {
                NhLayer::Mamba => Mixer::Mamba(MambaW {
                    in_proj: qref(wf, &format!("{m}in_proj"))?,
                    conv_w: plain(wf, &format!("{m}conv1d.weight"), "F32", c.conv_dim() * c.conv_kernel)?,
                    conv_b: plain(wf, &format!("{m}conv1d.bias"), "F32", c.conv_dim())?,
                    a_log: plain(wf, &format!("{m}A_log"), "F32", c.mamba_heads)?,
                    d: plain(wf, &format!("{m}D"), "F32", c.mamba_heads)?,
                    dt_bias: plain(wf, &format!("{m}dt_bias"), "F32", c.mamba_heads)?,
                    norm: plain(wf, &format!("{m}norm.weight"), "BF16", c.inner())?,
                    out_proj: qref(wf, &format!("{m}out_proj"))?,
                }),
                NhLayer::Attn => Mixer::Attn(AttnW {
                    q: qref(wf, &format!("{m}q_proj"))?,
                    k: qref(wf, &format!("{m}k_proj"))?,
                    v: qref(wf, &format!("{m}v_proj"))?,
                    o: qref(wf, &format!("{m}o_proj"))?,
                }),
                NhLayer::Moe => {
                    let rname = format!("{m}gate.weight");
                    let r = plain(wf, &rname, "BF16", c.num_experts * c.hidden)?;
                    if wf.tensor_info(&format!("{m}gate.scales")).is_some() {
                        return Err(NhEngineError::BadTensor(format!("{rname}: expected an unquantized BF16 router")));
                    }
                    let bname = format!("{m}gate.e_score_correction_bias");
                    plain(wf, &bname, "F32", c.num_experts)?;
                    let bytes = wf.tensor_bytes(&bname).ok_or_else(|| NhEngineError::Missing(bname.clone()))?;
                    let bias = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                    Mixer::Moe(MoeW {
                        router: WeightRef { w_off: r, s_off: 0, b_off: 0, bits: 16 },
                        bias,
                        up: qref(wf, &format!("{m}shared_experts.up_proj"))?,
                        down: qref(wf, &format!("{m}shared_experts.down_proj"))?,
                    })
                }
            };
            layers.push(LayerW { norm, mixer });
        }
        Ok(Self {
            final_norm: plain(wf, "model.norm.weight", "BF16", c.hidden)?,
            lm_head: qref(wf, "lm_head")?,
            layers,
        })
    }
}

// --- Buffers ---------------------------------------------------------------

/// Pass buffers, `chunk` rows each (all persistent).
///
/// The Mamba, attention and MoE layers never run at once and each
/// finishes with its scratch before the next layer starts (every step
/// runs in order on one queue), so their scratch shares four buffers
/// ([`shared_sizes`]): A = `proj` | `q` | `b_in`, B = `conv_out` and
/// `yn` (the scan has read `conv_out` before the gated norm writes
/// `yn`) | `k` | `b_out`, C = `y` | `attn` | `b_mid`, D = `v` |
/// `out_sum`. Work that keeps a MoE layer's `b_*` rows across the next
/// layer's steps would need its own buffers.
struct Bufs {
    h: FBuf,
    normed: FBuf,
    proj: FBuf,
    conv_out: FBuf,
    y: FBuf,
    yn: FBuf,
    block: FBuf,
    q: FBuf,
    k: FBuf,
    v: FBuf,
    attn: FBuf,
    router: FBuf,
    s_up: FBuf,
    s_down: FBuf,
    out_sum: FBuf,
    /// Expert rows: `[chunk · top_k, H]` in, `[.., MI]` mid, `[.., H]` out.
    b_in: FBuf,
    b_mid: FBuf,
    b_out: FBuf,
    /// Per expert row: its token row (i32) and its routing weight.
    b_tok: FBuf,
    b_wts: FBuf,
    /// [`staging_slots`] experts of `expert_size` bytes.
    staging: FBuf,
    logits: FBuf,
    /// Decode's cross-layer guess: the next MoE layer's norm and router
    /// logits on this MoE layer's input (one row).
    g_normed: FBuf,
    g_router: FBuf,
    /// Attention's split-key scratch ([`ATTN_PART_FLOATS`]).
    attn_part: FBuf,
}

/// Layer-major window buffers ([`NhEngine::forward_window`]), `window`
/// rows each.
#[derive(Clone, Copy)]
struct WinBufs {
    /// The residual stream `[W, H]`.
    hw: FBuf,
    /// One MoE layer's expert sums `[W, H]`.
    ow: FBuf,
    /// One MoE layer's router logits `[W, E]`.
    rw: FBuf,
    /// The routing table, chunk by chunk (`chunk start · top_k` on):
    /// each chunk's bucket rows' token rows in the chunk (i32) and
    /// weights.
    tok: FBuf,
    wts: FBuf,
}

/// Per-layer sequence state.
enum LayerBufs {
    Mamba { conv: FBuf, ssm: FBuf },
    Attn { k_cache: FBuf, v_cache: FBuf },
    Moe,
}

fn alloc<B: NhExec>(b: &mut B, floats: usize, label: &'static str) -> Result<FBuf> {
    b.pool_mut()
        .alloc::<crate::riir::backend::HiddenBuf>(floats.max(1) * 4, label, true)
        .map_err(|e| NhEngineError::Other(format!("alloc {label}: {e}")))
}

fn upload<B: NhExec, T: bytemuck::Pod>(b: &mut B, id: FBuf, data: &[T]) -> Result<()> {
    b.pool_mut()
        .upload(id, bytemuck::cast_slice(data))
        .map_err(|e| NhEngineError::Other(format!("upload: {e}")))
}

fn download<B: NhExec>(b: &B, id: FBuf, n: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; n];
    b.pool()
        .download(id, bytemuck::cast_slice_mut(&mut out))
        .map_err(|e| NhEngineError::Other(format!("download: {e}")))?;
    Ok(out)
}

fn t<A: Buf>(id: FBuf) -> BufId<A> {
    retag(id)
}

fn matvec(label: &'static str, w: WeightRef, input: FBuf, output: FBuf, in_dim: usize, out_dim: usize, n: u32) -> Step {
    Step::G(Op::MatvecNTokens {
        label,
        weight: w,
        input: t(input),
        input_off: 0,
        output: t(output),
        output_off: 0,
        in_dim: in_dim as u32,
        out_dim: out_dim as u32,
        n_tokens: n,
    })
}

/// Floats of the four shared pass buffers A–D ([`Bufs`]) at `n` rows.
fn shared_sizes(c: &NhConfig, n: usize) -> [usize; 4] {
    let (h, rows) = (c.hidden, n * c.top_k);
    [
        (n * c.proj_dim()).max(n * c.q_dim()).max(rows * h),
        (n * c.conv_dim()).max(n * c.inner()).max(n * c.kv_dim()).max(rows * h),
        (n * c.inner()).max(n * c.q_dim()).max(rows * c.moe_intermediate),
        (n * c.kv_dim()).max(n * h),
    ]
}

/// Bytes the engine allocates, by budget account.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NhPlanBytes {
    /// Attention K / V caches at `n_ctx`.
    pub kv: u64,
    /// A compact [`KvFormat`]'s f32 K / V scratch of
    /// [`kv_scratch_rows`] rows, one for all attention layers (the
    /// attended prefix is dequantized into it before each SDPA, or only
    /// the pass's new rows go through it for a cache read in
    /// place); 0 for f32.
    pub kv_scratch: u64,
    /// Mamba conv + scan state.
    pub state: u64,
    /// The expert staging.
    pub expert_slots: u64,
    /// Pass buffers sized by the chunk (and the logits row).
    pub scratch: u64,
}

impl NhPlanBytes {
    pub fn total(&self) -> u64 {
        self.kv + self.kv_scratch + self.state + self.expert_slots + self.scratch
    }
}

/// [`NhPlanBytes`] of an engine at `n_ctx` with a prefill chunk of
/// `chunk` tokens and `slots` staged experts of `expert_size` bytes,
/// f32 KV.
pub fn plan_bytes(n_ctx: usize, chunk: usize, slots: usize, expert_size: usize) -> NhPlanBytes {
    plan_bytes_fmt(n_ctx, chunk, slots, expert_size, KvFormat::F32, false)
}

/// Rows of a compact format's f32 scratch at `n_ctx` with passes of up
/// to `chunk` tokens, on a backend that can (`reads_compact`) read a
/// compact cache in place: the pass's rows (at least 8, the passes that
/// take the dequantized copy) when read in place, `n_ctx` otherwise.
pub fn kv_scratch_rows(fmt: KvFormat, n_ctx: usize, chunk: usize, reads_compact: bool) -> usize {
    if fmt != KvFormat::F32 && kv_in_place(reads_compact, u32::MAX) {
        chunk.max(8).min(n_ctx)
    } else {
        n_ctx
    }
}

/// Whether a pass ending at `end` rows reads a compact cache in place on
/// a backend that can (`reads_compact`;
/// [`super::engine_exec::attn_reads_compact`]).
fn kv_in_place(reads_compact: bool, end: u32) -> bool {
    let c = nh_config();
    reads_compact && super::engine_exec::attn_reads_compact(c.head_dim as u32, (c.attn_heads / c.kv_heads) as u32, end)
}

/// [`plan_bytes`] with the K / V caches in `fmt`, on a backend that
/// reads a compact cache in place when `reads_compact` (Metal).
pub fn plan_bytes_fmt(n_ctx: usize, chunk: usize, slots: usize, expert_size: usize, fmt: KvFormat, reads_compact: bool) -> NhPlanBytes {
    let c = nh_config();
    let (n, h) = (chunk as u64, c.hidden as u64);
    let rows = n * c.top_k as u64;
    // h, normed, block, s_down; router, s_up; the shared A–D; b_tok,
    // b_wts; the logits row; attention's split scratch.
    let shared: u64 = shared_sizes(&c, chunk).iter().map(|&x| x as u64).sum();
    let per_row = 4 * h + c.num_experts as u64 + c.shared_intermediate as u64;
    let scratch = 4 * (n * per_row + shared + 2 * rows + c.vocab as u64 + ATTN_PART_FLOATS as u64);
    // Host rows a pass holds while it runs: the embedded tokens, one
    // MoE layer's router logits, the logits row read back.
    let host = 4 * (n * (h + c.num_experts as u64) + c.vocab as u64);
    let scratch = scratch + host;
    NhPlanBytes {
        kv: (kv_bytes_per_token(fmt) * n_ctx) as u64,
        kv_scratch: if fmt == KvFormat::F32 {
            0
        } else {
            2 * 4 * (c.kv_dim() * kv_scratch_rows(fmt, n_ctx, chunk, reads_compact)) as u64
        },
        state: 4 * (c.count(NhLayer::Mamba) * (c.conv_state_len() + c.ssm_state_len())) as u64,
        expert_slots: (slots * expert_size) as u64,
        scratch,
    }
}

/// Bytes of an f32-KV snapshot at position `pos`.
pub fn state_size_at(pos: usize) -> usize {
    state_size_fmt(pos, KvFormat::F32)
}

/// Bytes of a snapshot at position `pos` with the K / V rows in `fmt`.
pub fn state_size_fmt(pos: usize, fmt: KvFormat) -> usize {
    let c = nh_config();
    let per: usize = c
        .layers
        .iter()
        .map(|k| match k {
            NhLayer::Mamba => 4 * (c.conv_state_len() + c.ssm_state_len()),
            NhLayer::Attn => 2 * pos * kv_row_bytes(fmt),
            NhLayer::Moe => 0,
        })
        .sum();
    state_header(fmt) + per
}

/// The routed experts of `n` token rows from their router logits
/// (`[n, E]`): `sigmoid(logit) + bias` picks the top `k` (ties to the
/// lower index), weighted by the plain sigmoids of the picks
/// renormalized (`Σ + 1e-20`) and times `scale` — mlx-lm's
/// `group_expert_select` with one group.
pub fn route_sigmoid(logits: &[f32], bias: &[f32], n: usize, k: usize, scale: f32, idx: &mut [i32], wts: &mut [f32]) {
    let e = bias.len();
    let mut order: Vec<usize> = Vec::with_capacity(e);
    for r in 0..n {
        let orig: Vec<f32> = logits[r * e..(r + 1) * e].iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
        let sel: Vec<f32> = orig.iter().zip(bias).map(|(&o, &b)| o + b).collect();
        order.clear();
        order.extend(0..e);
        order.sort_by(|&a, &b| sel[b].total_cmp(&sel[a]).then(a.cmp(&b)));
        let sum: f32 = order[..k].iter().map(|&i| orig[i]).sum();
        for (j, &i) in order[..k].iter().enumerate() {
            idx[r * k + j] = i as i32;
            wts[r * k + j] = orig[i] / (sum + 1e-20) * scale;
        }
    }
}

// --- Engine ------------------------------------------------------------------

/// The family's forward state on backend `B`.
pub struct NhEngine<B: NhExec> {
    fam: B::Fam,
    cfg: NhConfig,
    w: NhWeights,
    bufs: Bufs,
    layers: Vec<LayerBufs>,
    /// The K / V caches' format; a compact one stores the rows in
    /// `k_cache` / `v_cache` and appends (and, unless F16 is read in
    /// place, attends) through `kv_scratch` (f32 `[kv_scratch_rows,
    /// kv_dim]` K and V shared by the attention layers).
    kv_fmt: KvFormat,
    kv_scratch: Option<(FBuf, FBuf)>,
    /// Rows `kv_scratch` holds ([`kv_scratch_rows`]).
    kv_scratch_rows: usize,
    n_ctx: usize,
    pos: usize,
    /// Rows the pass buffers hold, and the chunk [`Self::eval`] uses.
    max_chunk: usize,
    chunk: usize,
    /// Layer-major window (tokens, whole chunks; `0`: off) and its buffers.
    window: usize,
    win: Option<WinBufs>,
    slots: usize,
    expert_size: usize,
    layout: ExpertLayout,
    /// Where the K / V rows were first written after each move back
    /// of the position, oldest first (the last [`MAX_REWINDS`]), and
    /// how many were dropped before them: what tells a checkpoint
    /// whether its rows are still there.
    rewinds: std::collections::VecDeque<usize>,
    rewind_base: u64,
    /// The position moved back (a reset, a checkpoint load) and nothing
    /// was written since: the next pass records where it writes.
    rewind_pending: bool,
    /// Decode's cross-layer expert prefetch ([`Self::set_prefetch`]).
    pf: NhPrefetch,
    /// Per layer: the next MoE layer after it, and each MoE layer's
    /// ordinal (its read-ahead set is the ordinal's parity).
    next_moe: Vec<Option<usize>>,
    moe_ord: Vec<usize>,
}

impl<B: NhExec> NhEngine<B> {
    /// Build the engine for `n_ctx` positions, the prefill chunk of
    /// [`prefill_chunk`] and [`staging_slots`] staged experts; `root`
    /// is the experts directory (unused for now: the experts come
    /// through the caller's [`ExpertFiles`]).
    pub fn new(b: &mut B, wf: &WeightFile, _root: &Path, n_ctx: usize, expert_size: usize) -> Result<Self> {
        Self::with_options(b, wf, n_ctx, expert_size, prefill_chunk(n_ctx), staging_slots())
    }

    pub fn with_options(
        b: &mut B,
        wf: &WeightFile,
        n_ctx: usize,
        expert_size: usize,
        chunk: usize,
        slots: usize,
    ) -> Result<Self> {
        Self::with_kv_format(b, wf, n_ctx, expert_size, chunk, slots, KvFormat::F32)
    }

    /// [`Self::with_options`] with the K / V caches in `fmt` (F16 and
    /// the Turbo formats of [`crate::riir::attn::kv_quant`]).
    pub fn with_kv_format(
        b: &mut B,
        wf: &WeightFile,
        n_ctx: usize,
        expert_size: usize,
        chunk: usize,
        slots: usize,
        fmt: KvFormat,
    ) -> Result<Self> {
        let window = prefill_window(n_ctx, chunk.clamp(1, n_ctx.max(1)));
        Self::with_layout(b, wf, n_ctx, expert_size, chunk, slots, fmt, window)
    }

    /// [`Self::with_options`] with a layer-major window of `window`
    /// tokens (cut to whole chunks; `0` or one chunk: off).
    pub fn with_window(
        b: &mut B,
        wf: &WeightFile,
        n_ctx: usize,
        expert_size: usize,
        chunk: usize,
        slots: usize,
        window: usize,
    ) -> Result<Self> {
        Self::with_layout(b, wf, n_ctx, expert_size, chunk, slots, KvFormat::F32, window)
    }

    /// The engine with the K / V caches in `fmt` and a layer-major
    /// window of `window` tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn with_layout(
        b: &mut B,
        wf: &WeightFile,
        n_ctx: usize,
        expert_size: usize,
        chunk: usize,
        slots: usize,
        fmt: KvFormat,
        window: usize,
    ) -> Result<Self> {
        let cfg = nh_config();
        fmt.validate(&crate::riir::variants::VARIANT).map_err(NhEngineError::Other)?;
        let layout = ExpertLayout::Q4;
        if expert_size != layout.expert_size() {
            return Err(NhEngineError::Other(format!(
                "experts of {expert_size} B: only the 4-bit layout ({} B) is supported for Nemotron-H",
                layout.expert_size()
            )));
        }
        let w = NhWeights::load(wf, &cfg)?;
        let fam = b.fam_new().map_err(NhEngineError::Kernels)?;
        let chunk = chunk.clamp(1, n_ctx.max(1));
        let slots = slots.clamp(cfg.top_k, cfg.num_experts);
        let (n, h) = (chunk, cfg.hidden);
        let rows = n * cfg.top_k;
        // Four buffers serve the three layer kinds, which never run at
        // once ([`Bufs`]): sized for the largest user of each.
        let sh = shared_sizes(&cfg, n);
        let (sa, sb, sc, sd) = (
            alloc(b, sh[0], "nh.shared_a")?,
            alloc(b, sh[1], "nh.shared_b")?,
            alloc(b, sh[2], "nh.shared_c")?,
            alloc(b, sh[3], "nh.shared_d")?,
        );
        let bufs = Bufs {
            h: alloc(b, n * h, "nh.h")?,
            normed: alloc(b, n * h, "nh.normed")?,
            proj: sa,
            conv_out: sb,
            y: sc,
            yn: sb,
            block: alloc(b, n * h, "nh.block")?,
            q: sa,
            k: sb,
            v: sd,
            attn: sc,
            router: alloc(b, n * cfg.num_experts, "nh.router")?,
            s_up: alloc(b, n * cfg.shared_intermediate, "nh.s_up")?,
            s_down: alloc(b, n * h, "nh.s_down")?,
            out_sum: sd,
            b_in: sa,
            b_mid: sc,
            b_out: sb,
            b_tok: alloc(b, rows, "nh.b_tok")?,
            b_wts: alloc(b, rows, "nh.b_wts")?,
            staging: alloc(b, (slots * expert_size).div_ceil(4), "nh.staging")?,
            logits: alloc(b, cfg.vocab, "nh.logits")?,
            g_normed: alloc(b, h, "nh.guess_normed")?,
            g_router: alloc(b, cfg.num_experts, "nh.guess_router")?,
            attn_part: alloc(b, ATTN_PART_FLOATS, "nh.attn_part")?,
        };
        let window = fit_window(window, n_ctx, chunk);
        let win = if window > 0 {
            let w = window;
            Some(WinBufs {
                hw: alloc(b, w * h, "nh.win.h")?,
                ow: alloc(b, w * h, "nh.win.out")?,
                rw: alloc(b, w * cfg.num_experts, "nh.win.router")?,
                tok: alloc(b, w * cfg.top_k, "nh.win.tok")?,
                wts: alloc(b, w * cfg.top_k, "nh.win.wts")?,
            })
        } else {
            None
        };
        let mut layers = Vec::with_capacity(cfg.layers.len());
        for kind in &cfg.layers {
            layers.push(match kind {
                NhLayer::Mamba => LayerBufs::Mamba {
                    conv: alloc(b, cfg.conv_state_len(), "nh.conv_state")?,
                    ssm: alloc(b, cfg.ssm_state_len(), "nh.ssm_state")?,
                },
                NhLayer::Attn => LayerBufs::Attn {
                    k_cache: alloc(b, (n_ctx * kv_row_bytes(fmt)).div_ceil(4), "nh.k_cache")?,
                    v_cache: alloc(b, (n_ctx * kv_row_bytes(fmt)).div_ceil(4), "nh.v_cache")?,
                },
                NhLayer::Moe => LayerBufs::Moe,
            });
        }
        let kv_scratch_rows = kv_scratch_rows(fmt, n_ctx, chunk, B::READS_COMPACT_KV);
        let kv_scratch = if fmt == KvFormat::F32 {
            None
        } else {
            let n = kv_scratch_rows * cfg.kv_dim();
            Some((alloc(b, n, "nh.k_scratch")?, alloc(b, n, "nh.v_scratch")?))
        };
        let moe: Vec<usize> = (0..cfg.layers.len()).filter(|&l| cfg.layers[l] == NhLayer::Moe).collect();
        let next_moe = (0..cfg.layers.len()).map(|l| moe.iter().copied().find(|&m| m > l)).collect();
        let moe_ord = (0..cfg.layers.len()).map(|l| moe.iter().filter(|&&m| m < l).count()).collect();
        let mut e = Self {
            fam,
            cfg,
            w,
            bufs,
            layers,
            kv_fmt: fmt,
            kv_scratch,
            kv_scratch_rows,
            n_ctx,
            pos: 0,
            max_chunk: chunk,
            chunk,
            window,
            win,
            slots,
            expert_size,
            layout,
            rewinds: Default::default(),
            rewind_base: 0,
            rewind_pending: false,
            pf: NhPrefetch::new(0),
            next_moe,
            moe_ord,
        };
        e.reset(b)?;
        Ok(e)
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    pub fn config(&self) -> &NhConfig {
        &self.cfg
    }

    /// Tokens per prefill pass, at most the buffers' rows.
    pub fn set_prefill_chunk(&mut self, n: usize) {
        self.chunk = n.clamp(1, self.max_chunk);
    }

    pub fn prefill_chunk(&self) -> usize {
        self.chunk
    }

    /// Read ahead up to `n` experts per MoE layer in decode (0 = off),
    /// bounded by the staging: two sets of read-ahead slots after the
    /// top-k a token's misses use. Returns the number in effect.
    pub fn set_prefetch(&mut self, n: usize) -> usize {
        self.pf.drain_all();
        let k = self.cfg.top_k;
        self.pf.max = n.min(k).min(self.slots.saturating_sub(k) / 2);
        self.pf.guess = None;
        self.pf.max
    }

    /// Experts per MoE layer decode reads ahead.
    pub fn prefetch(&self) -> usize {
        self.pf.max
    }

    pub fn staging_slots(&self) -> usize {
        self.slots
    }

    pub fn kv_format(&self) -> KvFormat {
        self.kv_fmt
    }

    /// The layer-major window (`0`: off).
    pub fn prefill_window(&self) -> usize {
        self.window
    }

    /// Whether [`Self::eval`] of `n` tokens uses the window buffers
    /// (which the caller lends to the hot tier between prompts).
    pub fn uses_window(&self, n: usize) -> bool {
        self.win.is_some() && n > self.chunk
    }

    /// The window buffers, idle between [`Self::eval`] calls: what the
    /// caller may lend to the hot tier while decoding.
    pub fn window_buffers(&self) -> Vec<FBuf> {
        self.win.map_or_else(Vec::new, |w| vec![w.hw, w.ow])
    }

    /// Empty sequence: Mamba state zeroed, position 0 (the K / V rows
    /// past the position are never read).
    pub fn reset(&mut self, b: &mut B) -> Result<()> {
        let (cl, sl) = (self.cfg.conv_state_len(), self.cfg.ssm_state_len());
        let (zc, zs) = (vec![0.0f32; cl], vec![0.0f32; sl]);
        for lb in &self.layers {
            if let LayerBufs::Mamba { conv, ssm } = *lb {
                upload(b, conv, &zc)?;
                upload(b, ssm, &zs)?;
            }
        }
        self.rewind_pending = true;
        self.pos = 0;
        Ok(())
    }

    fn flush(&self, b: &B, steps: &mut Vec<Step>, label: &'static str) -> Result<()> {
        if steps.is_empty() {
            return Ok(());
        }
        let r = run_steps(b, &self.fam, steps, label);
        steps.clear();
        r?;
        // Everything committed earlier has completed: drain the list.
        b.wait_pending(0).map_err(Into::into)
    }

    /// `tokens` in chunks of [`Self::prefill_chunk`]; the last token's
    /// logits into `logits` when given.
    pub fn eval(
        &mut self,
        b: &mut B,
        wf: &WeightFile,
        experts: &ExpertFiles,
        io_pool: &rayon::ThreadPool,
        tokens: &[i32],
        mut logits: Option<&mut [f32]>,
    ) -> Result<()> {
        if self.pos + tokens.len() > self.n_ctx {
            return Err(NhEngineError::Other(format!("context full ({} tokens)", self.n_ctx)));
        }
        if self.uses_window(tokens.len()) {
            // Layer-major: each window (whole chunks) runs layer by layer.
            let wins = tokens.chunks(self.window);
            let last = wins.len().saturating_sub(1);
            for (i, w) in wins.enumerate() {
                let out = if i == last { logits.as_deref_mut() } else { None };
                if w.len() > self.chunk {
                    self.forward_window(b, wf, experts, io_pool, w, out)?;
                } else {
                    self.forward_chunk(b, wf, experts, io_pool, w, out)?;
                }
            }
            return Ok(());
        }
        let chunks = tokens.chunks(self.chunk);
        let last = chunks.len().saturating_sub(1);
        for (i, ch) in chunks.enumerate() {
            let out = if i == last { logits.as_deref_mut() } else { None };
            self.forward_chunk(b, wf, experts, io_pool, ch, out)?;
        }
        Ok(())
    }

    /// One token at the next position.
    pub fn step(
        &mut self,
        b: &mut B,
        wf: &WeightFile,
        experts: &ExpertFiles,
        io_pool: &rayon::ThreadPool,
        token: i32,
        logits: Option<&mut [f32]>,
    ) -> Result<()> {
        self.forward_chunk(b, wf, experts, io_pool, &[token], logits)
    }

    /// One pass of `tokens` (at most the buffers' rows).
    pub fn forward_chunk(
        &mut self,
        b: &mut B,
        wf: &WeightFile,
        experts: &ExpertFiles,
        io_pool: &rayon::ThreadPool,
        tokens: &[i32],
        logits: Option<&mut [f32]>,
    ) -> Result<()> {
        let r = self.forward_pass(b, wf, experts, io_pool, tokens, logits);
        // No read ahead outlives the pass (`prefetch` module docs).
        self.pf.drain_all();
        r
    }

    fn forward_pass(
        &mut self,
        b: &mut B,
        wf: &WeightFile,
        experts: &ExpertFiles,
        io_pool: &rayon::ThreadPool,
        tokens: &[i32],
        logits: Option<&mut [f32]>,
    ) -> Result<()> {
        let n = tokens.len();
        if n == 0 {
            return Ok(());
        }
        if n > self.max_chunk {
            return Err(NhEngineError::Other(format!("chunk of {n} tokens, buffers hold {}", self.max_chunk)));
        }
        if self.pos + n > self.n_ctx {
            return Err(NhEngineError::Other(format!("context full ({} tokens)", self.n_ctx)));
        }
        tmark("nh.pass");
        if std::mem::take(&mut self.rewind_pending) {
            self.kv_written_from(self.pos);
        }
        // The last pass ended waiting on the queue: no GPU work reads a
        // hot slot bound before this point.
        experts.begin_epoch();
        let c = self.cfg.clone();
        let (nt, hd) = (n as u32, c.hidden);
        let mut emb = vec![0.0f32; n * hd];
        for (&tok, row) in tokens.iter().zip(emb.chunks_mut(hd)) {
            embed_lookup(wf, tok, row).map_err(|e| NhEngineError::Other(format!("embedding: {e}")))?;
        }
        upload(b, self.bufs.h, &emb)?;
        let mut steps = Vec::new();
        for l in 0..c.layers.len() {
            let bu = &self.bufs;
            steps.push(Step::G(Op::RmsNormBf16NTokens {
                label: "nh.norm",
                x: t(bu.h),
                weight_off: self.w.layers[l].norm,
                out: t(bu.normed),
                dim: hd as u32,
                n_tokens: nt,
                eps: c.eps,
            }));
            match &self.w.layers[l].mixer {
                Mixer::Mamba(m) if stage_split() => {
                    // Each Mamba op in its own waited command buffer.
                    self.flush(b, &mut steps, "nh.split.norm")?;
                    let mut ms = Vec::new();
                    self.mamba_steps(m, l, nt, &mut ms);
                    for s in ms {
                        let label = match &s {
                            Step::F(FamOp::Conv { .. }) => "nh.mamba.conv",
                            Step::F(FamOp::Ssm { .. }) => "nh.mamba.ssm",
                            Step::F(FamOp::GatedNorm { .. }) => "nh.mamba.gated_norm",
                            Step::G(_) => "nh.mamba.proj",
                            _ => "nh.mamba.other",
                        };
                        steps.push(s);
                        self.flush(b, &mut steps, label)?;
                    }
                }
                Mixer::Mamba(m) => self.mamba_steps(m, l, nt, &mut steps),
                Mixer::Attn(a) => {
                    self.attn_steps(a, l, nt, &mut steps);
                    if stage_split() {
                        self.flush(b, &mut steps, "nh.attn")?;
                    }
                }
                Mixer::Moe(_) => self.moe_layer(b, l, n, experts, io_pool, &mut steps)?,
            }
        }
        if logits.is_some() {
            let bu = &self.bufs;
            steps.push(Step::G(Op::RmsNormBf16NTokens {
                label: "nh.norm_f",
                x: t(bu.h),
                weight_off: self.w.final_norm,
                out: t(bu.normed),
                dim: hd as u32,
                n_tokens: nt,
                eps: c.eps,
            }));
            steps.push(Step::G(Op::MatvecNTokens {
                label: "nh.lm_head",
                weight: self.w.lm_head,
                input: t(bu.normed),
                input_off: ((n - 1) * hd * 4) as u64,
                output: t(bu.logits),
                output_off: 0,
                in_dim: hd as u32,
                out_dim: c.vocab as u32,
                n_tokens: 1,
            }));
        }
        self.flush(b, &mut steps, "nh.tail")?;
        if let Some(out) = logits {
            let v = download(b, self.bufs.logits, c.vocab)?;
            out.copy_from_slice(&v);
        }
        self.pos += n;
        Ok(())
    }

    fn mamba_steps(&self, m: &MambaW, l: usize, nt: u32, steps: &mut Vec<Step>) {
        let c = &self.cfg;
        let bu = &self.bufs;
        let LayerBufs::Mamba { conv, ssm } = self.layers[l] else { unreachable!("layer {l} is Mamba") };
        let (i_dim, cd, pd) = (c.inner() as u32, c.conv_dim() as u32, c.proj_dim() as u32);
        steps.push(matvec("nh.mamba.in_proj", m.in_proj, bu.normed, bu.proj, c.hidden, c.proj_dim(), nt));
        steps.push(Step::F(FamOp::Conv {
            src: bu.proj,
            src_off: i_dim,
            src_stride: pd,
            state: conv,
            w_off: m.conv_w,
            b_off: m.conv_b,
            out: bu.conv_out,
            channels: cd,
            n_tokens: nt,
        }));
        steps.push(Step::F(FamOp::Ssm {
            xbc: bu.conv_out,
            dt_src: bu.proj,
            dt_off: i_dim + cd,
            dt_stride: pd,
            state: ssm,
            a_log_off: m.a_log,
            d_off: m.d,
            dt_bias_off: m.dt_bias,
            y: bu.y,
            heads: c.mamba_heads as u32,
            head_dim: c.mamba_head_dim as u32,
            groups: c.groups as u32,
            state_dim: c.state as u32,
            n_tokens: nt,
        }));
        steps.push(Step::F(FamOp::GatedNorm {
            y: bu.y,
            z: bu.proj,
            z_stride: pd,
            w_off: m.norm,
            out: bu.yn,
            dim: i_dim,
            group: c.norm_group() as u32,
            n_tokens: nt,
            eps: c.eps,
        }));
        steps.push(matvec("nh.mamba.out_proj", m.out_proj, bu.yn, bu.block, c.inner(), c.hidden, nt));
        steps.push(Step::F(FamOp::Add { dst: bu.h, src: bu.block, n: nt * c.hidden as u32 }));
    }

    fn attn_steps(&self, a: &AttnW, l: usize, nt: u32, steps: &mut Vec<Step>) {
        let c = &self.cfg;
        let bu = &self.bufs;
        let LayerBufs::Attn { k_cache: k_store, v_cache: v_store } = self.layers[l] else {
            unreachable!("layer {l} is attention")
        };
        // A compact format appends to the shared f32 scratch, quantizes
        // the new rows into the layer's store, then dequantizes every
        // row up to the pass's end back into the scratch for the SDPA
        // (the new rows too, so a row reads the same whatever the chunk
        // — the qwen3_5_moe full-attention path's order). A cache read
        // in place (F16 widened as it loads, Turbo decoded in its
        // rotated space) skips the dequantized copy: its scratch holds
        // only the pass's rows ([`kv_scratch_rows`]), appended from row
        // 0. A pass of fewer than 8 rows still takes the copy, which
        // fits that scratch.
        let (k_cache, v_cache) = self.kv_scratch.unwrap_or((k_store, v_store));
        let (qd, kvd) = (c.q_dim(), c.kv_dim());
        let end = self.pos as u32 + nt;
        let direct = self.kv_fmt != KvFormat::F32 && kv_in_place(B::READS_COMPACT_KV, end);
        let f32_start = if direct { 0 } else { self.pos as u32 };
        debug_assert!(self.kv_scratch.is_none() || direct || end as usize <= self.kv_scratch_rows);
        steps.push(matvec("nh.attn.q_proj", a.q, bu.normed, bu.q, c.hidden, qd, nt));
        steps.push(matvec("nh.attn.k_proj", a.k, bu.normed, bu.k, c.hidden, kvd, nt));
        steps.push(matvec("nh.attn.v_proj", a.v, bu.normed, bu.v, c.hidden, kvd, nt));
        steps.push(Step::G(Op::KvCacheAppendNTokens {
            label: "nh.attn.kv_append",
            k_src: t(bu.k),
            v_src: t(bu.v),
            k_cache: t(k_cache),
            v_cache: t(v_cache),
            kv_dim: kvd as u32,
            n_tokens: nt,
            kv_start: if self.kv_scratch.is_some() { f32_start } else { self.pos as u32 },
        }));
        if self.kv_scratch.is_some() {
            for (label, quantize, row_start, n_rows) in [
                ("nh.attn.kv_quant", true, self.pos as u32, nt),
                ("nh.attn.kv_dequant", false, 0, end),
            ] {
                if direct && !quantize {
                    continue;
                }
                steps.push(Step::G(Op::KvConvertRows {
                    label,
                    quantize,
                    fmt: self.kv_fmt,
                    k_f32: t(k_cache),
                    v_f32: t(v_cache),
                    k_store: t(k_store),
                    v_store: t(v_store),
                    row_start,
                    f32_row_start: if quantize { f32_start } else { row_start },
                    n_rows,
                }));
            }
        }
        let (k_read, v_read) = if direct { (k_store, v_store) } else { (k_cache, v_cache) };
        steps.push(Step::F(FamOp::Attn {
            q: bu.q,
            k: k_read,
            v: v_read,
            kv: if direct { self.kv_fmt } else { KvFormat::F32 },
            out: bu.attn,
            part: bu.attn_part,
            n_tokens: nt,
            num_heads: c.attn_heads as u32,
            heads_per_kv: (c.attn_heads / c.kv_heads) as u32,
            head_dim: c.head_dim as u32,
            kv_dim: kvd as u32,
            kv_start: self.pos as u32,
            scale: 1.0 / (c.head_dim as f32).sqrt(),
        }));
        steps.push(matvec("nh.attn.o_proj", a.o, bu.attn, bu.block, qd, c.hidden, nt));
        steps.push(Step::F(FamOp::Add { dst: bu.h, src: bu.block, n: nt * c.hidden as u32 }));
    }

    /// The MoE block of layer `l` on `n` rows of `normed` into `h`.
    ///
    /// One wait per layer: the router logits (the steps queued so far
    /// run with the router). Then, not waited, the shared expert, the
    /// rows gathered and the experts the hot tier holds (bound in place
    /// on Metal) run while the other experts are read into the staging;
    /// those, the scatter-add and the residual stay queued and run with
    /// the next layer's command buffer. A chunk that misses more experts
    /// than the staging holds waits once more per extra batch.
    fn moe_layer(
        &mut self,
        b: &mut B,
        l: usize,
        n: usize,
        experts: &ExpertFiles,
        io_pool: &rayon::ThreadPool,
        steps: &mut Vec<Step>,
    ) -> Result<()> {
        let c = self.cfg.clone();
        let (h, k, ne, si) = (c.hidden, c.top_k, c.num_experts, c.shared_intermediate);
        let nt = n as u32;
        // Decode reads the next MoE layer's guessed experts ahead.
        let ahead = n == 1 && self.pf.max > 0;
        let next = if ahead { self.next_moe[l] } else { None };
        let Mixer::Moe(m) = &self.w.layers[l].mixer else { unreachable!("layer {l} is MoE") };
        let bu = &self.bufs;
        steps.push(matvec("nh.moe.router", m.router, bu.normed, bu.router, h, ne, nt));
        steps.push(Step::G(Op::ZeroBuffer { label: "nh.moe.out_sum_zero", buf: t(bu.out_sum), n_bytes: nt * h as u32 * 4 }));
        if let Some(ln) = next {
            // The next MoE layer's norm and router on this layer's input.
            let Mixer::Moe(mn) = &self.w.layers[ln].mixer else { unreachable!("layer {ln} is MoE") };
            steps.push(Step::G(Op::RmsNormBf16NTokens {
                label: "nh.moe.guess_norm",
                x: t(bu.h),
                weight_off: self.w.layers[ln].norm,
                out: t(bu.g_normed),
                dim: h as u32,
                n_tokens: 1,
                eps: c.eps,
            }));
            steps.push(matvec("nh.moe.guess_router", mn.router, bu.g_normed, bu.g_router, h, ne, 1));
        }
        self.flush(b, steps, "nh.moe.router")?;
        let logits = download(b, self.bufs.router, n * ne)?;
        let (mut idx, mut wts) = (vec![0i32; n * k], vec![0.0f32; n * k]);
        let Mixer::Moe(m) = &self.w.layers[l].mixer else { unreachable!() };
        route_sigmoid(&logits, &m.bias, n, k, c.routed_scaling, &mut idx, &mut wts);
        if ahead {
            if let Some((gl, g)) = self.pf.guess.take() {
                if gl == l {
                    experts.counters().record_guess(Guesser::CrossLayer, k as u64, guess_overlap(&g, &idx));
                }
            }
        }
        // The next layer's guess: its top-k, the strongest not in the
        // hot tier read ahead.
        let mut ahead_read: Option<(usize, Vec<usize>)> = None;
        if let Some(ln) = next {
            let gl = download(b, self.bufs.g_router, ne)?;
            let Mixer::Moe(mn) = &self.w.layers[ln].mixer else { unreachable!() };
            let (mut gi, mut gw) = (vec![0i32; k], vec![0.0f32; k]);
            route_sigmoid(&gl, &mn.bias, 1, k, c.routed_scaling, &mut gi, &mut gw);
            let hot = experts.hot_tier();
            let read: Vec<usize> = gi
                .iter()
                .map(|&e| e as usize)
                .filter(|&e| !hot.is_some_and(|t| t.contains(ln, e)))
                .take(self.pf.max)
                .collect();
            self.pf.guess = Some((ln, gi));
            ahead_read = Some((ln, read));
        }
        let bk = build_expert_buckets(&idx, &wts, n, k, ne);
        let nb = bk.expert_ids.len();
        for bi in 0..nb {
            experts.record_pick(l, bk.expert_ids[bi] as usize, bk.offsets[bi + 1] - bk.offsets[bi]);
        }
        let kind = if n > 1 { ReadKind::Prefill } else { ReadKind::Demand };
        let es = self.expert_size;
        let sp = self.staging_ptr(b)?;
        // Each bucket's weights: a hot-tier slot bound in place (looked
        // up before any read below can admit over it; the lookup pins
        // the slot for this pass), else a staging slot.
        let mut hot_at: Vec<Option<(u32, u64)>> = vec![None; nb];
        let hot = if B::BINDS_EXT { experts.hot_tier() } else { None };
        if let Some(hot) = hot {
            for (bi, at) in hot_at.iter_mut().enumerate() {
                if let Some((buf, off)) = hot.lookup(l, bk.expert_ids[bi] as usize) {
                    *at = Some((b.fam_ext(&self.fam, buf), off));
                    if kind == ReadKind::Prefill {
                        experts.counters().record_prefill_hot(l, 1);
                    }
                }
            }
        }
        // Experts read ahead for this layer: done ones run early, the
        // ones still in flight after this layer's own reads.
        let set = self.moe_ord[l] % 2;
        let mut ready: Vec<(usize, usize)> = Vec::new();
        let mut pending: Vec<(usize, usize)> = Vec::new();
        if ahead {
            for bi in (0..nb).filter(|&bi| hot_at[bi].is_none()) {
                match self.pf.lookup(set, l, bk.expert_ids[bi] as usize) {
                    Ahead::Ready(s) => ready.push((bi, s)),
                    Ahead::Pending(i) => pending.push((bi, i)),
                    Ahead::No => {}
                }
            }
        }
        let rows = bk.offsets[nb];
        upload(b, self.bufs.b_tok, &bk.token_idx[..rows as usize])?;
        upload(b, self.bufs.b_wts, &bk.weights[..rows as usize])?;
        let Mixer::Moe(m) = &self.w.layers[l].mixer else { unreachable!() };
        let bu = &self.bufs;
        steps.push(matvec("nh.moe.shared_up", m.up, bu.normed, bu.s_up, h, si, nt));
        steps.push(Step::F(FamOp::Relu2 { v: bu.s_up, off: 0, n: nt * si as u32 }));
        steps.push(matvec("nh.moe.shared_down", m.down, bu.s_up, bu.s_down, si, h, nt));
        steps.push(Step::F(FamOp::GatherRows { src: bu.normed, idx: bu.b_tok, dst: bu.b_in, width: h as u32, n_rows: rows }));
        for (bi, at) in hot_at.iter().enumerate() {
            if let Some((x, off)) = *at {
                self.expert_steps(&bk.offsets, bi, ExpertSrc::Ext(x), off, steps);
            }
        }
        let staging = ExpertSrc::Pool(self.bufs.staging);
        for &(bi, s) in &ready {
            self.expert_steps(&bk.offsets, bi, staging, (s * es) as u64, steps);
        }
        run_steps_nowait(b, &self.fam, steps, "nh.moe.early")?;
        steps.clear();
        let is_ahead = |bi: usize| ready.iter().chain(&pending).any(|&(x, _)| x == bi);
        let misses: Vec<usize> = (0..nb).filter(|&bi| hot_at[bi].is_none() && !is_ahead(bi)).collect();
        for (i, batch) in misses.chunks(self.slots).enumerate() {
            if i > 0 {
                // The previous batch reads the staging.
                self.flush(b, steps, "nh.moe.experts")?;
            }
            let ids: Vec<usize> = batch.iter().map(|&bi| bk.expert_ids[bi] as usize).collect();
            tmark("io_start");
            // SAFETY: the staging's first `ids.len()` slots (at most
            // top-k in decode, below every read-ahead slot); no GPU work
            // in flight reads them (the last wait was this layer's
            // router or the previous batch).
            let s = unsafe { std::slice::from_raw_parts_mut(sp, ids.len() * es) };
            io_pool.install(|| {
                s.par_chunks_mut(es).zip(ids.par_iter()).try_for_each(|(dst, &e)| {
                    if hot.is_some() {
                        // Looked up above: a miss.
                        experts.read_expert_disk_as(kind, l, e, dst)
                    } else {
                        experts.read_expert_as(kind, l, e, dst)
                    }
                })
            })?;
            tmark("io_end");
            for (slot, &bi) in batch.iter().enumerate() {
                self.expert_steps(&bk.offsets, bi, staging, (slot * es) as u64, steps);
            }
        }
        // This layer's own reads are done: start the next layer's, then
        // take the read ahead still in flight.
        self.issue_ahead(ahead_read.take(), sp, experts, io_pool);
        for &(bi, e) in &pending {
            let Some(s) = self.pf.wait(set, e) else {
                return Err(NhEngineError::Other(format!("layer {l}: read ahead of expert {} failed", bk.expert_ids[bi])));
            };
            self.expert_steps(&bk.offsets, bi, staging, (s * es) as u64, steps);
        }
        if ahead {
            experts.counters().record_decode_layer(l, 0, (ready.len() + pending.len()) as u64);
        }
        let bu = &self.bufs;
        let nh = nt * h as u32;
        steps.push(Step::F(FamOp::ScatterAdd {
            src: bu.b_out,
            idx: bu.b_tok,
            wts: bu.b_wts,
            dst: bu.out_sum,
            width: h as u32,
            n_rows: rows,
        }));
        steps.push(Step::F(FamOp::Add { dst: bu.out_sum, src: bu.s_down, n: nh }));
        steps.push(Step::F(FamOp::Add { dst: bu.h, src: bu.out_sum, n: nh }));
        if stage_split() {
            self.flush(b, steps, "nh.moe.experts")?;
        }
        Ok(())
    }

    /// The staging's bytes (a pool buffer allocated with the engine:
    /// the address holds for its life).
    fn staging_ptr(&self, b: &mut B) -> Result<*mut u8> {
        b.pool_mut()
            .with_bytes_mut(self.bufs.staging, |s: &mut [u8]| s.as_mut_ptr())
            .map_err(|e| NhEngineError::Other(format!("staging: {e}")))
    }

    /// Start reading `read` = `(layer, experts)` ahead into that layer's
    /// set of slots (after the top-k demand slots).
    fn issue_ahead(&mut self, read: Option<(usize, Vec<usize>)>, sp: *mut u8, experts: &ExpertFiles, io_pool: &rayon::ThreadPool) {
        let Some((ln, ids)) = read else { return };
        let set = self.moe_ord[ln] % 2;
        let base = self.cfg.top_k + set * self.pf.max;
        // The CPU backend's buffers are no shared memory: wait here.
        self.pf.issue(set, ln, ids, base, sp, self.expert_size, experts, io_pool, !B::BINDS_EXT);
    }

    /// `down(relu²(up(rows)))` of bucket `bi` (rows `offsets[bi] ..
    /// offsets[bi + 1]` of `b_in` into `b_out`), its weights at byte
    /// `base` of `src`.
    fn expert_steps(&self, offsets: &[u32], bi: usize, src: ExpertSrc, base: u64, steps: &mut Vec<Step>) {
        let (h, mi) = (self.cfg.hidden, self.cfg.moe_intermediate);
        let (up, down) = (self.layout.offsets(0), self.layout.offsets(1));
        let bu = &self.bufs;
        let (a0, a1) = (offsets[bi] as usize, offsets[bi + 1] as usize);
        let rows = (a1 - a0) as u32;
        steps.push(Step::F(FamOp::ExpertMatvec {
            base: src,
            w_off: base + up.0 as u64,
            s_off: base + up.1 as u64,
            b_off: base + up.2 as u64,
            input: bu.b_in,
            input_off: (a0 * h * 4) as u64,
            output: bu.b_mid,
            output_off: (a0 * mi * 4) as u64,
            in_dim: h as u32,
            out_dim: mi as u32,
            n_tokens: rows,
        }));
        steps.push(Step::F(FamOp::Relu2 { v: bu.b_mid, off: (a0 * mi) as u32, n: rows * mi as u32 }));
        steps.push(Step::F(FamOp::ExpertMatvec {
            base: src,
            w_off: base + down.0 as u64,
            s_off: base + down.1 as u64,
            b_off: base + down.2 as u64,
            input: bu.b_mid,
            input_off: (a0 * mi * 4) as u64,
            output: bu.b_out,
            output_off: (a0 * h * 4) as u64,
            in_dim: mi as u32,
            out_dim: h as u32,
            n_tokens: rows,
        }));
    }

    // --- Snapshots -----------------------------------------------------------

    pub fn state_size(&self) -> usize {
        state_size_fmt(self.pos, self.kv_fmt)
    }

    /// The sequence state's buffers in snapshot order with their bytes
    /// at position `pos`: per layer the Mamba conv + scan state, or the
    /// attention layer's `pos` K and V rows (MoE layers carry none);
    /// with `kv` false, the Mamba state only.
    fn state_parts(&self, pos: usize, kv: bool) -> Vec<(FBuf, usize)> {
        let c = &self.cfg;
        let mut parts = Vec::with_capacity(2 * self.layers.len());
        for lb in &self.layers {
            match *lb {
                LayerBufs::Mamba { conv, ssm } => {
                    parts.push((conv, 4 * c.conv_state_len()));
                    parts.push((ssm, 4 * c.ssm_state_len()));
                }
                LayerBufs::Attn { k_cache, v_cache } if kv => {
                    parts.push((k_cache, pos * kv_row_bytes(self.kv_fmt)));
                    parts.push((v_cache, pos * kv_row_bytes(self.kv_fmt)));
                }
                LayerBufs::Attn { .. } | LayerBufs::Moe => {}
            }
        }
        parts
    }

    /// Copy `parts` out of the pool into `buf` in order, in place (no
    /// host copy of the state: at 32K tokens one is 0.4 GiB).
    fn download_parts(b: &B, parts: &[(FBuf, usize)], buf: &mut [u8]) -> Result<usize> {
        let mut o = 0;
        for &(id, n) in parts {
            b.pool().download(id, &mut buf[o..o + n]).map_err(|e| NhEngineError::Other(format!("download: {e}")))?;
            o += n;
        }
        Ok(o)
    }

    fn upload_parts(b: &mut B, parts: &[(FBuf, usize)], buf: &[u8]) -> Result<usize> {
        let mut o = 0;
        for &(id, n) in parts {
            b.pool_mut().upload(id, &buf[o..o + n]).map_err(|e| NhEngineError::Other(format!("upload: {e}")))?;
            o += n;
        }
        Ok(o)
    }

    /// Serialize the sequence state (`NHS1`): magic, version,
    /// position, layer count (v2: then the [`KvFormat`] code), then per
    /// layer the Mamba conv + scan state, or the attention layer's `pos`
    /// K and V rows as stored (MoE layers carry none). Written straight
    /// into `buf`. f32 KV writes v1, unchanged.
    pub fn state_save(&self, b: &B, buf: &mut [u8]) -> Result<usize> {
        let need = self.state_size();
        if buf.len() < need {
            return Err(SnapErr::BufferTooSmall { need, got: buf.len() }.into());
        }
        buf[0..4].copy_from_slice(&NH_STATE_MAGIC.to_le_bytes());
        let hd = state_header(self.kv_fmt);
        let version = if hd == HEADER { NH_STATE_VERSION } else { NH_STATE_VERSION_FMT };
        buf[4..8].copy_from_slice(&version.to_le_bytes());
        buf[8..12].copy_from_slice(&(self.pos as u32).to_le_bytes());
        buf[12..16].copy_from_slice(&(self.layers.len() as u32).to_le_bytes());
        if hd > HEADER {
            buf[16..20].copy_from_slice(&self.kv_fmt.code().to_le_bytes());
        }
        let n = hd + Self::download_parts(b, &self.state_parts(self.pos, true), &mut buf[hd..need])?;
        debug_assert_eq!(n, need);
        Ok(n)
    }

    /// Restore a [`Self::state_save`] snapshot. Checks the header and
    /// the length before changing anything, then uploads from `buf` in
    /// place.
    pub fn state_load(&mut self, b: &mut B, buf: &[u8]) -> Result<()> {
        let u32_at = |o: usize| -> Result<u32> {
            buf.get(o..o + 4)
                .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
                .ok_or(NhEngineError::Snapshot(SnapErr::Truncated { layer: 0, need: o + 4, got: buf.len() }))
        };
        let magic = u32_at(0)?;
        if magic != NH_STATE_MAGIC {
            return Err(SnapErr::BadMagic { got: magic, want: NH_STATE_MAGIC }.into());
        }
        let version = u32_at(4)?;
        let want_version = if self.kv_fmt == KvFormat::F32 { NH_STATE_VERSION } else { NH_STATE_VERSION_FMT };
        let snap_fmt = match version {
            NH_STATE_VERSION => KvFormat::F32.code(),
            NH_STATE_VERSION_FMT => u32_at(16)?,
            _ => return Err(SnapErr::BadVersion { got: version, want: want_version }.into()),
        };
        if snap_fmt != self.kv_fmt.code() {
            return Err(SnapErr::ShapeMismatch { field: "kv_format", got: snap_fmt, want: self.kv_fmt.code() }.into());
        }
        let pos = u32_at(8)? as usize;
        let n_layers = u32_at(12)?;
        if n_layers as usize != self.layers.len() {
            return Err(SnapErr::ShapeMismatch { field: "num_layers", got: n_layers, want: self.layers.len() as u32 }
                .into());
        }
        if pos > self.n_ctx {
            return Err(SnapErr::LenOverflow { layer: 0, len: pos as i32, max: self.n_ctx }.into());
        }
        let need = state_size_fmt(pos, self.kv_fmt);
        if buf.len() < need {
            return Err(SnapErr::Truncated { layer: 0, need, got: buf.len() }.into());
        }
        let parts = self.state_parts(pos, true);
        Self::upload_parts(b, &parts, &buf[state_header(self.kv_fmt)..need])?;
        // Every K / V row below `pos` was rewritten.
        self.rewind_pending = false;
        self.kv_written_from(0);
        self.pos = pos;
        Ok(())
    }

    /// [`Self::state_save`] streamed to `w`: the same bytes, each part
    /// written straight from its GPU buffer (shared storage), so no
    /// host copy of the state is made. Returns the bytes written.
    pub fn state_write(&self, b: &mut B, w: &mut dyn std::io::Write) -> std::io::Result<u64> {
        let hd = state_header(self.kv_fmt);
        let mut head = [0u8; HEADER + 4];
        head[0..4].copy_from_slice(&NH_STATE_MAGIC.to_le_bytes());
        let version = if hd == HEADER { NH_STATE_VERSION } else { NH_STATE_VERSION_FMT };
        head[4..8].copy_from_slice(&version.to_le_bytes());
        head[8..12].copy_from_slice(&(self.pos as u32).to_le_bytes());
        head[12..16].copy_from_slice(&(self.layers.len() as u32).to_le_bytes());
        if hd > HEADER {
            head[16..20].copy_from_slice(&self.kv_fmt.code().to_le_bytes());
        }
        w.write_all(&head[..hd])?;
        let mut n = hd as u64;
        for (id, len) in self.state_parts(self.pos, true) {
            b.pool_mut().with_bytes_mut(id, |bytes| w.write_all(&bytes[..len]))
                .map_err(|e| std::io::Error::other(format!("state buffer: {e}")))??;
            n += len as u64;
        }
        Ok(n)
    }

    /// Restore a [`Self::state_save`] / [`Self::state_write`] snapshot
    /// from `r`, each part read straight into its GPU buffer (no host
    /// copy). The header is checked before anything changes; a read
    /// that fails after it leaves the sequence reset to empty.
    pub fn state_read(&mut self, b: &mut B, r: &mut dyn std::io::Read) -> std::io::Result<()> {
        let bad = |e: SnapErr| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string());
        let mut head = [0u8; HEADER + 4];
        r.read_exact(&mut head[..HEADER])?;
        let u32_at = |head: &[u8], o: usize| u32::from_le_bytes(head[o..o + 4].try_into().unwrap());
        if u32_at(&head, 0) != NH_STATE_MAGIC {
            return Err(bad(SnapErr::BadMagic { got: u32_at(&head, 0), want: NH_STATE_MAGIC }));
        }
        let want_version = if self.kv_fmt == KvFormat::F32 { NH_STATE_VERSION } else { NH_STATE_VERSION_FMT };
        let snap_fmt = match u32_at(&head, 4) {
            NH_STATE_VERSION => KvFormat::F32.code(),
            NH_STATE_VERSION_FMT => {
                r.read_exact(&mut head[HEADER..])?;
                u32_at(&head, HEADER)
            }
            got => return Err(bad(SnapErr::BadVersion { got, want: want_version })),
        };
        if snap_fmt != self.kv_fmt.code() {
            return Err(bad(SnapErr::ShapeMismatch { field: "kv_format", got: snap_fmt, want: self.kv_fmt.code() }));
        }
        let u32_at = |o: usize| u32_at(&head, o);
        let (pos, n_layers) = (u32_at(8) as usize, u32_at(12));
        if n_layers as usize != self.layers.len() {
            return Err(bad(SnapErr::ShapeMismatch { field: "num_layers", got: n_layers, want: self.layers.len() as u32 }));
        }
        if pos > self.n_ctx {
            return Err(bad(SnapErr::LenOverflow { layer: 0, len: pos as i32, max: self.n_ctx }));
        }
        let mut res = Ok(());
        for (id, len) in self.state_parts(pos, true) {
            res = b.pool_mut().with_bytes_mut(id, |bytes| r.read_exact(&mut bytes[..len]))
                .map_err(|e| std::io::Error::other(format!("state buffer: {e}")))
                .and_then(|x| x);
            if res.is_err() {
                break;
            }
        }
        if let Err(e) = res {
            // Some buffers hold the file's bytes, some the old state.
            let _ = self.reset(b);
            self.kv_written_from(0);
            return Err(e);
        }
        self.rewind_pending = false;
        self.kv_written_from(0);
        self.pos = pos;
        Ok(())
    }

    // --- Checkpoints ---------------------------------------------------------

    /// Record that K / V rows from `from` on are rewritten (the first
    /// write after the position moved back).
    fn kv_written_from(&mut self, from: usize) {
        if self.rewinds.len() == MAX_REWINDS {
            self.rewinds.pop_front();
            self.rewind_base += 1;
        }
        self.rewinds.push_back(from);
    }

    /// The rewind count so far (a checkpoint's epoch).
    fn epoch(&self) -> u64 {
        self.rewind_base + self.rewinds.len() as u64
    }

    /// Whether the K / V rows `0 .. pos` are those of epoch `epoch`:
    /// nothing since then wrote below `pos`.
    fn kv_intact(&self, epoch: u64, pos: usize) -> bool {
        if epoch < self.rewind_base || epoch > self.epoch() {
            return false;
        }
        self.rewinds.iter().skip((epoch - self.rewind_base) as usize).all(|&to| to >= pos)
    }

    pub fn checkpoint_size(&self) -> usize {
        checkpoint_size()
    }

    /// A prefix checkpoint (`NHC1`): the position, the epoch and the
    /// Mamba conv + scan state, not the K / V rows — those stay in the
    /// caches, which only ever append past the position, so they are
    /// still there when [`Self::checkpoint_load`] goes back to it
    /// unless a rewind below it rewrote them. ~48 MiB on the 30B-A3B
    /// at any position (a full [`Self::state_save`] at 32K is 0.42 GiB).
    pub fn checkpoint_save(&self, b: &B, buf: &mut [u8]) -> Result<usize> {
        let need = checkpoint_size();
        if buf.len() < need {
            return Err(SnapErr::BufferTooSmall { need, got: buf.len() }.into());
        }
        buf[0..4].copy_from_slice(&NH_CKPT_MAGIC.to_le_bytes());
        buf[4..8].copy_from_slice(&(self.pos as u32).to_le_bytes());
        buf[8..16].copy_from_slice(&self.epoch().to_le_bytes());
        let n = HEADER + Self::download_parts(b, &self.state_parts(self.pos, false), &mut buf[HEADER..need])?;
        debug_assert_eq!(n, need);
        Ok(n)
    }

    /// Go back to a [`Self::checkpoint_save`] checkpoint. `Ok(false)`
    /// (nothing changed) if its K / V rows were overwritten since: a
    /// pass after a reset or a load wrote below its position (a reset
    /// or load alone does not count).
    pub fn checkpoint_load(&mut self, b: &mut B, buf: &[u8]) -> Result<bool> {
        let need = checkpoint_size();
        if buf.len() < need {
            return Err(SnapErr::Truncated { layer: 0, need, got: buf.len() }.into());
        }
        let magic = u32::from_le_bytes(buf[0..4].try_into().unwrap());
        if magic != NH_CKPT_MAGIC {
            return Err(SnapErr::BadMagic { got: magic, want: NH_CKPT_MAGIC }.into());
        }
        let pos = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
        let epoch = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        if pos > self.n_ctx {
            return Err(SnapErr::LenOverflow { layer: 0, len: pos as i32, max: self.n_ctx }.into());
        }
        if !self.kv_intact(epoch, pos) {
            return Ok(false);
        }
        Self::upload_parts(b, &self.state_parts(pos, false), &buf[HEADER..need])?;
        self.rewind_pending = true;
        self.pos = pos;
        Ok(true)
    }
}

/// Checkpoint magic `NHC1` ([`NhEngine::checkpoint_save`]).
pub const NH_CKPT_MAGIC: u32 = u32::from_le_bytes(*b"NHC1");

/// Rewinds remembered for [`NhEngine::checkpoint_load`]'s check; a
/// checkpoint older than that many counts as overwritten.
const MAX_REWINDS: usize = 4096;

/// Bytes of a [`NhEngine::checkpoint_save`] checkpoint (any position).
pub fn checkpoint_size() -> usize {
    let c = nh_config();
    HEADER + c.count(NhLayer::Mamba) * 4 * (c.conv_state_len() + c.ssm_state_len())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The router against mlx-lm's `group_expert_select` by hand: the
    /// bias changes which experts win, not their weights' source.
    #[test]
    fn route_sigmoid_picks_by_biased_score() {
        let logits = [0.0f32, 2.0, -1.0, 1.0];
        let bias = [0.0f32, 0.0, 3.0, 0.0];
        let (mut idx, mut wts) = ([0i32; 2], [0.0f32; 2]);
        route_sigmoid(&logits, &bias, 1, 2, 2.5, &mut idx, &mut wts);
        assert_eq!(idx, [2, 1]);
        let s = |x: f32| 1.0 / (1.0 + (-x).exp());
        let (a, b) = (s(-1.0), s(2.0));
        assert!((wts[0] - a / (a + b) * 2.5).abs() < 1e-6);
        assert!((wts[1] - b / (a + b) * 2.5).abs() < 1e-6);
    }

    #[test]
    fn state_size_counts_layers() {
        let c = nh_config();
        let m = c.count(NhLayer::Mamba) * 4 * (c.conv_state_len() + c.ssm_state_len());
        assert_eq!(state_size_at(0), HEADER + m);
        assert_eq!(state_size_at(10) - state_size_at(0), c.count(NhLayer::Attn) * 2 * 4 * 10 * c.kv_dim());
    }

    /// K / V bytes per token by format, and the plan: a compact format
    /// adds one shared f32 scratch and keeps everything else.
    #[test]
    fn kv_formats_plan_bytes() {
        let c = nh_config();
        let attn = c.count(NhLayer::Attn);
        assert_eq!(kv_bytes_per_token(KvFormat::F32), attn * 2 * 4 * c.kv_dim());
        assert_eq!(kv_bytes_per_token(KvFormat::F16), attn * 2 * 2 * c.kv_dim());
        assert_eq!(kv_bytes_per_token(KvFormat::Turbo4), attn * 2 * c.kv_heads * (4 + c.head_dim / 2));
        assert_eq!(kv_bytes_per_token(KvFormat::Turbo3), attn * 2 * c.kv_heads * (4 + c.head_dim * 3 / 8));
        let f = plan_bytes(4096, 256, 16, 1 << 20);
        assert_eq!(f, plan_bytes_fmt(4096, 256, 16, 1 << 20, KvFormat::F32, true));
        assert_eq!(f.kv_scratch, 0);
        for fmt in [KvFormat::F16, KvFormat::Turbo4, KvFormat::Turbo3] {
            let p = plan_bytes_fmt(4096, 256, 16, 1 << 20, fmt, false);
            assert_eq!(p.kv, (kv_bytes_per_token(fmt) * 4096) as u64);
            assert_eq!(p.kv_scratch, (2 * 4 * c.kv_dim() * 4096) as u64);
            // Read in place, a compact scratch holds only a pass's rows
            // (not on the tiny model: `nh_attn` needs 8 query heads a KV
            // head).
            let m = plan_bytes_fmt(4096, 256, 16, 1 << 20, fmt, true);
            let rows = if kv_in_place(true, u32::MAX) { 256 } else { 4096 };
            assert_eq!(m.kv_scratch, (2 * 4 * c.kv_dim() * rows) as u64);
            assert_eq!((p.state, p.expert_slots, p.scratch), (f.state, f.expert_slots, f.scratch));
            // (Equal for F16 with 2 attention layers — the tiny model's.)
            assert!(p.total() <= f.total());
            assert_eq!(state_size_fmt(10, fmt) - state_size_fmt(0, fmt), attn * 2 * 10 * kv_row_bytes(fmt));
        }
    }
}
