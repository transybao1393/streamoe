//! End-to-end linear-attention layer forward — Phase 4c.
//!
//! Composes:
//!
//! 1. **Pre-attn input norm** (CPU `rms_norm`)
//! 2. **4 batched projection matvecs** (qkv → 12288, z → 8192, beta →
//!    64, alpha → 64) — `dequant_matvec_4bit_v3` against `wf_buf` at
//!    offsets
//! 3. **5 linear-attn fused kernels**: conv1d_step → rms_norm_qk →
//!    compute_decay_beta → gated_delta_net_step → gated_rms_norm
//!    (output staged into `buffers.o_proj_stack`)
//! 4. Hand-off to [`post_attention_tail`] which runs:
//!    - **o_proj** (matvec from `linear_total_value` → HIDDEN_DIM)
//!    - **Residual add + post-attn RMSNorm**
//!    - **MoE router** (gate matvec → CPU softmax/topK/normalize)
//!      + shared-expert gate score matvec
//!    - **Shared expert FFN** (gate / up / SwiGLU / down)
//!    - **K-expert MoE dispatch + combine** via the 9b path
//!      (`gpu_batched_experts_forward`)
//!
//! Output: post-combine HIDDEN_DIM hidden state in `buffers.input`.
//!
//! Mirrors `fused_layer_forward`'s `!is_full` GPU production path
//! (infer.m:4253–~5085), minus the `prev_gpu_combined` fast path and
//! the deferred-experts state machine — for the dump-hook diff this
//! runs synchronously: each command buffer is committed and waited
//! before the next.
//!
//! ## Why one big function
//!
//! Per the plan: the compose is a straight sequence of encode-and-go
//! steps. Splitting it across helpers obscures the data flow without
//! reducing complexity. The function is long but linear; comment
//! markers (`// ── step N: …`) make it scannable.

use metal::{Buffer, CommandBufferRef, ComputePipelineState, MTLSize, NSUInteger};

use crate::riir::range::RangeVec;

/// Process-wide cache for `STREAMMOE_MOE_GATHER_ID`. Routes the
/// batched MoE block through `Op::MoeGatherIdFuse` (the one-
/// dispatch `gather_mm_id.metal` kernel ported from llama.cpp)
/// vs `Op::MoeBatchedPermuteFuse` (the older MLX-vendored
/// `affine_gather_qmm_rhs` path).
///
/// **Default: ON.** Set `STREAMMOE_MOE_GATHER_ID=0` / `false` /
/// `off` to force the old path (kept for diff-oracle and A/B work).
///
/// 2026-05-21: flipped to ON-by-default after engine-level A/B on
/// a3b + 15.7k prefill measured **+11% throughput** (333 → 369.8
/// mean tok/s, n=5, peak-to-peak 0.49%) with no coherence
/// regression (jaccard 0.9469 / 1.0 / 0.9873; cosine ≥0.999973
/// across the three completion prompts in the streammoe_coherence
/// harness).
fn moe_gather_id_enabled() -> bool {
    use std::sync::OnceLock;
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| match std::env::var("STREAMMOE_MOE_GATHER_ID").as_deref() {
        Ok("0") | Ok("false") | Ok("off") => false,
        _ => true,
    })
}

/// Process-wide cache for `STREAMMOE_SDPA_VB`. Routes the full-attn SDPA
/// dispatch through the vB staging kernel instead of the vA direct-device
/// production kernel. Opt-in only — kept for diff-oracle and A/B work.
///
/// **Default: OFF.** Set `STREAMMOE_SDPA_VB=1` / `true` / `on` to use
/// the staging kernel.
pub(in crate::riir) fn sdpa_vb_enabled() -> bool {
    use std::sync::OnceLock;
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        matches!(
            std::env::var("STREAMMOE_SDPA_VB").as_deref(),
            Ok("1") | Ok("true") | Ok("on")
        )
    })
}

/// Process-wide cache for `STREAMMOE_SDPA_GQA`. Controls GQA fold (fold=2)
/// for even `heads_per_kv`.
///
/// **Default: OFF.** Dirty A/B (2026-05-22) showed GQA fold is ~3%
/// slower than unfolded vA on a3b — serializing heads inside each TG
/// costs more in parallelism than it saves in L2 cache reuse. The
/// direct-device kernel isn't bandwidth-bound at the fold boundary.
///
/// Set `STREAMMOE_SDPA_GQA=1` / `true` / `on` to opt into fold=2.
pub(in crate::riir) fn sdpa_gqa_enabled() -> bool {
    use std::sync::OnceLock;
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        matches!(
            std::env::var("STREAMMOE_SDPA_GQA").as_deref(),
            Ok("1") | Ok("true") | Ok("on")
        )
    })
}

/// Process-wide cache for `STREAMMOE_DELTA_NET_VB`. Routes the batched
/// delta-net dispatch through the sequential-recurrent kernel (vB)
/// instead of the chunkwise-parallel production kernel (vA).
///
/// **Default: ON.** Set `STREAMMOE_DELTA_NET_VB=0` / `false` / `off` to
/// fall back to the chunkwise-parallel kernel (vA).
pub(in crate::riir) fn delta_net_vb_enabled() -> bool {
    use std::sync::OnceLock;
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        !matches!(
            std::env::var("STREAMMOE_DELTA_NET_VB").as_deref(),
            Ok("0") | Ok("false") | Ok("off")
        )
    })
}

use crate::riir::attn::gpu_attn::{
    GpuAttnPipelines, encode_attn_scores_batched_into, encode_attn_softmax_batched_into,
    encode_attn_values_batched_into, encode_sigmoid_gate_into,
};
use crate::riir::attn::gpu_linear_attn::{
    LinearAttnPipelines, encode_compute_decay_beta, encode_conv1d_step, encode_delta_net_step,
    encode_gated_rms_norm, encode_rms_norm_qk,
};
use crate::riir::backend::buftype::{
    AlphaStackBuf, AttnInputBuf, AttnOutBuf, BetaGateBuf, BetaStackBuf, BucketActBuf,
    BucketGateBuf, BucketInputBuf, BucketOutBuf, BucketTokenIdxBuf, BucketUpBuf, BucketWeightsBuf,
    ConvOutBuf, ConvStateBuf, DeltaOutBuf, DeltaStateBuf, ExpertBaseBuf, ExpertIndicesBuf,
    GDecayBuf, HiddenBuf, HidsBuf, HtpeBuf, KProjOutBuf, KvCacheKBuf, KvCacheVBuf, LogitsBuf,
    MoeInputBuf, MoeOutSumBuf, OProjOutBuf, QBuf, QGateBuf, QProjOutBuf, QkvStackBuf, ResidualBuf,
    RouterIdxBuf, RouterLogitsBuf, RouterWeightsBuf, SharedFfnActBuf, SharedFfnDownBuf,
    SharedFfnGateBuf, SharedFfnUpBuf, SharedGateBuf, TokenIdsBuf, VProjOutBuf, ValueOutBuf,
    ZStackBuf,
};
use crate::riir::backend::gpu::gpu_ctx::GpuLayerCtx;
use crate::riir::backend::gpu::gpu_matvec::{MatvecPipelines, MatvecSpec, encode_matvec};
use crate::riir::backend::gpu::gpu_norm::{RmsNormBf16Pipelines, encode_rms_norm_bf16_into};
use crate::riir::backend::gpu::metal::{MetalContext, MetalError};
use crate::riir::backend::{Backend, BufId, BufferPool, MetalBufferPool};
use crate::riir::io::expert_io::ExpertFiles;
use crate::riir::io::layer_weight_cache::LayerWeightCache;
use crate::riir::io::mtl_weight_buf::MtlWeightBuf;
use crate::riir::io::weight_file::WeightFile;
use crate::riir::moe::deferred::{
    DeferredError, gpu_batched_experts_begin, gpu_batched_experts_begin_mmap,
};
use crate::riir::moe::expert_forward::{ChainToNormed, ExpertPayload, MoeBuffers};
use crate::riir::moe::moe_router::moe_router_cpu;
use crate::riir::snapshot::state::LinearAttnState;
use crate::riir::variants::{RMS_NORM_EPS, VARIANT, Variant};

/// Errors that can surface during a layer forward (linear or full
/// attention). 4d renamed from `LinearAttnForwardError` once
/// [`post_attention_tail`] became shared between the two paths.
#[derive(Debug, thiserror::Error)]
pub enum LayerForwardError {
    #[error("missing tensor for layer {layer}: {tensor}")]
    MissingTensor { layer: usize, tensor: &'static str },
    #[error("hidden_in must be HIDDEN_DIM={expected} floats, got {actual}")]
    BadHiddenLen { expected: usize, actual: usize },
    #[error("Metal: {0}")]
    Metal(#[from] MetalError),
    #[error("MoE router: {0}")]
    Router(#[from] crate::riir::moe::moe_router::MoeRouterError),
    #[error("expert FFN: {0}")]
    Expert(#[from] crate::riir::moe::expert_forward::ExpertForwardError),
    #[error("expert I/O: {0}")]
    ExpertIo(#[from] crate::riir::io::expert_io::ExpertIoError),
    #[error("RoPE: {0}")]
    Rope(#[from] crate::riir::attn::rope::RopeError),
    #[error("SDPA: {0}")]
    Sdpa(#[from] crate::riir::attn::sdpa::SdpaError),
    #[error("RMSNorm: {0}")]
    RmsNorm(#[from] crate::riir::attn::rms_norm::RmsNormError),
    #[error("deferred experts: {0}")]
    Deferred(#[from] DeferredError),
    #[error("graph: {0}")]
    Graph(#[from] crate::riir::backend::GraphError),
}

/// Backwards-compat alias. `LinearAttnForwardError` was the original
/// name in 4c; 4d generalised it.
pub type LinearAttnForwardError = LayerForwardError;

/// Persistent GPU scratch + recurrence-state buffers needed by the
/// per-layer forward (linear and full attention). Allocated once per
/// [`crate::riir::RsCtx`].
///
/// Renamed from `LinearAttnBuffers` in 4d. Hosts buffers shared across
/// the two attention paths (input/normed/residual/h_mid/output, the
/// 7-slot batch_out, MoE shared FFN scratch) plus path-specific
/// recurrence/cache:
///
/// - Linear-attn: `conv_state`, `delta_state`, `conv_output`,
///   `delta_g_decay`, `delta_beta`, `delta_output`.
/// - Full-attn: `q_proj_out`, `k_out`, `v_out` (the 3 projection
///   outputs read back to host for CPU per-head norm + RoPE + KV
///   append + SDPA).
pub struct LayerForwardBuffers {
    pub input: BufId<HiddenBuf>,
    pub normed: BufId<AttnInputBuf>,
    pub residual: BufId<ResidualBuf>,
    pub h_mid: BufId<ResidualBuf>,
    pub output: BufId<HiddenBuf>,
    // Former `batch_out: [BufId; 7]` — broken into named fields per
    // tag (plan Q7). The original 7 slots were heterogeneous; the
    // array layout was a smell, the named fields make the per-slot
    // role explicit. Slot index ↔ field name mapping:
    //   [0] → q_stack (linear-attn qkv stack)
    //   [1] → z_stack (linear-attn z proj)
    //   [2] → beta_stack
    //   [3] → alpha_stack
    //   [4] → gate_logits (router output, both paths)
    //   [5] → shared_gate (shared-expert gate scalar, both paths)
    //   [6] → o_proj_stack (o_proj input staging; both paths land
    //         attention output here)
    pub q_stack: BufId<QkvStackBuf>,
    pub z_stack: BufId<ZStackBuf>,
    pub beta_stack: BufId<BetaStackBuf>,
    pub alpha_stack: BufId<AlphaStackBuf>,
    pub gate_logits: BufId<RouterLogitsBuf>,
    pub shared_gate: BufId<SharedGateBuf>,
    pub o_proj_stack: BufId<OProjOutBuf>,
    /// Per-linear-layer recurrence state, indexed by linear-layer
    /// index ([`linear_layer_idx_for`]). Holds only the context's
    /// layer range (plan phase 3).
    pub conv_state: RangeVec<BufId<ConvStateBuf>>,
    pub delta_state: RangeVec<BufId<DeltaStateBuf>>,
    /// Scratch for one layer's linear-attn pipeline (reused across
    /// layers).
    pub conv_output: BufId<ConvOutBuf>,
    pub delta_g_decay: BufId<GDecayBuf>,
    pub delta_beta: BufId<BetaGateBuf>,
    pub delta_output: BufId<DeltaOutBuf>,
    /// 1-float scratch for `rms_norm_sum_sq` intermediate.
    pub sum_sq: BufId<HiddenBuf>,
    /// Shared-expert intermediate (SHARED_INTERMEDIATE floats).
    pub shared_gate_out: BufId<SharedFfnGateBuf>,
    pub shared_up_out: BufId<SharedFfnUpBuf>,
    pub shared_act: BufId<SharedFfnActBuf>,
    pub shared_out: BufId<SharedFfnDownBuf>,
    /// Full-attn projection outputs. `q_proj_out` carries the raw
    /// per-head `(q, gate)` interleave (`num_attn_heads * head_dim *
    /// 2` floats); `k_out` / `v_out` carry the `kv_dim` raw outputs
    /// before per-head norm + RoPE + KV append.
    pub q_proj_out: BufId<QProjOutBuf>,
    pub k_out: BufId<KProjOutBuf>,
    pub v_out: BufId<VProjOutBuf>,

    /// Shared scratch for the GPU SDPA fast path. Reused across layers
    /// because SDPA is layer-sequential per token (matches C). Sizes:
    /// - `gpu_attn_q` / `gpu_attn_out` / `gpu_attn_gate`:
    ///   `num_attn_heads * head_dim` floats each
    /// - `gpu_attn_scores`: `num_attn_heads * GPU_KV_SEQ` floats
    pub gpu_attn_q: BufId<QBuf>,
    pub gpu_attn_scores: BufId<HiddenBuf>,
    pub gpu_attn_out: BufId<AttnOutBuf>,
    pub gpu_attn_gate: BufId<QGateBuf>,
}

/// Backwards-compat alias for the original 4c name.
pub type LinearAttnBuffers = LayerForwardBuffers;

/// Run-lifetime scratch BufIds for the batched linear-attn `graph1`
/// (S10b-2 / prefill-arc Phase 3). Allocated once, sized at
/// the context's prefill-chunk token width; every step and every layer reuses
/// these ids. A smaller chunk (or a decode step at `n_tokens = 1`)
/// processes only a prefix — the `*NTokens` Ops stride by the real
/// `n_tokens`.
///
/// Holds *only* the linear-attn-specific intra-`graph1` transients.
/// The graph1→MoE boundary + the MoE block's working set live in the
/// shared [`MoeGraphScratch`]; the cross-layer hidden double-buffer in
/// [`HiddenDoubleBuffer`]. All allocated `persistent = false` — the
/// first producer call `commit_plan`s, which lifetime-colors them down
/// to a small physical set and pins them for the run.
pub struct LinearAttnGraphScratch {
    // Intra-graph1 transients (colorable).
    pub normed: BufId<AttnInputBuf>,
    pub qkv_stack: BufId<QkvStackBuf>,
    pub z_stack: BufId<ZStackBuf>,
    pub beta_stack: BufId<BetaStackBuf>,
    pub alpha_stack: BufId<AlphaStackBuf>,
    pub conv_out_stack: BufId<ConvOutBuf>,
    pub g_decay_stack: BufId<GDecayBuf>,
    pub beta_gate_stack: BufId<BetaGateBuf>,
    pub delta_out_stack: BufId<DeltaOutBuf>,
    pub value_out_stack: BufId<ValueOutBuf>,
    pub o_proj_stack: BufId<OProjOutBuf>,
    pub gate_logits: BufId<RouterLogitsBuf>,
    /// One-time latch: cleared at construction, set by the first
    /// producer call after it `commit_plan`s `graph1`. Gates the
    /// lifetime-coloring pass to run exactly once per run. The MoE
    /// `graph2` has its own latch on [`MoeGraphScratch`].
    pub commit_planned: std::cell::Cell<bool>,
}

impl LinearAttnGraphScratch {
    /// Allocate the `graph1` transients for `chunk`-token prefill
    /// chunks, all `persistent = false` (the first producer call
    /// `commit_plan`s + pins them).
    pub fn new(pool: &mut MetalBufferPool, chunk: usize) -> Self {
        let v = VARIANT;
        // All-full-attention variants (OLMoE) never run graph1 here;
        // keep the slots but don't pay for chunk-wide transients.
        let chunk = if v.has_linear_attn() { chunk } else { 0 };
        let f32_sz = std::mem::size_of::<f32>();
        let hidden = v.hidden_dim;
        let conv = v.linear_conv_dim();
        let total_value = v.linear_total_value();
        let num_v = v.linear_num_v_heads;
        let delta_out = num_v * Variant::LINEAR_VALUE_DIM;
        // Closures over `pool` can only fix one tag-arg per call, so
        // we expand alloc sites inline. `bytes_of` keeps the size
        // computation close to the site for readability.
        let bytes_of = |elems: usize| chunk * elems * f32_sz;
        Self {
            normed: pool
                .alloc(bytes_of(hidden), "lags.normed", false)
                .expect("LinearAttnGraphScratch::new pool alloc"),
            qkv_stack: pool
                .alloc(bytes_of(conv), "lags.qkv_stack", false)
                .expect("LinearAttnGraphScratch::new pool alloc"),
            z_stack: pool
                .alloc(bytes_of(total_value), "lags.z_stack", false)
                .expect("LinearAttnGraphScratch::new pool alloc"),
            beta_stack: pool
                .alloc(bytes_of(num_v), "lags.beta_stack", false)
                .expect("LinearAttnGraphScratch::new pool alloc"),
            alpha_stack: pool
                .alloc(bytes_of(num_v), "lags.alpha_stack", false)
                .expect("LinearAttnGraphScratch::new pool alloc"),
            conv_out_stack: pool
                .alloc(bytes_of(conv), "lags.conv_out_stack", false)
                .expect("LinearAttnGraphScratch::new pool alloc"),
            g_decay_stack: pool
                .alloc(bytes_of(num_v), "lags.g_decay_stack", false)
                .expect("LinearAttnGraphScratch::new pool alloc"),
            beta_gate_stack: pool
                .alloc(bytes_of(num_v), "lags.beta_gate_stack", false)
                .expect("LinearAttnGraphScratch::new pool alloc"),
            delta_out_stack: pool
                .alloc(bytes_of(delta_out), "lags.delta_out_stack", false)
                .expect("LinearAttnGraphScratch::new pool alloc"),
            value_out_stack: pool
                .alloc(bytes_of(total_value), "lags.value_out_stack", false)
                .expect("LinearAttnGraphScratch::new pool alloc"),
            o_proj_stack: pool
                .alloc(bytes_of(hidden), "lags.o_proj_stack", false)
                .expect("LinearAttnGraphScratch::new pool alloc"),
            gate_logits: pool
                .alloc(bytes_of(v.num_experts), "lags.gate_logits", false)
                .expect("LinearAttnGraphScratch::new pool alloc"),
            commit_planned: std::cell::Cell::new(false),
        }
    }
}

/// Cross-layer hidden double-buffer — run-lifetime, orchestrator-owned.
/// Each layer reads `hidden_in` and writes `hidden_out`; the
/// orchestrator swaps the pair between layers. Lifted out of the
/// per-layer scratch (prefill-arc Phase 3) so the attention scratch
/// structs hold only per-layer state, not run-level orchestrator state.
pub struct HiddenDoubleBuffer {
    pub hidden_a: BufId<HiddenBuf>,
    pub hidden_b: BufId<HiddenBuf>,
}

impl HiddenDoubleBuffer {
    /// Allocate the alternating hidden pair for `chunk`-token prefill
    /// chunks, both `persistent = true` (never aliased — they bridge
    /// layers).
    pub fn new(pool: &mut MetalBufferPool, chunk: usize) -> Self {
        let v = VARIANT;
        let bytes = chunk * v.hidden_dim * std::mem::size_of::<f32>();
        Self {
            hidden_a: pool
                .alloc(bytes, "hdb.hidden_a", true)
                .expect("HiddenDoubleBuffer::new pool alloc"),
            hidden_b: pool
                .alloc(bytes, "hdb.hidden_b", true)
                .expect("HiddenDoubleBuffer::new pool alloc"),
        }
    }
}

/// Run-lifetime scratch for the orchestrator's head and tail —
/// owned at run scope, both BufIds `persistent = true`, allocated
/// once by [`Self::new`] (prefill-arc Phase 4).
///
/// - `token_ids` — `[chunk]` i32. The head uploads this
///   step's token ids here for `Op::EmbedGatherNTokens`.
/// - `logits` — `[vocab_size]` f32. The tail's lm-head matvec writes
///   the final logits here, downloaded to the caller's slice.
pub struct HeadTailScratch {
    pub token_ids: BufId<TokenIdsBuf>,
    pub logits: BufId<LogitsBuf>,
}

impl HeadTailScratch {
    /// Allocate the token-id input (`chunk` ids) and logits-output
    /// buffers.
    pub fn new(pool: &mut MetalBufferPool, chunk: usize) -> Self {
        let v = VARIANT;
        let token_ids: BufId<TokenIdsBuf> = pool
            .alloc(chunk * std::mem::size_of::<i32>(), "hts.token_ids", true)
            .expect("HeadTailScratch::new token_ids alloc");
        let logits: BufId<LogitsBuf> = pool
            .alloc(
                v.vocab_size * std::mem::size_of::<f32>(),
                "hts.logits",
                true,
            )
            .expect("HeadTailScratch::new logits alloc");
        Self { token_ids, logits }
    }
}

/// `[chunk, k]` index tables in [`MoeGraphScratch::expert_indices`]:
/// the most expert groups of one layer that can be in flight on the
/// GPU at once (`prefill_overlap_groups` is clamped to it).
pub const MOE_INDEX_SETS: usize = 8;

/// Run-lifetime scratch for the shared MoE block (`graph2`) — the
/// graph1→MoE boundary buffers plus the shared-FFN + permute-fuse
/// working set. One instance, owned by the orchestrator, reused by
/// every layer's MoE block regardless of attention kind (layers run
/// sequentially — no aliasing hazard). Both attention producers
/// receive it as `&MoeGraphScratch` (prefill-arc Phase 3).
///
/// Two `commit_plan` classes:
/// - **graph1→MoE boundary** (`h_mid` … `routing_weights`): written by
///   the attention `graph1`, read by the MoE block. `persistent = true`
///   — never aliased.
/// - **MoE working set** (`shared_ffn_gate` … `expert_indices`):
///   `shared_ffn_gate` … `out_sum` are colorable transients
///   (`persistent = false`); the host-uploaded inputs (`bucket_input`,
///   `bucket_token_idx`, `bucket_weights`, `expert_indices`) are
///   `persistent = true`.
pub struct MoeGraphScratch {
    // Graph1→MoE boundary (persistent, never aliased).
    pub h_mid: BufId<ResidualBuf>,
    pub h_post: BufId<MoeInputBuf>,
    pub shared_gate: BufId<SharedGateBuf>,
    pub routing_indices: BufId<RouterIdxBuf>,
    pub routing_weights: BufId<RouterWeightsBuf>,
    // Shared FFN intermediates (colorable transients).
    pub shared_ffn_gate: BufId<SharedFfnGateBuf>,
    pub shared_up: BufId<SharedFfnUpBuf>,
    pub shared_act: BufId<SharedFfnActBuf>,
    pub shared_down: BufId<SharedFfnDownBuf>,
    // Bucket-flat scratch. Sized for `chunk * k_active`
    // assignments.
    pub bucket_input: BufId<BucketInputBuf>,
    pub bucket_gate: BufId<BucketGateBuf>,
    pub bucket_up: BufId<BucketUpBuf>,
    pub bucket_act: BufId<BucketActBuf>,
    pub bucket_out: BufId<BucketOutBuf>,
    pub bucket_token_idx: BufId<BucketTokenIdxBuf>,
    pub bucket_weights: BufId<BucketWeightsBuf>,
    /// MoE permute-fuse scatter accumulator. `Op::ZeroBuffer` clears
    /// it each layer before `Op::MoeBatchedPermuteFuse` accumulates.
    pub out_sum: BufId<MoeOutSumBuf>,
    /// Pread-mode prefill staging — every expert's 4-bit block packed
    /// contiguously at `expert_size_4bit()` stride, the gather GEMM's
    /// `expert_base`. The producer `read_expert`s each layer's hit
    /// experts into their `expert_id * expert_size` offset before
    /// dispatching the layer's `graph2`. `None` in mmap mode, which
    /// addresses the layer's mmap buffer directly via
    /// `ExpertFiles::mmap_id_for_expert`. The slot is registered as
    /// `BufId<ExpertBaseBuf>` to match the `Op::MoeGatherIdFuse` /
    /// `Op::MoeBatchedPermuteFuse` field type.
    ///
    /// Bounded (`staging_experts < num_experts`): `staging_experts`
    /// slots; `moe_block_forward` stages the layer's routed experts in
    /// groups that fit, compactly (slot `i` = the group's `i`-th
    /// expert), and runs the MoE matmul once per group.
    pub expert_base: Option<BufId<ExpertBaseBuf>>,
    /// Expert slots in `expert_base`: `VARIANT.num_experts` (full
    /// staging, and always in mmap mode) or fewer (bounded,
    /// [`crate::riir::OpenConfig::prefill_staging_experts`]).
    pub staging_experts: usize,
    /// Bytes per expert in `expert_base` / the layer mmap: the
    /// `expert_stride` of the MoE ops (4-bit or packed 3-bit).
    pub expert_stride: u64,
    /// Per-assignment-row expert slot table (`u32`), `chunk *
    /// k_active` wide — the gather kernel's `indices`. Filled per
    /// layer from `buckets`. [`MOE_INDEX_SETS`] such tables back to
    /// back: overlapped expert groups each read their own.
    pub expert_indices: BufId<ExpertIndicesBuf>,
    /// Expert groups per batched MoE layer whose staging overlaps the
    /// GPU ([`crate::riir::OpenConfig::prefill_overlap_groups`]); 0 =
    /// off (stage everything, then compute).
    pub overlap_groups: usize,
    /// **`Op::MoeGatherIdFuse` scratch** — per-expert assignment
    /// count `[n_experts]` u32. Always allocated; only touched by
    /// the new-kernel path. Tiny (~1 KB at n_experts=256).
    pub htpe: BufId<HtpeBuf>,
    /// **`Op::MoeGatherIdFuse` scratch** — per-expert assignment
    /// list `[n_experts, chunk]` i32 (encoded `token*k + slot`).
    /// Always allocated; only touched by the new-kernel path.
    /// `~8 MB` at n_experts=256, chunk=8192. The `bucket_gate` /
    /// `bucket_up` / `bucket_out` slots above are byte-equivalent
    /// to the new path's `gate_mid` / `up_mid` / `down_mid` and
    /// are reused in-place by `Op::MoeGatherIdFuse` via the
    /// unidirectional `From<BucketGateBuf> for BufId<GateMidBuf>`
    /// (etc.) impls in `buftype.rs` — no second allocation; the
    /// `.into()` at the push site documents the path swap.
    pub hids: BufId<HidsBuf>,
    /// One-time latch: cleared at construction, set by the first MoE
    /// block call after it `commit_plan`s `graph2`. `graph2`'s
    /// topology is identical regardless of which attention kind
    /// produced its inputs, so one pass holds for the whole run.
    pub commit_planned: std::cell::Cell<bool>,
    /// Layer-major prefill with full staging: while set,
    /// `moe_block_forward` keeps track of which of the layer's experts
    /// already sit in `expert_base` (`staged`) and stages only the
    /// others, so a layer's later chunks reuse what its earlier chunks
    /// read. Off (the default), every call stages its routed experts.
    pub keep_staged: std::cell::Cell<bool>,
    /// Experts of one layer resident in `expert_base` (full staging,
    /// `keep_staged` only). Cleared by [`Self::forget_staged`] — at the
    /// start of every layer-major window, since the staging buffer is
    /// lent to the hot tier between prefills.
    pub staged: std::cell::RefCell<StagedExperts>,
}

/// Which experts of which layer sit in the full staging buffer
/// ([`MoeGraphScratch::staged`]).
#[derive(Debug, Default)]
pub struct StagedExperts {
    /// The layer the flags describe; `None` = nothing known.
    pub layer: Option<usize>,
    /// `have[e]`: expert `e` of `layer` is in its slot.
    pub have: Vec<bool>,
}

impl MoeGraphScratch {
    /// Forget which experts are staged (the buffer may have been
    /// overwritten since).
    pub fn forget_staged(&self) {
        let mut st = self.staged.borrow_mut();
        st.layer = None;
        st.have.clear();
    }

    /// One more chunk's MoE boundary set for a bounded layer-major
    /// window: its own `h_mid`, `h_post`, shared gate, router ids /
    /// weights and `[chunk, k]` expert rows (`bucket_input`, the
    /// grouped path's `down_mid`), all persistent; every other buffer
    /// (shared-FFN and gather working set, staging, index tables) is
    /// `self`'s. The attention `graph1` of that chunk writes the
    /// boundary buffers, and its rows survive until the chunk's
    /// combine, after every expert group of the layer has run.
    /// [`crate::riir::budget::layer_major_chunk_bytes`] plans it.
    /// Its `commit_planned` latch is never consulted (the window path
    /// latches on the first chunk's scratch).
    pub fn chunk_view(&self, pool: &mut MetalBufferPool, chunk: usize, k_active: usize) -> Self {
        let v = VARIANT;
        let f32_sz = std::mem::size_of::<f32>();
        let chk = |elems: usize| chunk * elems * f32_sz;
        let max_k = crate::riir::moe::expert_forward::MAX_K;
        let e = "MoeGraphScratch::chunk_view pool alloc";
        Self {
            h_mid: pool.alloc(chk(v.hidden_dim), "lm.h_mid", true).expect(e),
            h_post: pool.alloc(chk(v.hidden_dim), "lm.h_post", true).expect(e),
            shared_gate: pool.alloc(chk(1), "lm.shared_gate", true).expect(e),
            routing_indices: pool.alloc(chk(max_k), "lm.routing_indices", true).expect(e),
            routing_weights: pool.alloc(chk(max_k), "lm.routing_weights", true).expect(e),
            bucket_input: pool.alloc(chk(k_active * v.hidden_dim), "lm.down_mid", true).expect(e),
            shared_ffn_gate: self.shared_ffn_gate,
            shared_up: self.shared_up,
            shared_act: self.shared_act,
            shared_down: self.shared_down,
            bucket_gate: self.bucket_gate,
            bucket_up: self.bucket_up,
            bucket_act: self.bucket_act,
            bucket_out: self.bucket_out,
            bucket_token_idx: self.bucket_token_idx,
            bucket_weights: self.bucket_weights,
            out_sum: self.out_sum,
            expert_base: self.expert_base,
            staging_experts: self.staging_experts,
            expert_stride: self.expert_stride,
            expert_indices: self.expert_indices,
            overlap_groups: self.overlap_groups,
            htpe: self.htpe,
            hids: self.hids,
            commit_planned: std::cell::Cell::new(true),
            keep_staged: std::cell::Cell::new(false),
            staged: Default::default(),
        }
    }

    /// Split a layer's routed experts `ids` into those still to stage
    /// and those already in `expert_base` from an earlier chunk of the
    /// same layer ([`Self::keep_staged`]; without it, nothing is
    /// staged yet).
    fn split_staged(&self, layer_idx: usize, ids: &[i32]) -> (Vec<i32>, Vec<usize>) {
        if !self.keep_staged.get() {
            return (ids.to_vec(), Vec::new());
        }
        let mut st = self.staged.borrow_mut();
        if st.layer != Some(layer_idx) {
            st.layer = Some(layer_idx);
            st.have.clear();
            st.have.resize(VARIANT.num_experts, false);
        }
        let (mut todo, mut done) = (Vec::with_capacity(ids.len()), Vec::new());
        for &e in ids {
            if st.have[e as usize] {
                done.push(e as usize);
            } else {
                todo.push(e);
            }
        }
        (todo, done)
    }

    /// Record that `ids` of the layer [`Self::split_staged`] named are
    /// now staged (`ok`), or forget everything (a failed staging may
    /// have left slots half written).
    fn mark_staged(&self, ids: &[i32], ok: bool) {
        if !self.keep_staged.get() {
            return;
        }
        if !ok {
            self.forget_staged();
            return;
        }
        let mut st = self.staged.borrow_mut();
        for &e in ids {
            st.have[e as usize] = true;
        }
    }

    /// Bounded staging: fewer slots than a layer has experts.
    pub fn bounded(&self) -> bool {
        self.expert_base.is_some() && self.staging_experts < VARIANT.num_experts
    }
}

/// Layer-major prefill buffers ([`crate::riir::OpenConfig::layer_major`]):
/// the hidden rows of a window of `chunks` prefill chunks, which
/// carry each chunk from one layer to the next, and with bounded
/// staging a [`MoeGraphScratch::chunk_view`] for every chunk past the
/// first. All persistent. [`crate::riir::budget::layer_major_bytes`]
/// plans them.
pub struct LayerMajorScratch {
    /// `[chunks * chunk, hidden]` f32.
    pub window: BufId<HiddenBuf>,
    /// Chunks per window.
    pub chunks: usize,
    /// Chunks `1..chunks`' MoE boundary sets (bounded staging only;
    /// chunk 0 uses the prefill scratch's own).
    pub moe_chunks: Vec<MoeGraphScratch>,
}

impl LayerMajorScratch {
    /// Allocate for `chunks` chunks of `chunk` tokens next to `moe`.
    pub fn new(pool: &mut MetalBufferPool, moe: &MoeGraphScratch, chunk: usize, chunks: usize) -> Self {
        let v = VARIANT;
        let window = pool
            .alloc(chunks * chunk * v.hidden_dim * std::mem::size_of::<f32>(), "lm.window", true)
            .expect("LayerMajorScratch::new pool alloc");
        let moe_chunks = if moe.bounded() {
            (1..chunks).map(|_| moe.chunk_view(pool, chunk, v.num_experts_per_tok)).collect()
        } else {
            Vec::new()
        };
        Self { window, chunks, moe_chunks }
    }
}

impl MoeGraphScratch {
    /// Allocate the MoE-block scratch for `chunk`-token prefill chunks. The shared-
    /// FFN intermediates are `persistent = false` (the first MoE block
    /// call `commit_plan`s + pins them); the boundary buffers +
    /// host-uploaded inputs are `persistent = true`. `k_active` sizes
    /// the bucket-flat buffers. `mode == Pread` additionally allocates
    /// the `num_experts * expert_size_4bit()` staging buffer that the
    /// prefill gather kernel reads from (mmap mode addresses the
    /// per-layer mmap buffer directly instead).
    pub fn new(
        pool: &mut MetalBufferPool,
        k_active: usize,
        mode: crate::riir::io::expert_io_mode::ExpertIoMode,
        chunk: usize,
        expert_size: usize,
    ) -> Self {
        Self::new_with_staging(pool, k_active, mode, chunk, expert_size, VARIANT.num_experts)
    }

    /// [`Self::new`] with `staging_experts` pread staging slots
    /// (`num_experts` = full staging; see
    /// [`crate::riir::budget::staging_experts`]).
    pub fn new_with_staging(
        pool: &mut MetalBufferPool,
        k_active: usize,
        mode: crate::riir::io::expert_io_mode::ExpertIoMode,
        chunk: usize,
        expert_size: usize,
        staging_experts: usize,
    ) -> Self {
        let v = VARIANT;
        let staging_experts = if mode.is_pread() { staging_experts.min(v.num_experts) } else { v.num_experts };
        let f32_sz = std::mem::size_of::<f32>();
        let hidden = v.hidden_dim;
        let shared_inter = v.shared_intermediate;
        let moe_inter = v.moe_intermediate;
        let chk = |elems: usize| chunk * elems * f32_sz;
        // Bucket-flat buffers hold `chunk * k_active` assignments.
        let bkt = |per: usize| chunk * k_active * per * f32_sz;
        let max_k = crate::riir::moe::expert_forward::MAX_K;
        // Colorable transients first (`persistent = false`).
        let shared_ffn_gate: BufId<SharedFfnGateBuf> = pool
            .alloc(chk(shared_inter), "mgs.shared_ffn_gate", false)
            .expect("MoeGraphScratch::new pool alloc");
        let shared_up: BufId<SharedFfnUpBuf> = pool
            .alloc(chk(shared_inter), "mgs.shared_up", false)
            .expect("MoeGraphScratch::new pool alloc");
        let shared_act: BufId<SharedFfnActBuf> = pool
            .alloc(chk(shared_inter), "mgs.shared_act", false)
            .expect("MoeGraphScratch::new pool alloc");
        // No shared expert (OLMoE): graph2 never touches the shared
        // FFN, so its `[chunk, hidden]` output slot stays empty too.
        let shared_down_elems = if v.has_shared_expert() { hidden } else { 0 };
        let shared_down: BufId<SharedFfnDownBuf> = pool
            .alloc(chk(shared_down_elems), "mgs.shared_down", false)
            .expect("MoeGraphScratch::new pool alloc");
        let bucket_gate: BufId<BucketGateBuf> = pool
            .alloc(chk(k_active * moe_inter), "mgs.bucket_gate", false)
            .expect("MoeGraphScratch::new pool alloc");
        let bucket_up: BufId<BucketUpBuf> = pool
            .alloc(chk(k_active * moe_inter), "mgs.bucket_up", false)
            .expect("MoeGraphScratch::new pool alloc");
        let bucket_act: BufId<BucketActBuf> = pool
            .alloc(chk(k_active * moe_inter), "mgs.bucket_act", false)
            .expect("MoeGraphScratch::new pool alloc");
        let bucket_out: BufId<BucketOutBuf> = pool
            .alloc(chk(k_active * hidden), "mgs.bucket_out", false)
            .expect("MoeGraphScratch::new pool alloc");
        let out_sum: BufId<MoeOutSumBuf> = pool
            .alloc(chk(hidden), "mgs.out_sum", false)
            .expect("MoeGraphScratch::new pool alloc");

        // Pinned buffers (`persistent = true`) — graph1→MoE boundary
        // and host-uploaded inputs.
        let h_mid: BufId<ResidualBuf> = pool
            .alloc(chk(hidden), "mgs.h_mid", true)
            .expect("MoeGraphScratch::new pool alloc");
        let h_post: BufId<MoeInputBuf> = pool
            .alloc(chk(hidden), "mgs.h_post", true)
            .expect("MoeGraphScratch::new pool alloc");
        let shared_gate: BufId<SharedGateBuf> = pool
            .alloc(chk(1), "mgs.shared_gate", true)
            .expect("MoeGraphScratch::new pool alloc");
        let routing_indices: BufId<RouterIdxBuf> = pool
            .alloc(chk(max_k), "mgs.routing_indices", true)
            .expect("MoeGraphScratch::new pool alloc");
        let routing_weights: BufId<RouterWeightsBuf> = pool
            .alloc(chk(max_k), "mgs.routing_weights", true)
            .expect("MoeGraphScratch::new pool alloc");
        let bucket_input: BufId<BucketInputBuf> = pool
            .alloc(bkt(hidden), "mgs.bucket_input", true)
            .expect("MoeGraphScratch::new pool alloc");
        let bucket_token_idx: BufId<BucketTokenIdxBuf> = pool
            .alloc(chunk * k_active * f32_sz, "mgs.bucket_token_idx", true)
            .expect("MoeGraphScratch::new pool alloc");
        let bucket_weights: BufId<BucketWeightsBuf> = pool
            .alloc(chunk * k_active * f32_sz, "mgs.bucket_weights", true)
            .expect("MoeGraphScratch::new pool alloc");
        // `MOE_INDEX_SETS` tables, one per expert group in flight
        // when staging overlaps the GPU (`prefill_overlap_groups`).
        let expert_indices: BufId<ExpertIndicesBuf> = pool
            .alloc(
                MOE_INDEX_SETS * chunk * k_active * std::mem::size_of::<u32>(),
                "mgs.expert_indices",
                true,
            )
            .expect("MoeGraphScratch::new pool alloc");
        // One staging buffer holding every expert's block at
        // `expert_size` stride. Allocated only in `Pread` mode
        // (the prefill gather GEMM reads from here instead of the
        // layer mmap); `Mmap` mode addresses the per-layer mmap
        // buffer directly. Persistent so the layer loop can rewrite
        // its hit experts in place without `commit_plan` coloring
        // them under us.
        let expert_base: Option<BufId<ExpertBaseBuf>> = if mode.is_pread() {
            Some(
                pool.alloc(
                    staging_experts * expert_size,
                    "mgs.expert_base",
                    true,
                )
                .expect("MoeGraphScratch::new pool alloc (expert_base)"),
            )
        } else {
            None
        };
        // `Op::MoeGatherIdFuse` scratch — sized for the max chunk
        // width. Persistent because the new kernel's map0 + matmul
        // dispatches assume these buffers don't get colored under
        // them by `commit_plan`. `htpe` is small (~1 KB); `hids`
        // is `n_experts * chunk * 4` bytes.
        let n_experts = v.num_experts.max(1);
        let htpe: BufId<HtpeBuf> = pool
            .alloc(n_experts * std::mem::size_of::<u32>(), "mgs.htpe", true)
            .expect("MoeGraphScratch::new pool alloc");
        let hids: BufId<HidsBuf> = pool
            .alloc(
                n_experts * chunk * std::mem::size_of::<i32>(),
                "mgs.hids",
                true,
            )
            .expect("MoeGraphScratch::new pool alloc");
        Self {
            h_mid,
            h_post,
            shared_gate,
            routing_indices,
            routing_weights,
            shared_ffn_gate,
            shared_up,
            shared_act,
            shared_down,
            bucket_input,
            bucket_gate,
            bucket_up,
            bucket_act,
            bucket_out,
            bucket_token_idx,
            bucket_weights,
            out_sum,
            expert_indices,
            overlap_groups: 0,
            expert_base,
            staging_experts,
            expert_stride: expert_size as u64,
            htpe,
            hids,
            commit_planned: std::cell::Cell::new(false),
            keep_staged: std::cell::Cell::new(false),
            staged: Default::default(),
        }
    }
}

impl LayerForwardBuffers {
    /// Allocate every per-layer / per-step buffer as a persistent BufId
    /// in the graph-mode pool. `pool.alloc` zero-fills under the hood,
    /// so the recurrence buffers (`conv_state` / `delta_state`) start
    /// at zero — matching the C `metal_setup` calloc semantics.
    pub fn new(pool: &mut MetalBufferPool) -> Self {
        Self::new_for_range(pool, 0..VARIANT.num_layers)
    }

    /// Per-step buffers for one more token of decode with T tokens: its
    /// own input / normed / projection / router scratch, and `main`'s
    /// recurrence state (the tokens of one pass advance the same state,
    /// in order). Callers refresh `conv_state` / `delta_state` from the
    /// live set before each pass — a request switch swaps them.
    pub fn new_step_set(pool: &mut MetalBufferPool, main: &Self) -> Self {
        let mut s = Self::new_for_range(pool, 0..0);
        s.conv_state = main.conv_state.clone();
        s.delta_state = main.delta_state.clone();
        s
    }

    /// [`Self::new`] allocating recurrence state only for the
    /// linear-attn layers in `range` (plan phase 3).
    pub fn new_for_range(pool: &mut MetalBufferPool, range: std::ops::Range<usize>) -> Self {
        let v = VARIANT;
        let f32_bytes = |n: usize| n * std::mem::size_of::<f32>();
        let q_dim_full = v.num_attn_heads * v.head_dim;
        let q_proj_dim_full = v.q_proj_dim();
        let kv_dim_full = v.num_kv_heads * v.head_dim;
        // The former `batch_out[6]` "o_proj input" slot has to fit
        // either the linear-attn (`linear_total_value`) or full-attn
        // (`q_dim_full`) attention output. Pick max so either fits.
        let oproj_in_max = v.linear_total_value().max(q_dim_full);

        let (conv_state, delta_state) = alloc_recurrence(pool, &range);

        Self {
            input: pool
                .alloc(f32_bytes(v.hidden_dim), "lfb.input", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            normed: pool
                .alloc(f32_bytes(v.hidden_dim), "lfb.normed", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            residual: pool
                .alloc(f32_bytes(v.hidden_dim), "lfb.residual", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            h_mid: pool
                .alloc(f32_bytes(v.hidden_dim), "lfb.h_mid", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            output: pool
                .alloc(f32_bytes(v.hidden_dim), "lfb.output", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            // Former batch_out[0..7] expanded to named fields.
            q_stack: pool
                .alloc(f32_bytes(v.linear_conv_dim()), "lfb.batch_out[0:qkv]", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            z_stack: pool
                .alloc(
                    f32_bytes(v.linear_total_value()),
                    "lfb.batch_out[1:z]",
                    true,
                )
                .expect("LayerForwardBuffers::new pool alloc"),
            beta_stack: pool
                .alloc(
                    f32_bytes(v.linear_num_v_heads),
                    "lfb.batch_out[2:beta]",
                    true,
                )
                .expect("LayerForwardBuffers::new pool alloc"),
            alpha_stack: pool
                .alloc(
                    f32_bytes(v.linear_num_v_heads),
                    "lfb.batch_out[3:alpha]",
                    true,
                )
                .expect("LayerForwardBuffers::new pool alloc"),
            gate_logits: pool
                .alloc(
                    f32_bytes(v.num_experts),
                    "lfb.batch_out[4:router_gate]",
                    true,
                )
                .expect("LayerForwardBuffers::new pool alloc"),
            shared_gate: pool
                .alloc(f32_bytes(1), "lfb.batch_out[5:shared_gate]", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            o_proj_stack: pool
                .alloc(f32_bytes(oproj_in_max), "lfb.batch_out[6:oproj_in]", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            conv_state,
            delta_state,
            conv_output: pool
                .alloc(f32_bytes(v.linear_conv_dim()), "lfb.conv_output", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            delta_g_decay: pool
                .alloc(f32_bytes(v.linear_num_v_heads), "lfb.delta_g_decay", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            delta_beta: pool
                .alloc(f32_bytes(v.linear_num_v_heads), "lfb.delta_beta", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            delta_output: pool
                .alloc(f32_bytes(v.linear_total_value()), "lfb.delta_output", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            sum_sq: pool
                .alloc(f32_bytes(1), "lfb.sum_sq", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            shared_gate_out: pool
                .alloc(
                    f32_bytes(v.shared_intermediate),
                    "lfb.shared_gate_out",
                    true,
                )
                .expect("LayerForwardBuffers::new pool alloc"),
            shared_up_out: pool
                .alloc(f32_bytes(v.shared_intermediate), "lfb.shared_up_out", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            shared_act: pool
                .alloc(f32_bytes(v.shared_intermediate), "lfb.shared_act", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            shared_out: pool
                .alloc(f32_bytes(v.hidden_dim), "lfb.shared_out", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            q_proj_out: pool
                .alloc(f32_bytes(q_proj_dim_full), "lfb.q_proj_out", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            k_out: pool
                .alloc(f32_bytes(kv_dim_full), "lfb.k_out", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            v_out: pool
                .alloc(f32_bytes(kv_dim_full), "lfb.v_out", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            gpu_attn_q: pool
                .alloc(f32_bytes(q_dim_full), "lfb.gpu_attn_q", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            gpu_attn_scores: pool
                .alloc(
                    f32_bytes(v.num_attn_heads * crate::riir::variants::GPU_KV_SEQ),
                    "lfb.gpu_attn_scores",
                    true,
                )
                .expect("LayerForwardBuffers::new pool alloc"),
            gpu_attn_out: pool
                .alloc(f32_bytes(q_dim_full), "lfb.gpu_attn_out", true)
                .expect("LayerForwardBuffers::new pool alloc"),
            gpu_attn_gate: pool
                .alloc(f32_bytes(q_dim_full), "lfb.gpu_attn_gate", true)
                .expect("LayerForwardBuffers::new pool alloc"),
        }
    }

    /// Reset every per-layer state buffer to zero. Called from
    /// `RsCtx::memory_clear` to clear the recurrence in addition to
    /// the host-side state vector (which today the GPU doesn't read,
    /// so this is the source of truth on the GPU side).
    pub fn reset_recurrence(&self, pool: &MetalBufferPool) {
        reset_recurrence_ids(pool, &self.conv_state, &self.delta_state);
    }

}

/// Allocate zeroed conv + delta recurrence buffers for the linear-attn
/// layers in `range`, indexed by linear-layer index. Persistent pool
/// allocations.
pub fn alloc_recurrence(
    pool: &mut MetalBufferPool,
    range: &std::ops::Range<usize>,
) -> (RangeVec<BufId<ConvStateBuf>>, RangeVec<BufId<DeltaStateBuf>>) {
    let v = VARIANT;
    let f32_bytes = |n: usize| n * std::mem::size_of::<f32>();
    let span = crate::riir::range::linear_span(range);
    let conv_state = RangeVec::from_fn(span.clone(), |_| {
        pool.alloc(
            f32_bytes((Variant::CONV_KERNEL_SIZE - 1) * v.linear_conv_dim()),
            "lfb.conv_state",
            true,
        )
        .expect("LayerForwardBuffers::new pool alloc")
    });
    let delta_state = RangeVec::from_fn(span, |_| {
        pool.alloc(
            f32_bytes(v.linear_num_v_heads * Variant::LINEAR_VALUE_DIM * Variant::LINEAR_KEY_DIM),
            "lfb.delta_state",
            true,
        )
        .expect("LayerForwardBuffers::new pool alloc")
    });
    (conv_state, delta_state)
}

/// Zero a set of recurrence buffers (see
/// [`LayerForwardBuffers::reset_recurrence`]); same no-GPU-in-flight
/// contract.
pub fn reset_recurrence_ids(
    pool: &MetalBufferPool,
    conv_state: &RangeVec<BufId<ConvStateBuf>>,
    delta_state: &RangeVec<BufId<DeltaStateBuf>>,
) {
    for &id in conv_state.iter() {
        zero_f32_buffer(pool.handle(id));
    }
    for &id in delta_state.iter() {
        zero_f32_buffer(pool.handle(id));
    }
}

/// Zero every byte of a shared-storage Metal buffer. Used by
/// `memory_clear` to reset GPU-resident linear-attn recurrence state.
///
/// # Safety
///
/// `memory_clear` is the only caller and must run after all
/// in-flight dispatches have completed. The deferred-ring drain at
/// the top of `memory_clear` enforces this; no other path reaches
/// this function.
fn zero_f32_buffer(b: &Buffer) {
    let bytes = b.length() as usize;
    // SAFETY: see fn docs.
    unsafe {
        std::ptr::write_bytes(b.contents() as *mut u8, 0, bytes);
    }
}

/// `linear_layer_idx = layer_idx - (layer_idx + 1) / FULL_ATTN_INTERVAL`.
/// Returns `None` if `layer_idx` is a full-attention layer. The
/// modulo arithmetic for the linear index is qwen3_5_moe-specific
/// (full-attn layers are evenly spaced); the kind dispatch goes
/// through [`Variant::layer_kind`] so a future variant can plug in a
/// different layer-kind sequence without touching this helper's
/// callers.
pub fn linear_layer_idx_for(layer_idx: usize) -> Option<usize> {
    use crate::riir::variants::LayerKind;
    if VARIANT.layer_kind(layer_idx) == LayerKind::FullAttn {
        None
    } else {
        Some(layer_idx - (layer_idx + 1) / VARIANT.full_attn_interval)
    }
}

/// `fa_idx = (layer_idx + 1) / FULL_ATTN_INTERVAL - 1`. Returns
/// `None` if `layer_idx` is a linear-attn layer. Mirrors C
/// `(layer_idx + 1) / FULL_ATTN_INTERVAL - 1` at `infer.m:5092`.
pub fn full_attn_layer_idx_for(layer_idx: usize) -> Option<usize> {
    use crate::riir::variants::LayerKind;
    if VARIANT.layer_kind(layer_idx) == LayerKind::FullAttn {
        Some((layer_idx + 1) / VARIANT.full_attn_interval - 1)
    } else {
        None
    }
}

/// Per-tensor bit-width lookup for the matvec dispatcher. Defaults to
/// 4-bit for tensors not in the manifest; the dispatcher's max(_, 4)
/// floor guards against misreads.
pub(in crate::riir) fn bits_of(wf: &WeightFile, name: &str) -> u32 {
    wf.tensor_info(name)
        .map(|i| i.bits as u32)
        .unwrap_or(4)
        .max(4)
}

/// Prefetch context for the batched layer forwards — session-5
/// Phase 3.
///
/// When `Some`, the caller has fired
/// [`crate::riir::io::prefetch::PrefetchState::dispatch`] for THIS layer before invoking
/// the batched forward and wants the in-flight pread to be drained +
/// set-matched against the bucket experts. Hits route through the
/// per-slot `moe.data_prefetch[set]` buffers (zero-I/O); misses fall
/// through to the existing mmap-or-pread path.
///
/// Caller fires the dispatch only at small N (the per-layer
/// prefetch is wasted work at N ≥ 32 — the bucket spans most or all
/// experts) and only in pread mode (mmap mode has zero pread cost
/// to begin with; the prefetch's pread would duplicate work the
/// kernel's demand-fault handler is about to do anyway).
pub(in crate::riir) struct PrefetchEnv<'a> {
    pub prefetch: &'a mut crate::riir::io::prefetch::PrefetchState,
    // `prefetch_set` field removed 2026-05-20 alongside the pread
    // teardown: it indexed the cold-path lookup of
    // `moe_buffers.data_prefetch_id(set, buf_idx)` inside
    // `moe_block_forward`, which is gone. `pe.prefetch.record_actual`
    // (still used by the producer) doesn't need it.
}

/// Adapter naming the o_proj weights + input shape to use for one
/// call into [`post_attention_tail`]. Linear-attn fills with
/// `linear_o_proj_*`; full-attn fills with `full_o_proj_*`.
pub(in crate::riir) struct OProj {
    pub w_off: u64,
    pub s_off: u64,
    pub b_off: u64,
    pub bits: u32,
    /// Number of input floats the matvec reads from
    /// `buffers.o_proj_stack` (CPU SDPA path) or
    /// `buffers.gpu_attn_out` (GPU SDPA path). Linear:
    /// `linear_total_value`. Full: `num_attn_heads * head_dim`.
    pub in_dim: u32,
}

/// Slice 5d-7b — args for the GPU SDPA fast path encoded at the top
/// of CMD2 inside [`post_attention_tail`]. Carries the per-call
/// inputs not derivable from `VARIANT`: the canonical KV buffers to
/// attend, and the current KV length. When `Some`, the tail
/// encodes the 4 attn kernels (`attn_scores_batched` →
/// `attn_softmax_batched` → `attn_values_batched` → `sigmoid_gate`)
/// into the same cmdbuf as `o_proj`, residual_add, and post-attn
/// rms_norm — no extra commit-wait. Q + q_gate are pre-staged into
/// `buffers.gpu_attn_q` / `buffers.gpu_attn_gate` by the caller; K/V
/// are read directly from the canonical pool KV.
///
/// When `None`, the tail follows the existing CPU-attn path: o_proj
/// reads from `buffers.o_proj_stack` (caller-staged via
/// `sdpa_cpu` + memcpy).
pub(in crate::riir) struct GpuAttnEncodeArgs {
    /// Canonical pool KV buffers (`kv_state.k_id` / `v_id`). The oracle
    /// SDPA kernels read these directly — the prompt region is written
    /// by both the batched-prefill and per-token append paths, so no
    /// separate GPU mirror is needed (#2).
    pub k_cache: BufId<KvCacheKBuf>,
    pub v_cache: BufId<KvCacheVBuf>,
    /// `kv_state.len` after this token's KV append — the number of
    /// positions the kernels read from the cache.
    pub kv_len: u32,
}

/// Run one linear-attention layer's forward pass on the GPU.
///
/// Pre: `buffers.input` holds the input hidden state (HIDDEN_DIM
/// floats). The targeted layer's `conv_state` / `delta_state` are
/// mutated in place. `state` is the host-side mirror used for
/// `memory_*` ops; for 4c we keep it in lockstep with the GPU
/// buffers via reset only — partial truncation will resync GPU
/// buffers via `reset_recurrence` (a faithful port of the lossy
/// semantic).
///
/// Post: `*deferred` holds an in-flight K-expert dispatch (committed
/// without `wait`). The caller is responsible for draining it via
/// `complete_deferred_experts_into` (writes the post-combine hidden
/// into a host slice or the next layer's `buffers.input`) or
/// `discard_deferred_experts_in` (drop without readback). `buffers.
/// input` is **not** the output target after slice 4f-3.
#[allow(clippy::too_many_arguments)]
pub fn linear_attn_layer_forward(
    metal: &mut MetalContext,
    gpu: &GpuLayerCtx<'_>,
    moe: &mut MoeBuffers,
    deferred: &mut crate::riir::moe::deferred::DeferredRing,
    layer_idx: usize,
    k_active: usize,
    expert_files: &ExpertFiles,
    pool: &rayon::ThreadPool,
    prefetch: &mut crate::riir::io::prefetch::PrefetchState,
    // Slice 5d-9: which `data_prefetch` set this layer reads from
    // (parity ping-pong: `layer_idx % 2`). Plumbed through to
    // `post_attention_tail`'s K-expert dispatch.
    prefetch_set: usize,
    _layer_state: &mut LinearAttnState,
    gpu_combine: bool,
    // Slice 5d-8: previous layer's K-expert dispatch chained the
    // post-combine rms_norm into its cmdbuf, so `buffers.normed` is
    // already populated when we land here. Skip CMD1's input-norm
    // prelude in that case.
    prev_layer_chained: bool,
    // Slice 5d-8: when `Some`, this layer's K-expert cmdbuf appends
    // rms_norm_sum_sq + rms_norm_apply_bf16 against the next layer's
    // input_layernorm.weight at this offset (in `wf_buf`). Output lands
    // in `buffers.normed`, ready for the next layer's CMD1. `None`
    // disables the chain — used for the last layer and the dump hook.
    chain_next_norm_off: Option<u64>,
    // Issue this layer's own prefetch ([`layer_prefetch`]) after
    // committing CMD1+CMD2+3, while the GPU runs it, instead of the
    // caller issuing it before encoding (`STREAMMOE_ATTN_FIRST`).
    prefetch_after_commit: bool,
) -> Result<(), LayerForwardError> {
    let queue = metal.queue_clone();
    let cmdbuf = queue.new_command_buffer();
    let o_proj = encode_linear_attn_cmd1(metal, cmdbuf, gpu, layer_idx, prev_layer_chained)?;

    // ── Hand off to the shared post-attention tail ───────────────
    // `batch_out[6]` already holds the `gated_rms_norm` output —
    // exactly the o_proj input the tail consumes. The tail leaves an
    // in-flight K-expert dispatch in `*deferred`. Linear-attn never
    // takes the GPU SDPA fast path (it has no attention-kernel
    // pipeline), so `gpu_attn_args = None`.
    post_attention_tail(
        metal,
        cmdbuf,
        gpu,
        moe,
        deferred,
        layer_idx,
        k_active,
        expert_files,
        pool,
        prefetch,
        prefetch_set,
        o_proj,
        gpu_combine,
        /* gpu_attn_args = */ None,
        chain_next_norm_off,
        prefetch_after_commit,
    )
}

/// [`linear_attn_layer_forward`] for a layer of the decode chain
/// (prototype B, [`crate::riir::moe::chain`]): CMD1, CMD2+3, the GPU
/// router, the experts and the combine in one command buffer,
/// committed without waiting and pushed onto `deferred`. No prefetch:
/// a chained layer's experts are all resident.
#[allow(clippy::too_many_arguments)]
pub(in crate::riir) fn linear_attn_layer_forward_chained(
    metal: &mut MetalContext,
    gpu: &GpuLayerCtx<'_>,
    moe: &MoeBuffers,
    deferred: &mut crate::riir::moe::deferred::DeferredRing,
    chain: &mut crate::riir::moe::chain::ChainState,
    layer_idx: usize,
    k_active: usize,
    prev_layer_chained: bool,
    chain_next_norm_off: Option<u64>,
) -> Result<(), LayerForwardError> {
    let queue = metal.queue_clone();
    let cmdbuf = queue.new_command_buffer();
    let o_proj = encode_linear_attn_cmd1(metal, cmdbuf, gpu, layer_idx, prev_layer_chained)?;
    encode_post_attention(metal, cmdbuf, gpu, layer_idx, o_proj, None)?;
    chain.encode_moe(cmdbuf, gpu, moe, layer_idx, k_active, chain_next_norm_off)?;
    cmdbuf.commit();
    crate::riir::backend::gpu::gpu_timing::mark("commit:chain.layer");
    deferred.push_chain(cmdbuf.to_owned(), layer_idx as i32, k_active)?;
    Ok(())
}

/// CMD1 of [`linear_attn_layer_forward`] — input norm (unless the
/// previous layer chained it), projections, conv, gated delta-net step
/// — encoded into `cmdbuf` without committing. The recurrence state
/// is updated in place, so several tokens' CMD1s encoded in order into
/// one command buffer advance it token by token (decode with T
/// tokens). Returns the layer's o_proj for the post-attention tail.
pub(in crate::riir) fn encode_linear_attn_cmd1(
    metal: &mut MetalContext,
    cmdbuf: &CommandBufferRef,
    gpu: &GpuLayerCtx<'_>,
    layer_idx: usize,
    prev_layer_chained: bool,
) -> Result<OProj, LayerForwardError> {
    encode_linear_attn_cmd1_steps(metal, cmdbuf, std::slice::from_ref(gpu), layer_idx, prev_layer_chained, &[])
}

/// [`encode_linear_attn_cmd1`] for several consecutive tokens of decode
/// with T tokens, `gpus[t]` holding token `t`'s step buffers. Encoded
/// op by op across the tokens; the conv and delta-net steps run token
/// by token, in order, on the recurrence their step sets share. `rollback[t]`, when given, receives this layer's conv /
/// delta state after token `t`. Per token the kernels and their order
/// are the single-token path's, so results are bit-identical.
pub(in crate::riir) fn encode_linear_attn_cmd1_steps(
    metal: &mut MetalContext,
    cmdbuf: &CommandBufferRef,
    gpus: &[GpuLayerCtx<'_>],
    layer_idx: usize,
    prev_layer_chained: bool,
    rollback: &[(BufId<ConvStateBuf>, BufId<DeltaStateBuf>)],
) -> Result<OProj, LayerForwardError> {
    let GpuLayerCtx {
        wf,
        wf_buf,
        layer_cache,
        buffer_pool,
        ..
    } = gpus[0];
    let steps: Vec<&LayerForwardBuffers> = gpus.iter().map(|g| g.buffers).collect();
    let v = VARIANT;
    let linear_layer_idx =
        linear_layer_idx_for(layer_idx).ok_or(LayerForwardError::MissingTensor {
            layer: layer_idx,
            tensor: "linear_layer_idx (called on full-attn layer)",
        })?;

    // Per-tensor bit width lookup. 4-bit is the default; A3B uses
    // 8-bit for `mlp.gate.weight` and `mlp.shared_expert_gate.weight`.
    let qkv_bits = bits_of(
        wf,
        &format!("model.layers.{layer_idx}.linear_attn.in_proj_qkv.weight"),
    );
    let z_bits = bits_of(
        wf,
        &format!("model.layers.{layer_idx}.linear_attn.in_proj_z.weight"),
    );
    let alpha_bits = bits_of(
        wf,
        &format!("model.layers.{layer_idx}.linear_attn.in_proj_a.weight"),
    );
    let beta_bits = bits_of(
        wf,
        &format!("model.layers.{layer_idx}.linear_attn.in_proj_b.weight"),
    );
    let o_bits = bits_of(
        wf,
        &format!("model.layers.{layer_idx}.linear_attn.out_proj.weight"),
    );

    // Pull the linear-attn-specific offsets out of the tagged-enum
    // cache. Returning early with `MissingTensor` here also guards
    // against accidentally calling this function on a full-attn layer
    // (the dispatcher in `layer_forward_dump` already filters; this
    // is defense in depth and matches the symmetric guard in
    // `full_attn_layer_forward`).
    let attn = layer_cache
        .attn
        .linear()
        .ok_or(LayerForwardError::MissingTensor {
            layer: layer_idx,
            tensor: "linear_attn weights (called on full-attn layer)",
        })?;
    let qkv_w = attn.qkv_w;
    let qkv_s = attn.qkv_s;
    let qkv_b = attn.qkv_b;
    let z_w = attn.z_w;
    let z_s = attn.z_s;
    let z_b = attn.z_b;
    let beta_w = attn.beta_w;
    let beta_s = attn.beta_s;
    let beta_b = attn.beta_b;
    let alpha_w = attn.alpha_w;
    let alpha_s = attn.alpha_s;
    let alpha_b = attn.alpha_b;
    let conv1d_w = attn.conv1d_w;
    let a_log = attn.a_log;
    let dt_bias = attn.dt_bias;
    let gnorm_w = attn.gated_norm_w;
    let o_w = attn.o_proj_w;
    let o_s = attn.o_proj_s;
    let o_b = attn.o_proj_b;

    // Pre-fetch every pipeline.
    let lp = LinearAttnPipelines::fetch(metal)?;
    let mv = MatvecPipelines::fetch(metal)?;
    let rms_pipes = RmsNormBf16Pipelines::fetch(metal)?;

    // ── CMD1: input rms_norm + projections + linear-attn pipeline ─
    //
    // Slice 5d-2: input rms_norm runs on the GPU as the prelude to
    // CMD1 (was CPU + 4 host↔GPU memcopies before). C path runs CPU
    // rms_norm in the slow branch (`infer.m:4492`) but the fast branch
    // chains a GPU rms_norm at the tail of the previous CMD3
    // (`infer.m:5712..5744`); functionally we get the latter shape by
    // running the same kernel pair as the first dispatches in CMD1.
    // Slice 9e established that the `rms_norm_sum_sq` /
    // `rms_norm_apply_bf16` pair is bit-exact per-PSO; agreement
    // against the C fast path is bit-exact, agreement against the C
    // slow path drifts by a few ULPs per layer (well within the
    // existing diff floor `cosine ≥ 0.9999`).
    //
    // `buffers.input` is the residual source consumed by
    // `post_attention_tail`'s `encode_residual_add` later this layer;
    // nothing in this layer's forward writes to it (the next layer's
    // top-of-forward `complete_deferred_experts_into` is the next
    // mutation), so the dual-use is safe.
    //
    // Slice cmdbuf-fold-1: the cmdbuf is hoisted out of CMD1 and
    // reused by `post_attention_tail` for CMD2+3, eliminating the
    // CMD1 commit-wait. Encoders within a single cmdbuf serialize
    // on Metal so the data flow is honored without the synchronous
    // boundary. Net per-layer count: 3 → 2 cmdbufs for linear-attn.
    //
    // `queue_clone` (not `queue`) so the cmdbuf borrow doesn't pin
    // `*metal` and block the `&mut metal` arg to `post_attention_tail`.
    {
        // Slice 5d-8: skip the input-norm prelude when the previous
        // layer chained — `buffers.normed` is already populated by the
        // appended rms_norm at the tail of the previous K-expert cmdbuf
        // (drained at the top of `step_internal`'s layer iteration).
        if !prev_layer_chained {
            for b in &steps {
                encode_rms_norm_bf16_into(
                    cmdbuf,
                    &rms_pipes,
                    buffer_pool.handle(b.input),
                    wf_buf.buffer(),
                    layer_cache.input_layernorm_w,
                    buffer_pool.handle(b.sum_sq),
                    buffer_pool.handle(b.normed),
                    v.hidden_dim as u32,
                    RMS_NORM_EPS,
                );
            }
        }

        // 4 projections from each token's normed input:
        let proj = |w_off, s_off, b_off, out_dim: usize, bits, outs: Vec<&Buffer>| {
            let specs: Vec<MatvecSpec> = steps
                .iter()
                .zip(outs)
                .map(|(b, output)| MatvecSpec {
                    w_off,
                    s_off,
                    b_off,
                    input: buffer_pool.handle(b.normed),
                    output,
                    out_dim: out_dim as u32,
                    in_dim: v.hidden_dim as u32,
                    bits,
                })
                .collect();
            for spec in &specs {
                encode_matvec(cmdbuf, &mv, wf_buf, spec);
            }
        };
        proj(qkv_w, qkv_s, qkv_b, v.linear_conv_dim(), qkv_bits, steps.iter().map(|b| buffer_pool.handle(b.q_stack)).collect());
        proj(z_w, z_s, z_b, v.linear_total_value(), z_bits, steps.iter().map(|b| buffer_pool.handle(b.z_stack)).collect());
        proj(beta_w, beta_s, beta_b, v.linear_num_v_heads, beta_bits, steps.iter().map(|b| buffer_pool.handle(b.beta_stack)).collect());
        proj(alpha_w, alpha_s, alpha_b, v.linear_num_v_heads, alpha_bits, steps.iter().map(|b| buffer_pool.handle(b.alpha_stack)).collect());

        // Copy this layer's state after token t into `rollback[t]`.
        let keep = |src: &Buffer, dst: &Buffer| {
            let blit = cmdbuf.new_blit_command_encoder();
            blit.copy_from_buffer(src, 0, dst, 0, src.length());
            blit.end_encoding();
        };
        for (t, b) in steps.iter().enumerate() {
            encode_conv1d_step(
                cmdbuf,
                &lp.conv1d_step,
                &lp.conv1d_state_update,
                buffer_pool.handle(b.conv_state[linear_layer_idx]),
                buffer_pool.handle(b.q_stack),
                0,
                wf_buf.buffer(),
                conv1d_w,
                buffer_pool.handle(b.conv_output),
                v.linear_conv_dim() as u32,
            );
            if let Some(&(conv, _)) = rollback.get(t) {
                keep(buffer_pool.handle(b.conv_state[linear_layer_idx]), buffer_pool.handle(conv));
            }
        }

        for b in &steps {
            encode_rms_norm_qk(
                cmdbuf,
                &lp.rms_norm_qk,
                buffer_pool.handle(b.conv_output),
                v.linear_num_k_heads as u32,
                Variant::LINEAR_KEY_DIM as u32,
            );
        }

        for b in &steps {
            encode_compute_decay_beta(
                cmdbuf,
                &lp.compute_decay_beta,
                buffer_pool.handle(b.alpha_stack), // alpha
                0,
                buffer_pool.handle(b.beta_stack), // beta
                0,
                wf_buf.buffer(),
                a_log,
                dt_bias,
                buffer_pool.handle(b.delta_g_decay),
                buffer_pool.handle(b.delta_beta),
                v.linear_num_v_heads as u32,
            );
        }

        let k_heads_per_v = (v.linear_num_v_heads / v.linear_num_k_heads) as u32;
        for (t, b) in steps.iter().enumerate() {
            encode_delta_net_step(
                cmdbuf,
                &lp.delta_net_step,
                buffer_pool.handle(b.delta_state[linear_layer_idx]),
                buffer_pool.handle(b.conv_output),
                buffer_pool.handle(b.delta_g_decay),
                buffer_pool.handle(b.delta_beta),
                buffer_pool.handle(b.delta_output),
                v.linear_num_v_heads as u32,
                Variant::LINEAR_VALUE_DIM as u32,
                k_heads_per_v,
            );
            if let Some(&(_, delta)) = rollback.get(t) {
                keep(buffer_pool.handle(b.delta_state[linear_layer_idx]), buffer_pool.handle(delta));
            }
        }

        for b in &steps {
            encode_gated_rms_norm(
                cmdbuf,
                &lp.gated_rms_norm,
                buffer_pool.handle(b.delta_output),
                buffer_pool.handle(b.z_stack), // z
                0,
                wf_buf.buffer(),
                gnorm_w,
                buffer_pool.handle(b.o_proj_stack),
                0,
                v.linear_num_v_heads as u32,
                Variant::LINEAR_VALUE_DIM as u32,
            );
        }

        // Slice cmdbuf-fold-1: CMD1's commit+wait is gone — the tail
        // commits the same cmdbuf below after encoding CMD2+3.
    }
    Ok(OProj {
        w_off: o_w,
        s_off: o_s,
        b_off: o_b,
        bits: o_bits,
        in_dim: v.linear_total_value() as u32,
    })
}

/// Host-side bookkeeping captured by [`post_attention_pre_moe`] and
/// consumed by [`moe_dispatch_per_token`] (per-token path) or by the
/// batched-prefill orchestrator (Phase B+). The GPU buffers
/// (`h_mid`, `normed`/`h_post`, `shared_out`) live in
/// [`LayerForwardBuffers`] and are referenced by callers directly;
/// this struct only carries the host-side values produced by the
/// CPU MoE router + shared-gate readback.
pub(in crate::riir) struct PostAttnIntermediates {
    /// Top-K expert indices from the CPU router, length = `k_active`.
    pub routing_indices: Vec<i32>,
    /// Top-K expert weights (normalized softmax), length = `k_active`.
    pub routing_weights: Vec<f32>,
    /// Pre-sigmoid shared-expert gate scalar.
    pub shared_gate_score: f32,
}

/// Shared post-attention tail used by both linear- and full-attention
/// layer forwards. Composed of [`post_attention_pre_moe`] (CMD2+3
/// work up to and including the CPU MoE router) and
/// [`moe_dispatch_per_token`] (K-expert dispatch + combine + optional
/// chained rms_norm into the next layer's input). Reads the
/// attention output from `buffers.o_proj_stack` (caller-staged) and
/// runs the rest of `fused_layer_forward`:
///
/// 1. CMD2: o_proj matvec → residual_add → post-attn rms_norm.
/// 2. CMD3a: gate logits + shared-expert gate scalar + shared FFN
///    `gate_proj` + `up_proj`.
/// 3. GPU swiglu of shared_gate × shared_up → `shared_act`.
/// 4. CMD3a-b: shared `down_proj` matvec.
/// 5. CPU MoE router on the gate logits.
/// 6. Load K expert blobs from disk via [`ExpertFiles::read_expert`].
/// 7. CMD3b: K-expert FFN + combine — submits the dispatch via
///    [`gpu_batched_experts_begin`] without waiting; ownership of
///    the in-flight cmdbuf transfers to `*deferred`.
///
/// On return, `*deferred` holds the in-flight K-expert dispatch.
/// The caller is responsible for either `complete_deferred_experts_into`
/// (drain into a host slice / next layer's `buffers.input`) or
/// `discard_deferred_experts_in` (drop without readback) before the
/// next `post_attention_tail` call. Slice 4f-3 wired this rewire;
/// before, the synchronous `gpu_batched_experts_forward` ran inline
/// and the result was written into `buffers.input` here. The async
/// path matches the C-side `g_deferred` lifecycle and unlocks the
/// fast/slow split landing in 4f-perf.
///
/// Session 4 split this function in two so the batched-prefill
/// orchestrator can run [`post_attention_pre_moe`] in a per-token
/// loop to populate the joint N×k_active routing CSR before
/// [`crate::riir::moe::expert_forward::encode_moe_batched_permute_fuse`], and
/// then call a batched combine kernel instead of the per-token
/// K-expert dispatch. The per-token path here remains identical in
/// behaviour.
#[allow(clippy::too_many_arguments)]
pub(in crate::riir) fn post_attention_tail(
    metal: &mut MetalContext,
    // Caller-owned cmdbuf into which CMD2+3 work is encoded. The
    // linear-attn caller passes its CMD1 cmdbuf so projections +
    // linear-attn fused kernels share the same submit (slice
    // cmdbuf-fold-1). Full-attn callers must create a fresh cmdbuf
    // *after* the host-bounce (q/k/v readback + CPU per-head norm +
    // RoPE + KV append) and pass it here. `commit + wait` of CMD2+3
    // happens inside this function; the caller must not commit before
    // returning.
    cmdbuf: &CommandBufferRef,
    gpu: &GpuLayerCtx<'_>,
    moe: &mut MoeBuffers,
    deferred: &mut crate::riir::moe::deferred::DeferredRing,
    layer_idx: usize,
    k_active: usize,
    expert_files: &ExpertFiles,
    pool: &rayon::ThreadPool,
    prefetch: &mut crate::riir::io::prefetch::PrefetchState,
    // Slice 5d-9: which `data_prefetch` set this layer reads from. The
    // caller assigns set `layer_idx % 2`; the prefetch state machine
    // wrote that same set at the top of this layer's iteration.
    prefetch_set: usize,
    o_proj: OProj,
    gpu_combine: bool,
    gpu_attn_args: Option<GpuAttnEncodeArgs>,
    // Slice 5d-8: when `Some` AND `gpu_combine` is true, the K-expert
    // cmdbuf appends rms_norm_sum_sq + rms_norm_apply_bf16 against the
    // next layer's input_layernorm.weight at this offset (in `wf_buf`).
    // Output lands in `buffers.normed`, ready for the next layer's
    // CMD1. `None` (or CPU-combine) disables the chain.
    chain_next_norm_off: Option<u64>,
    // Issue this layer's own prefetch ([`layer_prefetch`]) between
    // committing `cmdbuf` and waiting for it.
    prefetch_after_commit: bool,
) -> Result<(), LayerForwardError> {
    let GpuLayerCtx {
        wf,
        wf_buf,
        layer_cache: _,
        buffers,
        buffer_pool,
        ..
    } = *gpu;
    // Plan phase 6 overlap: with lookahead on, the next layer's
    // prefetch is issued while this layer's CMD2+3 runs.
    let want_ahead = prefetch.lookahead() && chain_next_norm_off.is_some();
    let mut between = || {
        if prefetch_after_commit {
            layer_prefetch(prefetch, moe, buffer_pool, pool, expert_files, wf, layer_idx, k_active);
        }
        if want_ahead {
            lookahead_prefetch(
                prefetch,
                moe,
                buffer_pool,
                deferred,
                pool,
                expert_files,
                layer_idx + 1,
                k_active,
            )
        }
    };
    let intermediates = post_attention_pre_moe(
        metal,
        cmdbuf,
        gpu,
        layer_idx,
        k_active,
        o_proj,
        gpu_attn_args,
        (want_ahead || prefetch_after_commit).then_some(&mut between as &mut dyn FnMut()),
    )?;
    moe_dispatch_per_token(
        metal,
        wf_buf,
        buffers,
        buffer_pool,
        moe,
        deferred,
        layer_idx,
        expert_files,
        pool,
        prefetch,
        prefetch_set,
        &intermediates,
        gpu_combine,
        chain_next_norm_off,
    )?;
    if chain_next_norm_off.is_some() {
        cross_early_prefetch(prefetch, moe, buffer_pool, deferred, pool, expert_files, wf, layer_idx + 1, k_active);
    }
    Ok(())
}

/// Whether decode should commit each layer's first command buffer
/// before issuing the layer's own prefetch (default on;
/// `STREAMMOE_ATTN_FIRST=0` turns it off). Read once per `RsCtx::open` into
/// [`PrefetchState::attn_first`](crate::riir::io::prefetch::PrefetchState::attn_first).
///
/// The prefetch's CPU work — the cross-layer guess (a 256 × 2048 gate
/// matvec on the CPU) and waiting out reads still in flight into its
/// prefetch set — otherwise runs between the previous layer's expert
/// commit and this layer's attention commit, and the GPU sits idle once
/// the short expert buffer finishes. The order of GPU work and the data
/// each kernel reads are unchanged, so output is bit-identical.
pub(in crate::riir) fn attn_first_from_env() -> bool {
    !std::env::var("STREAMMOE_ATTN_FIRST").is_ok_and(|v| v == "0")
}

/// Issue `layer_idx`'s own speculative prefetch (pread mode only):
/// the cross-layer guess from the previous layer's residual when
/// available, else the previous token's picks, minus experts resident
/// in the hot tier, into prefetch set `layer_idx % 2`. No-op if a
/// lookahead already put this layer's prefetch in flight or there is no
/// prediction (first token).
///
/// Must run after layer `layer_idx - 2`'s expert dispatch has drained
/// (it read the set this overwrites); the decode loop drains it at the
/// top of the layer.
#[allow(clippy::too_many_arguments)]
pub(in crate::riir) fn layer_prefetch(
    prefetch: &mut crate::riir::io::prefetch::PrefetchState,
    moe: &MoeBuffers,
    buffer_pool: &MetalBufferPool,
    pool: &rayon::ThreadPool,
    expert_files: &ExpertFiles,
    wf: &WeightFile,
    layer_idx: usize,
    k_active: usize,
) {
    if !prefetch.mode().is_pread() || prefetch.in_flight_for(layer_idx) {
        return;
    }
    // The cross guess ranks its strongest `prefetch_experts` candidates
    // (`cross_pool`); the resident ones are dropped below.
    let pool_n = crate::riir::io::prefetch::cross_pool(prefetch.max_experts());
    let cross = prefetch
        .cross_mut()
        .and_then(|c| c.guess(wf, layer_idx, pool_n));
    let (mut predicted, n) = match cross {
        Some(g) => (g, pool_n),
        None => match prefetch.predict_for(layer_idx) {
            Some(g) => (g, prefetch.max_experts().min(k_active)),
            None => return,
        },
    };
    // Experts already in the hot tier bind from RAM; don't spend SSD
    // bandwidth prefetching them. Either guess reads its first
    // `max_experts` minus the resident ones: topping them up from the
    // weaker picks costs more in wasted reads than it hits
    // (`cross_pool`; docs/design-notes.md, "Cross-layer guess").
    crate::riir::io::prefetch::mask_hot_compact(expert_files.hot_tier(), layer_idx, &mut predicted, n);
    let data_prefetch = moe.data_prefetch_slots_mut_array(buffer_pool, layer_idx % 2);
    prefetch.dispatch(layer_idx, predicted, k_active, data_prefetch, pool, expert_files);
}

/// `STREAMMOE_CROSS_EARLY=1` (default off, read once): issue the next
/// layer's cross-layer prefetch right after this layer's expert
/// dispatch is committed, instead of at the top of the next layer, so
/// the reads also run under this layer's expert compute and the
/// encoding of the next layer's attention. Qwen3-Next 3-bit at 6 GiB,
/// 6 guesses: 4.94 tok/s early vs 5.08 at the top of the layer
/// (within noise), so it stays opt-in. The Flash-Next engine always
/// issues its cross guess early (its own code path).
pub(in crate::riir) fn cross_early_from_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("STREAMMOE_CROSS_EARLY").is_ok_and(|v| v == "1"))
}

/// The early cross-layer prefetch ([`cross_early_from_env`]) of
/// `next_layer`, from the residual this layer's dispatch snapshotted.
/// No-op without the cross-layer guesser, with lookahead (which
/// already issued it) or when off. `next_layer` writes set
/// `next_layer % 2`, which layer `next_layer - 2`'s expert dispatch
/// read: every in-flight dispatch but the newest (this layer's, which
/// reads the other set) is waited for first.
#[allow(clippy::too_many_arguments)]
pub(in crate::riir) fn cross_early_prefetch(
    prefetch: &mut crate::riir::io::prefetch::PrefetchState,
    moe: &MoeBuffers,
    buffer_pool: &MetalBufferPool,
    deferred: &crate::riir::moe::deferred::DeferredRing,
    pool: &rayon::ThreadPool,
    expert_files: &ExpertFiles,
    wf: &WeightFile,
    next_layer: usize,
    k_active: usize,
) {
    if prefetch.cross_mut().is_none() || prefetch.lookahead() || !cross_early_from_env() {
        return;
    }
    if !prefetch.cross_mut().is_some_and(|c| c.can_guess(next_layer)) {
        return;
    }
    deferred.wait_all_but_newest();
    layer_prefetch(prefetch, moe, buffer_pool, pool, expert_files, wf, next_layer, k_active);
}

/// Lookahead prefetch (plan phase 6 overlap): issue `next_layer`'s
/// speculative reads now — while the current layer's GPU work runs —
/// instead of at the top of `next_layer`. Uses the previous-token
/// guess (the cross-layer guess isn't known until this layer's
/// attention finishes). No-op unless pread mode, a prediction exists
/// and nothing is in flight for `next_layer` yet.
///
/// `next_layer` writes prefetch set `next_layer % 2`, which the expert
/// dispatch of `next_layer - 2` read; that dispatch is the newest in
/// `deferred` here, so wait for it first. The CPU would block on the
/// current layer's command buffer (queued behind it) anyway.
#[allow(clippy::too_many_arguments)]
pub(in crate::riir) fn lookahead_prefetch(
    prefetch: &mut crate::riir::io::prefetch::PrefetchState,
    moe: &MoeBuffers,
    buffer_pool: &MetalBufferPool,
    deferred: &crate::riir::moe::deferred::DeferredRing,
    pool: &rayon::ThreadPool,
    expert_files: &ExpertFiles,
    next_layer: usize,
    k_active: usize,
) {
    if !prefetch.mode().is_pread() || prefetch.in_flight_for(next_layer) {
        return;
    }
    let Some(mut predicted) = prefetch.predict_for(next_layer) else {
        return;
    };
    crate::riir::io::prefetch::mask_hot_compact(
        expert_files.hot_tier(),
        next_layer,
        &mut predicted,
        prefetch.max_experts().min(k_active),
    );
    deferred.wait_in_place();
    let data_prefetch = moe.data_prefetch_slots_mut_array(buffer_pool, next_layer % 2);
    prefetch.dispatch(next_layer, predicted, k_active, data_prefetch, pool, expert_files);
}

/// First half of [`post_attention_tail`]: encode CMD2+3 (o_proj →
/// residual → post-attn rms_norm → gate logits + shared-gate scalar
/// → shared FFN gate/up/swiglu/down) into the caller-owned `cmdbuf`,
/// commit + wait, then run the CPU MoE router on the gate logits and
/// read back the shared-gate scalar. Returns
/// [`PostAttnIntermediates`] for the dispatch / combine stages.
///
/// Linear-attn callers pass their CMD1 cmdbuf so projections +
/// linear-attn fused kernels share the same submit (slice
/// cmdbuf-fold-1); full-attn callers create a fresh cmdbuf after the
/// host-bounce (q/k/v readback + CPU per-head norm + RoPE + KV
/// append).
///
/// Phase B's batched-prefill orchestrator runs this in a per-token
/// loop to populate the joint N×k_active routing CSR before
/// [`crate::riir::moe::expert_forward::encode_moe_batched_permute_fuse`].
#[allow(clippy::too_many_arguments)]
pub(in crate::riir) fn post_attention_pre_moe(
    metal: &mut MetalContext,
    cmdbuf: &CommandBufferRef,
    gpu: &GpuLayerCtx<'_>,
    layer_idx: usize,
    k_active: usize,
    o_proj: OProj,
    gpu_attn_args: Option<GpuAttnEncodeArgs>,
    // Plan phase 6: run on the CPU between committing CMD2+3 and
    // waiting for it (lookahead prefetch of the next layer).
    before_wait: Option<&mut dyn FnMut()>,
) -> Result<PostAttnIntermediates, LayerForwardError> {
    encode_post_attention(metal, cmdbuf, gpu, layer_idx, o_proj, gpu_attn_args)?;
    metal.commit_and_wait_labeled_with(cmdbuf, "post_attn_tail.cmd2_3", || {
        if let Some(f) = before_wait {
            f()
        }
    });
    finish_post_attention(gpu, k_active)
}

/// Encode CMD2+3 of [`post_attention_pre_moe`] — o_proj, residual,
/// post-attention norm, router logits, shared expert — into `cmdbuf`
/// without committing it. Decode with T tokens encodes every token's
/// CMD2+3 into one command buffer, each with its own `gpu.buffers`.
#[allow(clippy::too_many_arguments)]
pub(in crate::riir) fn encode_post_attention(
    metal: &mut MetalContext,
    cmdbuf: &CommandBufferRef,
    gpu: &GpuLayerCtx<'_>,
    layer_idx: usize,
    o_proj: OProj,
    gpu_attn_args: Option<GpuAttnEncodeArgs>,
) -> Result<(), LayerForwardError> {
    encode_post_attention_steps(metal, cmdbuf, std::slice::from_ref(gpu), layer_idx, o_proj, &[gpu_attn_args])
}

/// [`encode_post_attention`] for several tokens of one layer,
/// `gpus[t]` / `gpu_attn_args[t]` per token. Encoded op by op across
/// the tokens; per token the kernels and their order are the
/// single-token path's, so results are bit-identical.
pub(in crate::riir) fn encode_post_attention_steps(
    metal: &mut MetalContext,
    cmdbuf: &CommandBufferRef,
    gpus: &[GpuLayerCtx<'_>],
    layer_idx: usize,
    o_proj: OProj,
    gpu_attn_args: &[Option<GpuAttnEncodeArgs>],
) -> Result<(), LayerForwardError> {
    let GpuLayerCtx {
        wf,
        wf_buf,
        layer_cache,
        buffer_pool,
        ..
    } = gpus[0];
    let steps: Vec<&LayerForwardBuffers> = gpus.iter().map(|g| g.buffers).collect();
    let v = VARIANT;

    // Per-tensor bit widths for the MoE-side matvecs.
    let gate_bits = bits_of(wf, &format!("model.layers.{layer_idx}.mlp.gate.weight"));
    let seg_bits = bits_of(
        wf,
        &format!("model.layers.{layer_idx}.mlp.shared_expert_gate.weight"),
    );
    let s_gate_bits = bits_of(
        wf,
        &format!("model.layers.{layer_idx}.mlp.shared_expert.gate_proj.weight"),
    );
    let s_up_bits = bits_of(
        wf,
        &format!("model.layers.{layer_idx}.mlp.shared_expert.up_proj.weight"),
    );
    let s_down_bits = bits_of(
        wf,
        &format!("model.layers.{layer_idx}.mlp.shared_expert.down_proj.weight"),
    );

    let post_attn_norm_w = layer_cache.post_attention_layernorm_w;
    let gate_w = layer_cache.gate.w;
    let gate_s = layer_cache.gate.s;
    let gate_b = layer_cache.gate.b;
    // `None` → no shared expert (OLMoE): the shared-gate scalar and
    // shared FFN are skipped and the combine adds no shared term.
    let shared = layer_cache.shared.as_ref();

    let mv = MatvecPipelines::fetch(metal)?;
    let sum_sq = metal.pipeline("rms_norm_sum_sq")?.clone();
    let apply = metal.pipeline("rms_norm_apply_bf16")?.clone();
    let resid_add = metal.pipeline("residual_add")?.clone();
    let swiglu = metal.pipeline("swiglu_fused")?.clone();
    // Slice 5d-7b: pre-fetch attn pipelines only when the GPU SDPA
    // fast path is active. Keeps the CPU-SDPA / linear-attn paths
    // free of unrelated pipeline lookups.
    let attn_pipes = if gpu_attn_args.iter().any(Option::is_some) {
        Some(GpuAttnPipelines::fetch(metal)?)
    } else {
        None
    };

    // ── CMD2+3: post-attn + shared FFN + gate logits, single cmdbuf ─
    //
    // Slice 5d-3: collapses the previous CMD2 / CMD3a / CMD3a-b
    // commit+wait sequence into a single command buffer. The C path
    // also fuses post-attn + routing + shared-FFN gate/up into ONE
    // cmdbuf (`infer.m:5088..5258`, the `cmd_fused` block); we now
    // additionally fold the shared-FFN swiglu (was CPU) and the
    // shared_down matvec into the same buffer, eliminating the
    // CPU-side swiglu loop and the separate `cmd_dn` shape.
    //
    // GPU swiglu replaces the CPU SiLU loop the C path uses for the
    // shared FFN (`infer.m:2977 cpu_swiglu`). Per slice 9a's finding,
    // `swiglu_fused` is bit-exact per-PSO; the drift against C's
    // CPU swiglu here is small libm-precision territory and remains
    // within the diff oracle's `cosine ≥ 0.9999` floor. The K-expert
    // FFN already used GPU swiglu inside `gpu_batched_experts_*`, so
    // this is the only remaining cpu_swiglu site outside the experts.
    //
    // Encoders within one cmdbuf serialize on Metal, so the data
    // dependencies (o_proj → residual_add → rms_norm → projections →
    // swiglu → shared_down) are honored without per-encoder waits.
    //
    // The cmdbuf is now caller-owned (slice cmdbuf-fold-1). Linear-attn
    // callers pass their CMD1 cmdbuf so projections + linear-attn fused
    // kernels share the same submit; full-attn callers create a fresh
    // cmdbuf after the host-bounce.
    {
        // ── Slice 5d-7b: GPU full-attn fast path (Enc A1..A4) ──────
        //
        // When active, encode the 4 attn kernels at the head of CMD2
        // so SDPA + sigmoid gate piggyback on the same commit-wait as
        // o_proj + residual + post-attn rms_norm. Mirrors the C path's
        // `gpu_attn_fuse` block at `infer.m:5091..5163`. Q + q_gate
        // are pre-staged into `buffers.gpu_attn_q` / `gpu_attn_gate` by
        // the caller; K/V are read directly from the canonical pool KV
        // (`args.k_cache` / `v_cache`).
        for (b, args) in steps.iter().zip(gpu_attn_args) {
            let (Some(args), Some(attn_pipes)) = (args.as_ref(), attn_pipes.as_ref()) else {
                continue;
            };
            let head_dim = v.head_dim as u32;
            let kv_dim = (v.num_kv_heads * v.head_dim) as u32;
            let num_heads = v.num_attn_heads as u32;
            let heads_per_kv = (v.num_attn_heads / v.num_kv_heads) as u32;
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let seq_stride = crate::riir::variants::GPU_KV_SEQ as u32;

            encode_attn_scores_batched_into(
                cmdbuf,
                &attn_pipes.scores,
                buffer_pool.handle(b.gpu_attn_q),
                buffer_pool.handle(args.k_cache),
                buffer_pool.handle(b.gpu_attn_scores),
                num_heads,
                head_dim,
                kv_dim,
                args.kv_len,
                seq_stride,
                heads_per_kv,
                scale,
            );
            encode_attn_softmax_batched_into(
                cmdbuf,
                &attn_pipes.softmax,
                buffer_pool.handle(b.gpu_attn_scores),
                num_heads,
                args.kv_len,
                seq_stride,
            );
            encode_attn_values_batched_into(
                cmdbuf,
                &attn_pipes.values,
                buffer_pool.handle(b.gpu_attn_scores),
                buffer_pool.handle(args.v_cache),
                buffer_pool.handle(b.gpu_attn_out),
                num_heads,
                head_dim,
                kv_dim,
                args.kv_len,
                seq_stride,
                heads_per_kv,
            );
            if VARIANT.attn_output_gate {
                encode_sigmoid_gate_into(
                    cmdbuf,
                    &attn_pipes.gate,
                    buffer_pool.handle(b.gpu_attn_out),
                    buffer_pool.handle(b.gpu_attn_gate),
                    num_heads * head_dim,
                );
            }
        }

        // One matvec over every token: `io` gives each token's input /
        // output.
        let matvec = |w_off, s_off, b_off, out_dim: u32, in_dim: u32, bits, io: Vec<(&Buffer, &Buffer)>| {
            let specs: Vec<MatvecSpec> = io
                .into_iter()
                .map(|(input, output)| MatvecSpec { w_off, s_off, b_off, input, output, out_dim, in_dim, bits })
                .collect();
            for spec in &specs {
                encode_matvec(cmdbuf, &mv, wf_buf, spec);
            }
        };

        // o_proj + residual_add + post-attn rms_norm (was CMD2).
        // GPU SDPA path: read from `gpu_attn_out` (zero-host-stage).
        // CPU SDPA / linear-attn paths: read from `batch_out[6]`.
        let oproj_io = steps
            .iter()
            .zip(gpu_attn_args)
            .map(|(b, args)| {
                let input = if args.is_some() {
                    buffer_pool.handle(b.gpu_attn_out)
                } else {
                    buffer_pool.handle(b.o_proj_stack)
                };
                (input, buffer_pool.handle(b.output))
            })
            .collect();
        matvec(o_proj.w_off, o_proj.s_off, o_proj.b_off, v.hidden_dim as u32, o_proj.in_dim, o_proj.bits, oproj_io);
        for b in &steps {
            encode_residual_add(
                cmdbuf,
                &resid_add,
                buffer_pool.handle(b.output),
                buffer_pool.handle(b.input), // residual source — see slice 5d-2 note
                buffer_pool.handle(b.h_mid),
                v.hidden_dim as u32,
            );
            encode_rms_norm_pair(
                cmdbuf,
                &sum_sq,
                &apply,
                buffer_pool.handle(b.h_mid),
                wf_buf.buffer(),
                post_attn_norm_w,
                buffer_pool.handle(b.normed),
                buffer_pool.handle(b.sum_sq),
                v.hidden_dim as u32,
            );
        }

        // gate logits + shared-expert gate scalar + shared FFN
        // gate/up matvecs (was CMD3a).
        let hidden = v.hidden_dim as u32;
        macro_rules! from_normed {
            ($field:ident) => {
                steps.iter().map(|b| (buffer_pool.handle(b.normed), buffer_pool.handle(b.$field))).collect()
            };
        }
        matvec(gate_w, gate_s, gate_b, v.num_experts as u32, hidden, gate_bits, from_normed!(gate_logits));
        if let Some(sh) = shared {
            matvec(sh.seg_w, sh.seg_s, sh.seg_b, 1, hidden, seg_bits, from_normed!(shared_gate));
            let inter = v.shared_intermediate as u32;
            matvec(sh.gate_w, sh.gate_s, sh.gate_b, inter, hidden, s_gate_bits, from_normed!(shared_gate_out));
            matvec(sh.up_w, sh.up_s, sh.up_b, inter, hidden, s_up_bits, from_normed!(shared_up_out));

            // GPU swiglu — was the CPU loop between CMD3a and CMD3a-b.
            for b in &steps {
                encode_swiglu_buf(
                    cmdbuf,
                    &swiglu,
                    buffer_pool.handle(b.shared_gate_out),
                    buffer_pool.handle(b.shared_up_out),
                    buffer_pool.handle(b.shared_act),
                    inter,
                );
            }

            // shared_down matvec (was CMD3a-b).
            let down_io = steps.iter().map(|b| (buffer_pool.handle(b.shared_act), buffer_pool.handle(b.shared_out))).collect();
            matvec(sh.down_w, sh.down_s, sh.down_b, hidden, inter, s_down_bits, down_io);
        }

    }
    Ok(())
}

/// After [`encode_post_attention`]'s command buffer completed: the CPU
/// MoE router on `gpu.buffers`' gate logits and the shared-gate scalar.
pub(in crate::riir) fn finish_post_attention(
    gpu: &GpuLayerCtx<'_>,
    k_active: usize,
) -> Result<PostAttnIntermediates, LayerForwardError> {
    let GpuLayerCtx {
        layer_cache,
        buffers,
        buffer_pool,
        ..
    } = *gpu;
    let v = VARIANT;
    let shared = layer_cache.shared.as_ref();

    // ── CPU: MoE router on the gate logits ───────────────────────
    let mut scores = read_buffer_to_vec(buffer_pool.handle(buffers.gate_logits), v.num_experts);
    crate::riir::io::routing_trace::dump_gate(&scores, || {
        read_buffer_to_vec(buffer_pool.handle(buffers.shared_gate), 1)[0]
    });
    let mut routing_indices = vec![0i32; k_active];
    let mut routing_weights = vec![0f32; k_active];
    moe_router_cpu(
        &mut scores,
        k_active,
        &mut routing_indices,
        &mut routing_weights,
    )?;
    crate::riir::io::routing_trace::stash_probs(&scores);

    // Read shared-gate score scalar (pre-sigmoid). Unused (0) without
    // a shared expert — the no-shared combine never reads it.
    let shared_gate_score = if shared.is_some() {
        let s = read_buffer_to_vec(buffer_pool.handle(buffers.shared_gate), 1);
        s[0]
    } else {
        0.0
    };

    Ok(PostAttnIntermediates {
        routing_indices,
        routing_weights,
        shared_gate_score,
    })
}

/// B3-era variant of [`post_attention_pre_moe`] that assumes
/// `buffers.output` already holds the o_proj result (typically
/// populated via batched o_proj outside this function). Skips the
/// o_proj matvec entirely; runs residual_add → post-attn rms_norm →
/// gate logits → shared-gate scalar → shared FFN inside the caller-
/// owned `cmdbuf`.
///
/// B4 superseded this for `batched_full_attn_layer_forward` by also
/// batching the shared FFN externally.
/// Kept here as a forward-looking building block for callers (e.g.
/// a future eval_token path) that want o_proj batched but per-token
/// shared FFN inside one cmdbuf.
#[allow(dead_code, clippy::too_many_arguments)]
pub(in crate::riir) fn post_attention_post_o_proj_to_intermediates(
    metal: &mut MetalContext,
    cmdbuf: &CommandBufferRef,
    wf: &WeightFile,
    wf_buf: &MtlWeightBuf,
    layer_cache: &LayerWeightCache,
    buffers: &LayerForwardBuffers,
    buffer_pool: &MetalBufferPool,
    layer_idx: usize,
    k_active: usize,
) -> Result<PostAttnIntermediates, LayerForwardError> {
    let v = VARIANT;

    let gate_bits = bits_of(wf, &format!("model.layers.{layer_idx}.mlp.gate.weight"));
    let seg_bits = bits_of(
        wf,
        &format!("model.layers.{layer_idx}.mlp.shared_expert_gate.weight"),
    );
    let s_gate_bits = bits_of(
        wf,
        &format!("model.layers.{layer_idx}.mlp.shared_expert.gate_proj.weight"),
    );
    let s_up_bits = bits_of(
        wf,
        &format!("model.layers.{layer_idx}.mlp.shared_expert.up_proj.weight"),
    );
    let s_down_bits = bits_of(
        wf,
        &format!("model.layers.{layer_idx}.mlp.shared_expert.down_proj.weight"),
    );

    let post_attn_norm_w = layer_cache.post_attention_layernorm_w;
    let gate_w = layer_cache.gate.w;
    let gate_s = layer_cache.gate.s;
    let gate_b = layer_cache.gate.b;
    let shared = layer_cache
        .shared
        .as_ref()
        .ok_or(LayerForwardError::MissingTensor {
            layer: layer_idx,
            tensor: "mlp.shared_expert (variant has no shared expert)",
        })?;
    let shared_up_w = shared.up_w;
    let shared_up_s = shared.up_s;
    let shared_up_b = shared.up_b;
    let shared_gate_w = shared.gate_w;
    let shared_gate_s = shared.gate_s;
    let shared_gate_b = shared.gate_b;
    let shared_down_w = shared.down_w;
    let shared_down_s = shared.down_s;
    let shared_down_b = shared.down_b;
    let seg_w = shared.seg_w;
    let seg_s = shared.seg_s;
    let seg_b = shared.seg_b;

    let mv = MatvecPipelines::fetch(metal)?;
    let sum_sq = metal.pipeline("rms_norm_sum_sq")?.clone();
    let apply = metal.pipeline("rms_norm_apply_bf16")?.clone();
    let resid_add = metal.pipeline("residual_add")?.clone();
    let swiglu = metal.pipeline("swiglu_fused")?.clone();

    encode_residual_add(
        cmdbuf,
        &resid_add,
        buffer_pool.handle(buffers.output),
        buffer_pool.handle(buffers.input),
        buffer_pool.handle(buffers.h_mid),
        v.hidden_dim as u32,
    );
    encode_rms_norm_pair(
        cmdbuf,
        &sum_sq,
        &apply,
        buffer_pool.handle(buffers.h_mid),
        wf_buf.buffer(),
        post_attn_norm_w,
        buffer_pool.handle(buffers.normed),
        buffer_pool.handle(buffers.sum_sq),
        v.hidden_dim as u32,
    );
    encode_matvec(
        cmdbuf,
        &mv,
        wf_buf,
        &MatvecSpec {
            w_off: gate_w,
            s_off: gate_s,
            b_off: gate_b,
            input: buffer_pool.handle(buffers.normed),
            output: buffer_pool.handle(buffers.gate_logits),
            out_dim: v.num_experts as u32,
            in_dim: v.hidden_dim as u32,
            bits: gate_bits,
        },
    );
    encode_matvec(
        cmdbuf,
        &mv,
        wf_buf,
        &MatvecSpec {
            w_off: seg_w,
            s_off: seg_s,
            b_off: seg_b,
            input: buffer_pool.handle(buffers.normed),
            output: buffer_pool.handle(buffers.shared_gate),
            out_dim: 1,
            in_dim: v.hidden_dim as u32,
            bits: seg_bits,
        },
    );
    encode_matvec(
        cmdbuf,
        &mv,
        wf_buf,
        &MatvecSpec {
            w_off: shared_gate_w,
            s_off: shared_gate_s,
            b_off: shared_gate_b,
            input: buffer_pool.handle(buffers.normed),
            output: buffer_pool.handle(buffers.shared_gate_out),
            out_dim: v.shared_intermediate as u32,
            in_dim: v.hidden_dim as u32,
            bits: s_gate_bits,
        },
    );
    encode_matvec(
        cmdbuf,
        &mv,
        wf_buf,
        &MatvecSpec {
            w_off: shared_up_w,
            s_off: shared_up_s,
            b_off: shared_up_b,
            input: buffer_pool.handle(buffers.normed),
            output: buffer_pool.handle(buffers.shared_up_out),
            out_dim: v.shared_intermediate as u32,
            in_dim: v.hidden_dim as u32,
            bits: s_up_bits,
        },
    );
    encode_swiglu_buf(
        cmdbuf,
        &swiglu,
        buffer_pool.handle(buffers.shared_gate_out),
        buffer_pool.handle(buffers.shared_up_out),
        buffer_pool.handle(buffers.shared_act),
        v.shared_intermediate as u32,
    );
    encode_matvec(
        cmdbuf,
        &mv,
        wf_buf,
        &MatvecSpec {
            w_off: shared_down_w,
            s_off: shared_down_s,
            b_off: shared_down_b,
            input: buffer_pool.handle(buffers.shared_act),
            output: buffer_pool.handle(buffers.shared_out),
            out_dim: v.hidden_dim as u32,
            in_dim: v.shared_intermediate as u32,
            bits: s_down_bits,
        },
    );
    metal.commit_and_wait_labeled(cmdbuf, "post_attn_post_oproj.cmd");

    let mut scores = read_buffer_to_vec(buffer_pool.handle(buffers.gate_logits), v.num_experts);
    let mut routing_indices = vec![0i32; k_active];
    let mut routing_weights = vec![0f32; k_active];
    moe_router_cpu(
        &mut scores,
        k_active,
        &mut routing_indices,
        &mut routing_weights,
    )?;
    let shared_gate_score = {
        let s = read_buffer_to_vec(buffer_pool.handle(buffers.shared_gate), 1);
        s[0]
    };
    Ok(PostAttnIntermediates {
        routing_indices,
        routing_weights,
        shared_gate_score,
    })
}

/// Second half of [`post_attention_tail`]: K-expert FFN dispatch +
/// combine (and optional chain-rms-norm into the next layer's input)
/// against the [`PostAttnIntermediates`] from
/// [`post_attention_pre_moe`]. Handles the prefetch hit/miss state
/// machine, sync-pread for misses, records actuals for the next
/// token's prediction, and fires the async K-expert dispatch.
///
/// On return, `*deferred` holds the in-flight K-expert dispatch.
/// The caller drains it (next layer's top-of-forward
/// `complete_deferred_experts_into`, or `RsCtx::layer_forward_dump`'s
/// post-dispatch drain).
#[allow(clippy::too_many_arguments)]
/// Whether [`moe_dispatch_per_token`] dispatches resident experts
/// before the disk reads of the others (`STREAMMOE_EARLY_EXPERTS=0`
/// turns it off).
fn early_experts_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("STREAMMOE_EARLY_EXPERTS").map_or(true, |v| v != "0"))
}

pub(in crate::riir) fn moe_dispatch_per_token(
    metal: &mut MetalContext,
    wf_buf: &MtlWeightBuf,
    buffers: &LayerForwardBuffers,
    buffer_pool: &MetalBufferPool,
    moe: &mut MoeBuffers,
    deferred: &mut crate::riir::moe::deferred::DeferredRing,
    layer_idx: usize,
    expert_files: &ExpertFiles,
    pool: &rayon::ThreadPool,
    prefetch: &mut crate::riir::io::prefetch::PrefetchState,
    prefetch_set: usize,
    intermediates: &PostAttnIntermediates,
    gpu_combine: bool,
    chain_next_norm_off: Option<u64>,
) -> Result<(), LayerForwardError> {
    let v = VARIANT;

    // ── CMD3b: K-expert FFN + combine via slice 9b — async ───────
    //
    // Slice 5d-5 (production fast path, `gpu_combine = true`): pread
    // K expert blobs DIRECTLY into `moe.data[slot]`'s shared-storage
    // pages, then encode the dispatch with GPU buffer refs for the
    // post-attn-norm/residual/shared-out inputs. Saves ~7 MB / layer
    // of host memcpy (the intermediate `expert_data: Vec<u8>` is
    // gone) on top of slice 5d-4's ~2 MB / layer of input
    // round-tripping.
    //
    // The slot-reuse pattern is sound: each layer's K-expert dispatch
    // is waited at the top of the next layer's
    // `complete_deferred_experts_into`, so `moe.data[slot]` is GPU-
    // quiescent by the time this layer preads new bytes into it.
    //
    // CPU-combine fallback path (`gpu_combine = false`) still routes
    // through the host-slice variant — `DeferredMode::Cpu` needs host
    // snapshots of `h_mid` / `shared_out` for the finalize pass.
    let indices = &intermediates.routing_indices;
    let weights = &intermediates.routing_weights;
    let shared_gate_score = intermediates.shared_gate_score;
    let k = indices.len();
    for &idx in indices.iter() {
        expert_files.record_pick(layer_idx, idx as usize, 1);
    }
    crate::riir::io::routing_trace::record(layer_idx, indices);
    if crate::riir::io::guess_trace::enabled() {
        // SAFETY: shared-storage buffer of `hidden_dim` f32s; CMD2+3,
        // which wrote it, has completed (the routing came from it).
        let h_mid = unsafe {
            std::slice::from_raw_parts(
                buffer_pool.handle(buffers.h_mid).contents() as *const f32,
                v.hidden_dim,
            )
        };
        let hot = expert_files.hot_tier();
        crate::riir::io::guess_trace::record(layer_idx, h_mid, indices, weights, v.num_experts, |e| {
            hot.is_some_and(|h| h.contains(layer_idx, e))
        });
    }

    if gpu_combine {
        // Bindings layout: one `(&Buffer, byte_offset)` per active
        // expert slot — the K-expert kernel reads its expert weights
        // from those buffers. Two paths, chosen by the run-time gate:
        //
        // - **Mmap** (a3b and other variants whose expert working set
        //   fits ≤ 75% of physical RAM): bind directly to the per-
        //   layer mmap'd Metal buffer at `expert_idx * expert_size`
        //   offset. Zero host I/O on the per-token critical path.
        // - **Pread** (a17b — working set larger than the page cache
        //   can keep warm): run the speculative-prefetch state
        //   machine. Each slot binds to `data_prefetch[set][buf_idx]`
        //   on a hit (already loaded by the previous layer's
        //   prefetch) or `data_synced[slot]` on a miss (sync-pread
        //   here). See `expert_io_mode::select` for the gate, and
        //   `prefetch.rs` for the state machine.
        let bindings_synced; // backing storage for the pread arm
        // Slots whose FFN went out early (resident experts); the main
        // dispatch skips them.
        let mut early_done: Vec<bool> = Vec::new();
        let bindings: Vec<(&metal::Buffer, u64)> = if prefetch.mode().is_mmap() {
            indices
                .iter()
                .map(|&idx| {
                    expert_files
                        .mmap_buffer_for_expert(layer_idx, idx as u32)
                        .expect("mmap buffer missing for expert")
                })
                .collect()
        } else {
            use crate::riir::io::prefetch::SlotSource;
            use rayon::prelude::*;
            const MAX_K: usize = crate::riir::moe::expert_forward::MAX_K;

            // 0. Hot tier first: a resident expert binds its RAM slot
            //    directly (zero copy, zero I/O) and skips steps 2-3.
            let mut hot_bind: [Option<(&metal::Buffer, u64)>; MAX_K] = [None; MAX_K];
            if let Some(hot) = expert_files.hot_tier() {
                for slot in 0..k {
                    hot_bind[slot] = hot.lookup(layer_idx, indices[slot] as usize);
                }
            }

            // 0b. If some experts must still come from disk, start the
            //     resident ones' FFN now: the GPU works through the
            //     reads below instead of idling (and slowing down).
            let hot_n = hot_bind[..k].iter().filter(|b| b.is_some()).count();
            if early_experts_enabled() && hot_n > 0 && hot_n < k {
                let first = hot_bind[..k].iter().flatten().next().copied().expect("hot_n > 0");
                let early_bind: Vec<(&metal::Buffer, u64)> =
                    hot_bind[..k].iter().map(|b| b.unwrap_or(first)).collect();
                let ready: Vec<bool> = hot_bind[..k].iter().map(Option::is_some).collect();
                let early = crate::riir::moe::expert_forward::encode_experts_early(
                    metal,
                    moe,
                    buffer_pool,
                    buffer_pool.handle(buffers.normed),
                    &early_bind,
                    &ready,
                )?;
                if let Some(cmdbuf) = early {
                    cmdbuf.commit();
                    crate::riir::backend::gpu::gpu_timing::mark("commit:moe.experts_early");
                    crate::riir::backend::gpu::gpu_timing::record_later("moe.experts_early", &cmdbuf);
                    early_done = ready;
                }
            }

            // 1. What the in-flight prefetch for THIS layer is loading,
            //    without waiting for it: the misses below start at once
            //    and run alongside it. Everything from here to the last
            //    bound slot landing is I/O wait on the critical path.
            let io_t0 = std::time::Instant::now();
            crate::riir::io::io_trace::mark('R', layer_idx);
            crate::riir::backend::gpu::gpu_timing::mark("io_start");
            let prefetch_status = prefetch.begin_layer(layer_idx);

            // 2. Per-slot hit/miss decision. Set-based, not
            //    position-locked: the actual expert at slot `s` may
            //    have been prefetched into a different buf_idx than
            //    `s`. We record the buf_idx on hit so the encoder
            //    binds the correct prefetch slot.
            let mut data_set_per_slot: [SlotSource; MAX_K] = [SlotSource::Synced; MAX_K];
            let mut hit_count: u64 = 0;
            if let Some(status) = prefetch_status {
                for slot in 0..k {
                    if hot_bind[slot].is_some() {
                        continue;
                    }
                    let actual = indices[slot];
                    for buf_idx in 0..status.k {
                        if status.loaded_indices[buf_idx] == actual {
                            data_set_per_slot[slot] = SlotSource::Prefetched(buf_idx);
                            hit_count += 1;
                            break;
                        }
                    }
                }
            }
            // 3. Parallel sync-pread the misses into data_synced.
            //    Hoist disjoint-slice array outside the rayon closure
            //    so the closure captures `[&mut [u8]; MAX_K]` (Send)
            //    instead of `&mut MoeBuffers` (which it can't).
            //    No misses (every expert hot or prefetched): skip the
            //    pool, whose wake-up alone costs ~40 µs a layer.
            let mut dsts = moe.data_synced_slots_mut_array(buffer_pool);
            let misses = (0..k).any(|s| hot_bind[s].is_none() && data_set_per_slot[s] == SlotSource::Synced);
            if misses {
                pool.install(
                    || -> Result<(), crate::riir::io::expert_io::ExpertIoError> {
                        dsts[..k]
                            .par_iter_mut()
                            .enumerate()
                            .try_for_each(|(slot, dst)| {
                                if hot_bind[slot].is_none() && data_set_per_slot[slot] == SlotSource::Synced
                                {
                                    let expert_idx = indices[slot] as usize;
                                    expert_files.read_expert_disk(layer_idx, expert_idx, *dst)
                                } else {
                                    Ok(())
                                }
                            })
                    },
                )?;
            }
            // 3a. Wait for the prefetch slots this layer binds (wrong
            //     guesses keep reading in the background). A slot that
            //     failed is read synchronously instead.
            for slot in 0..k {
                if let SlotSource::Prefetched(buf_idx) = data_set_per_slot[slot] {
                    if !prefetch.wait_slot(layer_idx, buf_idx) {
                        expert_files.read_expert_disk(layer_idx, indices[slot] as usize, dsts[slot])?;
                        data_set_per_slot[slot] = SlotSource::Synced;
                        hit_count -= 1;
                    }
                }
            }
            let hot_count = hot_bind[..k].iter().filter(|b| b.is_some()).count() as u64;
            prefetch.record_outcome(hit_count, k as u64 - hit_count - hot_count);
            expert_files.counters().record_decode_layer(layer_idx, hot_count, hit_count);
            expert_files.counters().record_io_wait(io_t0.elapsed().as_nanos() as u64);
            crate::riir::io::io_trace::mark('W', layer_idx);
            crate::riir::backend::gpu::gpu_timing::mark("io_end");

            // 3b. Cross-layer guesses (plan phase 6): keep this layer's
            //     post-attention residual for the next layer's guess.
            //     CMD2+3 (which wrote `h_mid`) has completed and this
            //     layer's expert dispatch isn't committed yet.
            if let Some(c) = prefetch.cross_mut() {
                if c.can_guess(layer_idx + 1) {
                    // SAFETY: shared-storage buffer of `hidden_dim`
                    // f32s; no GPU work writing it is in flight.
                    let h_mid = unsafe {
                        std::slice::from_raw_parts(
                            buffer_pool.handle(buffers.h_mid).contents() as *const f32,
                            v.hidden_dim,
                        )
                    };
                    c.snapshot(layer_idx, h_mid);
                }
            }

            // 4. Score the previous-token guess (telemetry), then
            //    record actuals as the prediction for the next
            //    token's same-layer prefetch. Done before dispatch
            //    so it's independent of dispatch success.
            {
                use crate::riir::io::io_stats::{Guesser, guess_overlap};
                if let Some(prev) = prefetch.predict_for(layer_idx) {
                    let correct = guess_overlap(&prev[..k], &indices[..k]);
                    expert_files.counters().record_guess(Guesser::PrevToken, k as u64, correct);
                }
                let cross = prefetch.cross_mut().and_then(|c| c.take_guess_for(layer_idx));
                if let Some(cross) = cross {
                    let correct = guess_overlap(&cross[..k], &indices[..k]);
                    expert_files.counters().record_guess(Guesser::CrossLayer, k as u64, correct);
                }
            }
            // Strongest pick first, so a prefetch limited to the top
            // few reads the likeliest repeats. Only the guess is
            // reordered; the dispatch below uses `indices` as routed.
            let mut order: [usize; MAX_K] = std::array::from_fn(|i| i);
            order[..k].sort_by(|&a, &b| weights[b].total_cmp(&weights[a]));
            let mut actuals: [i32; MAX_K] = [0; MAX_K];
            for (dst, &i) in actuals[..k].iter_mut().zip(&order[..k]) {
                *dst = indices[i];
            }
            prefetch.record_actual(layer_idx, actuals);

            // 5. Build per-slot bindings — hits read from
            //    `data_prefetch[set][buf_idx]`, misses from
            //    `data_synced[slot]`. Both buffers hold ONE expert
            //    each, so the byte offset is always 0 (unlike the
            //    mmap path, where the buffer holds the whole layer).
            bindings_synced = (0..k)
                .map(|slot| match data_set_per_slot[slot] {
                    SlotSource::Synced => moe.data_synced_id(slot),
                    SlotSource::Prefetched(buf_idx) => moe.data_prefetch_id(prefetch_set, buf_idx),
                })
                .collect::<Vec<_>>();
            bindings_synced
                .iter()
                .enumerate()
                .map(|(slot, id)| hot_bind[slot].unwrap_or((buffer_pool.handle(*id), 0u64)))
                .collect()
        };

        let chain_rms_pipes = if chain_next_norm_off.is_some() {
            Some(crate::riir::backend::gpu::gpu_norm::RmsNormBf16Pipelines {
                sum: metal.pipeline("rms_norm_sum_sq")?.clone(),
                apply: metal.pipeline("rms_norm_apply_bf16")?.clone(),
            })
        } else {
            None
        };
        let chain = chain_next_norm_off.and_then(|off| {
            chain_rms_pipes.as_ref().map(|pipes| ChainToNormed {
                pipes,
                wf_buf: wf_buf.buffer(),
                next_norm_off: off,
                combine_out: buffer_pool.handle(buffers.input),
                chain_sum_sq: buffer_pool.handle(buffers.sum_sq),
                chain_normed: buffer_pool.handle(buffers.normed),
                eps: RMS_NORM_EPS,
            })
        });
        gpu_batched_experts_begin_mmap(
            metal,
            moe,
            buffer_pool,
            deferred,
            k as i32,
            buffer_pool.handle(buffers.normed),
            buffer_pool.handle(buffers.h_mid),
            buffer_pool.handle(buffers.shared_out),
            weights,
            shared_gate_score,
            layer_idx as i32,
            &bindings,
            chain,
            &early_done,
        )?;
    } else {
        let expert_size = expert_files.expert_size();
        let mut expert_data = vec![0u8; k * expert_size];
        for slot in 0..k {
            let expert_idx = indices[slot] as usize;
            let dst = &mut expert_data[slot * expert_size..(slot + 1) * expert_size];
            expert_files.read_expert(layer_idx, expert_idx, dst)?;
        }
        let h_mid_host = read_buffer_to_vec(buffer_pool.handle(buffers.h_mid), v.hidden_dim);
        let shared_out_host =
            read_buffer_to_vec(buffer_pool.handle(buffers.shared_out), v.hidden_dim);
        let normed_host = read_buffer_to_vec(buffer_pool.handle(buffers.normed), v.hidden_dim);
        let payload = ExpertPayload {
            h_post: &normed_host,
            h_mid: &h_mid_host,
            shared_out: &shared_out_host,
            expert_weights: weights,
            shared_gate_score,
        };
        gpu_batched_experts_begin(
            metal,
            moe,
            buffer_pool,
            deferred,
            k as i32,
            &expert_data,
            payload,
            layer_idx as i32,
            /* gpu_combine = */ false,
        )?;
    }

    Ok(())
}

/// Copy `len` f32s from a shared-storage Metal buffer into a fresh
/// `Vec`. Used by the layer-forward dump path and full-attn host
/// staging where the persistent buffers are bare `metal::Buffer`s
/// (not [`MtlBuffer<f32>`](crate::riir::backend::gpu::metal::MtlBuffer)). Direct
/// counterpart to [`MtlBuffer::to_vec`](crate::riir::backend::gpu::metal::MtlBuffer::to_vec)
/// for the unwrapped-buffer case.
///
/// # Safety
///
/// Caller must ensure no GPU command buffer writing to `b` is in
/// flight. Typical discipline: a `wait_until_completed` on the most
/// recent dispatch, or a `complete_deferred_experts_into` drain
/// before the read.
pub(in crate::riir) fn read_buffer_to_vec(b: &Buffer, len: usize) -> Vec<f32> {
    let ptr = b.contents() as *const f32;
    // SAFETY: see fn docs.
    unsafe { std::slice::from_raw_parts(ptr, len).to_vec() }
}

#[allow(clippy::too_many_arguments)]
fn encode_rms_norm_pair(
    cmdbuf: &CommandBufferRef,
    sum_pipe: &ComputePipelineState,
    apply_pipe: &ComputePipelineState,
    input: &Buffer,
    weight_buf: &Buffer,
    weight_off: u64,
    output: &Buffer,
    sum_sq: &Buffer,
    dim: u32,
) {
    {
        let enc = cmdbuf.new_compute_command_encoder();
        enc.set_compute_pipeline_state(sum_pipe);
        enc.set_buffer(0, Some(input), 0);
        enc.set_buffer(1, Some(sum_sq), 0);
        enc.set_bytes(2, 4, (&dim as *const u32).cast());
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    }
    {
        let enc = cmdbuf.new_compute_command_encoder();
        enc.set_compute_pipeline_state(apply_pipe);
        enc.set_buffer(0, Some(input), 0);
        enc.set_buffer(1, Some(weight_buf), weight_off as NSUInteger);
        enc.set_buffer(2, Some(sum_sq), 0);
        enc.set_buffer(3, Some(output), 0);
        let eps = RMS_NORM_EPS;
        enc.set_bytes(4, 4, (&dim as *const u32).cast());
        enc.set_bytes(5, 4, (&eps as *const f32).cast());
        let num_tgs = (dim + 255) / 256;
        enc.dispatch_thread_groups(
            MTLSize::new(num_tgs as NSUInteger, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        enc.end_encoding();
    }
}

/// One `swiglu_fused` dispatch into a fresh encoder. Mirrors the
/// shared-expert-FFN swiglu (`infer.m` `cpu_swiglu` at the production
/// path's `infer.m:2977`); replaces the CPU loop between the
/// shared `gate`/`up` matvecs and `shared_down`. Same kernel the
/// K-expert FFN uses (slice 9a — bit-exact per-PSO).
fn encode_swiglu_buf(
    cmdbuf: &CommandBufferRef,
    pipeline: &ComputePipelineState,
    gate: &Buffer,
    up: &Buffer,
    act: &Buffer,
    dim: u32,
) {
    let enc = cmdbuf.new_compute_command_encoder();
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(gate), 0);
    enc.set_buffer(1, Some(up), 0);
    enc.set_buffer(2, Some(act), 0);
    enc.set_bytes(3, 4, (&dim as *const u32).cast());
    let num_tgs = (dim + 255) / 256;
    enc.dispatch_thread_groups(
        MTLSize::new(num_tgs as NSUInteger, 1, 1),
        MTLSize::new(256, 1, 1),
    );
    enc.end_encoding();
}

fn encode_residual_add(
    cmdbuf: &CommandBufferRef,
    pipeline: &ComputePipelineState,
    a: &Buffer,
    b: &Buffer,
    out: &Buffer,
    dim: u32,
) {
    let enc = cmdbuf.new_compute_command_encoder();
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(a), 0);
    enc.set_buffer(1, Some(b), 0);
    enc.set_buffer(2, Some(out), 0);
    enc.set_bytes(3, 4, (&dim as *const u32).cast());
    let num_tgs = (dim + 255) / 256;
    enc.dispatch_thread_groups(
        MTLSize::new(num_tgs as NSUInteger, 1, 1),
        MTLSize::new(256, 1, 1),
    );
    enc.end_encoding();
}

/// Batched-prefill linear-attention forward — session-5 Phase 1.
///
/// Sibling of [`crate::riir::attn::full_attn_forward::batched_full_attn_layer_forward`]
/// for the linear-attn layers in the qwen3_5_moe family. Replaces the
/// per-token fallback inside [`crate::riir::step_internal_batched_gqa`] that
/// the post-session-4 profile flagged as 55% of prefill inclusive time
/// (vs. 9.9% for the batched full-attn path).
///
/// ## Phases
///
/// 1. **Per-token input rms_norm** (Phase 1a, host bounce — mirrors
///    full-attn's Phase 1a).
/// 2. **Batched projections** (Phase 1b): qkv / z / beta / alpha via
///    four `encode_matvec_n_tokens` calls into per-projection stacks.
/// 3. **Per-token recurrent kernels in one cmdbuf** (Phase 1c): N×5
///    dispatches (conv1d_step → rms_norm_qk → compute_decay_beta →
///    delta_net_step → gated_rms_norm) encoded into a single command
///    buffer. The recurrence buffers (`conv_state`, `delta_state`)
///    serialise on Metal encoder order within the cmdbuf, so state[t]
///    is visible to state[t+1] without a per-token commit. **This is
///    the win** — eliminates the per-token commit_and_wait dominating
///    the linear_attn_layer_forward profile.
/// 4. **Batched o_proj** (Phase 1d): one `encode_matvec_n_tokens` from
///    `value_out_stack` (gated_rms_norm output) → `o_proj_stack`.
/// 5. **Per-token post-attn tail** (Phase 1e): residual_add +
///    post-attn rms_norm + gate logits + shared-expert gate scalar +
///    CPU MoE routing. Same
///    pattern as full-attn's Phase 3c.
/// 6. **Batched shared FFN** (Phase 1f): three `encode_matvec_n_tokens`
///    + flat-dispatch `swiglu_fused` over `h_post_stack`. Mirrors
///    full-attn's Phase 3d exactly.
/// 7. **Batched MoE permute-fuse** (Phase 1g): one
///    `encode_moe_batched_permute_fuse` over the joint N×k_active
///    routing CSR. Mirrors full-attn's Phase 3e.
/// 8. **CPU combine** (Phase 1h): per-token
///    `h_mid + moe_sum + sigmoid(shared_gate) * shared_out`.
///
/// Recurrence state (`buffers.conv_state[layer_idx]`,
/// `buffers.delta_state[layer_idx]`) is advanced by N steps. The
/// 1-token-sized scratch buffers (`conv_output`, `delta_g_decay`,
/// `delta_beta`, `delta_output`) are reused per-token within the
/// Phase 1c cmdbuf — write-then-read serialises on encoder order.
///
/// `layer_state` is the host-side recurrence mirror. Not consumed
/// today (parity with [`linear_attn_layer_forward`]'s `_layer_state`),
/// kept on the signature for symmetry with the per-token oracle.
#[allow(clippy::too_many_arguments)]
pub(in crate::riir) fn batched_linear_attn_layer_forward<B>(
    backend: &mut B,
    wf: &WeightFile,
    layer_cache: &LayerWeightCache,
    buffers: &LayerForwardBuffers,
    layer_idx: usize,
    n_tokens: usize,
    k_active: usize,
    expert_files: &ExpertFiles,
    io_pool: &rayon::ThreadPool,
    moe_buffers: &mut crate::riir::moe::expert_forward::MoeBuffers,
    _layer_state: &mut LinearAttnState,
    // Session-5 Phase 3: when `Some`, the caller has fired
    // `prefetch.dispatch` for this layer and wants the bucket-vs-
    // prediction set match + record_outcome / record_actual. Only
    // enabled by `step_internal_batched_gqa` at N == 1 (decode
    // re-routed eval_token shape) and only in pread mode. Moved into
    // `moe_block_forward` unchanged.
    prefetch: Option<PrefetchEnv<'_>>,
    // S10b-1a-ii (session 11): hidden in/out are pool BufIds. The
    // orchestrator owns the alternating double-buffer pair and passes
    // ids per layer; this producer resolves to `&metal::Buffer` via
    // `buffer_pool.handle(...)` at the top of the body.
    hidden_in_id: BufId<HiddenBuf>,
    hidden_out_id: BufId<HiddenBuf>,
    // S10b-2: run-lifetime scratch BufIds for the batched graph,
    // allocated once at max chunk width. Replaces the per-layer
    // `pool.alloc` of the pre-MoE transients. `scratch` holds the
    // linear-attn `graph1` transients; `moe` is the shared MoE-block
    // scratch (boundary buffers + `graph2` working set).
    scratch: &LinearAttnGraphScratch,
    moe: &MoeGraphScratch,
    // False: stop after `graph1` (its outputs wait in `moe`'s
    // boundary buffers for a bounded layer-major window's
    // `moe_window_forward`).
    run_moe: bool,
) -> Result<(), LayerForwardError>
where
    B: Backend,
    LayerForwardError: From<B::Error>,
    LayerForwardError: From<<B::Pool as BufferPool>::Error>,
{
    use crate::riir::moe::expert_forward::MAX_K;

    // S10b-1b (session 11): no parts_mut destructure here — Phase 2's
    // graph build owns its own pool borrow inside an inner scope, then
    // re-borrows after `backend.execute(&graph)` for the imperative
    // MoE block (1f-1h).

    let v = VARIANT;
    debug_assert!(k_active <= MAX_K);

    let linear_layer_idx =
        linear_layer_idx_for(layer_idx).ok_or(LayerForwardError::MissingTensor {
            layer: layer_idx,
            tensor: "linear_layer_idx (batched called on full-attn layer)",
        })?;

    let hidden_dim = v.hidden_dim;
    let conv_dim = v.linear_conv_dim();
    let total_value = v.linear_total_value();
    let num_v_heads = v.linear_num_v_heads;

    // Per-tensor bit widths. Same lookups as the per-token path.
    let qkv_bits = bits_of(
        wf,
        &format!("model.layers.{layer_idx}.linear_attn.in_proj_qkv.weight"),
    );
    let z_bits = bits_of(
        wf,
        &format!("model.layers.{layer_idx}.linear_attn.in_proj_z.weight"),
    );
    let alpha_bits = bits_of(
        wf,
        &format!("model.layers.{layer_idx}.linear_attn.in_proj_a.weight"),
    );
    let beta_bits = bits_of(
        wf,
        &format!("model.layers.{layer_idx}.linear_attn.in_proj_b.weight"),
    );
    let o_bits = bits_of(
        wf,
        &format!("model.layers.{layer_idx}.linear_attn.out_proj.weight"),
    );

    let attn = layer_cache
        .attn
        .linear()
        .ok_or(LayerForwardError::MissingTensor {
            layer: layer_idx,
            tensor: "linear_attn weights (batched called on full-attn layer)",
        })?;
    let qkv_w = attn.qkv_w;
    let qkv_s = attn.qkv_s;
    let qkv_b = attn.qkv_b;
    let z_w = attn.z_w;
    let z_s = attn.z_s;
    let z_b = attn.z_b;
    let beta_w = attn.beta_w;
    let beta_s = attn.beta_s;
    let beta_b = attn.beta_b;
    let alpha_w = attn.alpha_w;
    let alpha_s = attn.alpha_s;
    let alpha_b = attn.alpha_b;
    let conv1d_w = attn.conv1d_w;
    let a_log = attn.a_log;
    let dt_bias = attn.dt_bias;
    let gnorm_w = attn.gated_norm_w;
    let o_w = attn.o_proj_w;
    let o_s = attn.o_proj_s;
    let o_b = attn.o_proj_b;

    // ── Phase 1a–1e: pre-MoE chain via the Graph compiler. ───────
    // S10b-1b (session 11): the imperative encode_X_into chain that
    // S7-1a (session 6) fused into one cmdbuf is now expressed as a
    // [`crate::riir::backend::Graph`]. Each former encoder call becomes one
    // [`crate::riir::backend::Op`] push; `MetalBackend::execute` walks the op
    // list and records them into a single cmdbuf, preserving the
    // commit-fusion win. The recurrent `*NTokens` Ops loop internally
    // over n_tokens — they expect *stacked* transient buffers
    // (n_tokens × per_token_size), not the single-token scratch the
    // imperative loop reused.
    use crate::riir::backend::{Graph, Op, WeightRef};

    // Hoist bits lookups for gate + shared_expert_gate so we can build
    // the WeightRefs at graph-build time.
    let gate_bits = bits_of(wf, &format!("model.layers.{layer_idx}.mlp.gate.weight"));
    let seg_bits = bits_of(
        wf,
        &format!("model.layers.{layer_idx}.mlp.shared_expert_gate.weight"),
    );

    // Linear-attn layers only exist on the qwen3_5_moe family, which
    // always carries the gated shared expert.
    let shared = layer_cache
        .shared
        .as_ref()
        .ok_or(LayerForwardError::MissingTensor {
            layer: layer_idx,
            tensor: "mlp.shared_expert (variant has no shared expert)",
        })?;

    let value_dim = Variant::LINEAR_VALUE_DIM as u32;
    let k_heads_per_v = (v.linear_num_v_heads / v.linear_num_k_heads) as u32;
    let key_offset_per_token = (v.linear_num_k_heads * Variant::LINEAR_KEY_DIM) as u32;

    // Build the graph + allocate transient pool BufIds in an inner
    // scope so the `pool` borrow ends before `backend.execute(&graph)`.
    // BufIds for buffers consumed by the imperative MoE block (1f-1h)
    // and the host-side routing readback are returned out.
    let graph = {
        let mut g = Graph::new();

        // S10b-2: transient BufIds come from the run-lifetime
        // `LinearAttnGraphScratch`; the graph1→MoE boundary BufIds from
        // the shared `MoeGraphScratch` (both allocated once at max
        // chunk width) instead of a fresh per-layer `pool.alloc`.
        // Same local names so the Op pushes below are unchanged; the
        // `*NTokens` Ops stride by the real `n_tokens` and the
        // scratch buffers' max-chunk tail is simply unused.
        let normed_id = scratch.normed;
        let qkv_stack_id = scratch.qkv_stack;
        let z_stack_id = scratch.z_stack;
        let beta_stack_id = scratch.beta_stack;
        let alpha_stack_id = scratch.alpha_stack;
        let conv_out_stack_id = scratch.conv_out_stack;
        let g_decay_stack_id = scratch.g_decay_stack;
        let beta_gate_stack_id = scratch.beta_gate_stack;
        let delta_out_stack_id = scratch.delta_out_stack;
        let value_out_stack_id = scratch.value_out_stack;
        let o_proj_stack_id = scratch.o_proj_stack;
        let gate_logits_id = scratch.gate_logits;
        let h_mid_id = moe.h_mid;
        let h_post_id = moe.h_post;
        let shared_gate_id = moe.shared_gate;
        let routing_indices_id = moe.routing_indices;
        let routing_weights_id = moe.routing_weights;

        // Phase 1a — input rms_norm.
        g.push(Op::RmsNormBf16NTokens {
            label: "linear_attn.input_norm",
            // HiddenBuf → RmsNormIn via the union impl.
            x: hidden_in_id.into(),
            weight_off: layer_cache.input_layernorm_w,
            out: normed_id.into(),
            dim: hidden_dim as u32,
            n_tokens: n_tokens as u32,
            eps: RMS_NORM_EPS,
        });

        // Phase 1b — 4 batched projections (qkv / z / beta / alpha).
        g.push(Op::MatvecNTokens {
            label: "linear_attn.qkv_proj",
            weight: WeightRef {
                w_off: qkv_w,
                s_off: qkv_s,
                b_off: qkv_b,
                bits: qkv_bits,
            },
            input: normed_id.into(),
            input_off: 0,
            output: qkv_stack_id.into(),
            output_off: 0,
            in_dim: hidden_dim as u32,
            out_dim: conv_dim as u32,
            n_tokens: n_tokens as u32,
        });
        g.push(Op::MatvecNTokens {
            label: "linear_attn.z_proj",
            weight: WeightRef {
                w_off: z_w,
                s_off: z_s,
                b_off: z_b,
                bits: z_bits,
            },
            input: normed_id.into(),
            input_off: 0,
            output: z_stack_id.into(),
            output_off: 0,
            in_dim: hidden_dim as u32,
            out_dim: total_value as u32,
            n_tokens: n_tokens as u32,
        });
        g.push(Op::MatvecNTokens {
            label: "linear_attn.beta_proj",
            weight: WeightRef {
                w_off: beta_w,
                s_off: beta_s,
                b_off: beta_b,
                bits: beta_bits,
            },
            input: normed_id.into(),
            input_off: 0,
            output: beta_stack_id.into(),
            output_off: 0,
            in_dim: hidden_dim as u32,
            out_dim: num_v_heads as u32,
            n_tokens: n_tokens as u32,
        });
        g.push(Op::MatvecNTokens {
            label: "linear_attn.alpha_proj",
            weight: WeightRef {
                w_off: alpha_w,
                s_off: alpha_s,
                b_off: alpha_b,
                bits: alpha_bits,
            },
            input: normed_id.into(),
            input_off: 0,
            output: alpha_stack_id.into(),
            output_off: 0,
            in_dim: hidden_dim as u32,
            out_dim: num_v_heads as u32,
            n_tokens: n_tokens as u32,
        });

        // Phase 1c — recurrent loop. Each *NTokens Op below loops
        // internally over n_tokens. The Rust per-token loop is gone.
        g.push(Op::Conv1dStepNTokens {
            label: "linear_attn.conv1d_step",
            qkv_in: qkv_stack_id,
            conv_state: buffers.conv_state[linear_layer_idx],
            weight_off: conv1d_w,
            conv_out: conv_out_stack_id,
            conv_dim: conv_dim as u32,
            n_tokens: n_tokens as u32,
        });
        g.push(Op::RmsNormQkNTokens {
            label: "linear_attn.rms_norm_qk",
            x: conv_out_stack_id,
            num_k_heads: v.linear_num_k_heads as u32,
            key_dim: Variant::LINEAR_KEY_DIM as u32,
            key_offset_per_token,
            // conv_out is `q | k | v` per token: stride = conv_dim.
            per_token_total: conv_dim as u32,
            n_tokens: n_tokens as u32,
        });
        g.push(Op::ComputeDecayBetaNTokens {
            label: "linear_attn.compute_decay_beta",
            alpha_in: alpha_stack_id,
            beta_in: beta_stack_id,
            a_log_off: a_log,
            dt_bias_off: dt_bias,
            g_decay_out: g_decay_stack_id,
            beta_gate_out: beta_gate_stack_id,
            num_v_heads: num_v_heads as u32,
            n_tokens: n_tokens as u32,
        });
        g.push(Op::GatedDeltaNetChunkwise {
            label: "linear_attn.gated_delta_net_step",
            state: buffers.delta_state[linear_layer_idx],
            conv_out: conv_out_stack_id,
            g_decay: g_decay_stack_id,
            beta_gate: beta_gate_stack_id,
            output: delta_out_stack_id,
            num_v_heads: num_v_heads as u32,
            value_dim,
            k_heads_per_v,
            n_tokens: n_tokens as u32,
            chunk_size: 16,
        });
        g.push(Op::GatedRmsNormNTokens {
            label: "linear_attn.gated_rms_norm",
            values: delta_out_stack_id,
            z: z_stack_id,
            weight_off: gnorm_w,
            output: value_out_stack_id,
            num_v_heads: num_v_heads as u32,
            value_dim,
            n_tokens: n_tokens as u32,
            eps: RMS_NORM_EPS,
        });

        // Phase 1d — o_proj.
        g.push(Op::MatvecNTokens {
            label: "linear_attn.o_proj",
            weight: WeightRef {
                w_off: o_w,
                s_off: o_s,
                b_off: o_b,
                bits: o_bits,
            },
            input: value_out_stack_id.into(),
            input_off: 0,
            output: o_proj_stack_id.into(),
            output_off: 0,
            in_dim: total_value as u32,
            out_dim: hidden_dim as u32,
            n_tokens: n_tokens as u32,
        });

        // Phase 1e — residual + post-norm + gate matvec + shared-gate
        // matvec + GPU MoE router (softmax-topK + normalize).
        g.push(Op::ResidualAddNTokens {
            label: "linear_attn.residual_add",
            a: o_proj_stack_id,
            // HiddenBuf → RmsNormIn via the union impl.
            b: hidden_in_id.into(),
            out: h_mid_id,
            n_tokens: n_tokens as u32,
            dim: hidden_dim as u32,
        });
        g.push(Op::RmsNormBf16NTokens {
            label: "linear_attn.post_attn_norm",
            // ResidualBuf → RmsNormIn; MoeInputBuf → RmsNormOut.
            x: h_mid_id.into(),
            weight_off: layer_cache.post_attention_layernorm_w,
            out: h_post_id.into(),
            dim: hidden_dim as u32,
            n_tokens: n_tokens as u32,
            eps: RMS_NORM_EPS,
        });
        g.push(Op::MatvecNTokens {
            label: "linear_attn.gate_router",
            weight: WeightRef {
                w_off: layer_cache.gate.w,
                s_off: layer_cache.gate.s,
                b_off: layer_cache.gate.b,
                bits: gate_bits,
            },
            input: h_post_id.into(),
            input_off: 0,
            output: gate_logits_id.into(),
            output_off: 0,
            in_dim: hidden_dim as u32,
            out_dim: v.num_experts as u32,
            n_tokens: n_tokens as u32,
        });
        g.push(Op::MatvecNTokens {
            label: "linear_attn.shared_gate",
            weight: WeightRef {
                w_off: shared.seg_w,
                s_off: shared.seg_s,
                b_off: shared.seg_b,
                bits: seg_bits,
            },
            input: h_post_id.into(),
            input_off: 0,
            output: shared_gate_id.into(),
            output_off: 0,
            in_dim: hidden_dim as u32,
            out_dim: 1,
            n_tokens: n_tokens as u32,
        });
        g.push(Op::MoeSoftmaxTopK {
            label: "linear_attn.router_softmax_topk",
            logits: gate_logits_id,
            indices_out: routing_indices_id,
            weights_out: routing_weights_id,
            n_tokens: n_tokens as u32,
            n_experts: v.num_experts as u32,
            k: k_active as u32,
        });
        g.push(Op::MoeNormalizeWeights {
            label: "linear_attn.router_normalize",
            weights: routing_weights_id,
            n_tokens: n_tokens as u32,
            k: k_active as u32,
        });

        g
    };

    // S10b-2 Phase 4: on the first call, lifetime-color graph1's
    // transient BufIds (and pin them). Topology is layer- and
    // step-invariant, so one pass holds for the whole run. graph2 has
    // its own latch on `moe` (prefill-arc Phase 3 split the latches).
    if !scratch.commit_planned.get() {
        backend.pool_mut().commit_plan(&graph)?;
        scratch.commit_planned.set(true);
    }
    // Submit + wait. Single cmdbuf, single commit (the S7-1a fusion
    // is preserved by `MetalBackend::execute`'s default loop body).
    backend.execute(&graph, "graph_linear_attn")?;

    // Prefill-arc Phase 3b: host readback → CPU bucket build → expert
    // staging → graph2 are the shared `moe_block_forward`, driven
    // identically by the full-attn producer.
    if !run_moe {
        return Ok(());
    }
    moe_block_forward(
        backend,
        moe,
        wf,
        layer_cache,
        layer_idx,
        n_tokens,
        k_active,
        expert_files,
        io_pool,
        moe_buffers,
        prefetch,
        hidden_out_id,
    )
}

/// Run the shared MoE block — the tail half of every batched layer
/// forward, after the attention `graph1` has produced its outputs into
/// the [`MoeGraphScratch`] boundary buffers (`h_mid`, `h_post`,
/// `shared_gate`, `routing_indices`, `routing_weights`).
///
/// Identical for linear-attn and full-attn layers: host-reads the
/// router output, builds the expert buckets on the CPU, stages expert
/// weights (pread) or points at the mmap layer, then runs `graph2` —
/// shared FFN + MoE permute-fuse + combine into `hidden_out_id`. The
/// `graph2` `commit_plan` is gated by `moe.commit_planned` (its
/// topology is identical regardless of which attention kind produced
/// the inputs, so one pass holds for the whole run).
pub(in crate::riir) fn moe_block_forward<B>(
    backend: &mut B,
    moe: &MoeGraphScratch,
    wf: &WeightFile,
    layer_cache: &LayerWeightCache,
    layer_idx: usize,
    n_tokens: usize,
    k_active: usize,
    expert_files: &ExpertFiles,
    io_pool: &rayon::ThreadPool,
    moe_buffers: &mut crate::riir::moe::expert_forward::MoeBuffers,
    mut prefetch: Option<PrefetchEnv<'_>>,
    hidden_out_id: BufId<HiddenBuf>,
) -> Result<(), LayerForwardError>
where
    B: Backend,
    LayerForwardError: From<B::Error>,
    LayerForwardError: From<<B::Pool as BufferPool>::Error>,
{
    use crate::riir::backend::Graph;
    use crate::riir::moe::moe_router::build_expert_buckets;

    let v = VARIANT;
    let hidden_dim = v.hidden_dim;
    let f32_sz_u = std::mem::size_of::<f32>();
    // Boundary BufIds produced by the attention `graph1`.
    let h_post_id = moe.h_post;
    let routing_indices_id = moe.routing_indices;
    let routing_weights_id = moe.routing_weights;

    // Host readback at the graph1 → MoE-graph split: h_post (for the
    // bucket_input gather) + routing indices/weights (for
    // build_expert_buckets). h_mid / shared_gate stay on GPU.
    let mut h_post_stack = vec![0.0f32; n_tokens * hidden_dim];
    let mut all_routing_indices = vec![0i32; n_tokens * k_active];
    let mut all_routing_weights = vec![0.0f32; n_tokens * k_active];
    {
        let pool = backend.pool();
        pool.download(h_post_id, unsafe {
            std::slice::from_raw_parts_mut(
                h_post_stack.as_mut_ptr() as *mut u8,
                n_tokens * hidden_dim * f32_sz_u,
            )
        })?;
        pool.download(routing_indices_id, unsafe {
            std::slice::from_raw_parts_mut(
                all_routing_indices.as_mut_ptr() as *mut u8,
                n_tokens * k_active * std::mem::size_of::<i32>(),
            )
        })?;
        pool.download(routing_weights_id, unsafe {
            std::slice::from_raw_parts_mut(
                all_routing_weights.as_mut_ptr() as *mut u8,
                n_tokens * k_active * f32_sz_u,
            )
        })?;
    }

    // ── Phases 1f-1h as graph2: shared FFN + MoE permute-fuse +
    //    combine.
    let g2w = Graph2Weights::new(wf, layer_cache, layer_idx);

    // CPU bucket prep — needs the routing readback above.
    let buckets = build_expert_buckets(
        &all_routing_indices,
        &all_routing_weights,
        n_tokens,
        k_active,
        v.num_experts,
    );
    let total_assignments = buckets.token_idx.len();
    debug_assert_eq!(total_assignments, n_tokens * k_active);

    let num_buckets = buckets.expert_ids.len();

    // Optional htpe (hits-tokens-per-expert) distribution dump. Gated
    // by `STREAMMOE_LOG_HTPE=1`. One stderr line per layer per chunk,
    // 128 comma-separated counts. Used to decide the gather→per-expert
    // dense pivot (see `gather_qmm_arch_pivot_plan.md`): the pivot
    // win depends on the routing distribution, not just the mean.
    if std::env::var_os("STREAMMOE_LOG_HTPE").is_some() {
        let mut counts = vec![0u32; v.num_experts];
        for bi in 0..num_buckets {
            let e = buckets.expert_ids[bi] as usize;
            counts[e] = buckets.offsets[bi + 1] - buckets.offsets[bi];
        }
        let mut line = String::with_capacity(v.num_experts * 5);
        for (i, &c) in counts.iter().enumerate() {
            if i > 0 {
                line.push(',');
            }
            line.push_str(&c.to_string());
        }
        eprintln!(
            "HTPE layer={layer_idx} n_tokens={n_tokens} k_active={k_active} \
             num_experts={} counts=[{line}]",
            v.num_experts,
        );
    }

    // Expert-weight resolution. `Mmap` mode points the gather GEMM
    // straight at the per-layer mmap buffer (`num_experts` blocks at
    // `expert_size` stride). `Pread` mode reads each bucketed
    // expert from disk into the run-lifetime `moe.expert_base`
    // staging buffer at `expert_id * expert_size` offset; the kernel
    // reads from there. The pread path was torn out on 2026-05-20
    // when measurements on a3b showed mmap matched it within noise
    // — but a17b regressed because its working set far exceeds page-
    // cache capacity. The runtime gate at
    // `io::expert_io_mode::select` picks the path per session.
    //
    // `prefetch` is decode-only and never active here (the batched
    // orchestrator never fires `prefetch.dispatch`); the param stays
    // for the per-token oracle's `record_actual` write at the end of
    // this function. `moe_buffers` is similarly decode-only.
    let _ = moe_buffers;
    // Routing popularity (profile + hot-tier admission), both modes.
    for (bi, &expert_id) in buckets.expert_ids.iter().enumerate() {
        let picks = buckets.offsets[bi + 1] - buckets.offsets[bi];
        expert_files.record_pick(layer_idx, expert_id as usize, picks as u32);
    }

    let build_graph2 = |experts: MoeExperts, last: bool| -> Graph {
        build_graph2(&g2w, moe, n_tokens, k_active, experts, last, hidden_out_id)
    };

    // Bounded staging (fewer slots than experts): stage the layer's
    // routed experts in groups of `staging_experts`, compactly (slot
    // `i` = the group's `i`-th expert), and run the gather-id MoE
    // matmul once per group with the router ids remapped to those
    // slots — ids of other groups become `GROUP_SKIP`, which map0
    // drops. Each group fills only its `[token, slot]` rows of
    // `down_mid`, kept across the per-group graphs in the persistent
    // `bucket_input` (unused by this path; colorable transients may
    // share memory between graphs). The last group's graph is the
    // whole graph2 — shared FFN, `combine_topk` over every row,
    // residual combine — so the output is bit-identical to one
    // dispatch: each row is computed from the same activation row and
    // expert weights, and combine sums the k slots in the same order.
    // Every expert is still read once per layer chunk. Always the
    // gather-id kernel (`STREAMMOE_MOE_GATHER_ID=0` is ignored here).
    //
    // Overlap (`overlap_groups > 0`), full staging: an I/O thread
    // stages the layer's routed experts at their own `expert_id`
    // slots, and as they land the GPU starts on them — each batch of
    // at least `routed / overlap_groups` landed experts becomes a
    // group, committed without waiting; whatever lands after the last
    // such group is the last group. Bounded staging double-buffers
    // instead: groups of half the slots alternate between the two
    // halves, and a half is restaged only after the group two back has
    // finished. Each group in flight reads its own index table
    // (`expert_indices` set). Same rows, same combine: bit-identical
    // to staging first.
    const GROUP_SKIP: u32 = 0xFFFF;
    let q4 = moe.expert_stride == crate::riir::variants::ExpertLayout::Q4.expert_size() as u64;
    let gather_id = moe_gather_id_enabled() || !q4;
    let bounded = moe.staging_experts < v.num_experts;
    let overlap = moe.overlap_groups > 0 && (bounded || gather_id);
    let set_bytes = total_assignments * std::mem::size_of::<u32>();
    if let (Some(base_id), false, true) = (moe.expert_base, bounded, overlap) {
        let min_group = num_buckets.div_ceil(moe.overlap_groups).max(1);
        let mut member = vec![false; v.num_experts];
        let mut group_indices = vec![GROUP_SKIP; total_assignments];
        // Commit the group of experts `ids` (index set `set`).
        let mut commit = |backend: &mut B, ids: &[usize], set: usize, last: bool| -> Result<(), LayerForwardError> {
            member.fill(false);
            for &e in ids {
                member[e] = true;
            }
            for (dst, &e) in group_indices.iter_mut().zip(&all_routing_indices) {
                *dst = if member[e as usize] { e as u32 } else { GROUP_SKIP };
            }
            backend.pool_mut().upload_at(moe.expert_indices, set * set_bytes, unsafe {
                std::slice::from_raw_parts(group_indices.as_ptr() as *const u8, set_bytes)
            })?;
            let graph = build_graph2(
                MoeExperts::GatherId {
                    expert_base: base_id,
                    indices: moe.expert_indices.into(),
                    indices_off: (set * set_bytes) as u64,
                    n_experts: v.num_experts as u32,
                    down_mid: moe.bucket_input.into(),
                },
                last,
            );
            if !moe.commit_planned.get() {
                backend.pool_mut().commit_plan(&graph)?;
                moe.commit_planned.set(true);
            }
            if last {
                backend.execute(&graph, "graph_moe")?;
            } else {
                backend.execute_nowait(&graph, "graph_moe_group")?;
            }
            Ok(())
        };
        /// The staging buffer, handed to the I/O thread.
        struct StagingView(*mut u8, usize);
        // SAFETY: the pointer is dereferenced only by the one thread
        // the view moves to, inside the scope below.
        unsafe impl Send for StagingView {}
        let view = backend.pool_mut().with_bytes_mut(base_id, |b| StagingView(b.as_mut_ptr(), b.len()))?;
        // Layer-major: what an earlier chunk of this layer staged is
        // in place already — it lands first, and only the rest is read.
        let (to_stage, pre_staged) = moe.split_staged(layer_idx, &buckets.expert_ids);
        let ids = &to_stage;
        let t0 = std::time::Instant::now();
        crate::riir::io::io_trace::mark('S', layer_idx);
        let mut landed: Vec<usize> = Vec::with_capacity(num_buckets);
        landed.extend(pre_staged);
        let mut sets_used = 0;
        if landed.len() >= min_group && !ids.is_empty() {
            if let Err(e) = commit(backend, &landed, sets_used, false) {
                moe.mark_staged(&[], false);
                return Err(e);
            }
            sets_used += 1;
            landed.clear();
        }
        let staged = std::thread::scope(|sc| -> Result<_, LayerForwardError> {
            let (tx, rx) = std::sync::mpsc::channel::<(usize, usize)>();
            let io = sc.spawn(move || {
                let view = view;
                // SAFETY: a live, persistent shared-storage buffer of
                // `view.1` bytes; nothing else writes it while the
                // layer stages, and the GPU reads only slots whose
                // experts have landed (reported through `tx`).
                let staging = unsafe { std::slice::from_raw_parts_mut(view.0, view.1) };
                let notify = move |first: usize, n: usize| {
                    let _ = tx.send((first, n));
                };
                expert_files.stage_layer_notify(io_pool, layer_idx, ids, staging, &notify)
            });
            // Each landed batch of at least `min_group` experts goes to
            // the GPU while the rest are read; the last index set is
            // kept for the last group.
            while let Ok((first, n)) = rx.recv() {
                landed.extend(first..first + n);
                while let Ok((first, n)) = rx.try_recv() {
                    landed.extend(first..first + n);
                }
                if landed.len() >= min_group && sets_used + 1 < MOE_INDEX_SETS {
                    if let Err(e) = commit(backend, &landed, sets_used, false) {
                        // Let the I/O thread finish first.
                        drop(rx);
                        let _ = io.join();
                        return Err(e);
                    }
                    sets_used += 1;
                    landed.clear();
                }
            }
            Ok(io.join().expect("staging thread panicked"))
        });
        crate::riir::io::io_trace::mark('s', layer_idx);
        expert_files.counters().record_prefill_io(t0.elapsed().as_nanos() as u64);
        let staged = match staged {
            Ok(r) => r,
            Err(e) => {
                moe.mark_staged(&[], false);
                backend.wait_pending(0)?;
                return Err(e);
            }
        };
        if let Err(e) = staged {
            moe.mark_staged(&[], false);
            backend.wait_pending(0)?;
            return Err(e.into());
        }
        moe.mark_staged(ids, true);
        // The rest, with the shared FFN and the combine. Done with it,
        // done with every earlier group (this only records stats).
        commit(backend, &landed, sets_used, true)?;
        backend.wait_pending(0)?;
        record_routing_actual(prefetch.as_mut(), layer_idx, k_active, &all_routing_indices);
        return Ok(());
    }
    if let (Some(base_id), true) = (moe.expert_base, bounded) {
        let slots = moe.staging_experts;
        let es = moe.expert_stride as usize;
        let mut bucket_of = vec![u32::MAX; v.num_experts];
        for (bi, &e) in buckets.expert_ids.iter().enumerate() {
            bucket_of[e as usize] = bi as u32;
        }
        // Experts per group.
        let group = if overlap { (slots / 2).max(1) } else { slots };
        let n_groups = num_buckets.div_ceil(group).max(1);
        let mut group_indices = vec![GROUP_SKIP; total_assignments];
        for gi in 0..n_groups {
            let ids = &buckets.expert_ids[(gi * group).min(num_buckets)..((gi + 1) * group).min(num_buckets)];
            // Index set and first slot of this group.
            let (set, base_slot) = if overlap { (gi % 2, (gi % 2) * group) } else { (0, 0) };
            if overlap {
                // The group two back used these slots: let it finish.
                backend.wait_pending(1)?;
            }
            let t0 = std::time::Instant::now();
            crate::riir::io::io_trace::mark('S', layer_idx);
            // The group before may still be running on the GPU; it
            // reads the other half of the slots.
            backend.pool_mut().with_bytes_mut(base_id, |staging| {
                expert_files.stage_layer_compact(io_pool, layer_idx, ids, &mut staging[base_slot * es..])
            })??;
            crate::riir::io::io_trace::mark('s', layer_idx);
            expert_files.counters().record_prefill_io(t0.elapsed().as_nanos() as u64);
            for (dst, &e) in group_indices.iter_mut().zip(&all_routing_indices) {
                let b = bucket_of[e as usize] as usize;
                *dst = if b / group == gi { (base_slot + b % group) as u32 } else { GROUP_SKIP };
            }
            backend.pool_mut().upload_at(moe.expert_indices, set * set_bytes, unsafe {
                std::slice::from_raw_parts(group_indices.as_ptr() as *const u8, set_bytes)
            })?;
            let last = gi + 1 == n_groups;
            let graph = build_graph2(
                MoeExperts::GatherId {
                    expert_base: base_id,
                    indices: moe.expert_indices.into(),
                    indices_off: (set * set_bytes) as u64,
                    n_experts: slots as u32,
                    down_mid: moe.bucket_input.into(),
                },
                last,
            );
            if !moe.commit_planned.get() {
                backend.pool_mut().commit_plan(&graph)?;
                moe.commit_planned.set(true);
            }
            if overlap && !last {
                backend.execute_nowait(&graph, "graph_moe_group")?;
            } else {
                backend.execute(&graph, "graph_moe")?;
            }
        }
        // Done with the last group, so with every earlier one too;
        // this only records their stats.
        backend.wait_pending(0)?;
        record_routing_actual(prefetch.as_mut(), layer_idx, k_active, &all_routing_indices);
        return Ok(());
    }
    let expert_base_id: BufId<ExpertBaseBuf> = match moe.expert_base {
        None => {
            expert_files
                .mmap_id_for_expert(layer_idx, 0)
                .expect("mmap layer present in Mmap mode")
                .0
        }
        Some(base_id) => {
            // Plan phase 6: each bucketed expert lands directly at
            // its `expert_id * expert_size` slot of the staging
            // buffer — hot-tier hits by a RAM copy, the rest by
            // sorted, coalesced, parallel reads on the I/O pool. No
            // host bounce buffer; each expert is read at most once per
            // layer chunk.
            let t0 = std::time::Instant::now();
            crate::riir::io::io_trace::mark('S', layer_idx);
            // Layer-major: skip what an earlier chunk of this layer
            // staged.
            let (to_stage, _) = moe.split_staged(layer_idx, &buckets.expert_ids);
            let r = backend.pool_mut().with_bytes_mut(base_id, |staging| {
                expert_files.stage_layer(io_pool, layer_idx, &to_stage, staging)
            });
            moe.mark_staged(&to_stage, matches!(r, Ok(Ok(()))));
            r??;
            crate::riir::io::io_trace::mark('s', layer_idx);
            expert_files.counters().record_prefill_io(t0.elapsed().as_nanos() as u64);
            base_id
        }
    };

    // `expert_slots[bi]` is the block index of `buckets.expert_ids[bi]`
    // within the layer's mmap buffer (`num_experts` blocks at
    // `expert_size` stride). `expert_indices` expands it per
    // assignment row for the gather kernel's per-row `indices`.
    let expert_slots: Vec<u32> = buckets.expert_ids.iter().map(|&e| e as u32).collect();
    let mut expert_indices_host = vec![0u32; total_assignments];
    for bi in 0..num_buckets {
        let start = buckets.offsets[bi] as usize;
        let end = buckets.offsets[bi + 1] as usize;
        expert_indices_host[start..end].fill(expert_slots[bi]);
    }

    // bucket_input host permute: gather each assignment's token row
    // from h_post into bucket-flat order. Then upload it + the small
    // routing tables into the run-lifetime scratch buffers.
    //
    // `Op::MoeGatherIdFuse` (the new-kernel path) does NOT consume
    // `bucket_input` — its kernel gathers per-(token, slot)
    // activations internally via `hids`. Skipping the host permute
    // + upload here is the load-bearing "no host-side permute" win
    // promised by the new path; running it anyway would inflate the
    // env=on bench by ~tens of ms per layer.
    if !moe_gather_id_enabled() {
        let mut bucket_input_host = vec![0.0f32; total_assignments * hidden_dim];
        for assignment_idx in 0..total_assignments {
            let t = buckets.token_idx[assignment_idx] as usize;
            let src = &h_post_stack[t * hidden_dim..(t + 1) * hidden_dim];
            let dst_off = assignment_idx * hidden_dim;
            bucket_input_host[dst_off..dst_off + hidden_dim].copy_from_slice(src);
        }
        let pool = backend.pool_mut();
        pool.upload(moe.bucket_input, unsafe {
            std::slice::from_raw_parts(
                bucket_input_host.as_ptr() as *const u8,
                total_assignments * hidden_dim * f32_sz_u,
            )
        })?;
    }
    {
        let pool = backend.pool_mut();
        pool.upload(moe.bucket_token_idx, unsafe {
            std::slice::from_raw_parts(
                buckets.token_idx.as_ptr() as *const u8,
                total_assignments * std::mem::size_of::<i32>(),
            )
        })?;
        pool.upload(moe.bucket_weights, unsafe {
            std::slice::from_raw_parts(
                buckets.weights.as_ptr() as *const u8,
                total_assignments * f32_sz_u,
            )
        })?;
        pool.upload(moe.expert_indices, unsafe {
            std::slice::from_raw_parts(
                expert_indices_host.as_ptr() as *const u8,
                total_assignments * std::mem::size_of::<u32>(),
            )
        })?;
    }

    // Packed 3-bit experts have only the gather_mm_id kernel.
    let experts = if gather_id {
        // Reuses the `bucket_out` BufId as `down_mid` scratch via the
        // unidirectional `From<BucketOutBuf> for BufId<DownMidBuf>`
        // impl in `buftype.rs` (likewise gate / up in `push`).
        MoeExperts::GatherId {
            expert_base: expert_base_id,
            indices: moe.routing_indices,
            indices_off: 0,
            n_experts: v.num_experts as u32,
            down_mid: moe.bucket_out.into(),
        }
    } else {
        MoeExperts::Permute {
            expert_base: expert_base_id,
            expert_slots,
            buckets,
        }
    };
    let graph2 = build_graph2(experts, true);
    // S10b-2 Phase 4: color graph2's transients on the first call,
    // then latch — `commit_plan` runs exactly once per run.
    if !moe.commit_planned.get() {
        backend.pool_mut().commit_plan(&graph2)?;
        moe.commit_planned.set(true);
    }
    backend.execute(&graph2, "graph_moe")?;

    // Phase 3: record this layer's actual routing as the prediction
    // for the next token's same layer. Only meaningful at N=1
    // (eval_token shape) — at larger N the layer routes many tokens
    // and the per-token prediction semantic is murky. The caller
    // gates the env to `None` for N != 1.
    record_routing_actual(prefetch.as_mut(), layer_idx, k_active, &all_routing_indices);

    Ok(())
}

/// The MoE blocks of one layer for every chunk of a bounded
/// layer-major window ([`crate::riir::OpenConfig::layer_major`]), after
/// each chunk's attention `graph1` has written its boundary buffers
/// (`moes[c]`, `ns[c]` tokens). Reads each routed expert of the layer
/// once for the whole window: the union of the chunks' experts is
/// staged in groups of the bounded slots (group-outer), and each group
/// runs the gather-id matmul for every chunk that routes to it
/// (chunk-inner), filling that chunk's rows of its own `down_mid`
/// (`moes[c].bucket_input`). The last group's graph per chunk is the
/// whole graph2 — shared FFN, `combine_topk` over every row, residual
/// combine into `hidden_out_id` — after which `after_chunk(backend, c)`
/// takes the chunk's output rows. Every row comes from the same
/// activation row and expert weights as in [`moe_block_forward`]'s
/// grouped path, and combine sums the k slots in the same order, so the
/// output is bit-identical to running the chunks one at a time. With
/// `overlap_groups > 0` the slot halves alternate as there (a half is
/// restaged once the group two back has finished), each dispatch in
/// flight with its own index table. `record_pick` gets each chunk's
/// counts, as chunk-major prefill gives them.
#[allow(clippy::too_many_arguments)]
pub(in crate::riir) fn moe_window_forward<B>(
    backend: &mut B,
    moes: &[&MoeGraphScratch],
    ns: &[usize],
    wf: &WeightFile,
    layer_cache: &LayerWeightCache,
    layer_idx: usize,
    k_active: usize,
    expert_files: &ExpertFiles,
    io_pool: &rayon::ThreadPool,
    hidden_out_id: BufId<HiddenBuf>,
    after_chunk: &mut dyn FnMut(&mut B, usize) -> Result<(), LayerForwardError>,
) -> Result<(), LayerForwardError>
where
    B: Backend,
    LayerForwardError: From<B::Error>,
    LayerForwardError: From<<B::Pool as BufferPool>::Error>,
{
    const GROUP_SKIP: u32 = 0xFFFF;
    let v = VARIANT;
    let moe0 = moes[0];
    let base_id = moe0.expert_base.expect("bounded staging has a staging buffer");
    debug_assert!(moe0.bounded() && moes.len() == ns.len());
    let g2w = Graph2Weights::new(wf, layer_cache, layer_idx);

    // Each chunk's routing, and the window's union of experts.
    let mut routing: Vec<Vec<i32>> = Vec::with_capacity(moes.len());
    let mut in_union = vec![false; v.num_experts];
    for (moe, &n) in moes.iter().zip(ns) {
        let mut idx = vec![0i32; n * k_active];
        backend.pool().download(moe.routing_indices, unsafe {
            std::slice::from_raw_parts_mut(idx.as_mut_ptr() as *mut u8, idx.len() * std::mem::size_of::<i32>())
        })?;
        let mut picks = vec![0u32; v.num_experts];
        for &e in &idx {
            assert!(e >= 0 && (e as usize) < v.num_experts, "router expert {e} out of range");
            picks[e as usize] += 1;
            in_union[e as usize] = true;
        }
        // Routing popularity, per chunk as the chunk-major path records it.
        for (e, &p) in picks.iter().enumerate() {
            if p > 0 {
                expert_files.record_pick(layer_idx, e, p);
            }
        }
        routing.push(idx);
    }
    // Ascending, as `stage_layer_compact` wants.
    let union: Vec<i32> = (0..v.num_experts as i32).filter(|&e| in_union[e as usize]).collect();
    let mut pos_of = vec![u32::MAX; v.num_experts];
    for (i, &e) in union.iter().enumerate() {
        pos_of[e as usize] = i as u32;
    }

    let slots = moe0.staging_experts;
    let es = moe0.expert_stride as usize;
    let overlap = moe0.overlap_groups > 0;
    let group = if overlap { (slots / 2).max(1) } else { slots };
    let n_groups = union.len().div_ceil(group).max(1);
    // Index tables at a fixed stride (the chunks differ in length).
    let set_stride = ns.iter().copied().max().unwrap_or(0) * k_active * std::mem::size_of::<u32>();
    let mut dispatches = 0usize;
    // Dispatches the previous group committed without a wait.
    let mut prev_group_pending = 0usize;
    for gi in 0..n_groups {
        let ids = &union[(gi * group).min(union.len())..((gi + 1) * group).min(union.len())];
        let base_slot = if overlap { (gi % 2) * group } else { 0 };
        if overlap {
            // The group two back used these slots: let it finish.
            backend.wait_pending(prev_group_pending)?;
        }
        let t0 = std::time::Instant::now();
        crate::riir::io::io_trace::mark('S', layer_idx);
        // The group before may still be running on the GPU; it reads
        // the other half of the slots.
        backend.pool_mut().with_bytes_mut(base_id, |staging| {
            expert_files.stage_layer_compact(io_pool, layer_idx, ids, &mut staging[base_slot * es..])
        })??;
        crate::riir::io::io_trace::mark('s', layer_idx);
        expert_files.counters().record_prefill_io(t0.elapsed().as_nanos() as u64);
        let last = gi + 1 == n_groups;
        let mut pending_here = 0usize;
        for (c, (moe, &n)) in moes.iter().zip(ns).enumerate() {
            let set_bytes = n * k_active * std::mem::size_of::<u32>();
            let mut rows = 0usize;
            let group_indices: Vec<u32> = routing[c]
                .iter()
                .map(|&e| {
                    let b = pos_of[e as usize] as usize;
                    if b / group == gi {
                        rows += 1;
                        (base_slot + b % group) as u32
                    } else {
                        GROUP_SKIP
                    }
                })
                .collect();
            // The last group always runs: it holds the combine.
            if rows == 0 && !last {
                continue;
            }
            // Each dispatch in flight reads its own index table; the
            // one that used this table last is `MOE_INDEX_SETS` back.
            let set = dispatches % MOE_INDEX_SETS;
            backend.wait_pending(MOE_INDEX_SETS - 1)?;
            backend.pool_mut().upload_at(moe0.expert_indices, set * set_stride, unsafe {
                std::slice::from_raw_parts(group_indices.as_ptr() as *const u8, set_bytes)
            })?;
            let graph = build_graph2(
                &g2w,
                moe,
                n,
                k_active,
                MoeExperts::GatherId {
                    expert_base: base_id,
                    indices: moe0.expert_indices.into(),
                    indices_off: (set * set_stride) as u64,
                    n_experts: slots as u32,
                    down_mid: moe.bucket_input.into(),
                },
                last,
                hidden_out_id,
            );
            // One latch for the window: the first chunk's scratch.
            if !moe0.commit_planned.get() {
                backend.pool_mut().commit_plan(&graph)?;
                moe0.commit_planned.set(true);
            }
            dispatches += 1;
            if overlap && !last {
                backend.execute_nowait(&graph, "graph_moe_group")?;
                pending_here += 1;
            } else {
                backend.execute(&graph, "graph_moe")?;
            }
            if last {
                after_chunk(backend, c)?;
            }
        }
        prev_group_pending = pending_here;
    }
    // Done with the last group, so with every earlier one too; this
    // only records their stats.
    backend.wait_pending(0)?;
    Ok(())
}

/// The layer's shared-expert weights and their bit widths, for
/// [`build_graph2`].
struct Graph2Weights<'a> {
    shared: Option<&'a crate::riir::io::layer_weight_cache::SharedExpertW>,
    /// gate / up / down projection bits.
    bits: [u32; 3],
}

impl<'a> Graph2Weights<'a> {
    fn new(wf: &WeightFile, layer_cache: &'a LayerWeightCache, layer_idx: usize) -> Self {
        let bits = |p: &str| bits_of(wf, &format!("model.layers.{layer_idx}.mlp.shared_expert.{p}.weight"));
        Self {
            shared: layer_cache.shared.as_ref(),
            bits: [bits("gate_proj"), bits("up_proj"), bits("down_proj")],
        }
    }
}

/// A batched MoE layer's graph2: shared FFN (gate/up matvec → swiglu
/// → down matvec), zero the out_sum accumulator, MoE permute-fuse,
/// combine into hidden_out. Without a shared expert (OLMoE) the shared
/// FFN is not dispatched and the combine adds no shared term — the
/// transient (colored) `shared_down` is never read. `last == false`
/// (a grouped layer's earlier groups) pushes only the expert op, which
/// fills its rows of `down_mid`.
fn build_graph2(
    w: &Graph2Weights<'_>,
    moe: &MoeGraphScratch,
    n_tokens: usize,
    k_active: usize,
    experts: MoeExperts,
    last: bool,
    hidden_out_id: BufId<HiddenBuf>,
) -> crate::riir::backend::Graph {
    use crate::riir::backend::{Graph, Op, WeightRef};
    let v = VARIANT;
    let hidden_dim = v.hidden_dim;
    let f32_sz_u = std::mem::size_of::<f32>();
    let (h_post_id, h_mid_id, shared_gate_id) = (moe.h_post, moe.h_mid, moe.shared_gate);
    let [s_gate_bits, s_up_bits, s_down_bits] = w.bits;
    let shared = w.shared;
    let mut g = Graph::new();
    if !last {
        // A grouped layer's earlier groups: only their rows of
        // `down_mid`.
        experts.push(&mut g, moe, h_post_id, n_tokens, k_active, false);
        return g;
    }
    if let Some(sh) = shared {
        g.push(Op::MatvecNTokens {
            label: "moe.shared_gate_proj",
            weight: WeightRef {
                w_off: sh.gate_w,
                s_off: sh.gate_s,
                b_off: sh.gate_b,
                bits: s_gate_bits,
            },
            input: h_post_id.into(),
            input_off: 0,
            output: moe.shared_ffn_gate.into(),
            output_off: 0,
            in_dim: hidden_dim as u32,
            out_dim: v.shared_intermediate as u32,
            n_tokens: n_tokens as u32,
        });
        g.push(Op::MatvecNTokens {
            label: "moe.shared_up_proj",
            weight: WeightRef {
                w_off: sh.up_w,
                s_off: sh.up_s,
                b_off: sh.up_b,
                bits: s_up_bits,
            },
            input: h_post_id.into(),
            input_off: 0,
            output: moe.shared_up.into(),
            output_off: 0,
            in_dim: hidden_dim as u32,
            out_dim: v.shared_intermediate as u32,
            n_tokens: n_tokens as u32,
        });
        g.push(Op::SwigluFusedBatched {
            label: "moe.shared_swiglu",
            gate: moe.shared_ffn_gate,
            up: moe.shared_up,
            out: moe.shared_act,
            total: (n_tokens * v.shared_intermediate) as u32,
        });
        g.push(Op::MatvecNTokens {
            label: "moe.shared_down_proj",
            weight: WeightRef {
                w_off: sh.down_w,
                s_off: sh.down_s,
                b_off: sh.down_b,
                bits: s_down_bits,
            },
            input: moe.shared_act.into(),
            input_off: 0,
            output: moe.shared_down.into(),
            output_off: 0,
            in_dim: v.shared_intermediate as u32,
            out_dim: hidden_dim as u32,
            n_tokens: n_tokens as u32,
        });
    }
    g.push(Op::ZeroBuffer {
        label: "moe.out_sum_zero",
        buf: moe.out_sum,
        n_bytes: (n_tokens * hidden_dim * f32_sz_u) as u32,
    });
    experts.push(&mut g, moe, h_post_id, n_tokens, k_active, true);
    if shared.is_some() {
        g.push(Op::MoeCombineResidualNTokens {
            label: "moe.combine",
            h_mid: h_mid_id,
            moe_sum: moe.out_sum,
            shared_out: moe.shared_down,
            shared_gate: shared_gate_id,
            hidden_out: hidden_out_id,
            n_tokens: n_tokens as u32,
            dim: hidden_dim as u32,
        });
    } else {
        g.push(Op::MoeCombineResidualNoSharedNTokens {
            label: "moe.combine",
            h_mid: h_mid_id,
            moe_sum: moe.out_sum,
            hidden_out: hidden_out_id,
            n_tokens: n_tokens as u32,
            dim: hidden_dim as u32,
        });
    }
    g
}

/// Record a layer's routing as the prefetch prediction for the next
/// token's same layer (the Phase 3 note in [`moe_block_forward`]).
fn record_routing_actual(
    prefetch: Option<&mut PrefetchEnv<'_>>,
    layer_idx: usize,
    k_active: usize,
    all_routing_indices: &[i32],
) {
    if let Some(pe) = prefetch {
        use crate::riir::moe::expert_forward::MAX_K;
        let mut actuals: [i32; MAX_K] = [0; MAX_K];
        let len = k_active.min(MAX_K).min(all_routing_indices.len());
        actuals[..len].copy_from_slice(&all_routing_indices[..len]);
        pe.prefetch.record_actual(layer_idx, actuals);
    }
}

/// The routed-expert op of a batched MoE layer's graph2.
enum MoeExperts {
    /// `Op::MoeGatherIdFuse` over `n_experts` blocks at `expert_base`,
    /// addressed by `indices` (`[n_tokens, k]`).
    GatherId {
        expert_base: BufId<ExpertBaseBuf>,
        indices: BufId<RouterIdxBuf>,
        /// Byte offset of the `[n_tokens, k]` table in `indices`.
        indices_off: u64,
        n_experts: u32,
        down_mid: BufId<crate::riir::backend::DownMidBuf>,
    },
    /// `Op::MoeBatchedPermuteFuse` (4-bit, `STREAMMOE_MOE_GATHER_ID=0`).
    Permute {
        expert_base: BufId<ExpertBaseBuf>,
        expert_slots: Vec<u32>,
        buckets: crate::riir::moe::moe_router::ExpertBuckets,
    },
}

impl MoeExperts {
    /// Push the op; `combine` reduces into `moe.out_sum` (always for
    /// `Permute`, which only runs whole).
    fn push(
        self,
        g: &mut crate::riir::backend::Graph,
        moe: &MoeGraphScratch,
        h_post_id: BufId<MoeInputBuf>,
        n_tokens: usize,
        k_active: usize,
        combine: bool,
    ) {
        use crate::riir::backend::Op;
        match self {
            MoeExperts::GatherId { expert_base, indices, indices_off, n_experts, down_mid } => {
                // New path: one-dispatch MoE matmul (`gather_mm_id.metal`).
                // Reuses the `bucket_gate` / `bucket_up` BufIds as
                // `gate_mid` / `up_mid` scratch via the unidirectional
                // `From<BucketGateBuf> for BufId<GateMidBuf>` (etc.)
                // impls in `buftype.rs`. The `.into()` at the push site
                // is the documentation of the path swap.
                g.push(Op::MoeGatherIdFuse {
                    label: "moe.gather_id_fuse",
                    expert_base,
                    expert_stride: moe.expert_stride,
                    indices,
                    indices_off,
                    weights: moe.routing_weights,
                    // h_post_id is BufId<MoeInputBuf>: the post-norm MoE
                    // input. This is the load-bearing bug-of-record check —
                    // session 19 passed `h_mid` (a BufId<ResidualBuf>) here,
                    // and the type system now rejects that swap at compile
                    // time (no From<ResidualBuf> for BufId<MoeInputBuf>).
                    mlp_in: h_post_id,
                    out_sum: moe.out_sum,
                    htpe: moe.htpe,
                    hids: moe.hids,
                    gate_mid: moe.bucket_gate.into(),
                    up_mid: moe.bucket_up.into(),
                    down_mid,
                    n_tokens: n_tokens as u32,
                    n_experts,
                    k: k_active as u32,
                    combine,
                });
            }
            MoeExperts::Permute { expert_base, expert_slots, buckets } => {
                debug_assert!(combine);
                g.push(Op::MoeBatchedPermuteFuse {
                    label: "moe.permute_fuse",
                    expert_base,
                    expert_stride: moe.expert_stride,
                    // Packed 3-bit takes the gather-id path above.
                    bits: 4,
                    expert_indices: moe.expert_indices,
                    expert_slots,
                    bucket_input: moe.bucket_input,
                    bucket_gate: moe.bucket_gate,
                    bucket_up: moe.bucket_up,
                    bucket_act: moe.bucket_act,
                    bucket_out: moe.bucket_out,
                    bucket_token_idx: moe.bucket_token_idx,
                    bucket_weights: moe.bucket_weights,
                    out_sum: moe.out_sum,
                    buckets,
                });
            }
        }
    }
}
