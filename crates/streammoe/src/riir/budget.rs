//! Hard memory cap — open-time plan, footprint measurement, checks.
//!
//! A context opened with [`crate::riir::OpenConfig::mem_cap`] set must
//! never push the process past the cap. Enforcement has three layers:
//!
//! 1. **Plan** ([`BudgetPlan::for_config`]) — before anything is
//!    allocated, add up every fixed account from the variant shape and
//!    the config. A plan over the cap fails `open`.
//! 2. **Measure at open** — under a cap, `open_with` builds every
//!    resource eagerly and touches the KV caches, then samples
//!    [`footprint`]. Over the cap fails `open`.
//! 3. **Tripwire** — each `eval_*` call re-samples the footprint and
//!    returns [`crate::riir::RsError::OverBudget`] if it crossed the
//!    cap (an accounting bug, by construction). Both checks compare the
//!    lifetime peak too, so a transient breach since the start of
//!    `open_with` is reported ([`check_footprint`] has the semantics).
//!
//! `phys_footprint` counts anonymous and GPU (IOAccelerator) memory
//! but not clean file-backed pages, so mmap'd model files sit outside
//! it. Under a cap the engine reads experts with `pread` (never
//! mmap-direct); `F_NOCACHE` reads that keep them out of the page
//! cache are part of the same plan.

use std::ops::Range;

use crate::riir::attn::kv_quant::KvFormat;
use crate::riir::io::expert_io_mode::ExpertIoMode;
use crate::riir::moe::expert_forward::MAX_K;
use crate::riir::variants::{AttnKind, LayerKind, VARIANT, Variant};

const GIB: u64 = 1 << 30;
const TWO_MIB: u64 = 2 << 20;

/// Default reservation for what the plan does not itemize: Metal
/// device/driver state and pipelines, the small fixed pool buffers
/// (per-token layer buffers, router/combine scratch, logits), thread
/// stacks, the heap, the driver state of the first GPU submit and
/// per-eval host vectors. Measured on OLMoE-1B-7B (M3 Pro,
/// 2026-10-25): ≈ 60 MiB above the exactly-planned bytes at open, and
/// the peak through a 25-token prefill + 32 decode steps stays within
/// 5 MiB of that. 512 MiB is that plus a > 5× margin for longer
/// prefill chunks and larger variants. Only used under a cap, to
/// decide whether the other accounts fit; the hot tier is sized from
/// the measured footprint instead ([`DEFAULT_GROWTH_RESERVE`]).
pub const DEFAULT_RUNTIME_OVERHEAD: u64 = GIB / 2;

/// Default room a capped open leaves above its measured footprint for
/// what grows after open (heap, driver state of longer passes): the
/// hot tier is `cap - footprint - growth_reserve`, measured once every
/// other resource is built and touched. Measured growth from open to
/// peak (2026-12-28): 0.02-0.12 GiB over the standard prompts at caps
/// 3-20 GiB on M3 Pro, M4, M4 Pro and M4 Max, 0.10-0.19 GiB through a
/// 32K-token prompt; Nemotron-H 0.04, Qwen4 0.05-0.13. The full
/// model-check suite at 4 GiB on the M4 Max (2026-12-29, 5 runs) grew
/// 146-191 MiB, in spikes shorter than 50 ms; 320 MiB keeps 64 MiB
/// above that (38 of 1,137 hot slots at 4 GiB, 4-bit). Only used
/// under a cap.
pub const DEFAULT_GROWTH_RESERVE: u64 = 320 << 20;

/// Prefill staging slots a capped open falls back to when staging
/// every expert of a layer does not fit the plan (and
/// [`crate::riir::OpenConfig::prefill_staging_experts`] is `None`).
/// The batched MoE layer then runs in expert groups of this many
/// (`moe_block_forward`). Each expert is still read once per layer
/// chunk; a group only costs a GPU submit and the small map0 /
/// SwiGLU passes, so the slots go further as hot tier. 64 × 6.75 MiB
/// = 0.42 GiB on Qwen3.5-397B-A17B (vs 3.38 GiB for all 512).
pub const BOUNDED_STAGING_EXPERTS: usize = 64;

/// Staging slots for a request of `n`: clamped to `1..=num_experts`;
/// below `num_experts` it is rounded down to a multiple of 8 (at
/// least 8), which keeps the map0 kernel's threadgroup memory
/// (`slots × k × 2` bytes) a multiple of 16 as Metal requires.
/// `num_experts` means full staging.
pub fn staging_experts(n: usize) -> usize {
    let all = VARIANT.num_experts;
    if n >= all {
        return all;
    }
    (n / 8 * 8).max(8).min(all)
}

/// One named slice of the cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Account {
    /// Non-expert weights (`model_weights.bin`).
    Weights,
    /// Full-attention KV caches at `n_ctx`, for every request slot,
    /// in the context's [`KvFormat`].
    Kv,
    /// The f32 attention scratch a non-F32 KV cache dequantizes into
    /// during batched prefill ([`kv_scratch_bytes`]); one, shared.
    KvScratch,
    /// Preallocated snapshot buffers for `checkpoint_pos` /
    /// `restore_to`: `max_checkpoints` × the largest state at `n_ctx`
    /// (`state_snapshot::state_size_full`).
    Checkpoints,
    /// Linear-attention conv + recurrence state (host + GPU copies),
    /// for every request slot.
    LinearState,
    /// Expert slot ring: synced + two prefetch sets, 2 MiB-aligned.
    ExpertSlots,
    /// Prefill expert staging (pread mode only): one block per expert
    /// of a layer, or [`staging_experts`] blocks when bounded.
    PrefillStaging,
    /// Batched-prefill scratch sized by the context's prefill chunk
    /// ([`prefill_scratch_bytes`]).
    PrefillScratch,
    /// Buffers for multi-token decode passes
    /// ([`crate::riir::OpenConfig::max_decode_tokens`],
    /// [`multi_decode_bytes`]).
    MultiDecode,
    /// Metal/driver/runtime overhead and scratch.
    RuntimeOverhead,
    /// RAM hot tier of experts (sized from what the cap leaves).
    HotTier,
    /// Fixed buffers the application holds next to the context
    /// ([`crate::riir::OpenConfig::host_buffers`], e.g. network frames).
    HostBuffers,
    /// Streamed embedding ([`crate::riir::OpenConfig::embed_stream`]):
    /// the row cache plus one prefill chunk of row staging. The table
    /// itself leaves [`Account::Weights`].
    EmbedCache,
    /// Layer-major prefill ([`crate::riir::OpenConfig::layer_major`],
    /// [`layer_major_bytes`]): the window's hidden rows, plus each
    /// extra chunk's MoE boundary rows with bounded staging.
    LayerMajor,
}

impl Account {
    /// Stable lowercase name for logs and errors.
    pub fn name(self) -> &'static str {
        match self {
            Account::Weights => "weights",
            Account::Kv => "kv",
            Account::KvScratch => "kv_scratch",
            Account::Checkpoints => "checkpoints",
            Account::LinearState => "linear_state",
            Account::ExpertSlots => "expert_slots",
            Account::PrefillStaging => "prefill_staging",
            Account::PrefillScratch => "prefill_scratch",
            Account::MultiDecode => "multi_decode",
            Account::RuntimeOverhead => "runtime_overhead",
            Account::HotTier => "hot_tier",
            Account::HostBuffers => "host_buffers",
            Account::EmbedCache => "embed_cache",
            Account::LayerMajor => "layer_major",
        }
    }
}

/// Byte totals per [`Account`] for one context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetPlan {
    /// `(account, bytes)` in a fixed order.
    pub entries: Vec<(Account, u64)>,
}

fn round_up(x: u64, to: u64) -> u64 {
    x.div_ceil(to) * to
}

/// KV bytes per position summed over every full-attn layer.
pub fn kv_bytes_per_token(v: Variant) -> u64 {
    kv_bytes_per_token_in(v, &(0..v.num_layers))
}

/// [`kv_bytes_per_token`] over the full-attn layers in `range` only.
pub fn kv_bytes_per_token_in(v: Variant, range: &Range<usize>) -> u64 {
    kv_bytes_per_token_fmt(v, range, KvFormat::F32)
}

/// [`kv_bytes_per_token_in`] with GQA rows stored as `fmt`.
pub fn kv_bytes_per_token_fmt(v: Variant, range: &Range<usize>, fmt: KvFormat) -> u64 {
    let f32b = std::mem::size_of::<f32>() as u64;
    let per_layer = match v.attn_kind {
        AttnKind::Gqa => 2 * fmt.row_bytes(&v) as u64,
        AttnKind::Mla => (v.kv_lora_rank + v.qk_rope_head_dim) as u64 * f32b,
    };
    full_attn_layers_in(v, range) * per_layer
}

fn full_attn_layers_in(v: Variant, range: &Range<usize>) -> u64 {
    range
        .clone()
        .filter(|&i| v.layer_kind(i) == LayerKind::FullAttn)
        .count() as u64
}

/// [`Account::KvScratch`]: the f32 K + V prefill scratch at `n_ctx`
/// a non-F32 cache needs (`KvCache::f32_scratch`); 0 for F32 or a
/// range without GQA layers.
pub fn kv_scratch_bytes(v: Variant, range: &Range<usize>, n_ctx: usize, fmt: KvFormat) -> u64 {
    if fmt == KvFormat::F32 || v.attn_kind != AttnKind::Gqa || full_attn_layers_in(v, range) == 0 {
        return 0;
    }
    2 * n_ctx as u64 * (v.num_kv_heads * v.head_dim) as u64 * 4
}

/// Linear-attn state bytes (host `LinearAttnState` + GPU mirror).
pub fn linear_state_bytes(v: Variant) -> u64 {
    linear_state_bytes_in(v, &(0..v.num_layers))
}

/// [`linear_state_bytes`] over the linear-attn layers in `range` only.
pub fn linear_state_bytes_in(v: Variant, range: &Range<usize>) -> u64 {
    let f32b = std::mem::size_of::<f32>() as u64;
    let linear_layers = range
        .clone()
        .filter(|&i| v.layer_kind(i) == LayerKind::LinearAttn)
        .count() as u64;
    let conv = ((Variant::CONV_KERNEL_SIZE - 1) * v.linear_conv_dim()) as u64;
    let ssm = (v.linear_num_v_heads * Variant::LINEAR_VALUE_DIM * Variant::LINEAR_KEY_DIM) as u64;
    2 * linear_layers * (conv + ssm) * f32b
}

/// Bytes one per-token step set (`LayerForwardBuffers::new_step_set`,
/// no recurrence of its own) requests: mirrors `new_for_range` term
/// for term.
fn step_set_bytes(v: Variant) -> u64 {
    let q_dim = v.num_attn_heads * v.head_dim;
    let kv_dim = v.num_kv_heads * v.head_dim;
    let floats = 6 * v.hidden_dim // input, normed, residual, h_mid, output, shared_out
        + 2 * v.linear_conv_dim() // qkv, conv_output
        + 2 * v.linear_total_value() // z, delta_output
        + 4 * v.linear_num_v_heads // beta, alpha, g_decay, delta_beta
        + v.num_experts // gate logits
        + 2 // shared gate, sum_sq
        + v.linear_total_value().max(q_dim) // o_proj input
        + 3 * v.shared_intermediate // shared gate / up / act
        + v.q_proj_dim()
        + 2 * kv_dim
        + 3 * q_dim // gpu_attn q / out / gate
        + v.num_attn_heads * crate::riir::variants::GPU_KV_SEQ; // gpu_attn scores
    (floats * std::mem::size_of::<f32>()) as u64
}

/// Bytes a multi-token decode pass of up to `tokens` tokens needs on
/// top of single-token decode (`decode_multi::MultiDecodeBuffers`):
/// `tokens - 1` step sets and GPU recurrence copies (for
/// `rewind_tokens`), a combine-params buffer per token, and the miss
/// slots past `MAX_K` that `tokens × K` routed experts can need
/// (2 MiB-aligned, like [`Account::ExpertSlots`]). 0 for one token.
/// `multi_decode_matches_pool` keeps it in step with the pool.
pub fn multi_decode_bytes(v: Variant, tokens: usize, expert: u64, range: &Range<usize>) -> u64 {
    if tokens < 2 {
        return 0;
    }
    let t = tokens as u64;
    let extra_slots = (tokens * v.num_experts_per_tok).saturating_sub(MAX_K) as u64;
    (t - 1) * (step_set_bytes(v) + linear_state_bytes_in(v, range) / 2)
        + t * 18 * std::mem::size_of::<f32>() as u64
        + extra_slots * round_up(expert, TWO_MIB)
}

/// Bytes the batched-prefill scratch structs request from the pool
/// for a `chunk`-token prefill chunk: `LinearAttnGraphScratch`,
/// `FullAttnGraphScratch`, `MoeGraphScratch` (minus its pread
/// `expert_base`, which is [`Account::PrefillStaging`]),
/// `HiddenDoubleBuffer` and `HeadTailScratch`. Mirrors their `new`
/// allocation formulas term for term; `prefill_scratch_matches_pool`
/// keeps the two in step. Zero for MLA variants, which prefill
/// token by token and never build these.
pub fn prefill_scratch_bytes(v: Variant, chunk: usize) -> u64 {
    if v.attn_kind == AttnKind::Mla {
        return 0;
    }
    let f32b = std::mem::size_of::<f32>();
    let hidden = v.hidden_dim;
    let q_dim = v.num_attn_heads * v.head_dim;
    let kv_dim = v.num_kv_heads * v.head_dim;
    let k = v.num_experts_per_tok;

    // LinearAttnGraphScratch — no slots without linear-attn layers.
    let lin_chunk = if v.has_linear_attn() { chunk } else { 0 };
    let num_v = v.linear_num_v_heads;
    let linear = lin_chunk
        * (2 * hidden
            + 2 * v.linear_conv_dim()
            + 2 * v.linear_total_value()
            + 4 * num_v
            + num_v * Variant::LINEAR_VALUE_DIM
            + v.num_experts);

    // FullAttnGraphScratch transients + the inv_freq table (+ the
    // `[chunk, 3]` i32 M-RoPE positions where the variant has them).
    let k_raw = if v.qk_norm == crate::riir::variants::QkNorm::Full { kv_dim } else { 0 };
    let q_gate = if v.attn_output_gate { q_dim } else { 0 };
    let mrope = if crate::riir::variants::MROPE_SECTION.is_some() { 3 } else { 0 };
    let full = chunk
        * (2 * hidden + v.q_proj_dim() + k_raw + 2 * kv_dim + 2 * q_dim + q_gate + v.num_experts + mrope)
        + v.rotary_dim() / 2;

    // MoeGraphScratch, `expert_base` excluded.
    let shared_down = if v.has_shared_expert() { hidden } else { 0 };
    let max_k = MAX_K;
    let moe = chunk
        * (3 * v.shared_intermediate
            + shared_down
            + 3 * k * v.moe_intermediate
            + k * hidden
            + 3 * hidden
            + 1
            + 2 * max_k
            + k * hidden
            + (2 + crate::riir::attn::linear_attn_forward::MOE_INDEX_SETS) * k
            + v.num_experts.max(1))
        + v.num_experts.max(1);

    // HiddenDoubleBuffer + HeadTailScratch.
    let hdb = 2 * chunk * hidden;
    let hts = chunk + v.vocab_size;

    ((linear + full + moe + hdb + hts) * f32b) as u64
}

/// Bytes one extra chunk's MoE boundary set takes in a bounded
/// layer-major window (`MoeGraphScratch::chunk_view`): `h_mid`,
/// `h_post`, the shared-expert gate, the router ids and weights, and
/// the `[chunk, k]` expert rows (`down_mid`).
pub fn layer_major_chunk_bytes(v: Variant, chunk: usize) -> u64 {
    let rows = 2 * v.hidden_dim + 1 + 2 * MAX_K + v.num_experts_per_tok * v.hidden_dim;
    (chunk * rows * std::mem::size_of::<f32>()) as u64
}

/// [`Account::LayerMajor`] for a window of `chunks` prefill chunks of
/// `chunk` tokens: the window's hidden rows, and with `bounded`
/// staging a [`layer_major_chunk_bytes`] set for every chunk past the
/// first (the first uses the prefill scratch's own). 0 when `chunks`
/// < 2 or for MLA variants (no batched prefill).
/// `layer_major_matches_pool` keeps it in step with the pool.
pub fn layer_major_bytes(v: Variant, chunk: usize, chunks: usize, bounded: bool) -> u64 {
    if chunks < 2 || v.attn_kind == AttnKind::Mla {
        return 0;
    }
    let window = (chunks * chunk * v.hidden_dim * std::mem::size_of::<f32>()) as u64;
    let extra = if bounded { (chunks - 1) as u64 * layer_major_chunk_bytes(v, chunk) } else { 0 };
    window + extra
}

impl BudgetPlan {
    /// Plan for the active variant.
    ///
    /// `weights_bytes` is the size of `model_weights.bin`;
    /// `runtime_overhead` is [`crate::riir::OpenConfig::runtime_overhead`].
    pub fn for_config(
        n_ctx: usize,
        mode: ExpertIoMode,
        weights_bytes: u64,
        runtime_overhead: u64,
        prefill_chunk: usize,
    ) -> Self {
        Self::for_range(
            n_ctx,
            mode,
            weights_bytes,
            runtime_overhead,
            &(0..VARIANT.num_layers),
            1,
            prefill_chunk,
        )
    }

    /// [`Self::for_config`] for a context running only the layers in
    /// `range` (plan phase 3) with a pool of `max_requests` sequence
    /// states (plan phase 4): KV and linear-attn state count only those
    /// layers, once per request slot; `weights_bytes` is what the
    /// context loads for them. `prefill_chunk` is
    /// [`crate::riir::OpenConfig::resolved_prefill_chunk`]; the
    /// prefill scratch is shared by every range and request.
    pub fn for_range(
        n_ctx: usize,
        mode: ExpertIoMode,
        weights_bytes: u64,
        runtime_overhead: u64,
        range: &Range<usize>,
        max_requests: usize,
        prefill_chunk: usize,
    ) -> Self {
        let reqs = max_requests.max(1) as u64;
        let v = VARIANT;
        let expert = v.expert_size_4bit() as u64;
        // `MoeBuffers::new`: MAX_K synced + 2 × MAX_K prefetch slots.
        let slots = 3 * MAX_K as u64 * round_up(expert, TWO_MIB);
        let staging = if mode.is_pread() {
            v.num_experts as u64 * expert
        } else {
            0
        };
        Self {
            entries: vec![
                (Account::Weights, weights_bytes),
                (Account::Kv, reqs * kv_bytes_per_token_in(v, range) * n_ctx as u64),
                (Account::LinearState, reqs * linear_state_bytes_in(v, range)),
                (Account::ExpertSlots, slots),
                (Account::PrefillStaging, staging),
                (Account::PrefillScratch, prefill_scratch_bytes(v, prefill_chunk)),
                (Account::RuntimeOverhead, runtime_overhead),
            ],
        }
    }

    /// Re-size the expert accounts for `expert`-byte experts (e.g. a
    /// 3-bit [`crate::riir::variants::ExpertLayout`]; the plan starts
    /// at 4-bit). The slots follow `MoeBuffers::new`; staging stays 0
    /// if the mode has none.
    pub fn set_expert_size(&mut self, expert: u64) {
        self.set(Account::ExpertSlots, 3 * MAX_K as u64 * round_up(expert, TWO_MIB));
        if self.get(Account::PrefillStaging) > 0 {
            self.set(Account::PrefillStaging, VARIANT.num_experts as u64 * expert);
        }
    }

    /// Re-size [`Account::PrefillStaging`] for `experts` slots of
    /// `expert` bytes (see [`staging_experts`]); stays 0 if the mode
    /// has no staging.
    pub fn set_staging_experts(&mut self, experts: usize, expert: u64) {
        if self.get(Account::PrefillStaging) > 0 {
            self.set(Account::PrefillStaging, experts as u64 * expert);
        }
    }

    /// Add (or replace) one account.
    pub fn set(&mut self, account: Account, bytes: u64) {
        match self.entries.iter_mut().find(|(a, _)| *a == account) {
            Some(e) => e.1 = bytes,
            None => self.entries.push((account, bytes)),
        }
    }

    /// Sum of every account, saturating: an overflowing plan must fail
    /// [`Self::check`], not wrap around to a small total that passes.
    pub fn total(&self) -> u64 {
        self.entries.iter().fold(0u64, |t, &(_, b)| t.saturating_add(b))
    }

    /// Bytes for one account (0 if absent).
    pub fn get(&self, account: Account) -> u64 {
        self.entries
            .iter()
            .find(|&&(a, _)| a == account)
            .map_or(0, |&(_, b)| b)
    }

    /// Fail if the plan exceeds `cap`, naming every account.
    pub fn check(&self, cap: u64) -> Result<(), String> {
        // The exact sum: a saturated total equals a `u64::MAX` cap.
        let exact: u128 = self.entries.iter().map(|&(_, b)| b as u128).sum();
        if exact <= cap as u128 {
            return Ok(());
        }
        let total = self.total();
        Err(format!(
            "planned {} exceeds cap {} ({})",
            fmt_gib(total),
            fmt_gib(cap),
            self.breakdown()
        ))
    }

    /// `name=1.23 GiB, …` for logs and errors.
    pub fn breakdown(&self) -> String {
        self.entries
            .iter()
            .map(|&(a, b)| format!("{}={}", a.name(), fmt_gib(b)))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Bytes the RAM hot tier gets under a cap: `requested`, or with
/// `u64::MAX` whatever the cap leaves after `planned`; at most every
/// expert of the range, whole experts only. An explicit request is not
/// shrunk to fit: the plan check that follows rejects it. The bounds
/// are proved for all inputs (`proofs::hot_tier_fits_the_cap`), whole
/// experts for small ones (`proofs::hot_tier_whole_experts`).
pub fn fit_hot_tier(requested: u64, cap: u64, planned: u64, range_expert_bytes: u64, expert_size: u64) -> u64 {
    if expert_size == 0 {
        return 0;
    }
    let want = if requested == u64::MAX { cap.saturating_sub(planned) } else { requested };
    want.min(range_expert_bytes) / expert_size * expert_size
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    fn hot_tier_fits_the_cap() {
        let (requested, cap, planned, range, es): (u64, u64, u64, u64, u64) =
            (kani::any(), kani::any(), kani::any(), kani::any(), kani::any());
        let h = fit_hot_tier(requested, cap, planned, range, es);
        assert!(h <= requested && h <= range);
        // "Whatever the plan leaves" keeps the plan plus the tier under
        // the cap (no overflow: h is at most cap - planned).
        if requested == u64::MAX && planned <= cap {
            assert!(planned + h <= cap);
        }
    }

    /// Whole experts only. A 64-bit `%` of a `/ *` result is out of
    /// the solvers' reach (CaDiCaL: no result in 10 min; kissat, z3:
    /// none in 3), so this one is bounded: byte counts below 2^16,
    /// expert sizes below 2^8. `tests::fit_hot_tier_grid` covers the
    /// u64 edge values.
    #[kani::proof]
    fn hot_tier_whole_experts() {
        let (requested, cap, planned, range, es): (u64, u64, u64, u64, u64) =
            (kani::any(), kani::any(), kani::any(), kani::any(), kani::any());
        for v in [cap, planned, range] {
            kani::assume(v < 1 << 16);
        }
        kani::assume(requested == u64::MAX || requested < 1 << 16);
        kani::assume(es < 1 << 8);
        let h = fit_hot_tier(requested, cap, planned, range, es);
        if es > 0 {
            assert!(h % es == 0);
        }
    }

    // `check`'s error text formats f64s, which the checker cannot get
    // through; the stubs keep its control flow and drop the text
    // (needs `-Z stubbing`).
    fn no_gib(_: u64) -> String {
        String::new()
    }

    fn no_breakdown(_: &BudgetPlan) -> String {
        String::new()
    }

    fn no_format(_: std::fmt::Arguments<'_>) -> String {
        String::new()
    }

    #[kani::proof]
    #[kani::unwind(5)]
    #[kani::stub(fmt_gib, no_gib)]
    #[kani::stub(BudgetPlan::breakdown, no_breakdown)]
    #[kani::stub(std::fmt::format, no_format)]
    fn total_saturates_and_check_agrees() {
        let a: [u64; 3] = kani::any();
        let cap: u64 = kani::any();
        let plan = BudgetPlan {
            entries: vec![(Account::Weights, a[0]), (Account::Kv, a[1]), (Account::HotTier, a[2])],
        };
        let exact = a[0] as u128 + a[1] as u128 + a[2] as u128;
        assert!(plan.total() as u128 == exact.min(u64::MAX as u128));
        // `check` passes only if the true sum fits the cap.
        assert!(plan.check(cap).is_ok() == (exact <= cap as u128));
    }
}

/// `1.23 GiB`.
pub fn fmt_gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / GIB as f64)
}

/// Process memory as the OS accounts it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Footprint {
    /// Current `phys_footprint` in bytes.
    pub current: u64,
    /// Lifetime peak `phys_footprint` in bytes.
    pub peak: u64,
}

/// Sample this process's `phys_footprint` (what Activity Monitor's
/// "Memory" column and jetsam use). `None` if the syscall fails.
pub fn footprint() -> Option<Footprint> {
    let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is a valid, writable `rusage_info_v4`, matching
    // the `RUSAGE_INFO_V4` flavor; the kernel writes at most its size.
    let rc = unsafe {
        libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            (&mut info as *mut libc::rusage_info_v4).cast(),
        )
    };
    if rc != 0 {
        return None;
    }
    Some(Footprint {
        current: info.ri_phys_footprint,
        peak: info.ri_lifetime_max_phys_footprint,
    })
}

/// Fail if the current footprint, or the peak reached since the
/// context started opening, is over `cap`. A failed sample is treated
/// as a failure — under a hard cap, unknown is not safe.
///
/// The OS only keeps a *lifetime* peak (`ri_lifetime_max_phys_footprint`,
/// since process start). `baseline_peak` is that peak sampled at the
/// start of `open_with`: a peak above it was reached during this
/// context's life and is checked against the cap, so a transient
/// breach between two checks is reported, not missed. A peak no
/// higher than the baseline predates the context (an earlier, larger
/// context in the same process) and is ignored — which also means a
/// transient that stays below that older peak cannot be seen.
pub fn check_footprint(cap: u64, baseline_peak: u64, when: &str) -> Result<Footprint, String> {
    let fp = footprint().ok_or_else(|| format!("{when}: could not read phys_footprint"))?;
    if fp.current > cap {
        return Err(format!(
            "{when}: footprint {} exceeds cap {} (peak {})",
            fmt_gib(fp.current),
            fmt_gib(cap),
            fmt_gib(fp.peak)
        ));
    }
    if fp.peak > baseline_peak && fp.peak > cap {
        return Err(format!(
            "{when}: peak footprint {} since open exceeds cap {} (now {})",
            fmt_gib(fp.peak),
            fmt_gib(cap),
            fmt_gib(fp.current)
        ));
    }
    Ok(fp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_scales_with_n_ctx() {
        let a = BudgetPlan::for_config(1024, ExpertIoMode::Pread, 0, 0, 512);
        let b = BudgetPlan::for_config(2048, ExpertIoMode::Pread, 0, 0, 512);
        assert_eq!(b.get(Account::Kv), 2 * a.get(Account::Kv));
        assert_eq!(a.get(Account::Kv), 1024 * kv_bytes_per_token(VARIANT));
    }

    #[test]
    fn staging_only_in_pread_mode() {
        let p = BudgetPlan::for_config(1, ExpertIoMode::Pread, 0, 0, 1);
        let m = BudgetPlan::for_config(1, ExpertIoMode::Mmap, 0, 0, 1);
        assert!(p.get(Account::PrefillStaging) > 0);
        assert_eq!(m.get(Account::PrefillStaging), 0);
    }

    /// `fit_hot_tier` on a grid that includes the edges (0, exact fits,
    /// a plan already over the cap, u64::MAX sizes).
    #[test]
    fn fit_hot_tier_grid() {
        let vals = [0u64, 1, 3, 7, 8, 100, u64::MAX / 2, u64::MAX - 1, u64::MAX];
        for &req in &vals {
            for &cap in &vals {
                for &planned in &vals {
                    for &range in &vals {
                        for es in [0u64, 1, 3, 8] {
                            let h = fit_hot_tier(req, cap, planned, range, es);
                            assert!(h <= req && h <= range);
                            if es > 0 {
                                assert_eq!(h % es, 0);
                            }
                            if req == u64::MAX && planned <= cap {
                                assert!(planned + h <= cap, "req={req} cap={cap} planned={planned}");
                            }
                        }
                    }
                }
            }
        }
        let over = BudgetPlan { entries: vec![(Account::Weights, u64::MAX), (Account::Kv, 2)] };
        assert_eq!(over.total(), u64::MAX);
        assert!(over.check(u64::MAX - 1).is_err());
        assert!(over.check(u64::MAX).is_err());
    }

    #[test]
    fn total_and_check() {
        let p = BudgetPlan::for_config(8, ExpertIoMode::Pread, 1000, 2000, 8);
        assert_eq!(p.total(), p.entries.iter().map(|e| e.1).sum::<u64>());
        assert!(p.check(p.total()).is_ok());
        let err = p.check(p.total() - 1).unwrap_err();
        assert!(err.contains("weights=") && err.contains("kv="), "{err}");
    }

    /// a3b numbers from the plan doc: 40 KiB of KV per token.
    #[cfg(feature = "model-qwen3-6-35b-a3b")]
    #[test]
    fn a3b_kv_per_token_is_40_kib() {
        assert_eq!(kv_bytes_per_token(VARIANT), 40 * 1024);
    }

    /// A split's per-range KV and linear state add up to the whole
    /// model's.
    #[test]
    fn range_accounts_partition_the_model() {
        let n = VARIANT.num_layers;
        let full = BudgetPlan::for_config(512, ExpertIoMode::Pread, 0, 0, 512);
        let cuts = [0, n / 2, n * 3 / 4, n];
        let (mut kv, mut lin) = (0, 0);
        for w in cuts.windows(2) {
            let p = BudgetPlan::for_range(512, ExpertIoMode::Pread, 0, 0, &(w[0]..w[1]), 1, 512);
            kv += p.get(Account::Kv);
            lin += p.get(Account::LinearState);
        }
        assert_eq!(kv, full.get(Account::Kv));
        assert_eq!(lin, full.get(Account::LinearState));
    }

    /// Per-request state scales with the pool; shared accounts don't.
    #[test]
    fn request_pool_scales_state_accounts() {
        let r = 0..VARIANT.num_layers;
        let one = BudgetPlan::for_range(256, ExpertIoMode::Pread, 7, 9, &r, 1, 256);
        let four = BudgetPlan::for_range(256, ExpertIoMode::Pread, 7, 9, &r, 4, 256);
        assert_eq!(four.get(Account::Kv), 4 * one.get(Account::Kv));
        assert_eq!(four.get(Account::LinearState), 4 * one.get(Account::LinearState));
        for a in [Account::Weights, Account::ExpertSlots, Account::PrefillStaging, Account::PrefillScratch] {
            assert_eq!(four.get(a), one.get(a), "{}", a.name());
        }
    }

    /// The plan's `prefill_scratch` is exactly what the scratch
    /// structs request from a real Metal pool, at several chunks.
    #[test]
    fn prefill_scratch_matches_pool() {
        use crate::riir::attn::full_attn_forward::FullAttnGraphScratch;
        use crate::riir::attn::linear_attn_forward::{
            HeadTailScratch, HiddenDoubleBuffer, LinearAttnGraphScratch, MoeGraphScratch,
        };
        use crate::riir::backend::MetalBufferPool;

        let v = VARIANT;
        if v.attn_kind == AttnKind::Mla {
            assert_eq!(prefill_scratch_bytes(v, 512), 0);
            return;
        }
        let device = metal::Device::system_default().expect("Metal device");
        for chunk in [1, 37, 512] {
            let mut pool = MetalBufferPool::new(device.clone());
            let _lin = LinearAttnGraphScratch::new(&mut pool, chunk);
            let _full = FullAttnGraphScratch::new(&mut pool, chunk);
            // Mmap mode: no `expert_base` (that is `prefill_staging`).
            let _moe = MoeGraphScratch::new(
                &mut pool,
                v.num_experts_per_tok,
                ExpertIoMode::Mmap,
                chunk,
                v.expert_size_4bit(),
            );
            let _hdb = HiddenDoubleBuffer::new(&mut pool, chunk);
            let _hts = HeadTailScratch::new(&mut pool, chunk);
            let want = prefill_scratch_bytes(v, chunk);
            assert_eq!(pool.requested_bytes(), want, "chunk {chunk}");
            // Physical buffers only add page rounding (and the 1-byte
            // floor for empty slots).
            let phys = pool.total_bytes();
            assert!(phys >= want && phys - want <= TWO_MIB, "chunk {chunk}: phys {phys} want {want}");
        }
    }

    /// `staging_experts` clamps to the expert count and rounds a
    /// bounded request down to a multiple of 8 (at least 8).
    #[test]
    #[cfg(not(feature = "model-qwen3-8-flash-next-tiny"))] // assumes >= 16 experts
    fn staging_experts_rounds_and_clamps() {
        let all = VARIANT.num_experts;
        assert_eq!(staging_experts(all), all);
        assert_eq!(staging_experts(usize::MAX), all);
        assert_eq!(staging_experts(1), 8);
        assert_eq!(staging_experts(17), 16);
        assert_eq!(staging_experts(BOUNDED_STAGING_EXPERTS), BOUNDED_STAGING_EXPERTS.min(all));
        for n in 1..all {
            let s = staging_experts(n);
            assert!(s % 8 == 0 && s >= 8 && s <= all, "{n} -> {s}");
        }
    }

    /// The plan's `prefill_staging` is exactly the `expert_base` a
    /// real Metal pool allocates, full and bounded, 4-bit and 3-bit.
    #[test]
    fn prefill_staging_matches_pool() {
        use crate::riir::attn::linear_attn_forward::MoeGraphScratch;
        use crate::riir::backend::MetalBufferPool;
        use crate::riir::variants::ExpertLayout;

        let v = VARIANT;
        let device = metal::Device::system_default().expect("Metal device");
        let chunk = 37;
        let scratch_bytes = |mode, experts, expert: usize| {
            let mut pool = MetalBufferPool::new(device.clone());
            let m = MoeGraphScratch::new_with_staging(&mut pool, v.num_experts_per_tok, mode, chunk, expert, experts);
            (pool.requested_bytes(), m.staging_experts)
        };
        for lay in [ExpertLayout::Q4, ExpertLayout::Q3] {
            let expert = lay.expert_size();
            let (mmap, _) = scratch_bytes(ExpertIoMode::Mmap, v.num_experts, expert);
            for n in [v.num_experts, BOUNDED_STAGING_EXPERTS, 16] {
                let experts = staging_experts(n);
                let mut plan = BudgetPlan::for_config(64, ExpertIoMode::Pread, 0, 0, chunk);
                plan.set_expert_size(expert as u64);
                plan.set_staging_experts(experts, expert as u64);
                let (pread, got) = scratch_bytes(ExpertIoMode::Pread, experts, expert);
                assert_eq!(got, experts);
                assert_eq!(pread - mmap, plan.get(Account::PrefillStaging), "{n} experts, {expert} B");
            }
            let mut mm = BudgetPlan::for_config(64, ExpertIoMode::Mmap, 0, 0, chunk);
            mm.set_staging_experts(16, expert as u64);
            assert_eq!(mm.get(Account::PrefillStaging), 0);
        }
    }

    /// Qwen3.5-397B-A17B: staging all 512 experts of a layer is
    /// 3.38 GiB; the bounded fallback is 64 of them, 0.42 GiB.
    #[cfg(feature = "model-qwen3-5-a17b")]
    #[test]
    fn a17b_bounded_staging_is_64_experts() {
        let expert = VARIANT.expert_size_4bit() as u64;
        let mut p = BudgetPlan::for_config(4096, ExpertIoMode::Pread, 0, 0, 512);
        let full = p.get(Account::PrefillStaging);
        assert_eq!(full, 512 * expert);
        p.set_staging_experts(staging_experts(BOUNDED_STAGING_EXPERTS), expert);
        assert_eq!(p.get(Account::PrefillStaging), 64 * expert);
        eprintln!(
            "a17b staging: full {} -> bounded {}; plan without weights {} ({})",
            fmt_gib(full),
            fmt_gib(64 * expert),
            fmt_gib(p.total()),
            p.breakdown()
        );
    }

    /// `layer_major_bytes` equals what `LayerMajorScratch` requests
    /// from a real Metal pool, full and bounded staging.
    #[test]
    fn layer_major_matches_pool() {
        use crate::riir::attn::linear_attn_forward::{LayerMajorScratch, MoeGraphScratch};
        use crate::riir::backend::MetalBufferPool;

        let v = VARIANT;
        if v.attn_kind == AttnKind::Mla {
            assert_eq!(layer_major_bytes(v, 512, 4, true), 0);
            return;
        }
        let device = metal::Device::system_default().expect("Metal device");
        let chunk = 37;
        for (chunks, staging) in [(2, v.num_experts), (4, v.num_experts), (3, 16)] {
            let mut pool = MetalBufferPool::new(device.clone());
            let moe = MoeGraphScratch::new_with_staging(
                &mut pool,
                v.num_experts_per_tok,
                ExpertIoMode::Pread,
                chunk,
                v.expert_size_4bit(),
                staging,
            );
            let before = pool.requested_bytes();
            let lm = LayerMajorScratch::new(&mut pool, &moe, chunk, chunks);
            let bounded = staging < v.num_experts;
            assert_eq!(lm.moe_chunks.len(), if bounded { chunks - 1 } else { 0 });
            assert_eq!(
                pool.requested_bytes() - before,
                layer_major_bytes(v, chunk, chunks, bounded),
                "{chunks} chunks, {staging} slots"
            );
        }
        assert_eq!(layer_major_bytes(v, 512, 1, true), 0);
    }

    /// `multi_decode_bytes` equals what `MultiDecodeBuffers` requests
    /// from a real Metal pool (aligned slots counted rounded, as
    /// planned).
    #[test]
    fn multi_decode_matches_pool() {
        use crate::riir::LayerForwardBuffers;
        use crate::riir::backend::MetalBufferPool;
        use crate::riir::decode_multi::MultiDecodeBuffers;

        let v = VARIANT;
        if v.attn_kind == AttnKind::Mla {
            return;
        }
        let device = metal::Device::system_default().expect("Metal device");
        let range = 0..v.num_layers;
        let expert = v.expert_size_4bit();
        for t in 2..=crate::riir::MAX_DECODE_TOKENS {
            let mut pool = MetalBufferPool::new(device.clone());
            let main = LayerForwardBuffers::new(&mut pool);
            let before = pool.requested_bytes();
            let _m = MultiDecodeBuffers::new(&mut pool, &main, expert, t, &range);
            let extra = (t * v.num_experts_per_tok).saturating_sub(MAX_K) as u64;
            let rounding = extra * (round_up(expert as u64, TWO_MIB) - expert as u64);
            let got = pool.requested_bytes() - before + rounding;
            assert_eq!(got, multi_decode_bytes(v, t, expert as u64, &range), "tokens {t}");
        }
        assert_eq!(multi_decode_bytes(v, 1, expert as u64, &range), 0);
    }

    #[test]
    fn footprint_is_readable_and_nonzero() {
        let fp = footprint().expect("proc_pid_rusage");
        assert!(fp.current > 0);
        // Not `peak >= current`: the kernel updates the lifetime max
        // lazily, so with other test threads allocating the current
        // footprint can read briefly above it (seen intermittently).
        assert!(fp.peak > 0);
        assert!(check_footprint(u64::MAX, 0, "test").is_ok());
        assert!(check_footprint(1, 0, "test").is_err());
        // A peak from before the baseline is not this context's.
        let below = fp.peak.max(fp.current) + (1 << 30);
        assert!(check_footprint(below, u64::MAX, "test").is_ok());
        // One reached after it is, even once the current is back down.
        // (Only the error side is race-free: the peak is monotone, but
        // parallel tests can raise it past any baseline sampled here.)
        let between = (fp.current + fp.peak) / 2;
        if fp.peak > fp.current + 2 {
            assert!(check_footprint(between, 0, "test").is_err());
        }
    }
}
