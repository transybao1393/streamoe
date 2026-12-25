//! Per-model shape constants — Rust port of `metal_infer/model_variant.h`.
//!
//! Mirrors the C header line-for-line: a single [`Variant`] struct
//! plus a feature-gated [`VARIANT`] const carrying the active model's
//! shape. Architecture-wide constants (RMS norm epsilon, RoPE theta,
//! quant group size, …) are plain module-level `pub const`s since
//! they don't change between variants — except where they do, in
//! which case the const itself is `cfg`-gated per variant.
//!
//! ## Adding a new variant
//!
//! 1. Add the matching Cargo feature to `crates/streammoe/Cargo.toml`.
//! 2. Add a new `#[cfg(feature = "…")]` `VARIANT` block below.
//!
//! ## Sync invariant
//!
//! The Rust constants here MUST agree with the C-side `model_variant.h`
//! values for the same Cargo feature, when both sides ship that
//! feature. The compile-time variant selection in C and the
//! `cfg(feature = …)` selection here are kept in lockstep manually.
//! Any drift is caught at runtime by the integration-test
//! `assert_matches_c` and at test time by the diff oracle.

/// Kind of a single transformer layer. The qwen3_5_moe family
/// alternates linear-attention layers with periodic full-attention
/// layers spaced by [`Variant::full_attn_interval`]; DeepSeek-V3
/// (Cogito-V2-671B) uses MLA on every layer with no linear-attn at
/// all. Kernel dispatch picks the attn flavor from
/// [`Variant::attn_kind`] when [`LayerKind::FullAttn`] applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// GatedDeltaNet linear-attention layer with conv1d + recurrence
    /// state. Cheap per token; constant memory per layer.
    LinearAttn,
    /// Full-attention layer with a KV cache. Memory grows linearly
    /// with sequence length. Inner kernel selected by
    /// [`Variant::attn_kind`] (`Gqa` → existing GQA path, `Mla` →
    /// new MLA path with latent KV cache).
    FullAttn,
}

/// Full-attention kernel flavor.
///
/// `Gqa` is grouped-query attention (Qwen3 family): each KV head is
/// shared across `num_attn_heads / num_kv_heads` query heads, full
/// per-head K/V cached.
///
/// `Mla` is multi-head latent attention (DeepSeek-V3 / Cogito-V2):
/// K and V are jointly compressed to a 576-dim latent (= `kv_lora_rank
/// + qk_rope_head_dim`) per token, decompressed at use time. Q is
/// also LoRA-compressed and split into nope + rope halves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnKind {
    Gqa,
    Mla,
}

/// MLP kernel flavor for a layer. DeepSeek-V3's first
/// [`Variant::first_k_dense_replace`] layers use a dense SwiGLU MLP
/// (no routing); the rest use the routed-MoE path with optional
/// shared experts. Qwen3-MoE variants are MoE on every layer that
/// gets [`LayerKind::FullAttn`] (linear-attn layers have their own
/// FFN block in the linear-attn forward).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlpKind {
    Dense,
    MoE,
}

/// RoPE flavor. The qwen3_5_moe family uses vanilla partial-rotary
/// RoPE with a fixed `ROPE_THETA = 1e7`. DeepSeek-V3 uses YaRN
/// extended-context scaling on top of vanilla RoPE: smooth-ramp
/// frequency interpolation between `freq_inter` (scaled) and
/// `freq_extra` (original) plus a softened mscale on cos/sin and
/// an additional mscale² factor on the attention softmax scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeKind {
    Vanilla,
    Yarn,
}

/// MoE router flavor.
///
/// `Softmax` is the qwen3_5_moe path: softmax over expert logits,
/// top-K selection, renormalize.
///
/// `NoauxTc` is DeepSeek-V3's load-balancing path: sigmoid scoring,
/// per-expert correction-bias added pre-selection, group-limit
/// (sum-of-top-2-per-group → top-`topk_group` groups → mask), final
/// top-K from the masked space, renormalize on **original** sigmoid
/// scores (not biased), multiply by `routed_scaling_factor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouterKind {
    Softmax,
    NoauxTc,
}

/// Composition rule for shared experts in MoE blocks.
///
/// `SigmoidGate` is the qwen3_5_moe path: shared-expert output is
/// scaled by `sigmoid(shared_gate_score)`.
///
/// `Unscaled` is the DeepSeek-V3 path: shared-expert output is added
/// to the routed-experts sum unconditionally, no gate.
///
/// `None` is the OLMoE path: no shared expert at all. Its weights are
/// not loaded, the shared FFN is never dispatched, and the combine is
/// `h_mid + Σ_k weights[k] * expert_out[k]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SharedExpertGate {
    SigmoidGate,
    Unscaled,
    None,
}

/// Shape of the GQA Q/K RMS norm.
///
/// `PerHead` is the qwen3 path: `q_norm` / `k_norm` are `[head_dim]`
/// weights applied to each head independently, after the projection
/// is split into heads.
///
/// `Full` is the OLMoE path: `q_norm` / `k_norm` are `[num_heads *
/// head_dim]` weights applied over the whole projection output (one
/// RMS per token per projection), before the split into heads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QkNorm {
    PerHead,
    Full,
}

/// All shape parameters for one model variant. `usize` everywhere
/// the C side uses an `int` macro so const arithmetic stays in one
/// type; the [`Variant::eos_*`] / [`Variant::think_*`] tokens stay
/// `i32` to match `mf_eos`'s C signature.
///
/// The MLA / noaux_tc / YaRN / dense-MLP fields are zero-valued (or
/// 1.0 for scale-like parameters) on Qwen3 variants since those
/// kernels are never reached from the GQA / softmax-router /
/// vanilla-RoPE paths.
///
/// `Eq` is intentionally not derived: YaRN / routing-scale fields
/// are `f32`. `PartialEq` is sufficient for the test-side equality
/// checks against the C oracle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Variant {
    pub name: &'static str,
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub num_attn_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate: usize,
    pub shared_intermediate: usize,
    pub full_attn_interval: usize,
    pub linear_num_v_heads: usize,
    pub linear_num_k_heads: usize,

    // Tokenizer specials. `-1` means "not present" (e.g. DeepSeek-V3
    // has no dedicated `<think>` tokens — those are inline ASCII in
    // the chat template).
    pub eos_token_1: i32,
    pub eos_token_2: i32,
    pub think_start_token: i32,
    pub think_end_token: i32,

    // --- Per-variant kernel-flavor selectors ---
    pub attn_kind: AttnKind,
    pub rope_kind: RopeKind,
    pub router_kind: RouterKind,
    pub shared_expert_gate: SharedExpertGate,

    // --- GQA attention / routing details ---
    /// qwen3_5_moe attention output gate: `q_proj` emits `2 * q_dim`
    /// channels (per head `[q | gate]`) and the attention output is
    /// multiplied by `sigmoid(gate)` before `o_proj`. `false` → `q_proj`
    /// emits `q_dim` channels and the output goes to `o_proj` as is.
    pub attn_output_gate: bool,
    /// Q/K RMS-norm shape (GQA only).
    pub qk_norm: QkNorm,
    /// Channels per head the GQA RoPE rotates — `head_dim / 4` for the
    /// qwen3_5_moe partial rotary, `head_dim` for full rotary. Unused
    /// for MLA (see [`Variant::rotary_dim`]).
    pub gqa_rotary_dim: usize,
    /// Softmax router: renormalize the top-K probabilities to sum to 1
    /// (`true`), or use the raw softmax probabilities of the chosen
    /// experts (`false`, OLMoE's `norm_topk_prob = false`).
    pub norm_topk_prob: bool,

    // --- MLA dimensions (zero for Gqa) ---
    /// Q-side LoRA bottleneck. Cogito-V2: 1536. (q_a_proj down,
    /// q_b_proj up.)
    pub q_lora_rank: usize,
    /// KV-side latent dimension cached per token. Cogito-V2: 512.
    pub kv_lora_rank: usize,
    /// Per-head non-rotated portion of Q and K. Cogito-V2: 128.
    pub qk_nope_head_dim: usize,
    /// Per-head rotated portion of Q and K (also the shared-K rope
    /// dim, broadcast across heads). Cogito-V2: 64.
    pub qk_rope_head_dim: usize,
    /// Per-head V dimension (independent of qk_*; V has no rope
    /// split). Cogito-V2: 128.
    pub v_head_dim: usize,

    // --- noaux_tc routing (zero for Softmax) ---
    /// Number of expert groups for group-limited top-K. Cogito-V2: 8.
    pub n_group: usize,
    /// Number of groups selected per token before global top-K.
    /// Cogito-V2: 4.
    pub topk_group: usize,
    /// Multiplier applied to the renormalized expert weights.
    /// Cogito-V2: 2.5. Qwen variants: 1.0.
    pub routed_scaling_factor: f32,

    // --- Dense-FFN-first-K dispatch ---
    /// Number of leading layers using a dense MLP instead of MoE.
    /// Cogito-V2: 3 (layers 0-2 are dense, 3-60 are MoE). Qwen: 0.
    pub first_k_dense_replace: usize,
    /// Hidden width of the dense MLP for the first K layers.
    /// Cogito-V2: 18432. Qwen: 0 (unused).
    pub dense_intermediate: usize,

    // --- YaRN parameters (zero/1.0 for Vanilla rope_kind) ---
    /// YaRN scaling factor. Original-context length is multiplied by
    /// this to get the supported extended context. Cogito-V2: 40.
    pub yarn_factor: f32,
    /// Original (pre-YaRN) max position embedding length used during
    /// pretraining. Cogito-V2: 4096.
    pub yarn_original_max_pos: usize,
    /// YaRN low-end correction-range bound (high-frequency dims
    /// stay at original freqs). Cogito-V2: 32.
    pub yarn_beta_fast: f32,
    /// YaRN high-end correction-range bound (low-frequency dims
    /// switch to scaled freqs). Cogito-V2: 1.
    pub yarn_beta_slow: f32,
    /// YaRN mscale (input to `yarn_get_mscale`). Cogito-V2: 1.0.
    pub yarn_mscale: f32,
    /// YaRN mscale_all_dim (denominator in the mscale ratio that
    /// gets applied to cos/sin and to the softmax scale).
    /// Cogito-V2: 1.0.
    pub yarn_mscale_all_dim: f32,
}

impl Variant {
    /// Linear-attention key dim per head (constant for the qwen3_5_moe
    /// architecture).
    pub const LINEAR_KEY_DIM: usize = 128;
    /// Linear-attention value dim per head.
    pub const LINEAR_VALUE_DIM: usize = 128;
    /// Conv1D kernel width on linear-attention conv state.
    pub const CONV_KERNEL_SIZE: usize = 4;

    /// Total linear-attention key channels = `LINEAR_NUM_K_HEADS * LINEAR_KEY_DIM`.
    pub const fn linear_total_key(&self) -> usize {
        self.linear_num_k_heads * Self::LINEAR_KEY_DIM
    }

    /// Total linear-attention value channels.
    pub const fn linear_total_value(&self) -> usize {
        self.linear_num_v_heads * Self::LINEAR_VALUE_DIM
    }

    /// Linear-attn conv channels (Q + K + V, with 2× key per the
    /// Delta-net split).
    pub const fn linear_conv_dim(&self) -> usize {
        self.linear_total_key() * 2 + self.linear_total_value()
    }

    /// Number of channels the RoPE rotation acts on per Q/K head.
    /// For GQA variants this is [`Variant::gqa_rotary_dim`]
    /// (`head_dim / 4` for the qwen3_5_moe partial rotary, `head_dim`
    /// for OLMoE). For MLA variants it's `qk_rope_head_dim` directly —
    /// RoPE is applied only to the rope half of the split Q/K.
    pub const fn rotary_dim(&self) -> usize {
        match self.attn_kind {
            AttnKind::Gqa => self.gqa_rotary_dim,
            AttnKind::Mla => self.qk_rope_head_dim,
        }
    }

    /// Output channels of the GQA `q_proj`: `q_dim`, doubled when the
    /// projection also carries the per-head output gate.
    pub const fn q_proj_dim(&self) -> usize {
        let q_dim = self.num_attn_heads * self.head_dim;
        if self.attn_output_gate { 2 * q_dim } else { q_dim }
    }

    /// Whether MoE layers carry a shared expert (FFN + combine term).
    pub const fn has_shared_expert(&self) -> bool {
        !matches!(self.shared_expert_gate, SharedExpertGate::None)
    }

    /// Whether any layer is a linear-attention layer.
    pub const fn has_linear_attn(&self) -> bool {
        self.full_attn_interval > 1
    }

    /// Per-layer attn dispatch. The qwen3_5_moe family alternates
    /// linear-attn with full-attn at `full_attn_interval`; DeepSeek-V3
    /// (and any future variant where every layer is MLA) sets
    /// `full_attn_interval = 1` so every layer takes the full-attn
    /// branch and the kernel-dispatch site reads
    /// [`Variant::attn_kind`] to pick MLA vs GQA.
    pub const fn layer_kind(&self, layer_idx: usize) -> LayerKind {
        if (layer_idx + 1) % self.full_attn_interval == 0 {
            LayerKind::FullAttn
        } else {
            LayerKind::LinearAttn
        }
    }

    /// Per-layer MLP dispatch. Layers `< first_k_dense_replace` use a
    /// dense SwiGLU MLP with `dense_intermediate` width; the rest use
    /// the routed-MoE path. For variants without dense early layers
    /// (`first_k_dense_replace = 0`) every layer is MoE.
    pub const fn mlp_kind_at(&self, layer_idx: usize) -> MlpKind {
        if layer_idx < self.first_k_dense_replace {
            MlpKind::Dense
        } else {
            MlpKind::MoE
        }
    }

    // --- 4-bit packed-expert layout (derived) ---------------------

    /// `MOE_INTERMEDIATE * HIDDEN_DIM * 4 / 8` packed nibbles per
    /// gate/up/down weight matrix.
    pub const fn expert_weight_bytes_4bit(&self) -> usize {
        self.moe_intermediate * self.hidden_dim * BITS / 8
    }

    /// `MOE_INTERMEDIATE * (HIDDEN_DIM / GROUP_SIZE) * 2` BF16
    /// scales per matrix; biases share the layout.
    pub const fn expert_scale_bytes(&self) -> usize {
        self.moe_intermediate * (self.hidden_dim / GROUP_SIZE) * 2
    }

    /// One `[weights | scales | biases]` block (gate, up, or down).
    pub const fn expert_block_bytes_4bit(&self) -> usize {
        self.expert_weight_bytes_4bit() + 2 * self.expert_scale_bytes()
    }

    /// Bytes per expert for the 4-bit layout: gate + up + down
    /// ([`EXPERT_BLOCKS`] blocks).
    pub const fn expert_size_4bit(&self) -> usize {
        EXPERT_BLOCKS * self.expert_block_bytes_4bit()
    }

    // --- 4-bit expert block offsets ------------------------------
    // Mirror the GATE_*_OFF / UP_*_OFF / DOWN_*_OFF macros in
    // `model_variant.h`. Each block is laid out as
    // `[weights | scales | biases]`; gate is at offset 0, up follows,
    // down follows up.

    pub const fn gate_w_off_4bit(&self) -> usize {
        0
    }
    pub const fn gate_s_off_4bit(&self) -> usize {
        self.expert_weight_bytes_4bit()
    }
    pub const fn gate_b_off_4bit(&self) -> usize {
        self.expert_weight_bytes_4bit() + self.expert_scale_bytes()
    }
    pub const fn up_w_off_4bit(&self) -> usize {
        self.expert_block_bytes_4bit()
    }
    pub const fn up_s_off_4bit(&self) -> usize {
        self.expert_block_bytes_4bit() + self.expert_weight_bytes_4bit()
    }
    pub const fn up_b_off_4bit(&self) -> usize {
        self.expert_block_bytes_4bit() + self.expert_weight_bytes_4bit() + self.expert_scale_bytes()
    }
    pub const fn down_w_off_4bit(&self) -> usize {
        2 * self.expert_block_bytes_4bit()
    }
    pub const fn down_s_off_4bit(&self) -> usize {
        2 * self.expert_block_bytes_4bit() + self.expert_weight_bytes_4bit()
    }
    pub const fn down_b_off_4bit(&self) -> usize {
        2 * self.expert_block_bytes_4bit()
            + self.expert_weight_bytes_4bit()
            + self.expert_scale_bytes()
    }

    // --- 2-bit packed-expert layout (derived) ---------------------

    pub const fn expert_weight_bytes_2bit(&self) -> usize {
        self.moe_intermediate * self.hidden_dim * 2 / 8
    }

    pub const fn expert_block_bytes_2bit(&self) -> usize {
        self.expert_weight_bytes_2bit() + 2 * self.expert_scale_bytes()
    }

    pub const fn expert_size_2bit(&self) -> usize {
        EXPERT_BLOCKS * self.expert_block_bytes_2bit()
    }
}

/// Packed-expert layout at a given weight width: `[gate | up | down]`,
/// each block `[weights | scales | biases]` with BF16 scales and biases
/// per [`GROUP_SIZE`] weights (`w = q * scale + bias`). Only the weight
/// plane depends on `bits`:
///
/// - 4-bit: 8 weights per `u32`, low nibble first (the MLX layout).
/// - 3-bit: 8 weights per 3 bytes, a little-endian 24-bit pack with
///   weight `i` at bits `3i..3i+3` (MLX's 3-bit layout).
///
/// The experts directory decides it ([`ExpertLayout::from_expert_size`]
/// on the layer files' size); the variant's shapes are compile-time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertLayout {
    /// Bits per weight: 4 or 3.
    pub bits: u32,
}

impl ExpertLayout {
    /// The converter's default layout (MLX 4-bit).
    pub const Q4: Self = Self { bits: 4 };
    /// Packed 3-bit (`tools/pack_experts.py`).
    pub const Q3: Self = Self { bits: 3 };

    /// Packed weight bytes of one `[rows, in_dim]` matrix row.
    pub const fn row_bytes(&self, in_dim: usize) -> usize {
        in_dim * self.bits as usize / 8
    }
    /// Packed weight bytes of one gate/up/down matrix.
    pub const fn weight_bytes(&self) -> usize {
        VARIANT.moe_intermediate * self.row_bytes(VARIANT.hidden_dim)
    }
    /// One `[weights | scales | biases]` block.
    pub const fn block_bytes(&self) -> usize {
        self.weight_bytes() + 2 * VARIANT.expert_scale_bytes()
    }
    /// Bytes per expert: gate + up + down ([`EXPERT_BLOCKS`] blocks).
    pub const fn expert_size(&self) -> usize {
        EXPERT_BLOCKS * self.block_bytes()
    }

    /// The layout whose expert is `size` bytes, if a supported one.
    pub const fn from_expert_size(size: u64) -> Option<Self> {
        if size == Self::Q4.expert_size() as u64 {
            Some(Self::Q4)
        } else if size == Self::Q3.expert_size() as u64 {
            Some(Self::Q3)
        } else {
            None
        }
    }

    /// `(weights, scales, biases)` byte offsets of block `block`
    /// (0 = gate, 1 = up, 2 = down) within an expert. Nemotron-H's
    /// two-block experts: 0 = up (`fc1`), 1 = down (`fc2`).
    pub const fn offsets(&self, block: usize) -> (usize, usize, usize) {
        let w = block * self.block_bytes();
        let s = w + self.weight_bytes();
        (w, s, s + VARIANT.expert_scale_bytes())
    }
    pub const fn gate_w_off(&self) -> usize {
        self.offsets(0).0
    }
    pub const fn gate_s_off(&self) -> usize {
        self.offsets(0).1
    }
    pub const fn gate_b_off(&self) -> usize {
        self.offsets(0).2
    }
    pub const fn up_w_off(&self) -> usize {
        self.offsets(1).0
    }
    pub const fn up_s_off(&self) -> usize {
        self.offsets(1).1
    }
    pub const fn up_b_off(&self) -> usize {
        self.offsets(1).2
    }
    pub const fn down_w_off(&self) -> usize {
        self.offsets(2).0
    }
    pub const fn down_s_off(&self) -> usize {
        self.offsets(2).1
    }
    pub const fn down_b_off(&self) -> usize {
        self.offsets(2).2
    }
}

// --- Architecture-wide constants ---------------------------------

/// Weight blocks per routed expert in `packed_experts/layer_XX.bin`:
/// gate, up, down (SwiGLU experts), or for Nemotron-H's ReLU² experts
/// up (`fc1`) and down (`fc2`) only. Every block has the same size
/// (`moe_intermediate × hidden` weights either way round), so an
/// expert is `EXPERT_BLOCKS` × [`ExpertLayout::block_bytes`].
#[cfg(not(feature = "model-nemotron-h-30b-a3b"))]
pub const EXPERT_BLOCKS: usize = 3;
#[cfg(feature = "model-nemotron-h-30b-a3b")]
pub const EXPERT_BLOCKS: usize = 2;

/// Layer kinds of a hybrid stack whose layers do not all carry routed
/// experts: Nemotron-H's `hybrid_override_pattern` (`M` Mamba-2, `E`
/// MoE, `*` attention). `None`: every layer has experts (the other
/// variants). See [`layer_has_experts`].
#[cfg(not(feature = "model-nemotron-h-30b-a3b"))]
pub const LAYER_PATTERN: Option<&str> = None;
#[cfg(all(feature = "model-nemotron-h-30b-a3b", not(feature = "model-nemotron-h-tiny")))]
pub const LAYER_PATTERN: Option<&str> = Some("MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME");
#[cfg(feature = "model-nemotron-h-tiny")]
pub const LAYER_PATTERN: Option<&str> = Some("MEM*EM*E");

/// Whether layer `layer` has routed experts (a `packed_experts` layer
/// file): every layer, except under a [`LAYER_PATTERN`] its `E` layers.
pub const fn layer_has_experts(layer: usize) -> bool {
    match LAYER_PATTERN {
        None => true,
        Some(p) => layer < p.len() && p.as_bytes()[layer] == b'E',
    }
}

/// Number of layers with routed experts in `range`.
pub fn expert_layers_in(range: &std::ops::Range<usize>) -> usize {
    range.clone().filter(|&l| layer_has_experts(l)).count()
}

/// RMS-norm epsilon, for every norm (input / post-attention / final,
/// Q/K, MLA latents). Per-variant: the Qwen3 and DeepSeek-V3 families
/// use 1e-6; OLMoE uses 1e-5.
#[cfg(not(any(feature = "model-olmoe-1b-7b", feature = "model-nemotron-h-30b-a3b")))]
pub const RMS_NORM_EPS: f32 = 1e-6;
#[cfg(any(feature = "model-olmoe-1b-7b", feature = "model-nemotron-h-30b-a3b"))]
pub const RMS_NORM_EPS: f32 = 1e-5;
/// Quantization group size of the variant's 4-bit (and packed 3-bit)
/// weights: experts, projections, embedding, LM head. Per-variant:
/// 64 for every MLX build so far, 32 for Qwen3.8-Flash-Next (its MLX
/// 4-bit build uses `group_size = 32`; Qwen4-35B-A3B, which runs the
/// Flash-Next path, is back at 64). Scales and biases are
/// `[out_dim, in_dim / GROUP_SIZE]` bf16.
#[cfg(any(not(feature = "model-qwen3-8-flash-next"), feature = "model-qwen4-35b-a3b"))]
pub const GROUP_SIZE: usize = 64;
#[cfg(all(feature = "model-qwen3-8-flash-next", not(feature = "model-qwen4-35b-a3b")))]
pub const GROUP_SIZE: usize = 32;
/// Quantization group size of 8-bit weights (the MoE router gate and
/// `shared_expert_gate`). 64 for every variant; differs from
/// [`GROUP_SIZE`] on Qwen3.8-Flash-Next.
pub const GROUP_SIZE_8BIT: usize = 64;

/// Group size of a quantized tensor with `bits` bits per weight: 8-bit
/// tensors use [`GROUP_SIZE_8BIT`], 4-bit and 3-bit ones [`GROUP_SIZE`].
/// The one rule every matvec, GEMM and CPU reference applies, so a
/// [`crate::riir::backend::WeightRef`]'s `bits` alone picks the group.
pub const fn group_size_for_bits(bits: u32) -> usize {
    if bits == 8 { GROUP_SIZE_8BIT } else { GROUP_SIZE }
}

/// Bytes of one packed expert (`[gate | up | down]`, each block
/// `[weights | bf16 scales | bf16 biases]`) for any shape, width and
/// group size — what [`ExpertLayout::expert_size`] gives for the
/// active variant (`group = GROUP_SIZE`). For converters and budgets
/// that size a model other than the compiled one.
pub const fn expert_bytes(hidden: usize, inter: usize, bits: usize, group: usize) -> usize {
    let weights = inter * hidden * bits / 8;
    let scales = inter * (hidden / group) * 2;
    3 * (weights + 2 * scales)
}
/// 4-bit weight quantization (every variant's experts and projections;
/// the group size is [`GROUP_SIZE`]).
pub const BITS: usize = 4;

/// RoPE base frequency. Per-variant: Qwen3 family uses 1e7 (much
/// higher than the 1e4 default); DeepSeek-V3 / Cogito-V2 uses 1e4
/// (the YaRN scaling layers on top of this base); OLMoE uses 1e4;
/// Qwen3-Coder-Next uses 5e6. [`RsCtx::open`] checks it against the
/// manifest's `config.rope_theta`.
///
/// [`RsCtx::open`]: crate::riir::RsCtx::open
#[cfg(all(
    any(
        feature = "model-qwen3-5-a17b",
        feature = "model-qwen3-6-35b-a3b",
        feature = "model-qwen3-8-flash-next",
        feature = "model-qwen3-next-80b-a3b",
    ),
    not(feature = "model-qwen3-coder-next"),
))]
pub const ROPE_THETA: f32 = 10_000_000.0;
#[cfg(feature = "model-qwen3-coder-next")]
pub const ROPE_THETA: f32 = 5_000_000.0;
// Nemotron-H: the config's `rope_theta` (10000); its attention is NoPE,
// so the value only guards against a mismatched build.
#[cfg(any(feature = "model-cogito-v2-671b", feature = "model-olmoe-1b-7b", feature = "model-nemotron-h-30b-a3b"))]
pub const ROPE_THETA: f32 = 10_000.0;

/// Multimodal RoPE (`rope_parameters.mrope_section`, interleaved): of
/// the `rotary_dim / 2` frequency pairs, pair `i` rotates by the
/// height position when `i % 3 == 1 && i < 3 * s[1]`, by the width
/// position when `i % 3 == 2 && i < 3 * s[2]`, else by the temporal
/// one. A text token has all three equal, which is plain RoPE. `None`
/// for variants without vision input (or not yet checked: A17B).
#[cfg(any(feature = "model-qwen3-6-35b-a3b", feature = "model-qwen3-8-flash-next"))]
pub const MROPE_SECTION: Option<[usize; 3]> = Some([11, 11, 10]);
#[cfg(not(any(feature = "model-qwen3-6-35b-a3b", feature = "model-qwen3-8-flash-next")))]
pub const MROPE_SECTION: Option<[usize; 3]> = None;

/// Which of a token's `[t, h, w]` positions frequency pair `i` uses
/// under [`MROPE_SECTION`] `s`.
#[inline]
pub const fn mrope_axis(s: [usize; 3], i: usize) -> usize {
    if i % 3 == 1 && i < 3 * s[1] {
        1
    } else if i % 3 == 2 && i < 3 * s[2] {
        2
    } else {
        0
    }
}

// --- KV cache / runtime limits -----------------------------------

/// Maximum sequence length the KV cache buffers and the overflow
/// checks size against. Both Qwen variants are 262,144 native and
/// YaRN-extensible to ~1.01M (`rope_type: yarn`, `factor: 4.0`); 1M
/// is the common ceiling. Shared-storage KV buffers lazy-commit, so
/// the ceiling costs no physical RAM until rows are touched —
/// no per-variant value is needed.
pub const MAX_SEQ_LEN: usize = 1_048_576;
/// GPU-resident KV window — KV positions beyond this swap to host.
pub const GPU_KV_SEQ: usize = 8192;

// --- Per-variant selection ---------------------------------------

/// Debug-only compile-time override for `num_experts_per_tok`, set via
/// the `STREAMMOE_FORCE_K` build env (`STREAMMOE_FORCE_K=8 cargo build …`).
/// Baked at compile time so every reader of `VARIANT.num_experts_per_tok`
/// (decode dispatch, prefill gather-id, PSO selection, buffer sizing)
/// sees the same k — handy for A/B-ing top-k against perf/quality without
/// an inconsistent build (e.g. it isolated the a17b 8→10 transition while
/// chasing the #2 decode regression). Absent/unparseable → `default`, so
/// production builds are unaffected. Currently wired into the a17b
/// variant only; `#[allow(dead_code)]` covers variants that don't call it.
#[allow(dead_code)]
const fn forced_k(default: usize) -> usize {
    match option_env!("STREAMMOE_FORCE_K") {
        None => default,
        Some(s) => {
            let bytes = s.as_bytes();
            if bytes.is_empty() {
                return default;
            }
            let mut acc = 0usize;
            let mut i = 0;
            while i < bytes.len() {
                let b = bytes[i];
                if b < b'0' || b > b'9' {
                    return default;
                }
                acc = acc * 10 + (b - b'0') as usize;
                i += 1;
            }
            acc
        }
    }
}

#[cfg(feature = "model-qwen3-5-a17b")]
pub const VARIANT: Variant = Variant {
    name: "Qwen3.5-397B-A17B-4bit",
    hidden_dim: 4096,
    num_layers: 60,
    num_attn_heads: 32,
    num_kv_heads: 2,
    head_dim: 256,
    vocab_size: 248320,
    num_experts: 512,
    num_experts_per_tok: forced_k(10),
    moe_intermediate: 1024,
    shared_intermediate: 1024,
    full_attn_interval: 4,
    linear_num_v_heads: 64,
    linear_num_k_heads: 16,
    eos_token_1: 248046,
    eos_token_2: 248044,
    think_start_token: 248068,
    think_end_token: 248069,
    attn_kind: AttnKind::Gqa,
    rope_kind: RopeKind::Vanilla,
    router_kind: RouterKind::Softmax,
    shared_expert_gate: SharedExpertGate::SigmoidGate,
    attn_output_gate: true,
    qk_norm: QkNorm::PerHead,
    gqa_rotary_dim: 64, // head_dim / 4 (partial_rotary_factor 0.25)
    norm_topk_prob: true,
    q_lora_rank: 0,
    kv_lora_rank: 0,
    qk_nope_head_dim: 0,
    qk_rope_head_dim: 0,
    v_head_dim: 0,
    n_group: 0,
    topk_group: 0,
    routed_scaling_factor: 1.0,
    first_k_dense_replace: 0,
    dense_intermediate: 0,
    yarn_factor: 1.0,
    yarn_original_max_pos: 0,
    yarn_beta_fast: 0.0,
    yarn_beta_slow: 0.0,
    yarn_mscale: 1.0,
    yarn_mscale_all_dim: 1.0,
};

#[cfg(feature = "model-qwen3-6-35b-a3b")]
pub const VARIANT: Variant = Variant {
    name: "Qwen3.6-35B-A3B-4bit",
    hidden_dim: 2048,
    num_layers: 40,
    num_attn_heads: 16,
    num_kv_heads: 2,
    head_dim: 256,
    vocab_size: 248320,
    num_experts: 256,
    num_experts_per_tok: 8,
    moe_intermediate: 512,
    shared_intermediate: 512,
    full_attn_interval: 4,
    linear_num_v_heads: 32,
    linear_num_k_heads: 16,
    eos_token_1: 248046,
    eos_token_2: 248044,
    think_start_token: 248068,
    think_end_token: 248069,
    attn_kind: AttnKind::Gqa,
    rope_kind: RopeKind::Vanilla,
    router_kind: RouterKind::Softmax,
    shared_expert_gate: SharedExpertGate::SigmoidGate,
    attn_output_gate: true,
    qk_norm: QkNorm::PerHead,
    gqa_rotary_dim: 64, // head_dim / 4 (partial_rotary_factor 0.25)
    norm_topk_prob: true,
    q_lora_rank: 0,
    kv_lora_rank: 0,
    qk_nope_head_dim: 0,
    qk_rope_head_dim: 0,
    v_head_dim: 0,
    n_group: 0,
    topk_group: 0,
    routed_scaling_factor: 1.0,
    first_k_dense_replace: 0,
    dense_intermediate: 0,
    yarn_factor: 1.0,
    yarn_original_max_pos: 0,
    yarn_beta_fast: 0.0,
    yarn_beta_slow: 0.0,
    yarn_mscale: 1.0,
    yarn_mscale_all_dim: 1.0,
};

/// Cogito-V2-Preview-671B (DeepSeek-V3 architecture). Source MLX
/// 4-bit safetensors: `mlx-community/cogito-v2-preview-deepseek-
/// 671B-MoE-4bit/config.json`.
///
/// MLA attention with KV-latent compression to 576 dims/token.
/// noaux_tc routing with sigmoid + group-limit. First 3 layers
/// dense (no MoE). YaRN RoPE extension (factor=40 over original
/// 4096-token context).
#[cfg(feature = "model-cogito-v2-671b")]
pub const VARIANT: Variant = Variant {
    name: "Cogito-V2-Preview-671B-4bit",
    hidden_dim: 7168,
    num_layers: 61,
    num_attn_heads: 128,
    // MLA shares K and V state across heads via the latent — the
    // GQA-style num_kv_heads concept doesn't apply. Set equal to
    // num_attn_heads so divisibility checks gated on Gqa stay
    // self-consistent if ever evaluated.
    num_kv_heads: 128,
    // Documentation only for MLA: this is qk_head_dim = nope+rope =
    // 128+64 = 192. Kernels read qk_nope_head_dim / qk_rope_head_dim
    // / v_head_dim directly.
    head_dim: 192,
    vocab_size: 128815,
    num_experts: 256,
    num_experts_per_tok: 8,
    moe_intermediate: 2048,
    shared_intermediate: 2048,
    // Every layer is MLA full-attn; no linear-attn.
    full_attn_interval: 1,
    linear_num_v_heads: 0,
    linear_num_k_heads: 0,
    // bos=0, eos=1. No dedicated <think> tokens — the chat template
    // uses inline ASCII <think>/</think> that the BPE tokenizer
    // splits across multiple tokens.
    eos_token_1: 1,
    eos_token_2: 1,
    think_start_token: -1,
    think_end_token: -1,
    attn_kind: AttnKind::Mla,
    rope_kind: RopeKind::Yarn,
    router_kind: RouterKind::NoauxTc,
    shared_expert_gate: SharedExpertGate::Unscaled,
    // GQA-only selectors — unused on the MLA path.
    attn_output_gate: false,
    qk_norm: QkNorm::PerHead,
    gqa_rotary_dim: 0,
    // noaux_tc always renormalizes (then scales).
    norm_topk_prob: true,
    q_lora_rank: 1536,
    kv_lora_rank: 512,
    qk_nope_head_dim: 128,
    qk_rope_head_dim: 64,
    v_head_dim: 128,
    n_group: 8,
    topk_group: 4,
    routed_scaling_factor: 2.5,
    first_k_dense_replace: 3,
    dense_intermediate: 18432,
    yarn_factor: 40.0,
    yarn_original_max_pos: 4096,
    yarn_beta_fast: 32.0,
    yarn_beta_slow: 1.0,
    yarn_mscale: 1.0,
    yarn_mscale_all_dim: 1.0,
};

/// OLMoE-1B-7B-0125-Instruct (`model_type: olmoe`), MLX 4-bit.
/// Source: `allenai/OLMoE-1B-7B-0125-Instruct/config.json` +
/// mlx-lm `olmoe.py`.
///
/// Every layer is plain MHA full attention (no linear-attn, no
/// attention output gate) with Q/K RMS norms over the whole
/// 2048-wide projection and full-head-dim RoPE. Every layer is MoE:
/// softmax router over 64 experts, top-8 *without* renormalization
/// (`norm_topk_prob = false`), no shared expert.
#[cfg(feature = "model-olmoe-1b-7b")]
pub const VARIANT: Variant = Variant {
    name: "OLMoE-1B-7B-0125-Instruct-4bit",
    hidden_dim: 2048,
    num_layers: 16,
    num_attn_heads: 16,
    num_kv_heads: 16,
    head_dim: 128,
    vocab_size: 50304,
    num_experts: 64,
    num_experts_per_tok: 8,
    moe_intermediate: 1024,
    shared_intermediate: 0,
    full_attn_interval: 1,
    linear_num_v_heads: 0,
    linear_num_k_heads: 0,
    // eos = `<|endoftext|>` (50279); pad = 1. No think tokens.
    eos_token_1: 50279,
    eos_token_2: 50279,
    think_start_token: -1,
    think_end_token: -1,
    attn_kind: AttnKind::Gqa,
    rope_kind: RopeKind::Vanilla,
    router_kind: RouterKind::Softmax,
    shared_expert_gate: SharedExpertGate::None,
    attn_output_gate: false,
    qk_norm: QkNorm::Full,
    gqa_rotary_dim: 128,
    norm_topk_prob: false,
    q_lora_rank: 0,
    kv_lora_rank: 0,
    qk_nope_head_dim: 0,
    qk_rope_head_dim: 0,
    v_head_dim: 0,
    n_group: 0,
    topk_group: 0,
    routed_scaling_factor: 1.0,
    first_k_dense_replace: 0,
    dense_intermediate: 0,
    yarn_factor: 1.0,
    yarn_original_max_pos: 0,
    yarn_beta_fast: 0.0,
    yarn_beta_slow: 0.0,
    yarn_mscale: 1.0,
    yarn_mscale_all_dim: 1.0,
};

/// Qwen3.8-Flash-Next (`qwen4_exp`, architecture preview), MLX 4-bit
/// (`mlx-community/Qwen3.8-Flash-Next-4bit`, group size 32). Source:
/// `text_config` of its `config.json`.
///
/// The fields below cover what it shares with the qwen3_5_moe shape:
/// 12 × (3 Gated DeltaNet + 1 full-attention) layers, gated q_proj
/// with per-head Q/K norms and quarter-head interleaved MRoPE, softmax
/// top-10 routing with a sigmoid-gated shared expert. What `Variant`
/// cannot express — the Gated Residual (`hc_count` copies of the
/// hidden state), no per-layer input / post-attention norms, `1 + w`
/// norm gains, the sigmoid gate of the Gated DeltaNet output norm,
/// Qwen Sparse Attention's indexer, the n-gram PLE and group-size-32
/// quantization — lives in `model_layer::qwen3_8_flash_next::config`.
/// `num_attn_heads * head_dim` (6144) is not a multiple of
/// `hidden_dim` (2560); that static check is skipped for this variant.
#[cfg(all(
    feature = "model-qwen3-8-flash-next",
    not(feature = "model-qwen3-8-flash-next-tiny"),
    not(feature = "model-qwen4-35b-a3b"),
))]
pub const VARIANT: Variant = Variant {
    name: "Qwen3.8-Flash-Next-4bit",
    hidden_dim: 2560,
    num_layers: 48,
    num_attn_heads: 24,
    num_kv_heads: 2,
    head_dim: 256,
    vocab_size: 248320,
    num_experts: 512,
    num_experts_per_tok: 10,
    moe_intermediate: 640,
    shared_intermediate: 640,
    full_attn_interval: 4,
    linear_num_v_heads: 48,
    linear_num_k_heads: 16,
    eos_token_1: 248046,
    eos_token_2: 248044,
    // Same vocabulary and eos ids as Qwen3.5 / 3.6; the think ids are
    // assumed equal (no tokenizer.json on this host to check).
    think_start_token: 248068,
    think_end_token: 248069,
    attn_kind: AttnKind::Gqa,
    rope_kind: RopeKind::Vanilla,
    router_kind: RouterKind::Softmax,
    shared_expert_gate: SharedExpertGate::SigmoidGate,
    attn_output_gate: true,
    qk_norm: QkNorm::PerHead,
    gqa_rotary_dim: 64, // head_dim / 4 (partial_rotary_factor 0.25)
    norm_topk_prob: true,
    q_lora_rank: 0,
    kv_lora_rank: 0,
    qk_nope_head_dim: 0,
    qk_rope_head_dim: 0,
    v_head_dim: 0,
    n_group: 0,
    topk_group: 0,
    routed_scaling_factor: 1.0,
    first_k_dense_replace: 0,
    dense_intermediate: 0,
    yarn_factor: 1.0,
    yarn_original_max_pos: 0,
    yarn_beta_fast: 0.0,
    yarn_beta_slow: 0.0,
    yarn_mscale: 1.0,
    yarn_mscale_all_dim: 1.0,
};

/// Qwen4-35B-A3B (`model_type: qwen4_moe`), MLX 4-bit
/// (`mlx-community/Qwen4-35B-A3B-4bit`, group size 64, BF16 router).
/// Source: `text_config` of its `config.json`.
///
/// The Qwen3.8-Flash-Next architecture (transformers' `qwen4_moe`
/// classes are `qwen4_exp`'s) at the A3B size: 10 × (3 Gated DeltaNet
/// + 1 QSA) layers, hidden 2048, 16 Q / 2 KV heads of 256, linear
/// attention 16 key / 32 value heads of 128, 256 experts top-8 plus a
/// sigmoid-gated shared expert, intermediate 512. Turns on
/// `model-qwen3-8-flash-next` and runs that code path; the family
/// consts that differ (`hc_lowrank` 256, `ple_embed_dim` 2048, the
/// n-gram vocabulary, group 64, the BF16 router) are in
/// `model_layer::qwen3_8_flash_next::config`. The MLX layout differs
/// from Flash-Next's (block-inject rows fused into the mix-down
/// projection, `1 + w` norms stored with the 1 added, per-head n-gram
/// tables); `tools/model_layer/qwen4/convert.py` writes the
/// Flash-Next engine layout.
#[cfg(all(feature = "model-qwen4-35b-a3b", not(feature = "model-qwen3-8-flash-next-tiny")))]
pub const VARIANT: Variant = Variant {
    name: "Qwen4-35B-A3B-4bit",
    hidden_dim: 2048,
    num_layers: 40,
    num_attn_heads: 16,
    num_kv_heads: 2,
    head_dim: 256,
    vocab_size: 248320,
    num_experts: 256,
    num_experts_per_tok: 8,
    moe_intermediate: 512,
    shared_intermediate: 512,
    full_attn_interval: 4,
    linear_num_v_heads: 32,
    linear_num_k_heads: 16,
    // `<|im_end|>`, `<|endoftext|>` (the MLX config's eos list); the
    // same tokenizer ids as Qwen3.5 / 3.6 / 3.8.
    eos_token_1: 248046,
    eos_token_2: 248044,
    think_start_token: 248068,
    think_end_token: 248069,
    attn_kind: AttnKind::Gqa,
    rope_kind: RopeKind::Vanilla,
    router_kind: RouterKind::Softmax,
    shared_expert_gate: SharedExpertGate::SigmoidGate,
    attn_output_gate: true,
    qk_norm: QkNorm::PerHead,
    gqa_rotary_dim: 64, // head_dim / 4 (partial_rotary_factor 0.25)
    norm_topk_prob: true,
    q_lora_rank: 0,
    kv_lora_rank: 0,
    qk_nope_head_dim: 0,
    qk_rope_head_dim: 0,
    v_head_dim: 0,
    n_group: 0,
    topk_group: 0,
    routed_scaling_factor: 1.0,
    first_k_dense_replace: 0,
    dense_intermediate: 0,
    yarn_factor: 1.0,
    yarn_original_max_pos: 0,
    yarn_beta_fast: 0.0,
    yarn_beta_slow: 0.0,
    yarn_mscale: 1.0,
    yarn_mscale_all_dim: 1.0,
};

/// Test only (`model-qwen3-8-flash-next-tiny`, which turns on
/// `model-qwen3-8-flash-next` too): Qwen3.8-Flash-Next at the tiny
/// random-weight shapes of `tools/model_layer/qwen3_8_flash_next/
/// make_tiny.py --shapes engine` — hidden 256, 4 layers (3 Gated
/// DeltaNet + 1 QSA), the kernels' head dims (linear attention 128,
/// attention 128), 8 experts top-3. Lets the engine integration tests
/// open a converted tiny model; not a model anyone runs. The rest of
/// the tiny config is in `model_layer::qwen3_8_flash_next::config`.
#[cfg(feature = "model-qwen3-8-flash-next-tiny")]
pub const VARIANT: Variant = Variant {
    name: "Qwen3.8-Flash-Next-tiny",
    hidden_dim: 256,
    num_layers: 4,
    num_attn_heads: 4,
    num_kv_heads: 2,
    head_dim: 128,
    vocab_size: 1024,
    num_experts: 8,
    num_experts_per_tok: 3,
    moe_intermediate: 64,
    shared_intermediate: 64,
    full_attn_interval: 4,
    linear_num_v_heads: 4,
    linear_num_k_heads: 2,
    eos_token_1: 1023,
    eos_token_2: 1022,
    think_start_token: 1020,
    think_end_token: 1021,
    attn_kind: AttnKind::Gqa,
    rope_kind: RopeKind::Vanilla,
    router_kind: RouterKind::Softmax,
    shared_expert_gate: SharedExpertGate::SigmoidGate,
    attn_output_gate: true,
    qk_norm: QkNorm::PerHead,
    gqa_rotary_dim: 32, // head_dim / 4
    norm_topk_prob: true,
    q_lora_rank: 0,
    kv_lora_rank: 0,
    qk_nope_head_dim: 0,
    qk_rope_head_dim: 0,
    v_head_dim: 0,
    n_group: 0,
    topk_group: 0,
    routed_scaling_factor: 1.0,
    first_k_dense_replace: 0,
    dense_intermediate: 0,
    yarn_factor: 1.0,
    yarn_original_max_pos: 0,
    yarn_beta_fast: 0.0,
    yarn_beta_slow: 0.0,
    yarn_mscale: 1.0,
    yarn_mscale_all_dim: 1.0,
};

/// Qwen3-Next-80B-A3B (`model_type: qwen3_next`), MLX 4-bit
/// (`mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit`, group size 64;
/// `mlp.gate` and `mlp.shared_expert_gate` 8-bit). Source: its
/// `config.json`.
///
/// The qwen3_5_moe family grew out of this model and the math is the
/// same: 12 × (3 Gated DeltaNet + 1 gated full-attention) layers, the
/// A3B's per-layer shapes (hidden 2048, 16 / 2 heads of 256, quarter
/// rotary, linear attention 16 key / 32 value heads of 128), 512
/// experts top-10 renormalised plus a sigmoid-gated shared expert,
/// `1 + w` norms stored with the 1 added. Only the checkpoint layout
/// differs — fused `in_proj_qkvz` / `in_proj_ba`, grouped per key
/// head — and `tools/model_layer/qwen3_next/convert.py` re-lays them
/// into the four projections this path reads. No vision tower, so no
/// M-RoPE.
#[cfg(all(feature = "model-qwen3-next-80b-a3b", not(feature = "model-qwen3-next-tiny")))]
pub const VARIANT: Variant = Variant {
    name: if cfg!(feature = "model-qwen3-coder-next") { "Qwen3-Coder-Next-4bit" } else { "Qwen3-Next-80B-A3B-Instruct-4bit" },
    hidden_dim: 2048,
    num_layers: 48,
    num_attn_heads: 16,
    num_kv_heads: 2,
    head_dim: 256,
    vocab_size: 151936,
    num_experts: 512,
    num_experts_per_tok: 10,
    moe_intermediate: 512,
    shared_intermediate: 512,
    full_attn_interval: 4,
    linear_num_v_heads: 32,
    linear_num_k_heads: 16,
    // `<|im_end|>`, `<|endoftext|>`, `<think>`, `</think>` of the Qwen3
    // tokenizer (tokenizer_config.json). The Instruct build does not
    // think.
    eos_token_1: 151645,
    eos_token_2: 151643,
    think_start_token: 151667,
    think_end_token: 151668,
    attn_kind: AttnKind::Gqa,
    rope_kind: RopeKind::Vanilla,
    router_kind: RouterKind::Softmax,
    shared_expert_gate: SharedExpertGate::SigmoidGate,
    attn_output_gate: true,
    qk_norm: QkNorm::PerHead,
    gqa_rotary_dim: 64, // head_dim / 4 (partial_rotary_factor 0.25)
    norm_topk_prob: true,
    q_lora_rank: 0,
    kv_lora_rank: 0,
    qk_nope_head_dim: 0,
    qk_rope_head_dim: 0,
    v_head_dim: 0,
    n_group: 0,
    topk_group: 0,
    routed_scaling_factor: 1.0,
    first_k_dense_replace: 0,
    dense_intermediate: 0,
    yarn_factor: 1.0,
    yarn_original_max_pos: 0,
    yarn_beta_fast: 0.0,
    yarn_beta_slow: 0.0,
    yarn_mscale: 1.0,
    yarn_mscale_all_dim: 1.0,
};

/// Test only (`model-qwen3-next-tiny`, which turns on
/// `model-qwen3-next-80b-a3b` too): Qwen3-Next at the tiny
/// random-weight shapes of `tools/model_layer/qwen3_next/make_tiny.py`
/// — hidden 512, 8 layers (2 × (3 Gated DeltaNet + 1 full attention)),
/// the real per-head dims (linear attention 128, attention 256), 32
/// experts top-10. For the `qnext_engine` integration test; not a
/// model anyone runs.
#[cfg(feature = "model-qwen3-next-tiny")]
pub const VARIANT: Variant = Variant {
    name: "Qwen3-Next-tiny",
    hidden_dim: 512,
    num_layers: 8,
    num_attn_heads: 4,
    num_kv_heads: 2,
    head_dim: 256,
    vocab_size: 1024,
    num_experts: 32,
    num_experts_per_tok: 10,
    moe_intermediate: 128,
    shared_intermediate: 128,
    full_attn_interval: 4,
    linear_num_v_heads: 4,
    linear_num_k_heads: 2,
    eos_token_1: 1023,
    eos_token_2: 1022,
    think_start_token: -1,
    think_end_token: -1,
    attn_kind: AttnKind::Gqa,
    rope_kind: RopeKind::Vanilla,
    router_kind: RouterKind::Softmax,
    shared_expert_gate: SharedExpertGate::SigmoidGate,
    attn_output_gate: true,
    qk_norm: QkNorm::PerHead,
    gqa_rotary_dim: 64, // head_dim / 4 (partial_rotary_factor 0.25)
    norm_topk_prob: true,
    q_lora_rank: 0,
    kv_lora_rank: 0,
    qk_nope_head_dim: 0,
    qk_rope_head_dim: 0,
    v_head_dim: 0,
    n_group: 0,
    topk_group: 0,
    routed_scaling_factor: 1.0,
    first_k_dense_replace: 0,
    dense_intermediate: 0,
    yarn_factor: 1.0,
    yarn_original_max_pos: 0,
    yarn_beta_fast: 0.0,
    yarn_beta_slow: 0.0,
    yarn_mscale: 1.0,
    yarn_mscale_all_dim: 1.0,
};

/// Nemotron-H 30B-A3B (`model_type: nemotron_h`), MLX 4-bit group 64
/// (`mlx-community/NVIDIA-Nemotron-3-Nano-30B-A3B-4bit`; Nemotron-Cascade
/// and 3.5 Lightning-30B-A3B share the layout). Source: its
/// `config.json`. 52 layers from [`LAYER_PATTERN`]: 23 Mamba-2, 23 MoE
/// (128 ReLU² experts top-6 of width 1856, one shared expert of 3712),
/// 6 NoPE attention (32 / 2 heads of 128); every layer is
/// `x + mixer(rms_norm(x))`. The family's own engine runs it
/// (`model_layer::nemotron_h`); the qwen3_5_moe fields below only keep
/// the shared code's shapes valid. Mamba-2 shapes are in
/// `model_layer::nemotron_h::config`.
#[cfg(all(feature = "model-nemotron-h-30b-a3b", not(feature = "model-nemotron-h-tiny")))]
pub const VARIANT: Variant = Variant {
    name: "NVIDIA-Nemotron-3-Nano-30B-A3B-4bit",
    hidden_dim: 2688,
    num_layers: 52,
    num_attn_heads: 32,
    num_kv_heads: 2,
    head_dim: 128,
    vocab_size: 131072,
    num_experts: 128,
    num_experts_per_tok: 6,
    moe_intermediate: 1856,
    shared_intermediate: 3712,
    // No Gated DeltaNet layers: `has_linear_attn` is false.
    full_attn_interval: 1,
    linear_num_v_heads: 0,
    linear_num_k_heads: 0,
    // `<|im_end|>`, `</s>` (generation_config's eos list).
    eos_token_1: 11,
    eos_token_2: 2,
    think_start_token: 12,
    think_end_token: 13,
    attn_kind: AttnKind::Gqa,
    rope_kind: RopeKind::Vanilla,
    // Sigmoid scores plus a correction bias pick the experts; the
    // chosen experts' plain sigmoid scores, renormalized, times
    // `routed_scaling_factor` weight them (no group limit: one group).
    router_kind: RouterKind::NoauxTc,
    shared_expert_gate: SharedExpertGate::Unscaled,
    attn_output_gate: false,
    qk_norm: QkNorm::Full,
    // NoPE: no rotary embedding is applied (the field must be valid).
    gqa_rotary_dim: 128,
    norm_topk_prob: true,
    q_lora_rank: 0,
    kv_lora_rank: 0,
    qk_nope_head_dim: 0,
    qk_rope_head_dim: 0,
    v_head_dim: 0,
    n_group: 1,
    topk_group: 1,
    routed_scaling_factor: 2.5,
    first_k_dense_replace: 0,
    dense_intermediate: 0,
    yarn_factor: 1.0,
    yarn_original_max_pos: 0,
    yarn_beta_fast: 0.0,
    yarn_beta_slow: 0.0,
    yarn_mscale: 1.0,
    yarn_mscale_all_dim: 1.0,
};

/// Test only (`model-nemotron-h-tiny`): Nemotron-H at the tiny
/// random-weight shapes of `tools/model_layer/nemotron_h/make_tiny.py`
/// — hidden 256, 8 layers `MEM*EM*E`, attention heads of 128, 16
/// experts top-6. Not a model anyone runs.
#[cfg(feature = "model-nemotron-h-tiny")]
pub const VARIANT: Variant = Variant {
    name: "Nemotron-H-tiny",
    hidden_dim: 256,
    num_layers: 8,
    num_attn_heads: 4,
    num_kv_heads: 2,
    head_dim: 128,
    vocab_size: 1024,
    num_experts: 16,
    num_experts_per_tok: 6,
    moe_intermediate: 128,
    shared_intermediate: 256,
    full_attn_interval: 1,
    linear_num_v_heads: 0,
    linear_num_k_heads: 0,
    eos_token_1: 1023,
    eos_token_2: 1022,
    think_start_token: -1,
    think_end_token: -1,
    attn_kind: AttnKind::Gqa,
    rope_kind: RopeKind::Vanilla,
    // Sigmoid scores plus a correction bias pick the experts; the
    // chosen experts' plain sigmoid scores, renormalized, times
    // `routed_scaling_factor` weight them (no group limit: one group).
    router_kind: RouterKind::NoauxTc,
    shared_expert_gate: SharedExpertGate::Unscaled,
    attn_output_gate: false,
    qk_norm: QkNorm::Full,
    // NoPE: no rotary embedding is applied (the field must be valid).
    gqa_rotary_dim: 128,
    norm_topk_prob: true,
    q_lora_rank: 0,
    kv_lora_rank: 0,
    qk_nope_head_dim: 0,
    qk_rope_head_dim: 0,
    v_head_dim: 0,
    n_group: 1,
    topk_group: 1,
    routed_scaling_factor: 2.5,
    first_k_dense_replace: 0,
    dense_intermediate: 0,
    yarn_factor: 1.0,
    yarn_original_max_pos: 0,
    yarn_beta_fast: 0.0,
    yarn_beta_slow: 0.0,
    yarn_mscale: 1.0,
    yarn_mscale_all_dim: 1.0,
};

#[cfg(not(any(
    feature = "model-qwen3-5-a17b",
    feature = "model-qwen3-6-35b-a3b",
    feature = "model-cogito-v2-671b",
    feature = "model-olmoe-1b-7b",
    feature = "model-qwen3-8-flash-next",
    feature = "model-qwen3-next-80b-a3b",
    feature = "model-nemotron-h-30b-a3b",
)))]
compile_error!(
    "streammoe: enable exactly one model variant feature \
     (`model-qwen3-5-a17b`, `model-qwen3-6-35b-a3b`, \
     `model-cogito-v2-671b`, `model-olmoe-1b-7b`, \
     `model-qwen3-8-flash-next`, `model-qwen3-next-80b-a3b`, \
     or `model-nemotron-h-30b-a3b`)."
);

// --- Static sanity checks ----------------------------------------
//
// Architecture-wide invariants run for every variant; GQA-specific
// invariants (Q-expansion, KV-head divisibility) only run when the
// active variant uses GQA. MLA has its own constraints (latent
// dimension multiple of group_size, etc.) checked in the MLA-block.

const _: () = {
    assert!(
        VARIANT.hidden_dim % GROUP_SIZE == 0,
        "HIDDEN_DIM must be a multiple of GROUP_SIZE"
    );
    // The qmv decode matvec, the MoE gather-id matmul (NK = 32) and
    // MLX's qmm (BK = 32) read 32-weight chunks inside one group.
    assert!(
        GROUP_SIZE % 32 == 0 && GROUP_SIZE_8BIT % 32 == 0,
        "group sizes must be multiples of 32"
    );
    assert!(
        VARIANT.moe_intermediate % GROUP_SIZE == 0,
        "moe_intermediate must be a multiple of GROUP_SIZE (down_proj groups)"
    );
    assert!(
        VARIANT.num_experts_per_tok <= VARIANT.num_experts,
        "num_experts_per_tok must be ≤ num_experts"
    );

    // GQA-only: Q is projected into an expanded space whose total
    // channel count must factor cleanly into hidden_dim.
    if matches!(VARIANT.attn_kind, AttnKind::Gqa) {
        assert!(
            VARIANT.num_attn_heads % VARIANT.num_kv_heads == 0,
            "num_attn_heads must be a multiple of num_kv_heads (GQA)"
        );
        // Qwen3.8-Flash-Next: 24 × 256 = 6144 against hidden 2560;
        // Nemotron-H: 32 × 128 = 4096 against hidden 2688.
        #[cfg(not(any(feature = "model-qwen3-8-flash-next", feature = "model-nemotron-h-30b-a3b")))]
        assert!(
            (VARIANT.num_attn_heads * VARIANT.head_dim) % VARIANT.hidden_dim == 0,
            "num_attn_heads * head_dim must be a multiple of hidden_dim"
        );
        assert!(
            VARIANT.gqa_rotary_dim > 0
                && VARIANT.gqa_rotary_dim % 2 == 0
                && VARIANT.gqa_rotary_dim <= VARIANT.head_dim,
            "gqa_rotary_dim must be even and in (0, head_dim]"
        );
        // The batched graph splits the gated q_proj per head (qwen3)
        // or norms the ungated projection whole (OLMoE); the other
        // two pairings have no graph lowering.
        assert!(
            VARIANT.attn_output_gate == matches!(VARIANT.qk_norm, QkNorm::PerHead),
            "GQA needs attn_output_gate with QkNorm::PerHead, or neither with QkNorm::Full"
        );
    }

    // A variant without linear-attn layers must not carry linear-attn
    // dims (they size buffers nobody reads); one with them needs both.
    if VARIANT.has_linear_attn() {
        assert!(
            VARIANT.linear_num_k_heads > 0 && VARIANT.linear_num_v_heads > 0,
            "linear-attn layers need linear_num_k_heads and linear_num_v_heads > 0"
        );
    }

    // A shared expert needs a width; no shared expert means none.
    assert!(
        VARIANT.has_shared_expert() == (VARIANT.shared_intermediate > 0),
        "shared_intermediate must be > 0 exactly when a shared expert exists"
    );

    // MLA-only: latent dims must align with the MLX group_size for
    // 4-bit packing of the latent-down and latent-up projections.
    if matches!(VARIANT.attn_kind, AttnKind::Mla) {
        assert!(
            VARIANT.kv_lora_rank % GROUP_SIZE == 0,
            "kv_lora_rank must be a multiple of GROUP_SIZE"
        );
        assert!(
            VARIANT.q_lora_rank % GROUP_SIZE == 0,
            "q_lora_rank must be a multiple of GROUP_SIZE"
        );
        assert!(
            VARIANT.qk_nope_head_dim + VARIANT.qk_rope_head_dim > 0,
            "MLA must define qk_nope_head_dim + qk_rope_head_dim"
        );
        assert!(VARIANT.v_head_dim > 0, "MLA must define v_head_dim");
    }

    // Routing invariants for noaux_tc.
    if matches!(VARIANT.router_kind, RouterKind::NoauxTc) {
        assert!(
            VARIANT.n_group > 0 && VARIANT.topk_group > 0,
            "noaux_tc requires n_group and topk_group > 0"
        );
        assert!(
            VARIANT.num_experts % VARIANT.n_group == 0,
            "num_experts must be divisible by n_group for group-limit routing"
        );
        assert!(
            VARIANT.topk_group <= VARIANT.n_group,
            "topk_group must be ≤ n_group"
        );
    }

    // Dense-FFN-first-K must be < num_layers (otherwise no MoE
    // layers exist and the routed-expert kernels are dead code).
    assert!(
        VARIANT.first_k_dense_replace < VARIANT.num_layers,
        "first_k_dense_replace must be strictly less than num_layers"
    );

    // A layer pattern names every layer.
    if let Some(p) = LAYER_PATTERN {
        assert!(p.len() == VARIANT.num_layers, "LAYER_PATTERN must have num_layers entries");
    }
};

/// Compile-time invariants this module relies on. No-op at runtime;
/// presence forces the static asserts above to be evaluated when
/// the function is referenced (e.g. by tests).
pub const fn assert_static_invariants() {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compile-fast unit test: invariants and derived sizes don't
    /// blow up. Doesn't need a real model.
    #[test]
    fn variant_is_well_formed() {
        assert_static_invariants();
        let v = VARIANT;
        assert!(v.expert_size_4bit() > 0);
        assert!(v.expert_size_2bit() > 0);
        assert!(v.rotary_dim() > 0);
        // 2-bit experts are half the size of 4-bit (only the weight
        // tensor shrinks; scales/biases are unchanged BF16).
        assert!(v.expert_size_2bit() < v.expert_size_4bit());
        // The 4-bit ExpertLayout is the legacy *_4bit layout.
        let q4 = ExpertLayout::Q4;
        assert_eq!(q4.expert_size(), v.expert_size_4bit());
        assert_eq!(
            (q4.up_w_off(), q4.down_s_off(), q4.down_b_off()),
            (v.up_w_off_4bit(), v.down_s_off_4bit(), v.down_b_off_4bit())
        );
        // 3-bit: weights shrink by a quarter, scales/biases stay.
        let q3 = ExpertLayout::Q3;
        assert_eq!(q3.weight_bytes() * 4, q4.weight_bytes() * 3);
        assert_eq!(ExpertLayout::from_expert_size(q3.expert_size() as u64), Some(q3));
        assert_eq!(ExpertLayout::from_expert_size(q4.expert_size() as u64), Some(q4));
        assert_eq!(ExpertLayout::from_expert_size(1), None);
        // (`expert_bytes` counts three blocks; Nemotron-H has two.)
        assert_eq!(
            3 * q4.expert_size(),
            EXPERT_BLOCKS * expert_bytes(v.hidden_dim, v.moe_intermediate, 4, GROUP_SIZE)
        );
        assert_eq!(
            3 * q3.expert_size(),
            EXPERT_BLOCKS * expert_bytes(v.hidden_dim, v.moe_intermediate, 3, GROUP_SIZE)
        );
        // GQA: heads must group cleanly.
        if matches!(v.attn_kind, AttnKind::Gqa) {
            assert_eq!(v.num_attn_heads % v.num_kv_heads, 0);
        }
        if v.has_linear_attn() {
            assert!(v.linear_conv_dim() > 0);
        }
    }

    /// The per-bits group rule, and expert sizes at Qwen3.8-Flash-Next's
    /// shape (hidden 2560, intermediate 640): group 32 doubles the
    /// scales and biases, +11.1% per expert over group 64.
    #[cfg(any(
        feature = "model-qwen3-5-a17b",
        feature = "model-qwen3-6-35b-a3b",
        feature = "model-qwen3-8-flash-next",
    ))]
    #[test]
    fn group_sizes_and_expert_bytes() {
        assert_eq!(group_size_for_bits(8), GROUP_SIZE_8BIT);
        assert_eq!(group_size_for_bits(4), GROUP_SIZE);
        assert_eq!(group_size_for_bits(3), GROUP_SIZE);
        #[cfg(any(not(feature = "model-qwen3-8-flash-next"), feature = "model-qwen4-35b-a3b"))]
        assert_eq!(GROUP_SIZE, 64);
        #[cfg(all(feature = "model-qwen3-8-flash-next", not(feature = "model-qwen4-35b-a3b")))]
        assert_eq!(GROUP_SIZE, 32);
        assert_eq!(expert_bytes(2560, 640, 4, 64), 2_764_800);
        assert_eq!(expert_bytes(2560, 640, 4, 32), 3_072_000);
        assert_eq!(expert_bytes(2560, 640, 3, 32), 2_457_600);
        assert_eq!(expert_bytes(2560, 640, 3, 64), 2_150_400);
        // a3b at group 64: the 1.77 MB 4-bit / 1.38 MB packed 3-bit experts.
        assert_eq!(expert_bytes(2048, 512, 4, 64), 1_769_472);
        assert_eq!(expert_bytes(2048, 512, 3, 64), 1_376_256);
    }

    /// The qwen3_5_moe attention shape: gated q_proj, per-head Q/K
    /// norms, quarter-head RoPE, renormalized top-K, gated shared
    /// expert.
    #[cfg(any(
        feature = "model-qwen3-5-a17b",
        feature = "model-qwen3-6-35b-a3b",
        feature = "model-qwen3-8-flash-next",
        feature = "model-qwen3-next-80b-a3b",
    ))]
    #[test]
    fn qwen_attention_and_routing_flags() {
        let v = VARIANT;
        assert!(v.attn_output_gate);
        assert_eq!(v.q_proj_dim(), 2 * v.num_attn_heads * v.head_dim);
        assert_eq!(v.qk_norm, QkNorm::PerHead);
        assert_eq!(v.rotary_dim(), v.head_dim / 4);
        assert!(v.norm_topk_prob);
        assert!(v.has_shared_expert());
        assert!(v.has_linear_attn());
        assert_eq!(RMS_NORM_EPS, 1e-6);
    }

    /// OLMoE-1B-7B constants against its `config.json`, and the
    /// derived 4-bit expert layout the converter packs to.
    #[cfg(feature = "model-olmoe-1b-7b")]
    #[test]
    fn olmoe_constants_and_expert_layout() {
        let v = VARIANT;
        assert_eq!(
            (v.hidden_dim, v.num_layers, v.num_attn_heads, v.num_kv_heads, v.head_dim),
            (2048, 16, 16, 16, 128)
        );
        assert_eq!((v.vocab_size, v.num_experts, v.num_experts_per_tok), (50304, 64, 8));
        assert_eq!(v.moe_intermediate, 1024);
        assert_eq!(v.eos_token_1, 50279);
        assert_eq!((v.think_start_token, v.think_end_token), (-1, -1));
        // MHA, no output gate, full-projection Q/K norm, full RoPE.
        assert!(!v.attn_output_gate);
        assert_eq!(v.q_proj_dim(), 2048);
        assert_eq!(v.qk_norm, QkNorm::Full);
        assert_eq!(v.rotary_dim(), 128);
        // Every layer full attention + MoE; no linear attn, no shared.
        assert!(!v.has_linear_attn());
        assert!((0..v.num_layers).all(|i| v.layer_kind(i) == LayerKind::FullAttn));
        assert!((0..v.num_layers).all(|i| v.mlp_kind_at(i) == MlpKind::MoE));
        assert!(!v.has_shared_expert());
        assert!(!v.norm_topk_prob);
        assert_eq!(v.router_kind, RouterKind::Softmax);
        assert_eq!(RMS_NORM_EPS, 1e-5);
        assert_eq!(ROPE_THETA, 10_000.0);
        // Per expert [gate | up | down], each U32 weights + BF16
        // scales + BF16 biases: gate/up [1024, 2048], down [2048, 1024].
        assert_eq!(v.expert_weight_bytes_4bit(), 1024 * 2048 / 2);
        assert_eq!(v.expert_scale_bytes(), 1024 * (2048 / 64) * 2);
        // down's scales are [2048, 1024/64] bf16 — the same byte count.
        assert_eq!(v.expert_scale_bytes(), 2048 * (1024 / 64) * 2);
        assert_eq!(v.expert_size_4bit(), 3_538_944);
        assert_eq!(v.down_w_off_4bit(), 2 * 1_179_648);
        assert_eq!(v.down_s_off_4bit(), 2 * 1_179_648 + 1_048_576);
        assert_eq!(v.down_b_off_4bit(), 2 * 1_179_648 + 1_048_576 + 65_536);
    }

    /// Qwen3-Next-80B-A3B constants against its `config.json`; the
    /// 4-bit expert is the A3B's (hidden 2048, intermediate 512).
    #[cfg(all(feature = "model-qwen3-next-80b-a3b", not(feature = "model-qwen3-next-tiny")))]
    #[test]
    fn qwen3_next_constants() {
        let v = VARIANT;
        assert_eq!(
            (v.hidden_dim, v.num_layers, v.num_attn_heads, v.num_kv_heads, v.head_dim),
            (2048, 48, 16, 2, 256)
        );
        assert_eq!((v.vocab_size, v.num_experts, v.num_experts_per_tok), (151936, 512, 10));
        assert_eq!((v.moe_intermediate, v.shared_intermediate), (512, 512));
        assert_eq!((v.linear_num_k_heads, v.linear_num_v_heads, v.linear_conv_dim()), (16, 32, 8192));
        assert_eq!((v.eos_token_1, v.eos_token_2), (151645, 151643));
        assert_eq!(v.expert_size_4bit(), 1_769_472);
        assert_eq!(GROUP_SIZE, 64);
        let theta = if cfg!(feature = "model-qwen3-coder-next") { 5_000_000.0 } else { 10_000_000.0 };
        assert_eq!(ROPE_THETA, theta);
        assert!(MROPE_SECTION.is_none());
        assert_eq!((0..v.num_layers).filter(|&i| v.layer_kind(i) == LayerKind::FullAttn).count(), 12);
    }

    /// `layer_kind(i)` must agree with the legacy modulo predicate for
    /// every layer index in the active variant.
    #[test]
    fn layer_kind_matches_legacy_modulo() {
        let v = VARIANT;
        for i in 0..v.num_layers {
            let legacy_full = (i + 1) % v.full_attn_interval == 0;
            let kind = v.layer_kind(i);
            assert_eq!(
                kind == LayerKind::FullAttn,
                legacy_full,
                "layer_kind({i}) disagrees with legacy modulo predicate \
                 (full_attn_interval = {})",
                v.full_attn_interval,
            );
        }
        let n_full = (0..v.num_layers)
            .filter(|&i| v.layer_kind(i) == LayerKind::FullAttn)
            .count();
        assert!(n_full > 0, "every shipping variant has full-attn layers");
        assert_eq!(n_full, v.num_layers / v.full_attn_interval);
    }

    /// `mlp_kind_at(i)` boundary check: layers strictly below
    /// `first_k_dense_replace` are Dense, the rest are MoE.
    #[test]
    fn mlp_kind_dense_then_moe() {
        let v = VARIANT;
        for i in 0..v.num_layers {
            let expected = if i < v.first_k_dense_replace {
                MlpKind::Dense
            } else {
                MlpKind::MoE
            };
            assert_eq!(v.mlp_kind_at(i), expected, "mlp_kind_at({i})");
        }
    }
}
