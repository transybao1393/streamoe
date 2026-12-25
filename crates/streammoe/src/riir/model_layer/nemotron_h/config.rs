//! Family shapes [`crate::riir::variants::Variant`] can't carry: the
//! layer pattern's kinds and the Mamba-2 dimensions.
//!
//! The real build's values are `NVIDIA-Nemotron-3-Nano-30B-A3B`'s
//! `config.json`; the tiny build's are
//! `tools/model_layer/nemotron_h/make_tiny.py`'s (keep them in step).

use crate::riir::variants::{LAYER_PATTERN, RMS_NORM_EPS, VARIANT};

/// What a layer's mixer is (`hybrid_override_pattern`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NhLayer {
    /// `M`: Mamba-2 (selective state space, conv + SSD scan).
    Mamba,
    /// `E`: routed MoE (ReLU² experts, sigmoid router) + shared expert.
    Moe,
    /// `*`: grouped-query attention without positional encoding.
    Attn,
}

/// Mamba-2 heads (`mamba_num_heads`).
#[cfg(not(feature = "model-nemotron-h-tiny"))]
pub const MAMBA_HEADS: usize = 64;
#[cfg(feature = "model-nemotron-h-tiny")]
pub const MAMBA_HEADS: usize = 8;
/// Channels per Mamba-2 head (`mamba_head_dim`).
pub const MAMBA_HEAD_DIM: usize = 64;
/// B / C groups (`n_groups`); head `h` reads group `h / (heads / groups)`.
#[cfg(not(feature = "model-nemotron-h-tiny"))]
pub const MAMBA_GROUPS: usize = 8;
#[cfg(feature = "model-nemotron-h-tiny")]
pub const MAMBA_GROUPS: usize = 2;
/// State size per channel (`ssm_state_size`; a multiple of 32, at most
/// 256: the scan kernel keeps `state / 32` values per lane).
pub const SSM_STATE: usize = 128;
/// Causal depthwise conv taps (`conv_kernel`; the kernels are 4-tap).
pub const CONV_KERNEL: usize = 4;

/// The family's runtime shapes.
#[derive(Debug, Clone)]
pub struct NhConfig {
    pub hidden: usize,
    pub vocab: usize,
    pub layers: Vec<NhLayer>,
    pub eps: f32,
    // Mamba-2
    pub mamba_heads: usize,
    pub mamba_head_dim: usize,
    pub groups: usize,
    pub state: usize,
    pub conv_kernel: usize,
    // Attention (NoPE)
    pub attn_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    // MoE
    pub num_experts: usize,
    pub top_k: usize,
    pub moe_intermediate: usize,
    pub shared_intermediate: usize,
    pub routed_scaling: f32,
}

impl NhConfig {
    /// `I = heads · head_dim`: the SSM's channels (z, x, y widths).
    pub fn inner(&self) -> usize {
        self.mamba_heads * self.mamba_head_dim
    }
    /// Conv channels: x, then B and C (`groups · state` each).
    pub fn conv_dim(&self) -> usize {
        self.inner() + 2 * self.groups * self.state
    }
    /// `in_proj` rows: `[z (I) | xBC (conv_dim) | dt (heads)]`.
    pub fn proj_dim(&self) -> usize {
        self.inner() + self.conv_dim() + self.mamba_heads
    }
    /// Gated-norm group width (`I / groups`).
    pub fn norm_group(&self) -> usize {
        self.inner() / self.groups
    }
    pub fn q_dim(&self) -> usize {
        self.attn_heads * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    /// Conv state floats per Mamba layer (`K - 1` rows of `conv_dim`).
    pub fn conv_state_len(&self) -> usize {
        (self.conv_kernel - 1) * self.conv_dim()
    }
    /// SSM state floats per Mamba layer (`[heads, head_dim, state]`).
    pub fn ssm_state_len(&self) -> usize {
        self.mamba_heads * self.mamba_head_dim * self.state
    }
    pub fn count(&self, kind: NhLayer) -> usize {
        self.layers.iter().filter(|&&k| k == kind).count()
    }
}

/// The build's config.
pub fn nh_config() -> NhConfig {
    let v = VARIANT;
    let pattern = LAYER_PATTERN.expect("Nemotron-H builds set LAYER_PATTERN");
    let layers = pattern
        .bytes()
        .map(|c| match c {
            b'M' => NhLayer::Mamba,
            b'E' => NhLayer::Moe,
            b'*' => NhLayer::Attn,
            _ => unreachable!("LAYER_PATTERN holds M, E and * only"),
        })
        .collect();
    NhConfig {
        hidden: v.hidden_dim,
        vocab: v.vocab_size,
        layers,
        eps: RMS_NORM_EPS,
        mamba_heads: MAMBA_HEADS,
        mamba_head_dim: MAMBA_HEAD_DIM,
        groups: MAMBA_GROUPS,
        state: SSM_STATE,
        conv_kernel: CONV_KERNEL,
        attn_heads: v.num_attn_heads,
        kv_heads: v.num_kv_heads,
        head_dim: v.head_dim,
        num_experts: v.num_experts,
        top_k: v.num_experts_per_tok,
        moe_intermediate: v.moe_intermediate,
        shared_intermediate: v.shared_intermediate,
        routed_scaling: v.routed_scaling_factor,
    }
}

const _: () = {
    assert!(SSM_STATE % 32 == 0 && SSM_STATE <= 256, "the scan kernel keeps state / 32 (≤ 8) values per lane");
    assert!(MAMBA_HEADS % MAMBA_GROUPS == 0, "mamba heads must split into the groups");
    assert!(CONV_KERNEL == 4, "the conv kernels are 4-tap");
};

#[cfg(test)]
mod tests {
    use super::*;

    /// The real build's shapes against `config.json`
    /// (NVIDIA-Nemotron-3-Nano-30B-A3B): 23 / 23 / 6 layers, in_proj
    /// 10304 rows, conv 6144 channels.
    #[cfg(not(feature = "model-nemotron-h-tiny"))]
    #[test]
    fn real_shapes() {
        let c = nh_config();
        assert_eq!((c.count(NhLayer::Mamba), c.count(NhLayer::Moe), c.count(NhLayer::Attn)), (23, 23, 6));
        assert_eq!((c.inner(), c.conv_dim(), c.proj_dim(), c.norm_group()), (4096, 6144, 10304, 512));
        assert_eq!((c.q_dim(), c.kv_dim()), (4096, 256));
        assert_eq!(crate::riir::variants::ExpertLayout::Q4.expert_size(), 5_612_544);
    }

    #[cfg(feature = "model-nemotron-h-tiny")]
    #[test]
    fn tiny_shapes() {
        let c = nh_config();
        assert_eq!(c.layers.len(), 8);
        assert_eq!((c.inner(), c.conv_dim(), c.proj_dim()), (512, 1024, 1544));
        assert_eq!(crate::riir::variants::ExpertLayout::Q4.expert_size(), 36_864);
    }
}
