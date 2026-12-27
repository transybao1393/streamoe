//! Nemotron-H (`nemotron_h`): NVIDIA's hybrid Mamba-2 / MoE /
//! attention stack. Stage 1 is the 30B-A3B layout
//! (NVIDIA-Nemotron-3-Nano-30B-A3B, Nemotron-Cascade, 3.5
//! Lightning-30B-A3B); the latent-MoE Super / Ultra are stage 2 and go
//! in this folder too.
//!
//! 52 layers from `hybrid_override_pattern`, each `x + mixer(rms_norm(x))`
//! (no separate MLP):
//!
//! - `M` Mamba-2 (23): `in_proj` to `[z | xBC | dt]`, a 4-tap
//!   depthwise causal conv with bias and SiLU, the selective scan (64
//!   heads of 64 channels, 8 B / C groups, state 128), the gated group
//!   norm `rms_norm_groups(silu(z) · y) · w` (groups of 512), `out_proj`;
//! - `E` MoE (23): 128 routed experts top-6, each `down(relu²(up(x)))`
//!   (no gate projection), one shared expert of the same form; a
//!   BF16 sigmoid router whose correction bias picks the experts while
//!   the plain sigmoids, renormalized and times 2.5, weight them;
//! - `*` attention (6): 32 query / 2 KV heads of 128, no RoPE (NoPE),
//!   no Q/K norm, no output gate.
//!
//! Reference: mlx-lm 0.32.2 `models/nemotron_h.py` and `models/ssm.py`.
//!
//! ## Modules
//!
//! - [`config`] — the layer pattern's kinds and the Mamba-2 shapes.
//! - [`mamba`] — the Mamba-2 math on the host (conv, scan step by step
//!   and in SSD chunks, gated norm), with the step-vs-chunked tests.
//! - [`engine_exec`] — the family ops ([`engine_exec::FamOp`]) on Metal
//!   and on the CPU backend.
//! - [`engine`] — [`engine::NhEngine`], the forward (prefill chunks and
//!   decode tokens) and the `NHS1` snapshot.
//! - [`prefetch`] — decode's cross-layer expert read ahead.
//! - `ctx` — the `RsCtx` glue (small `cfg` hunks in `riir/mod.rs`).
//!
//! ## Engine integration
//!
//! The qwen3_5_moe layer paths are not reused (no Mamba, SwiGLU-only
//! experts). The engine builds each pass from the shared graph ops
//! (RMSNorm, 4-bit and BF16 matvecs, KV append, causal SDPA) plus the
//! family ops. Experts are two blocks (`EXPERT_BLOCKS` = 2: fc1 | fc2)
//! and only the `E` layers have `packed_experts` files. Not supported
//! yet (rejected at open): layer ranges, more than one
//! request, multi-token decode passes, packed 3-bit experts, rewinding
//! to a middle position.

#[cfg(all(test, target_os = "macos"))]
mod attn_tests;
pub mod config;
pub(crate) mod ctx;
pub mod engine;
pub mod engine_exec;
#[cfg(all(test, feature = "model-nemotron-h-tiny"))]
mod engine_tests;
pub mod mamba;
pub mod prefetch;
