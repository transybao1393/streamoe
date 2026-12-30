//! Decode chain (prototype B): routing on the GPU, so a layer's
//! experts follow its attention in the same command buffer.
//!
//! Without it every decode layer waits for its router logits
//! (`post_attn_tail.cmd2_3`), routes on the CPU and only then commits
//! the experts: ~0.175 ms of GPU idle per layer, 40 times a token. A
//! chained layer encodes CMD1, CMD2+3, [`moe_route_chain`] (top-K, the
//! combine weights and the shared-gate score, written on the GPU), the
//! expert FFN through an address table and the combine, then commits
//! without waiting. Linear-attention layers then need no CPU at all;
//! a full-attention layer still waits once, for its CMD1 (the host
//! attention step), and its CMD2+3 and experts open the next chain.
//!
//! **Address table.** Hot-tier slots are not expert indices and the
//! tier is many Metal buffers (chunks of up to 1 GiB, plus lent prefill
//! scratch), so the table holds one GPU address per `(layer, expert)`,
//! written at the start of a token for layers whose experts are all
//! resident ([`HotTier::fill_chain_table`]). Those layers are pinned:
//! misses in other layers never evict their experts, so the addresses
//! stay valid while chained work runs. Only [`HotTier::reclaim`] (a
//! new prompt) can empty them, and every `eval_token` drains its
//! command buffers before returning, so no chain is in flight then; the
//! table is rebuilt when the tier's generation moves. Mmap mode points
//! the table into the per-layer file buffers. The encoders make every
//! buffer the table can point into resident (`useResources`).
//!
//! **Telemetry.** The routed experts stay on the GPU until the token's
//! last command buffer completes; [`ChainState::after_token`] then
//! reads them back and records picks (routing profile, hot-tier
//! popularity), hits and the prefetch prediction. The routing trace
//! (`STREAMMOE_ROUTING_TRACE`) and guess telemetry skip chained layers.
//!
//! Off by default: `STREAMMOE_CHAIN=1` (or `all`) chains every layer,
//! `STREAMMOE_CHAIN=linear` the linear-attention layers, in both cases
//! only when every MoE layer's experts are resident: under a cap with
//! some layers chained, decode was slower (6 GiB, 7 of 40 layers:
//! non-I/O −3.2 ms per token, I/O wait +5.5, as the layer after a
//! chained one loses its cross-layer prefetch guess).
//! `STREAMMOE_CHAIN_PARTIAL=1` chains whichever layers are resident,
//! for the correctness tests on small hosts. The first token logs how
//! many layers chain (`[chain] ...`), again whenever that changes.
//!
//! [`moe_route_chain`]: ../../../shaders/shaders.metal
//! [`HotTier::fill_chain_table`]: crate::riir::io::hot_tier::HotTier::fill_chain_table
//! [`HotTier::reclaim`]: crate::riir::io::hot_tier::HotTier::reclaim

use metal::{
    Buffer, BufferRef, CommandBufferRef, ComputeCommandEncoderRef, ComputePipelineState, MTLResourceOptions,
    MTLResourceUsage, MTLSize, NSUInteger, ResourceRef,
};

use crate::riir::attn::linear_attn_forward::LayerForwardError;
use crate::riir::backend::gpu::gpu_ctx::GpuLayerCtx;
use crate::riir::backend::gpu::gpu_norm::{RmsNormBf16Pipelines, encode_rms_norm_bf16_into};
use crate::riir::backend::gpu::metal::MetalContext;
use crate::riir::backend::BufferPool;
use crate::riir::io::expert_io::ExpertFiles;
use crate::riir::moe::expert_forward::{MAX_K, MoeBuffers, combine_flat_kernel_name, encode_combine_flat_at};
use crate::riir::variants::{ExpertLayout, GROUP_SIZE, SharedExpertGate, VARIANT};

/// Which decode layers chain (`STREAMMOE_CHAIN`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainMode {
    Off,
    /// Linear-attention layers only.
    Linear,
    /// Every layer; full-attention layers wait once, for CMD1.
    All,
}

impl ChainMode {
    pub fn from_env() -> Self {
        match std::env::var("STREAMMOE_CHAIN").as_deref() {
            Ok("linear") => Self::Linear,
            Ok("1") | Ok("all") => Self::All,
            Ok("") | Ok("0") | Err(_) => Self::Off,
            Ok(other) => {
                eprintln!("[chain] STREAMMOE_CHAIN={other:?} not understood (1, all, linear or 0); off");
                Self::Off
            }
        }
    }
}

/// Per-layer stride of the routed-expert ids (i32s) and of the
/// combine params (f32s): 256 bytes, so every offset is aligned.
const IDS_STRIDE: usize = 64;
const PARAMS_STRIDE: usize = 64;

/// Whether this variant's expert dispatch has a chained form: the
/// batched kernels (hidden ≤ 4096, K ≤ 16), 3- or 4-bit experts, the
/// flat combine, softmax routing.
pub fn variant_supported(layout: ExpertLayout) -> bool {
    let v = VARIANT;
    v.hidden_dim <= 4096
        && v.num_experts_per_tok <= MAX_K
        && v.num_experts <= 512
        && matches!(layout.bits, 3 | 4)
        && matches!(v.shared_expert_gate, SharedExpertGate::SigmoidGate | SharedExpertGate::None)
        && matches!(v.attn_kind, crate::riir::variants::AttnKind::Gqa)
}

fn experts_ind_kernel_name(layout: ExpertLayout) -> &'static str {
    match layout.bits {
        3 => "dequant_matvec_3bit_v3_experts_ind",
        _ => "dequant_matvec_4bit_v3_experts_ind",
    }
}

/// See the module docs.
pub struct ChainState {
    mode: ChainMode,
    /// `num_layers * num_experts` GPU addresses.
    table: Buffer,
    /// `num_layers * IDS_STRIDE` i32s: each chained layer's routing.
    ids: Buffer,
    /// `num_layers * PARAMS_STRIDE` f32s: each chained layer's combine
    /// params.
    params: Buffer,
    /// Layers whose table rows are valid this token.
    ok: Vec<bool>,
    /// Hot-tier generation the table was built at.
    built_at: Option<u64>,
    /// Per layer, the hot tier's layer generation its row was built at.
    layer_built: Vec<Option<u64>>,
    /// Buffers the table points into.
    resident: Vec<Buffer>,
    /// Layers chained this token, for [`Self::after_token`].
    chained: Vec<usize>,
    /// How many layers the last token chained.
    last_chained: usize,
    /// Chainable-layer count last logged.
    logged: Option<usize>,
    /// `STREAMMOE_CHAIN_PARTIAL=1`: chain resident layers even when
    /// others are not.
    partial: bool,
    /// Chaining this token: every layer of the range resident, or
    /// `partial`.
    active: bool,
    route: ComputePipelineState,
    experts: ComputePipelineState,
    swiglu: ComputePipelineState,
    combine: ComputePipelineState,
    norm: RmsNormBf16Pipelines,
}

impl ChainState {
    pub fn new(metal: &mut MetalContext, mode: ChainMode, layout: ExpertLayout) -> Result<Self, LayerForwardError> {
        let v = VARIANT;
        let shared = |bytes: usize| {
            metal.device().new_buffer(bytes.max(16) as NSUInteger, MTLResourceOptions::StorageModeShared)
        };
        let table = shared(v.num_layers * v.num_experts * 8);
        let ids = shared(v.num_layers * IDS_STRIDE * 4);
        let params = shared(v.num_layers * PARAMS_STRIDE * 4);
        Ok(Self {
            mode,
            table,
            ids,
            params,
            ok: vec![false; v.num_layers],
            built_at: None,
            layer_built: vec![None; v.num_layers],
            resident: Vec::new(),
            chained: Vec::new(),
            last_chained: 0,
            logged: None,
            partial: std::env::var("STREAMMOE_CHAIN_PARTIAL").is_ok_and(|v| v == "1"),
            active: false,
            route: metal.pipeline("moe_route_chain")?.clone(),
            experts: metal.pipeline(experts_ind_kernel_name(layout))?.clone(),
            swiglu: metal.pipeline("swiglu_fused")?.clone(),
            combine: metal.pipeline(combine_flat_kernel_name())?.clone(),
            norm: RmsNormBf16Pipelines {
                sum: metal.pipeline("rms_norm_sum_sq")?.clone(),
                apply: metal.pipeline("rms_norm_apply_bf16")?.clone(),
            },
        })
    }

    pub fn mode(&self) -> ChainMode {
        self.mode
    }

    /// Start of a token, nothing in flight: rebuild the table if the
    /// tier changed. `mmap`: experts are read from the per-layer file
    /// buffers, every opened layer qualifies.
    pub fn refresh(&mut self, experts: &ExpertFiles, mmap: bool, range: std::ops::Range<usize>) {
        let v = VARIANT;
        self.chained.clear();
        let generation = if mmap { 0 } else { experts.hot_tier().map_or(u64::MAX, |h| h.generation()) };
        if self.built_at == Some(generation) {
            return;
        }
        // SAFETY: shared-storage buffer of `num_layers * num_experts`
        // u64s; no GPU work reads it (start of a token).
        let table = unsafe {
            std::slice::from_raw_parts_mut(self.table.contents() as *mut u64, v.num_layers * v.num_experts)
        };
        if mmap {
            self.ok.fill(false);
            self.resident.clear();
            for l in range.clone() {
                let Some((buf, _)) = experts.mmap_buffer_for_expert(l, 0) else { continue };
                let base = buf.gpu_address();
                let stride = experts.expert_stride() as u64;
                for (e, dst) in table[l * v.num_experts..(l + 1) * v.num_experts].iter_mut().enumerate() {
                    *dst = base + e as u64 * stride;
                }
                self.ok[l] = true;
                self.resident.push(buf.clone());
            }
        } else if let Some(hot) = experts.hot_tier() {
            // Only layers whose resident set changed: a pinned full
            // layer keeps its row until a reclaim empties it.
            for l in range.clone() {
                let gen_l = hot.layer_generation(l);
                if self.layer_built[l] != Some(gen_l) {
                    self.ok[l] = hot.fill_chain_table(l, &mut table[l * v.num_experts..(l + 1) * v.num_experts]);
                    self.layer_built[l] = Some(gen_l);
                }
            }
            self.resident = hot.gpu_buffers().into_iter().cloned().collect();
        }
        self.built_at = Some(generation);
        let total = range.len();
        let resident = range.clone().filter(|&l| self.ok[l]).count();
        self.active = self.partial || resident == total;
        let chained = range
            .clone()
            .filter(|&l| self.chains(l, v.layer_kind(l) == crate::riir::variants::LayerKind::FullAttn))
            .count();
        if self.logged != Some(chained) {
            let why = if self.active {
                String::new()
            } else {
                format!(" ({resident} of {total} layers fully resident; STREAMMOE_CHAIN_PARTIAL=1 chains those)")
            };
            eprintln!(
                "[chain] {:?}: chaining {chained} of {total} layers{why}{}",
                self.mode,
                if self.partial { " [partial]" } else { "" }
            );
            self.logged = Some(chained);
        }
    }

    /// Whether `layer` chains this token.
    pub fn chains(&self, layer: usize, is_full: bool) -> bool {
        self.active && self.ok.get(layer).copied().unwrap_or(false) && (!is_full || self.mode == ChainMode::All)
    }

    /// Encode `layer`'s routing, expert FFN, combine and (when
    /// `chain_next_norm_off`) the next layer's input norm into
    /// `cmdbuf`, after its CMD2+3. Inputs as in
    /// `moe_dispatch_per_token`: `buffers.normed` (expert input),
    /// `h_mid`, `shared_out`, `gate_logits`, `shared_gate`; output in
    /// `buffers.input` when chaining the norm, else `moe.moe_hidden`.
    pub fn encode_moe(
        &mut self,
        cmdbuf: &CommandBufferRef,
        gpu: &GpuLayerCtx<'_>,
        moe: &MoeBuffers,
        layer: usize,
        k: usize,
        chain_next_norm_off: Option<u64>,
    ) -> Result<(), LayerForwardError> {
        let v = VARIANT;
        let GpuLayerCtx { wf_buf, buffers, buffer_pool, .. } = *gpu;
        let ids_off = (layer * IDS_STRIDE * 4) as NSUInteger;
        let params_off = (layer * PARAMS_STRIDE * 4) as NSUInteger;
        let table_off = (layer * v.num_experts * 8) as NSUInteger;
        let k32 = k as u32;

        // Routing: ids + combine params, on the GPU.
        {
            let enc = cmdbuf.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.route);
            enc.set_buffer(0, Some(buffer_pool.handle(buffers.gate_logits)), 0);
            enc.set_buffer(1, Some(buffer_pool.handle(buffers.shared_gate)), 0);
            enc.set_buffer(2, Some(&self.ids), ids_off);
            enc.set_buffer(3, Some(&self.params), params_off);
            let n_experts = v.num_experts as u32;
            let normalize = v.norm_topk_prob as u32;
            let has_shared = v.has_shared_expert() as u32;
            for (i, x) in [(4, &n_experts), (5, &k32), (6, &normalize), (7, &has_shared)] {
                enc.set_bytes(i, 4, (x as *const u32).cast());
            }
            enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(64, 1, 1));
            enc.end_encoding();
        }

        // Expert FFN, blobs through the table.
        let lay = moe.layout();
        let input = buffer_pool.handle(buffers.normed);
        let gate_flat = buffer_pool.handle(moe.gate_flat_id());
        let up_flat = buffer_pool.handle(moe.up_flat_id());
        let act_flat = buffer_pool.handle(moe.act_flat_id());
        let out_flat = buffer_pool.handle(moe.out_flat_id());
        let inter = v.moe_intermediate as u32;
        let resident: Vec<&ResourceRef> = self.resident.iter().map(|b| b.as_ref() as &ResourceRef).collect();
        let ind = |enc: &ComputeCommandEncoderRef| {
            enc.set_compute_pipeline_state(&self.experts);
            enc.set_buffer(0, Some(&self.table), table_off);
            enc.set_buffer(1, Some(&self.ids), ids_off);
            enc.use_resources(&resident, MTLResourceUsage::Read);
        };
        {
            let enc = cmdbuf.new_compute_command_encoder();
            ind(enc);
            for (out, w, s, b) in [
                (gate_flat, lay.gate_w_off(), lay.gate_s_off(), lay.gate_b_off()),
                (up_flat, lay.up_w_off(), lay.up_s_off(), lay.up_b_off()),
            ] {
                encode_experts_ind(enc, input, out, inter, v.hidden_dim as u32, [w, s, b], k32, 0);
            }
            enc.end_encoding();
        }
        {
            let enc = cmdbuf.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.swiglu);
            enc.set_buffer(0, Some(gate_flat), 0);
            enc.set_buffer(1, Some(up_flat), 0);
            enc.set_buffer(2, Some(act_flat), 0);
            let dim = k32 * inter;
            enc.set_bytes(3, 4, (&dim as *const u32).cast());
            enc.dispatch_thread_groups(MTLSize::new(dim.div_ceil(256) as NSUInteger, 1, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
        }
        {
            let enc = cmdbuf.new_compute_command_encoder();
            ind(enc);
            let down = [lay.down_w_off(), lay.down_s_off(), lay.down_b_off()];
            encode_experts_ind(enc, act_flat, out_flat, v.hidden_dim as u32, inter, down, k32, inter);
            enc.end_encoding();
        }

        // Combine, then the next layer's input norm.
        let combine_out: &BufferRef = if chain_next_norm_off.is_some() {
            buffer_pool.handle(buffers.input)
        } else {
            buffer_pool.handle(moe.moe_hidden_id())
        };
        {
            let enc = cmdbuf.new_compute_command_encoder();
            encode_combine_flat_at(
                enc,
                &self.combine,
                buffer_pool.handle(buffers.h_mid),
                buffer_pool.handle(buffers.shared_out),
                combine_out,
                out_flat,
                (&self.params, params_off),
                v.hidden_dim as u32,
                k32,
            );
            enc.end_encoding();
        }
        if let Some(off) = chain_next_norm_off {
            encode_rms_norm_bf16_into(
                cmdbuf,
                &self.norm,
                buffer_pool.handle(buffers.input),
                wf_buf.buffer(),
                off,
                buffer_pool.handle(buffers.sum_sq),
                buffer_pool.handle(buffers.normed),
                v.hidden_dim as u32,
                crate::riir::variants::RMS_NORM_EPS,
            );
        }
        self.chained.push(layer);
        Ok(())
    }

    /// After the token's last command buffer completed: record the
    /// chained layers' routing as the per-token path does.
    pub fn after_token(&mut self, experts: &ExpertFiles, prefetch: &mut crate::riir::io::prefetch::PrefetchState, k: usize) {
        self.last_chained = self.chained.len();
        if self.chained.is_empty() {
            return;
        }
        let v = VARIANT;
        // SAFETY: shared-storage buffers; the GPU work that wrote them
        // has completed (caller contract).
        let (ids, params) = unsafe {
            (
                std::slice::from_raw_parts(self.ids.contents() as *const i32, v.num_layers * IDS_STRIDE),
                std::slice::from_raw_parts(self.params.contents() as *const f32, v.num_layers * PARAMS_STRIDE),
            )
        };
        for &l in &self.chained {
            let picks = &ids[l * IDS_STRIDE..l * IDS_STRIDE + k];
            let weights = &params[l * PARAMS_STRIDE..l * PARAMS_STRIDE + k];
            for &e in picks {
                experts.record_pick(l, e as usize, 1);
            }
            experts.counters().record_decode_layer(l, k as u64, 0);
            if let Some(hot) = experts.hot_tier() {
                hot.record_hits(k as u64);
            }
            let mut order: [usize; MAX_K] = std::array::from_fn(|i| i);
            order[..k].sort_by(|&a, &b| weights[b].total_cmp(&weights[a]));
            let mut actuals = [0i32; MAX_K];
            for (dst, &i) in actuals[..k].iter_mut().zip(&order[..k]) {
                *dst = picks[i];
            }
            prefetch.record_actual(l, actuals);
        }
        self.chained.clear();
    }

    /// How many layers the last token chained.
    pub fn last_chained(&self) -> usize {
        self.last_chained
    }

    /// The routed experts of `layer` from the last token (tests).
    pub fn routed(&self, layer: usize, k: usize) -> (Vec<i32>, Vec<f32>) {
        // SAFETY: as in `after_token`.
        unsafe {
            let ids = std::slice::from_raw_parts((self.ids.contents() as *const i32).add(layer * IDS_STRIDE), k);
            let p = std::slice::from_raw_parts((self.params.contents() as *const f32).add(layer * PARAMS_STRIDE), 18);
            (ids.to_vec(), p.to_vec())
        }
    }
}

/// One projection of every routed expert through the table bound at
/// buffers 0–1 (one dispatch: the table has no 8-blob limit). Same
/// arguments 8..19 as `encode_matvec_experts`.
#[allow(clippy::too_many_arguments)]
fn encode_experts_ind(
    enc: &ComputeCommandEncoderRef,
    input: &BufferRef,
    output: &BufferRef,
    out_dim: u32,
    in_dim: u32,
    [w, s, b]: [usize; 3],
    k: u32,
    input_stride: u32,
) {
    let group_size = GROUP_SIZE as u32;
    let num_row_tiles = out_dim.div_ceil(8);
    let base = 0u32;
    let (w, s, b) = (w as u32, s as u32, b as u32);
    enc.set_buffer(8, Some(input), 0);
    enc.set_buffer(9, Some(output), 0);
    for (i, x) in [
        (10, &out_dim),
        (11, &in_dim),
        (12, &group_size),
        (13, &w),
        (14, &s),
        (15, &b),
        (16, &num_row_tiles),
        (17, &k),
        (18, &input_stride),
        (19, &base),
    ] {
        enc.set_bytes(i, 4, (x as *const u32).cast());
    }
    enc.dispatch_thread_groups(
        MTLSize::new((num_row_tiles * k) as NSUInteger, 1, 1),
        MTLSize::new(256, 1, 1),
    );
}

/// Encode [`moe_route_chain`] alone on `logits` (`[num_experts]`) and
/// `shared_gate` (`[1]`), writing `ids` (`[k]` i32) and `params`
/// (`[18]` f32). For the router test.
///
/// [`moe_route_chain`]: ../../../shaders/shaders.metal
pub fn encode_route_chain(
    metal: &mut MetalContext,
    cmdbuf: &CommandBufferRef,
    logits: &Buffer,
    shared_gate: &Buffer,
    ids: &Buffer,
    params: &Buffer,
    k: u32,
    normalize: bool,
) -> Result<(), crate::riir::backend::gpu::metal::MetalError> {
    let pipe = metal.pipeline("moe_route_chain")?.clone();
    let enc = cmdbuf.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pipe);
    enc.set_buffer(0, Some(logits), 0);
    enc.set_buffer(1, Some(shared_gate), 0);
    enc.set_buffer(2, Some(ids), 0);
    enc.set_buffer(3, Some(params), 0);
    let n_experts = (logits.length() / 4) as u32;
    let (normalize, has_shared) = (normalize as u32, 1u32);
    for (i, x) in [(4, &n_experts), (5, &k), (6, &normalize), (7, &has_shared)] {
        enc.set_bytes(i, 4, (x as *const u32).cast());
    }
    enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(64, 1, 1));
    enc.end_encoding();
    Ok(())
}
