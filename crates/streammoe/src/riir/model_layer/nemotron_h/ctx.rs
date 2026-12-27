//! [`RsCtx`] glue for Nemotron-H (`model-nemotron-h-30b-a3b`).
//!
//! The family's forward is [`NhEngine`]; `RsCtx` keeps its expert
//! files, weight file, hot tier, IO pool, checkpoint store and memory
//! cap, and routes every eval and state op here (small `cfg` hunks in
//! `riir/mod.rs`). The qwen3_5_moe layer caches, linear buffers and
//! per-layer `LayerStates` stay empty for this family.
//!
//! Rejected at open or at the call: a partial `layer_range` /
//! `eval_stage`, `max_requests > 1`,
//! `max_decode_tokens > 1`, `memory_seq_rm` to a middle position
//! (`false`: the Mamba state cannot be truncated — use checkpoints),
//! M-RoPE positions. Decode prefetch is the cross-layer guess only
//! ([`super::prefetch`]); the previous-token guess is not used.

use std::path::PathBuf;

use super::engine::{self, NhEngine, NhEngineError};
use crate::riir::budget::{Account, BudgetPlan};
use crate::riir::config::OpenConfig;
use crate::riir::snapshot::state_snapshot::StateSnapshotError;
use crate::riir::{KvFormat, MetalBackend, RsCtx, RsError, StageInput, StageOutput};

/// The family engine and where its model lives.
pub(crate) struct NhSlot {
    pub root: PathBuf,
    pub engine: Option<NhEngine<MetalBackend>>,
    /// `(prefill chunk, staging slots, layer-major window)` the budget
    /// plan fitted to the cap (`None` uncapped: the environment's).
    pub io: Option<(usize, usize, usize)>,
    /// The attention K / V caches' format (`OpenConfig::kv_format`).
    pub kv_format: KvFormat,
}

impl NhSlot {
    pub fn new(root: &std::path::Path, io: Option<(usize, usize, usize)>, kv_format: KvFormat) -> Self {
        Self { root: root.to_path_buf(), engine: None, io, kv_format }
    }
}

fn unsupported(detail: &str) -> RsError {
    RsError::InvalidConfig { detail: format!("Nemotron-H: {detail}") }
}

/// Reject the [`OpenConfig`] settings this family's engine lacks.
pub(crate) fn check_config(config: &OpenConfig) -> Result<(), RsError> {
    if !crate::riir::range::is_full(&config.resolved_layer_range()) {
        return Err(unsupported("layer ranges are not supported yet"));
    }
    config.kv_format.validate(&crate::riir::variants::VARIANT).map_err(|e| unsupported(&e))?;
    if config.max_requests > 1 {
        return Err(unsupported("max_requests > 1 is not supported"));
    }
    if config.max_decode_tokens > 1 {
        return Err(unsupported("max_decode_tokens > 1 is not supported"));
    }
    Ok(())
}

/// The engine's buffers in the budget plan, on the existing accounts:
/// attention K / V in `fmt` → `Kv` (a compact format's shared f32
/// scratch → `KvScratch`); Mamba conv + scan state → `LinearState`;
/// the expert staging → `ExpertSlots`; the pass buffers and the
/// layer-major window ([`engine::window_bytes`]) → `PrefillScratch`.
/// No prefill staging of its own (the staging is shared), no
/// multi-decode buffers. A compact `fmt` leaves the bytes it saves to
/// the hot tier, which takes what the plan leaves. The window's two
/// `[W, H]` buffers are lent to the hot tier between prompts
/// ([`RsCtx::nh_step`]), so they cost the tier only while a long
/// prompt runs.
///
/// Returns the `(prefill chunk, staging slots, window)` the engine
/// must be built with: the environment's, the window halved (until
/// off), then the chunk halved (down to 32) and then the slots halved
/// (down to top-k) while the plan does not fit `cap`, so the hot tier
/// is what gives way last.
pub(crate) fn plan(
    plan: &mut BudgetPlan,
    n_ctx: usize,
    expert_size: u64,
    cap: u64,
    fmt: KvFormat,
) -> Result<(usize, usize, usize), RsError> {
    let es = expert_size as usize;
    let chunk0 = engine::prefill_chunk(n_ctx);
    let want = (chunk0, engine::staging_slots(), engine::prefill_window(n_ctx, chunk0));
    let (mut chunk, mut slots, mut window) = want;
    let k = super::config::nh_config().top_k;
    loop {
        let reads_compact = <crate::riir::MetalBackend as super::engine_exec::NhExec>::READS_COMPACT_KV;
        let mut p = engine::plan_bytes_fmt(n_ctx, chunk, slots, es, fmt, reads_compact);
        p.scratch += engine::window_bytes(window);
        plan.set(Account::Kv, p.kv);
        plan.set(Account::KvScratch, p.kv_scratch);
        plan.set(Account::LinearState, p.state);
        plan.set(Account::ExpertSlots, p.expert_slots);
        plan.set(Account::PrefillStaging, 0);
        plan.set(Account::PrefillScratch, p.scratch);
        plan.set(Account::MultiDecode, 0);
        if plan.check(cap).is_ok() {
            break;
        }
        if window > 0 {
            window = engine::fit_window(window / 2, n_ctx, chunk);
        } else if chunk > 32 {
            chunk /= 2;
        } else if slots > k {
            slots = (slots / 2).max(k);
        } else {
            break;
        }
    }
    if (chunk, slots, window) != want {
        eprintln!("[nemotron-h] prefill chunk {} / staging {} experts / window {} do not fit the cap; using {chunk} / {slots} / {window}",
                  want.0, want.1, want.2);
    }
    Ok((chunk, slots, window))
}

fn eval_err(e: NhEngineError) -> RsError {
    eprintln!("[nemotron-h] eval failed: {e}");
    RsError::EvalFailed
}

fn snap_err(e: NhEngineError) -> StateSnapshotError {
    match e {
        NhEngineError::Snapshot(s) => s,
        other => {
            eprintln!("[nemotron-h] state op failed: {other}");
            StateSnapshotError::BuffersNotReady
        }
    }
}

impl RsCtx<MetalBackend> {
    /// Build the backend and the engine (idempotent): every buffer is
    /// allocated and zeroed here, so under a cap this runs at open.
    pub(crate) fn ensure_nh(&mut self) -> Result<(), RsError> {
        if self.nh.engine.is_some() {
            return Ok(());
        }
        self.ensure_backend()?;
        let es = self.experts.expert_size();
        let Self { backend, wf, nh, n_ctx, prefetch, .. } = self;
        let b = backend.as_mut().expect("just built");
        let (chunk, slots, window) = nh.io.unwrap_or_else(|| {
            let chunk = engine::prefill_chunk(*n_ctx);
            (chunk, engine::staging_slots(), engine::prefill_window(*n_ctx, chunk))
        });
        let mut e = NhEngine::with_layout(b, wf, *n_ctx, es, chunk, slots, nh.kv_format, window).map_err(|e| {
            eprintln!("[nemotron-h] engine init failed: {e}");
            RsError::InitFailed
        })?;
        // Decode's cross-layer read ahead: `prefetch_guess: CrossLayer`
        // with `prefetch_experts`, or `STREAMMOE_NH_PREFETCH=<n>`.
        let want = super::prefetch::env_override().unwrap_or(match prefetch.guess() {
            crate::riir::PrefetchGuess::CrossLayer => prefetch.max_experts(),
            crate::riir::PrefetchGuess::PrevToken => 0,
        });
        let got = e.set_prefetch(want);
        if want > 0 {
            eprintln!("[nemotron-h] decode reads {got} guessed experts ahead per MoE layer (asked {want})");
        }
        nh.engine = Some(e);
        Ok(())
    }

    /// `step_internal` / the per-token path for this family: tokens
    /// only, positions continuing the sequence.
    pub(crate) fn nh_step(&mut self, input: StageInput<'_>, start_pos: i32, output: StageOutput<'_>) -> Result<(), RsError> {
        let StageInput::Tokens(tokens) = input else {
            return Err(RsError::StageMismatch { detail: "Nemotron-H takes token input only (no hidden-row stages)".into() });
        };
        let logits = match output {
            StageOutput::Logits(l) => Some(l),
            StageOutput::Discard => None,
            StageOutput::Hidden(_) => {
                return Err(RsError::StageMismatch { detail: "Nemotron-H has no hidden-row stage output".into() })
            }
        };
        self.ensure_nh()?;
        let Self { backend, wf, experts, io_pool, nh, .. } = self;
        let e = nh.engine.as_mut().expect("just built");
        let at = e.pos() as i32;
        if start_pos != at {
            return Err(RsError::StageMismatch {
                detail: format!("Nemotron-H continues at position {at}, got {start_pos}; memory_clear or restore_to first"),
            });
        }
        let b = backend.as_mut().expect("built with the engine");
        let hot = experts.hot_tier();
        if let (Some(hot), true) = (hot, e.uses_window(tokens.len())) {
            // The window buffers were lent to the tier: take them back.
            hot.reclaim();
        }
        e.eval(b, wf, experts, io_pool, tokens, logits).map_err(eval_err)?;
        // Idle until the next long prompt: lend the window buffers to the
        // hot tier (the pass ended waiting on the queue).
        if let Some(hot) = hot {
            if std::env::var("STREAMMOE_HOT_LEND").map_or(true, |v| v != "0") {
                let bufs = e.window_buffers();
                let n = hot.lend(|| {
                    use crate::riir::backend::{Backend, BufferPool};
                    let pool = b.pool();
                    bufs.iter().map(|&id| crate::riir::io::hot_tier::Loan { buffer: pool.handle(id).clone(), scrub: false }).collect()
                });
                static ONCE: std::sync::Once = std::sync::Once::new();
                if n > 0 {
                    ONCE.call_once(|| eprintln!("[nemotron-h] lending the prefill window to the hot tier: {n} slots"));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn nh_clear(&mut self) {
        let Self { backend, nh, .. } = self;
        if let (Some(e), Some(b)) = (nh.engine.as_mut(), backend.as_mut()) {
            if let Err(err) = e.reset(b) {
                eprintln!("[nemotron-h] reset failed: {err}");
            }
        }
    }

    /// Only a truncation to the start (`p0 <= 0`) or one past the end
    /// is possible.
    pub(crate) fn nh_seq_rm(&mut self, p0: i32, p1: i32) -> bool {
        let pos = self.nh.engine.as_ref().map_or(0, |e| e.pos()) as i32;
        let p1 = if p1 < 0 { i32::MAX } else { p1 };
        if p0 >= pos || p1 <= p0 {
            return true;
        }
        if p0 <= 0 && p1 >= pos {
            self.nh_clear();
            return true;
        }
        false
    }

    pub(crate) fn nh_pos_max(&self) -> i32 {
        self.nh.engine.as_ref().map_or(-1, |e| e.pos() as i32 - 1)
    }

    pub(crate) fn nh_state_size(&self) -> usize {
        self.nh.engine.as_ref().map_or(engine::state_size_fmt(0, self.nh.kv_format), |e| e.state_size())
    }

    pub(crate) fn nh_state_save(&mut self, buf: &mut [u8]) -> Result<usize, StateSnapshotError> {
        self.ensure_nh().map_err(|_| StateSnapshotError::BuffersNotReady)?;
        let Self { backend, nh, .. } = self;
        let e = nh.engine.as_ref().expect("just built");
        e.state_save(backend.as_ref().expect("built"), buf).map_err(snap_err)
    }

    pub(crate) fn nh_state_load(&mut self, buf: &[u8]) -> Result<(), StateSnapshotError> {
        self.ensure_nh().map_err(|_| StateSnapshotError::BuffersNotReady)?;
        let Self { backend, nh, .. } = self;
        let e = nh.engine.as_mut().expect("just built");
        e.state_load(backend.as_mut().expect("built"), buf).map_err(snap_err)
    }

    pub(crate) fn nh_state_write(&mut self, w: &mut dyn std::io::Write) -> std::io::Result<u64> {
        self.ensure_nh().map_err(|e| std::io::Error::other(e.to_string()))?;
        let Self { backend, nh, .. } = self;
        let e = nh.engine.as_ref().expect("just built");
        e.state_write(backend.as_mut().expect("built"), w)
    }

    pub(crate) fn nh_state_read(&mut self, r: &mut dyn std::io::Read) -> std::io::Result<()> {
        self.ensure_nh().map_err(|e| std::io::Error::other(e.to_string()))?;
        let Self { backend, nh, .. } = self;
        let e = nh.engine.as_mut().expect("just built");
        e.state_read(backend.as_mut().expect("built"), r)
    }

    /// `checkpoint_pos` / `restore_to` keep the engine's prefix
    /// checkpoints ([`NhEngine::checkpoint_save`]: the Mamba state and
    /// the position, the K / V rows left in the caches), one fixed size
    /// at any position.
    pub(crate) fn nh_checkpoint_save(&mut self, buf: &mut [u8]) -> Result<usize, StateSnapshotError> {
        self.ensure_nh().map_err(|_| StateSnapshotError::BuffersNotReady)?;
        let Self { backend, nh, .. } = self;
        let e = nh.engine.as_ref().expect("just built");
        e.checkpoint_save(backend.as_ref().expect("built"), buf).map_err(snap_err)
    }

    /// `Ok(false)`: the checkpoint's K / V rows were overwritten since
    /// (a reset or a restore below it, then new tokens); nothing changed.
    pub(crate) fn nh_checkpoint_load(&mut self, buf: &[u8]) -> Result<bool, StateSnapshotError> {
        self.ensure_nh().map_err(|_| StateSnapshotError::BuffersNotReady)?;
        let Self { backend, nh, .. } = self;
        let e = nh.engine.as_mut().expect("just built");
        e.checkpoint_load(backend.as_mut().expect("built"), buf).map_err(snap_err)
    }
}
