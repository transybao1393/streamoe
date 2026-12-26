//! Nemotron-H through the public context: `Ctx::open_with` under a
//! memory cap, `eval_prompt` / `eval_token`, state save / load, against
//! the MLX goldens of the tiny random-weight model.
//!
//! Needs `--features model-nemotron-h-tiny` and `STREAMMOE_NH_TINY` =
//! the `tiny/` directory written by
//! `tools/model_layer/nemotron_h/make_tiny.py`, with `streammoe/`
//! converted by `convert.py`. Skips when unset.
//!
//! ```text
//! STREAMMOE_NH_TINY=…/tiny cargo test -p streammoe \
//!     --features model-nemotron-h-tiny --test nemotron_h_engine
//! ```
//!
//! The engine-level tests (CPU backend vs Metal, chunked prefill vs
//! token by token, the snapshot on its own) are in
//! `src/riir/model_layer/nemotron_h/engine_tests.rs`.

#![cfg(all(target_os = "macos", feature = "model-nemotron-h-tiny"))]

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use streammoe::{Ctx, OpenConfig};

/// `max |Δ| ≤ TOL · max |golden|` per logits row (MLX runs the same
/// 4-bit weights in f32, its prefill through the chunked SSD form).
/// Measured ≤ 3.2e-6 token by token and after the batched prefill.
const TOL: f32 = 1e-4;
const GIB: u64 = 1 << 30;

/// The tests run one at a time: the footprint test reads the process's
/// lifetime peak, which the others' contexts would raise.
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static M: std::sync::Mutex<()> = std::sync::Mutex::new(());
    M.lock().unwrap_or_else(|e| e.into_inner())
}

fn tiny_dir() -> Option<PathBuf> {
    let d = PathBuf::from(std::env::var_os("STREAMMOE_NH_TINY")?);
    d.join("goldens.safetensors").is_file().then_some(d)
}

struct Golden {
    ids: Vec<i32>,
    rows: Vec<Vec<f32>>,
    decode: Vec<i32>,
}

fn goldens(dir: &Path) -> Vec<Golden> {
    let bytes = std::fs::read(dir.join("goldens.safetensors")).unwrap();
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let data = &bytes[8 + n..];
    let mut t: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
    for (k, v) in header.as_object().unwrap() {
        let Some(dtype) = v.get("dtype").and_then(|d| d.as_str()) else { continue };
        let shape: Vec<usize> = v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let o = v["data_offsets"].as_array().unwrap();
        let s = &data[o[0].as_u64().unwrap() as usize..o[1].as_u64().unwrap() as usize];
        let vals: Vec<f32> = match dtype {
            "F32" => s.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "I64" => s.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
            _ => continue,
        };
        t.insert(k.clone(), (shape, vals));
    }
    let mut out = Vec::new();
    for i in 0.. {
        let k = |f: &str| format!("q4.p{i}.{f}");
        let Some((_, ids)) = t.get(&k("input_ids")) else { break };
        let (ps, pl) = &t[&k("prefill_logits")];
        let (_, dl) = &t[&k("decode_logits")];
        let v = ps[1];
        out.push(Golden {
            ids: ids.iter().map(|&x| x as i32).collect(),
            rows: pl.chunks(v).chain(dl.chunks(v)).map(|r| r.to_vec()).collect(),
            decode: t[&k("decode_tokens")].1.iter().map(|&x| x as i32).collect(),
        });
    }
    assert!(!out.is_empty());
    out
}

fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    let scale = b.iter().fold(0.0f32, |m, &x| m.max(x.abs())).max(1e-6);
    a.iter().zip(b).fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs())) / scale
}

fn open_cfg(model: &Path, cfg: &OpenConfig) -> Result<Ctx, streammoe::Error> {
    let a = model.join("artifacts");
    Ctx::open_with(
        &a.join("model_weights.bin"),
        &a.join("model_weights.json"),
        &a.join("vocab.bin"),
        &model.join("root"),
        false,
        cfg,
    )
}

fn open(model: &Path, n_ctx: usize, cap: Option<u64>) -> Ctx {
    open_cfg(model, &OpenConfig { n_ctx, mem_cap: cap, ..OpenConfig::default() }).expect("open the tiny model")
}

/// Every golden prompt (7, 40 and 300 tokens), under a 2 GiB cap:
/// `eval_token` row by row over the prompt and the golden decode
/// tokens, then `eval_prompt` over the whole prompt (one pass: the
/// chunk is clamped to `n_ctx`; the engine tests and
/// `long_prefill_checkpoint_stays_in_plan` cover several) for its last
/// row, and decode continuing from it.
#[test]
fn ctx_matches_goldens_under_cap() {
    let _serial = serial();
    let Some(dir) = tiny_dir() else {
        eprintln!("[nemotron_h_engine] STREAMMOE_NH_TINY unset: skipped");
        return;
    };
    let gs = goldens(&dir);
    let mut ctx = open(&dir.join("streammoe"), 320, Some(2 * GIB));
    let v = ctx.n_vocab();
    assert_eq!(v, gs[0].rows[0].len());
    let mut logits = vec![0.0f32; v];
    for (pi, g) in gs.iter().enumerate() {
        let mut worst = 0.0f32;
        let mut worst_row = 0;
        ctx.memory_clear();
        for (r, &tok) in g.ids.iter().chain(&g.decode).enumerate() {
            ctx.eval_token(tok, r, 0, &mut logits).unwrap();
            let e = rel_err(&logits, &g.rows[r]);
            if e > worst {
                worst = e;
                worst_row = r;
            }
        }
        eprintln!("[nemotron_h_engine] prompt {pi} ({} tokens): eval_token worst rel err {worst:.3e} at row {worst_row}",
                  g.ids.len());
        assert!(worst <= TOL, "prompt {pi} eval_token row {worst_row}: rel err {worst}");
        // This family reports the last position (as Qwen3.8-Flash-Next).
        assert_eq!(ctx.memory_seq_pos_max(0), (g.ids.len() + g.decode.len()) as i32 - 1);
        ctx.memory_clear();
        assert_eq!(ctx.memory_seq_pos_max(0), -1);
        ctx.eval_prompt(&g.ids, 0, 0, &mut logits).unwrap();
        let e = rel_err(&logits, &g.rows[g.ids.len() - 1]);
        eprintln!("[nemotron_h_engine] prompt {pi}: eval_prompt last row rel err {e:.3e}");
        assert!(e <= TOL, "prompt {pi} eval_prompt: rel err {e}");
        let mut worst = 0.0f32;
        for (k, &tok) in g.decode.iter().enumerate() {
            ctx.eval_token(tok, g.ids.len() + k, 0, &mut logits).unwrap();
            let e = rel_err(&logits, &g.rows[g.ids.len() + k]);
            worst = worst.max(e);
            assert!(e <= TOL, "prompt {pi} decode {k} after eval_prompt: rel err {e}");
        }
        eprintln!("[nemotron_h_engine] prompt {pi}: decode after eval_prompt worst rel err {worst:.3e}");
    }
    let fp = ctx.footprint().expect("footprint");
    assert!(fp.current <= 2 * GIB, "footprint over the cap");
}

/// Prompt cut mid-way, state saved (Mamba conv + scan state and the
/// attention K / V), continuation reproduced bit for bit after
/// `memory_clear` + `state_load`, against the goldens.
#[test]
fn state_save_load_continues_on_goldens() {
    let _serial = serial();
    let Some(dir) = tiny_dir() else {
        eprintln!("[nemotron_h_engine] STREAMMOE_NH_TINY unset: skipped");
        return;
    };
    let gs = goldens(&dir);
    let g = &gs[1];
    let mut ctx = open(&dir.join("streammoe"), 64, Some(2 * GIB));
    let v = ctx.n_vocab();
    let mut logits = vec![0.0f32; v];
    let cut = 20;
    ctx.eval_prompt(&g.ids[..cut], 0, 0, &mut logits).unwrap();
    assert!(rel_err(&logits, &g.rows[cut - 1]) <= TOL);
    let mut snap = vec![0u8; ctx.state_size()];
    ctx.state_save(&mut snap).unwrap();
    let tail: Vec<i32> = g.ids[cut..].iter().chain(&g.decode).copied().collect();
    let run = |ctx: &mut Ctx| -> Vec<Vec<f32>> {
        tail.iter()
            .enumerate()
            .map(|(i, &t)| {
                let mut l = vec![0.0f32; v];
                ctx.eval_token(t, cut + i, 0, &mut l).unwrap();
                l
            })
            .collect()
    };
    let first = run(&mut ctx);
    for (i, row) in first.iter().enumerate() {
        assert!(rel_err(row, &g.rows[cut + i]) <= TOL, "row {}", cut + i);
    }
    ctx.memory_clear();
    ctx.state_load(&snap).unwrap();
    assert_eq!(ctx.memory_seq_pos_max(0), cut as i32 - 1);
    assert_eq!(run(&mut ctx), first, "state_load");
}

/// The prompt cache's path: `state_write` streams the same bytes as
/// `state_save`; `state_read` into a second context (a server after a
/// restart) continues bit for bit, drops the checkpoints, and a short
/// or foreign file is refused (the sequence left empty, not wrong).
#[test]
fn state_write_read_streams_the_snapshot() {
    let _serial = serial();
    let Some(dir) = tiny_dir() else {
        eprintln!("[nemotron_h_engine] STREAMMOE_NH_TINY unset: skipped");
        return;
    };
    let gs = goldens(&dir);
    let g = &gs[1];
    let model = dir.join("streammoe");
    let cfg = OpenConfig { n_ctx: 64, mem_cap: Some(2 * GIB), max_checkpoints: 1, ..OpenConfig::default() };
    let mut ctx = open_cfg(&model, &cfg).expect("open");
    let v = ctx.n_vocab();
    let mut logits = vec![0.0f32; v];
    let cut = 20;
    ctx.eval_prompt(&g.ids[..cut], 0, 0, &mut logits).unwrap();
    let mut snap = vec![0u8; ctx.state_size()];
    let n = ctx.state_save(&mut snap).unwrap();
    let mut file = Vec::new();
    assert_eq!(ctx.state_write(&mut file).unwrap(), n as u64);
    assert_eq!(file, snap[..n], "state_write bytes");
    let tail: Vec<i32> = g.ids[cut..].iter().chain(&g.decode).copied().collect();
    let run = |ctx: &mut Ctx| -> Vec<Vec<f32>> {
        tail.iter()
            .enumerate()
            .map(|(i, &t)| {
                let mut l = vec![0.0f32; v];
                ctx.eval_token(t, cut + i, 0, &mut l).unwrap();
                l
            })
            .collect()
    };
    let first = run(&mut ctx);
    for (i, row) in first.iter().enumerate() {
        assert!(rel_err(row, &g.rows[cut + i]) <= TOL, "row {}", cut + i);
    }
    drop(ctx);

    let mut ctx = open_cfg(&model, &cfg).expect("reopen");
    ctx.eval_prompt(&g.ids[..5], 0, 0, &mut logits).unwrap();
    ctx.checkpoint_pos(5).unwrap();
    // Short file: refused past the header, the sequence left empty.
    assert!(ctx.state_read(&mut &file[..file.len() - 7], file.len() - 7).is_err());
    assert_eq!(ctx.memory_seq_pos_max(0), -1);
    assert_eq!(ctx.checkpoint_count(), 0);
    // Foreign bytes: refused at the header.
    assert!(ctx.state_read(&mut &[7u8; 64][..], 64).is_err());
    ctx.state_read(&mut &file[..], file.len()).unwrap();
    assert_eq!(ctx.memory_seq_pos_max(0), cut as i32 - 1);
    assert_eq!(run(&mut ctx), first, "state_read");
}

/// The Mamba state cannot be cut at a middle position: `memory_seq_rm`
/// refuses it (`false`) and leaves the sequence alone, while removing
/// everything, or nothing past the end, succeeds. A position that does
/// not continue the sequence is an error, not a silent wrong answer.
#[test]
fn seq_rm_only_whole_sequence() {
    let _serial = serial();
    let Some(dir) = tiny_dir() else {
        eprintln!("[nemotron_h_engine] STREAMMOE_NH_TINY unset: skipped");
        return;
    };
    let gs = goldens(&dir);
    let g = &gs[0];
    let mut ctx = open(&dir.join("streammoe"), 64, Some(2 * GIB));
    let mut logits = vec![0.0f32; ctx.n_vocab()];
    ctx.eval_prompt(&g.ids, 0, 0, &mut logits).unwrap();
    let n = g.ids.len() as i32;
    assert!(!ctx.memory_seq_rm(0, 3, -1), "a middle cut must be refused");
    assert_eq!(ctx.memory_seq_pos_max(0), n - 1);
    assert!(ctx.memory_seq_rm(0, n, -1), "nothing past the end");
    assert_eq!(ctx.memory_seq_pos_max(0), n - 1);
    assert!(ctx.eval_token(g.decode[0], 3, 0, &mut logits).is_err(), "position 3 does not continue at {n}");
    assert!(ctx.memory_seq_rm(0, 0, -1));
    assert_eq!(ctx.memory_seq_pos_max(0), -1);
    ctx.eval_prompt(&g.ids, 0, 0, &mut logits).unwrap();
    assert!(rel_err(&logits, &g.rows[g.ids.len() - 1]) <= TOL);
}

/// A hot tier only changes where an expert's bytes come from (a hot
/// expert is bound in place, not copied): with and without one the
/// logits are identical over the 40-token prompt and its decode tokens.
#[test]
fn hot_tier_does_not_change_logits() {
    let _serial = serial();
    let Some(dir) = tiny_dir() else {
        eprintln!("[nemotron_h_engine] STREAMMOE_NH_TINY unset: skipped");
        return;
    };
    let gs = goldens(&dir);
    let g = &gs[1];
    let model = dir.join("streammoe");
    let mut base: Option<Vec<Vec<f32>>> = None;
    for hot in [0u64, 4 << 20] {
        let cfg = OpenConfig { n_ctx: 64, mem_cap: Some(2 * GIB), hot_tier_bytes: Some(hot), ..OpenConfig::default() };
        let mut ctx = open_cfg(&model, &cfg).expect("open");
        let v = ctx.n_vocab();
        let mut rows = Vec::new();
        let mut l = vec![0.0f32; v];
        ctx.eval_prompt(&g.ids, 0, 0, &mut l).unwrap();
        rows.push(l.clone());
        for (k, &t) in g.decode.iter().enumerate() {
            ctx.eval_token(t, g.ids.len() + k, 0, &mut l).unwrap();
            rows.push(l.clone());
        }
        if hot > 0 {
            // The decode tokens hit (bound in place on Metal).
            let hits = ctx.expert_io_stats().hot.map_or(0, |h| h.hits);
            eprintln!("[nemotron_h_engine] hot tier {hot} B: {hits} hits");
            assert!(hits > 0, "the hot tier was never hit");
        }
        match &base {
            None => base = Some(rows),
            Some(b) => assert_eq!(&rows, b, "hot tier {hot} B changed the logits"),
        }
    }
}

/// Decode's cross-layer read ahead only changes when an expert's bytes
/// are read: with it on (all guesses or 2, with and without a hot tier)
/// the logits are identical to prefetch off, and some routed experts
/// come from the read-ahead slots.
#[test]
fn prefetch_does_not_change_logits() {
    let _serial = serial();
    let Some(dir) = tiny_dir() else {
        eprintln!("[nemotron_h_engine] STREAMMOE_NH_TINY unset: skipped");
        return;
    };
    let gs = goldens(&dir);
    let g = &gs[1];
    let model = dir.join("streammoe");
    let mut base: Option<Vec<Vec<f32>>> = None;
    for (hot, pf) in [(0u64, 0usize), (0, 6), (4 << 20, 6), (1 << 20, 2), (0, 1)] {
        let cfg = OpenConfig {
            n_ctx: 64,
            mem_cap: Some(2 * GIB),
            hot_tier_bytes: Some(hot),
            prefetch_guess: streammoe::PrefetchGuess::CrossLayer,
            prefetch_experts: Some(pf),
            ..OpenConfig::default()
        };
        let mut ctx = open_cfg(&model, &cfg).expect("open");
        let v = ctx.n_vocab();
        let mut rows = Vec::new();
        let mut l = vec![0.0f32; v];
        ctx.eval_prompt(&g.ids, 0, 0, &mut l).unwrap();
        rows.push(l.clone());
        for (k, &t) in g.decode.iter().enumerate() {
            ctx.eval_token(t, g.ids.len() + k, 0, &mut l).unwrap();
            rows.push(l.clone());
        }
        let st = ctx.expert_io_stats();
        eprintln!(
            "[nemotron_h_engine] hot {hot} B, prefetch {pf}: {} read ahead, {} used, guess {:?}",
            st.prefetch.reads, st.prefetch_hits, st.guess_cross.accuracy()
        );
        assert!(st.prefetch_hits <= st.prefetch.reads);
        if pf == 0 {
            assert_eq!(st.prefetch.reads, 0);
        } else if hot < 4 << 20 {
            // (A 4 MiB tier holds every tiny expert: nothing to read.)
            assert!(st.prefetch_hits > 0, "no routed expert came from the read ahead");
        }
        match &base {
            None => base = Some(rows),
            Some(b) => assert_eq!(&rows, b, "hot {hot} B, prefetch {pf} changed the logits"),
        }
    }
}

/// The settings this engine lacks are refused at open with a message,
/// not run wrong.
#[test]
fn unsupported_config_is_refused() {
    let _serial = serial();
    let Some(dir) = tiny_dir() else {
        eprintln!("[nemotron_h_engine] STREAMMOE_NH_TINY unset: skipped");
        return;
    };
    let model = dir.join("streammoe");
    for cfg in [
        OpenConfig { n_ctx: 64, max_requests: 2, ..OpenConfig::default() },
        OpenConfig { n_ctx: 64, max_decode_tokens: 4, ..OpenConfig::default() },
    ] {
        assert!(open_cfg(&model, &cfg).is_err(), "should refuse {cfg:?}");
    }
}

/// `kv_format` through the context, under a cap: F16 / Turbo4 / Turbo3
/// open, plan their K / V (+ the shared f32 scratch) instead of the
/// f32 caches, follow the goldens prompt by prompt (F16 within 5e-4,
/// Turbo4 / Turbo3 within 0.6 / 0.8 — lossy by design, and more so on
/// random weights; the engine test
/// `kv_formats_match_f32_within_bounds` has the details), and
/// `state_save` / `state_load` continues bit-identically.
#[test]
fn kv_formats_open_and_follow_goldens() {
    use streammoe::KvFormat;
    let _serial = serial();
    let Some(dir) = tiny_dir() else {
        eprintln!("[nemotron_h_engine] STREAMMOE_NH_TINY unset: skipped");
        return;
    };
    let gs = goldens(&dir);
    let model = dir.join("streammoe");
    for (fmt, tol) in [(KvFormat::F16, 5e-4f32), (KvFormat::Turbo4, 0.6), (KvFormat::Turbo3, 0.8)] {
        let cfg = OpenConfig { n_ctx: 320, mem_cap: Some(2 * GIB), kv_format: fmt, ..OpenConfig::default() };
        let mut ctx = open_cfg(&model, &cfg).expect("open");
        let v = ctx.n_vocab();
        let mut worst = 0.0f32;
        for g in &gs {
            ctx.memory_clear();
            let mut l = vec![0.0f32; v];
            ctx.eval_prompt(&g.ids, 0, 0, &mut l).unwrap();
            worst = worst.max(rel_err(&l, &g.rows[g.ids.len() - 1]));
            for (k, &tok) in g.decode.iter().enumerate() {
                ctx.eval_token(tok, g.ids.len() + k, 0, &mut l).unwrap();
                worst = worst.max(rel_err(&l, &g.rows[g.ids.len() + k]));
            }
        }
        eprintln!("[nemotron_h_engine] kv {fmt:?}: eval_prompt + decode vs goldens rel {worst:.3e}");
        assert!(worst <= tol, "{fmt:?}: {worst}");
        let g = &gs[1];
        ctx.memory_clear();
        let mut l = vec![0.0f32; v];
        ctx.eval_prompt(&g.ids[..20], 0, 0, &mut l).unwrap();
        let mut snap = vec![0u8; ctx.state_size()];
        ctx.state_save(&mut snap).unwrap();
        let mut a = vec![0.0f32; v];
        ctx.eval_token(g.ids[20], 20, 0, &mut a).unwrap();
        ctx.memory_clear();
        ctx.state_load(&snap).unwrap();
        ctx.eval_token(g.ids[20], 20, 0, &mut l).unwrap();
        assert_eq!(l, a, "{fmt:?} state_load");
    }
}

/// `checkpoint_pos` / `restore_to` (the server's prefix reuse) bring
/// back the Mamba state with the K / V rows: the continuation after a
/// restore is bit-identical, with the checkpoint inside the cap.
#[test]
fn checkpoint_restore_round_trip() {
    let _serial = serial();
    let Some(dir) = tiny_dir() else {
        eprintln!("[nemotron_h_engine] STREAMMOE_NH_TINY unset: skipped");
        return;
    };
    let gs = goldens(&dir);
    let g = &gs[1];
    let cfg = OpenConfig { n_ctx: 64, mem_cap: Some(2 * GIB), max_checkpoints: 1, ..OpenConfig::default() };
    let mut ctx = open_cfg(&dir.join("streammoe"), &cfg).expect("open");
    let v = ctx.n_vocab();
    let mut logits = vec![0.0f32; v];
    let cut = 30;
    ctx.eval_prompt(&g.ids[..cut], 0, 0, &mut logits).unwrap();
    ctx.checkpoint_pos(cut as i32).unwrap();
    let tail: Vec<i32> = g.ids[cut..].iter().chain(&g.decode).copied().collect();
    let run = |ctx: &mut Ctx| -> Vec<Vec<f32>> {
        tail.iter()
            .enumerate()
            .map(|(i, &t)| {
                let mut l = vec![0.0f32; v];
                ctx.eval_token(t, cut + i, 0, &mut l).unwrap();
                l
            })
            .collect()
    };
    let first = run(&mut ctx);
    for (i, row) in first.iter().enumerate() {
        assert!(rel_err(row, &g.rows[cut + i]) <= TOL, "row {}", cut + i);
    }
    ctx.restore_to(cut as i32).unwrap();
    assert_eq!(ctx.memory_seq_pos_max(0), cut as i32 - 1);
    assert_eq!(run(&mut ctx), first, "restore_to");
}

/// A long prefill, a checkpoint at its end, a restore and a state
/// save stay inside what the plan committed at open: the checkpoint
/// buffers are preallocated, so none of these may allocate a copy of
/// the sequence state (the K / V rows grow with the position — at
/// 32K tokens on the 30B-A3B a copy is 0.4 GiB, which a 5 GiB cap's
/// first decode once reported as over the budget). The peak footprint
/// after open may grow by at most `SLACK` while the state is ~120 MiB.
#[test]
fn long_prefill_checkpoint_stays_in_plan() {
    let _serial = serial();
    let Some(dir) = tiny_dir() else {
        eprintln!("[nemotron_h_engine] STREAMMOE_NH_TINY unset: skipped");
        return;
    };
    const SLACK: u64 = 48 << 20;
    let n_ctx = 32_768;
    let n = 30_000;
    let cfg = OpenConfig { n_ctx, mem_cap: Some(2 * GIB), max_checkpoints: 2, ..OpenConfig::default() };
    let mut ctx = open_cfg(&dir.join("streammoe"), &cfg).expect("open");
    let v = ctx.n_vocab();
    let mut logits = vec![0.0f32; v];
    let ids: Vec<i32> = (0..n).map(|i| ((i * 7919 + 13) % (v - 2)) as i32).collect();
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
    // The first pass's one-time cost (pipelines, driver state: ~70 MiB
    // here, flat in the prompt length) is the runtime overhead's.
    ctx.eval_prompt(&ids[..300], 0, 0, &mut logits).unwrap();
    ctx.memory_clear();
    let fp0 = ctx.footprint().expect("footprint");
    let mark = |what: &str, ctx: &Ctx| {
        let fp = ctx.footprint().unwrap();
        eprintln!("[nemotron_h_engine] {what:<16} current {:8.1} MiB  peak {:8.1} MiB  (+{:.1} MiB over the open peak)",
                  mib(fp.current), mib(fp.peak), mib(fp.peak.saturating_sub(fp0.peak)));
        fp
    };
    mark("open", &ctx);
    let half = n / 2;
    ctx.eval_prompt(&ids[..half], 0, 0, &mut logits).unwrap();
    mark("prefill half", &ctx);
    ctx.checkpoint_pos(half as i32).unwrap();
    mark("checkpoint half", &ctx);
    ctx.eval_prompt(&ids[half..], half, 0, &mut logits).unwrap();
    mark("prefill all", &ctx);
    eprintln!("[nemotron_h_engine] state at {n}: {:.1} MiB", mib(ctx.state_size() as u64));
    ctx.checkpoint_pos(n as i32).unwrap();
    mark("checkpoint end", &ctx);
    let mut want = vec![0.0f32; v];
    ctx.eval_token(ids[0], n, 0, &mut want).unwrap();
    mark("decode", &ctx);
    ctx.restore_to(half as i32).unwrap();
    mark("restore half", &ctx);
    ctx.eval_prompt(&ids[half..], half, 0, &mut logits).unwrap();
    ctx.eval_token(ids[0], n, 0, &mut logits).unwrap();
    assert_eq!(logits, want, "restored at {half}, the same tokens again");
    let want_end = want.clone();
    let fp = mark("prefill again", &ctx);
    assert!(fp.peak <= fp0.peak + SLACK,
            "peak {:.1} MiB is {:.1} MiB over the open peak", mib(fp.peak), mib(fp.peak - fp0.peak));
    // `state_save` / `state_load` write and read the caller's buffer in
    // place: the peak may rise by that buffer only.
    let mut snap = vec![0u8; ctx.state_size()];
    ctx.state_save(&mut snap).unwrap();
    ctx.eval_token(ids[1], n + 1, 0, &mut want).unwrap();
    // (`memory_clear` would drop the checkpoints; this reset keeps them.)
    assert!(ctx.memory_seq_rm(0, 0, -1));
    ctx.state_load(&snap).unwrap();
    let fp = mark("state save + load", &ctx);
    assert!(fp.peak <= fp0.peak + snap.len() as u64 + SLACK, "state_save / state_load copied the state");
    drop(snap);
    ctx.eval_token(ids[1], n + 1, 0, &mut logits).unwrap();
    assert_eq!(logits, want, "after state_load");
    // The checkpoints keep no K / V rows: once something may have
    // rewritten them (a `state_load`, a reset and new tokens),
    // restoring is refused, not wrong. `memory_seq_rm(0, 0, -1)`
    // resets the sequence and keeps the checkpoints.
    let refused = |ctx: &mut Ctx, p: usize| {
        matches!(ctx.restore_to(p as i32), Err(streammoe::CheckpointError::NoCheckpoint { .. }))
    };
    assert!(refused(&mut ctx, half), "a checkpoint from before a state_load must be refused");
    assert!(ctx.memory_seq_rm(0, 0, -1));
    ctx.eval_prompt(&ids[..half], 0, 0, &mut logits).unwrap();
    ctx.checkpoint_pos(half as i32).unwrap();
    ctx.restore_to(half as i32).unwrap();
    // A reset alone writes no K / V row.
    assert!(ctx.memory_seq_rm(0, 0, -1));
    ctx.restore_to(half as i32).unwrap();
    ctx.eval_prompt(&ids[half..], half, 0, &mut logits).unwrap();
    ctx.eval_token(ids[0], n, 0, &mut logits).unwrap();
    assert_eq!(logits, want_end, "restored after a reset");
    assert!(ctx.memory_seq_rm(0, 0, -1));
    ctx.eval_prompt(&ids[1..200], 0, 0, &mut logits).unwrap();
    assert!(refused(&mut ctx, half), "a checkpoint whose K / V rows were overwritten must be refused");
}
