//! One sequence's state on a context: the tokens it holds, its
//! checkpoints along the prompt (with the logits at a prompt's end),
//! and an optional prompt cache on disk. [`Sequence::admit`] puts a new
//! prompt on it: it reuses what [`crate::reuse`] says it can (all its
//! tokens, a checkpoint, or a saved state on disk), then prefills the
//! rest, split at the checkpoints and the disk save point.
//!
//! A sequence borrows the engine for each call ([`EvalCtx`]), so several
//! can share one context (streammoe-serve's `--parallel` slots, each its
//! own request id) and the caller keeps the decode loop.
//! `streammoe::Ctx` implements [`EvalCtx`] with the `engine` feature.

use std::fmt;
use std::io::{self, Read, Write};
use std::time::Instant;

use crate::cache::DiskCache;
use crate::reuse::{CACHE_MIN, Ckpts, DISK_MARGIN, Reuse, SlotView, prefix_point, split_points, victim};

/// The engine calls a [`Sequence`] makes. Sequence 0 is the context's
/// default sequence (the only one with checkpoints and the disk cache);
/// another id is a request admitted with `Ctx::admit_request`.
pub trait EvalCtx {
    /// Evaluate `toks` on sequence `seq` at positions `start..`; the
    /// logits after the last one into `logits`.
    fn eval(&mut self, seq: u64, toks: &[i32], start: usize, logits: &mut [f32]) -> Result<(), String>;
    /// Empty sequence `seq` (its checkpoints go too).
    fn reset(&mut self, seq: u64);
    /// Checkpoint the default sequence at `pos` (its current end).
    fn checkpoint_pos(&mut self, pos: usize) -> Result<(), String>;
    /// Restore the default sequence's checkpoint at `pos`; the ones
    /// past it are dropped.
    fn restore_to(&mut self, pos: usize) -> Result<(), String>;
    /// Drop the checkpoint at `pos`.
    fn forget_pos(&mut self, pos: usize);
    /// Bytes [`EvalCtx::state_write`] writes.
    fn state_size(&self) -> usize;
    /// Write the default sequence's state.
    fn state_write(&mut self, w: &mut dyn Write) -> io::Result<u64>;
    /// Read a state of `len` bytes into the default sequence.
    fn state_read(&mut self, r: &mut dyn Read, len: usize) -> io::Result<()>;
}

/// Where an admitted prompt's reused tokens came from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum How {
    /// Nothing reused.
    Fresh,
    /// All the tokens the sequence held.
    Whole,
    /// A checkpoint along an earlier prompt.
    Ckpt,
    /// A state saved on disk, loaded in this many ms.
    Disk(f64),
}

impl fmt::Display for How {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            How::Fresh => f.write_str("new"),
            How::Whole => f.write_str("cache"),
            How::Ckpt => f.write_str("checkpoint"),
            How::Disk(ms) => write!(f, "disk, loaded in {ms:.0} ms"),
        }
    }
}

/// What [`Sequence::prepare`] reused of a prompt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prepared {
    /// Prompt tokens the sequence holds now (not to be prefilled).
    pub n_cached: usize,
    /// Where they came from.
    pub how: How,
}

/// What [`Sequence::admit`] did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Admitted {
    /// Prompt tokens reused.
    pub n_cached: usize,
    /// Where they came from.
    pub how: How,
    /// Time prefilling the rest, ms.
    pub prefill_ms: f64,
}

/// One sequence: its tokens, checkpoints and disk cache.
pub struct Sequence {
    id: u64,
    /// Tokens evaluated into its KV cache.
    history: Vec<i32>,
    /// The checkpoints' positions and, at a prompt's end, the logits
    /// after it, oldest first.
    ckpts: Vec<(usize, Option<Vec<f32>>)>,
    /// Checkpoint each prompt's end.
    end: bool,
    /// Also checkpoint at [`prefix_point`].
    prefix: bool,
    /// Interval checkpoints' stride (0: none).
    stride: usize,
    /// Checkpoints the context holds for it.
    max: usize,
    cache: Option<DiskCache>,
    /// Log prefix (such as `[serve]`); `None`: quiet.
    log: Option<String>,
}

impl Sequence {
    /// Sequence `id` of a context opened with
    /// `max_checkpoints = ckpts.end + ckpts.prefix + ckpts.interval`
    /// (all off for an id other than 0: only the default sequence has
    /// checkpoints and the disk cache). Messages go to stderr after
    /// `log`, if given.
    pub fn new(id: u64, ckpts: Ckpts, cache: Option<DiskCache>, log: Option<String>) -> Self {
        let Ckpts { end, prefix, interval, stride } = if id == 0 { ckpts } else { Ckpts::default() };
        let prefix = end && prefix;
        let stride = if end && interval > 0 { stride } else { 0 };
        let max = end as usize + prefix as usize + if stride > 0 { interval } else { 0 };
        let cache = cache.filter(|_| id == 0);
        Self { id, history: Vec::new(), ckpts: Vec::new(), end, prefix, stride, max, cache, log }
    }

    /// Its id (`ReqId(id)` on the context).
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The tokens it holds.
    pub fn history(&self) -> &[i32] {
        &self.history
    }

    /// Its checkpoints' positions, oldest first.
    pub fn checkpoints(&self) -> impl Iterator<Item = usize> + '_ {
        self.ckpts.iter().map(|c| c.0)
    }

    /// The disk cache, if any.
    pub fn cache(&self) -> Option<&DiskCache> {
        self.cache.as_ref()
    }

    /// What slot selection ([`crate::reuse::choose_slot`]) sees of it.
    pub fn view(&self, busy: bool, used: u64) -> SlotView<'_> {
        SlotView { busy, history: &self.history, ckpts: self.ckpts.iter().map(|c| (c.0, c.1.is_some())).collect(),
                   used }
    }

    /// What `prompt` can reuse of it alone.
    pub fn reuse_of(&self, prompt: &[i32]) -> Reuse {
        crate::reuse::reuse_of(&self.view(false, 0), prompt)
    }

    fn say(&self, msg: impl FnOnce() -> String) {
        if let Some(l) = &self.log {
            eprintln!("{l} {}", msg());
        }
    }

    /// Empty it, on the context too; its checkpoints go.
    pub fn reset(&mut self, ctx: &mut impl EvalCtx) {
        ctx.reset(self.id);
        self.history.clear();
        self.ckpts.clear();
    }

    /// Evaluate `toks` at its next positions (the logits after the last
    /// into `logits`).
    pub fn eval(&mut self, ctx: &mut impl EvalCtx, toks: &[i32], logits: &mut [f32]) -> Result<(), String> {
        ctx.eval(self.id, toks, self.history.len(), logits)?;
        self.history.extend(toks);
        Ok(())
    }

    /// Record tokens the caller evaluated on it itself (a batched
    /// decode step, a speculative verify pass).
    pub fn push_evaluated(&mut self, toks: &[i32]) {
        self.history.extend(toks);
    }

    /// Checkpoint it at its current end, with `logits` (the row after
    /// it) at a prompt's end. When full it first drops its [`victim`],
    /// in the context too.
    pub fn checkpoint(&mut self, ctx: &mut impl EvalCtx, logits: Option<&[f32]>) {
        let n = self.history.len();
        self.ckpts.retain(|c| c.0 != n);
        if self.ckpts.len() >= self.max {
            let at: Vec<usize> = self.ckpts.iter().map(|c| c.0).collect();
            if let Some(i) = victim(&at, self.stride) {
                ctx.forget_pos(self.ckpts.remove(i).0);
            }
        }
        match ctx.checkpoint_pos(n) {
            Ok(()) => {
                if self.ckpts.len() >= self.max {
                    self.ckpts.remove(0);
                }
                self.ckpts.push((n, logits.map(<[f32]>::to_vec)));
            }
            Err(e) => {
                self.say(|| format!("checkpoint at {n} failed: {e}"));
                ctx.forget_pos(n);
            }
        }
    }

    /// Take what `prompt` reuses: `reuse` (from
    /// [`crate::reuse::choose_slot`] or [`Sequence::reuse_of`]), or a
    /// longer saved prefix from disk. Afterwards it holds exactly the
    /// reused tokens; when they are the whole prompt (a checkpoint at
    /// its end), `logits` gets the row after it.
    pub fn prepare(&mut self, ctx: &mut impl EvalCtx, prompt: &[i32], reuse: Reuse, logits: &mut [f32]) -> Prepared {
        if let Some((n, ms)) = self.disk_load(ctx, prompt, reuse.len()) {
            return Prepared { n_cached: n, how: How::Disk(ms) };
        }
        let n_cached = match reuse {
            Reuse::Whole(n) => n,
            Reuse::Ckpt(p) => match ctx.restore_to(p) {
                Ok(()) => {
                    self.history.truncate(p);
                    // The context dropped the ones past `p`.
                    self.ckpts.retain(|c| c.0 <= p);
                    if prompt.len() == p {
                        let c = self.ckpts.iter().find(|c| c.0 == p).expect("checkpoint");
                        logits.copy_from_slice(c.1.as_ref().expect("reuse_of: logits kept"));
                    }
                    p
                }
                Err(e) => {
                    self.say(|| format!("slot {}: restoring the checkpoint at {p} failed ({e}); prefilling from 0",
                                        self.id));
                    self.reset(ctx);
                    0
                }
            },
            Reuse::Fresh => {
                if !self.history.is_empty() || !self.ckpts.is_empty() {
                    self.reset(ctx);
                }
                0
            }
        };
        let how = match reuse {
            Reuse::Fresh => How::Fresh,
            Reuse::Whole(_) => How::Whole,
            Reuse::Ckpt(_) => How::Ckpt,
        };
        Prepared { n_cached, how }
    }

    /// Prefill the rest of `prompt` after [`Sequence::prepare`]: up to
    /// each interval checkpoint, the prefix checkpoint and the disk save
    /// point, then to the end (checkpointed with its logits). A failed
    /// evaluation resets it.
    pub fn prefill(&mut self, ctx: &mut impl EvalCtx, prompt: &[i32], logits: &mut [f32]) -> Result<(), String> {
        let from = self.history.len();
        let n = prompt.len();
        debug_assert!(prompt.starts_with(&self.history), "prefill: the sequence holds tokens the prompt lacks");
        if n <= from {
            return Ok(());
        }
        let b = prefix_point(n);
        let pre = b.filter(|_| self.prefix);
        let save = b.filter(|&b| self.cache.is_some() && b >= CACHE_MIN);
        let stride = self.stride;
        let mut a = from;
        for z in split_points(from, n, stride, &[pre, save]) {
            let piece = &prompt[a..z];
            a = z;
            if let Err(e) = self.eval(ctx, piece, logits) {
                self.reset(ctx);
                return Err(e);
            }
            if self.end && (z == n || Some(z) == pre || (stride > 0 && z % stride == 0)) {
                self.checkpoint(ctx, (z == n).then_some(&logits[..]));
            }
            if Some(z) == save {
                self.disk_save(ctx, z);
            }
        }
        Ok(())
    }

    /// [`Sequence::prepare`] then [`Sequence::prefill`], timing the
    /// prefill. On an error it is empty.
    pub fn admit(&mut self, ctx: &mut impl EvalCtx, prompt: &[i32], reuse: Reuse, logits: &mut [f32])
                 -> Result<Admitted, String> {
        let p = self.prepare(ctx, prompt, reuse, logits);
        let t0 = Instant::now();
        self.prefill(ctx, prompt, logits)?;
        Ok(Admitted { n_cached: p.n_cached, how: p.how, prefill_ms: t0.elapsed().as_secs_f64() * 1e3 })
    }

    /// Load the longest saved prefix of `prompt` if it beats the `have`
    /// tokens it can reuse by more than [`DISK_MARGIN`]; its length and
    /// the load time. A load that fails leaves it empty.
    fn disk_load(&mut self, ctx: &mut impl EvalCtx, prompt: &[i32], have: usize) -> Option<(usize, f64)> {
        let cache = self.cache.as_mut()?;
        let hit = cache.lookup(prompt).filter(|h| h.n > have + DISK_MARGIN)?;
        let t = Instant::now();
        let r = cache.load(hit, |r, len| ctx.state_read(r, len));
        self.history.clear();
        self.ckpts.clear();
        if let Err(e) = r {
            self.say(|| format!("cache: loading {} tokens failed ({e}); prefilling", hit.n));
            self.reset(ctx);
            return None;
        }
        let ms = t.elapsed().as_secs_f64() * 1e3;
        self.history.extend_from_slice(&prompt[..hit.n]);
        if self.end {
            self.checkpoint(ctx, None);
        }
        Some((hit.n, ms))
    }

    /// Save its state (its first `n` tokens, which it holds now).
    fn disk_save(&mut self, ctx: &mut impl EvalCtx, n: usize) {
        let Some(cache) = self.cache.as_mut() else { return };
        let toks = &self.history[..n];
        let t = Instant::now();
        let len = ctx.state_size() as u64;
        let r = cache.save(toks, len, |w| ctx.state_write(w));
        let msg = match r {
            Ok(true) => Some(format!("cache: saved {n} tokens ({:.0} MiB) in {:.0} ms; {} files, {:.2} GiB",
                                     len as f64 / (1u64 << 20) as f64, t.elapsed().as_secs_f64() * 1e3, cache.len(),
                                     cache.total_bytes() as f64 / (1u64 << 30) as f64)),
            Ok(false) => None,
            Err(e) => Some(format!("cache: saving {n} tokens failed: {e}")),
        };
        if let Some(m) = msg {
            self.say(|| m);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reuse::choose_slot;

    /// A context that records calls and keeps per-position "logits"
    /// (the last token evaluated, as a one-hot row) and checkpoints.
    #[derive(Default)]
    struct Fake {
        /// Default sequence's tokens.
        toks: Vec<i32>,
        ckpts: Vec<(usize, Vec<i32>)>,
        calls: Vec<String>,
        /// Fail the eval that would pass this position.
        fail_at: Option<usize>,
        fail_restore: bool,
        state: Vec<u8>,
    }

    const V: usize = 8;

    impl EvalCtx for Fake {
        fn eval(&mut self, seq: u64, toks: &[i32], start: usize, logits: &mut [f32]) -> Result<(), String> {
            assert_eq!(seq, 0);
            assert_eq!(start, self.toks.len(), "evaluated at the sequence's end");
            if self.fail_at.is_some_and(|f| f < start + toks.len()) {
                return Err("boom".into());
            }
            self.calls.push(format!("eval {start}+{}", toks.len()));
            self.toks.extend(toks);
            logits.fill(0.0);
            logits[*toks.last().unwrap() as usize % V] = 1.0;
            Ok(())
        }
        fn reset(&mut self, _seq: u64) {
            self.calls.push("reset".into());
            self.toks.clear();
            self.ckpts.clear();
        }
        fn checkpoint_pos(&mut self, pos: usize) -> Result<(), String> {
            assert_eq!(pos, self.toks.len());
            self.calls.push(format!("ckpt {pos}"));
            self.ckpts.retain(|c| c.0 != pos);
            self.ckpts.push((pos, self.toks.clone()));
            Ok(())
        }
        fn restore_to(&mut self, pos: usize) -> Result<(), String> {
            self.calls.push(format!("restore {pos}"));
            if self.fail_restore {
                return Err("gone".into());
            }
            let c = self.ckpts.iter().find(|c| c.0 == pos).ok_or("no checkpoint")?;
            self.toks = c.1.clone();
            self.ckpts.retain(|c| c.0 <= pos);
            Ok(())
        }
        fn forget_pos(&mut self, pos: usize) {
            self.calls.push(format!("forget {pos}"));
            self.ckpts.retain(|c| c.0 != pos);
        }
        fn state_size(&self) -> usize {
            4 * self.toks.len()
        }
        fn state_write(&mut self, w: &mut dyn Write) -> io::Result<u64> {
            let b: Vec<u8> = self.toks.iter().flat_map(|t| t.to_le_bytes()).collect();
            w.write_all(&b)?;
            Ok(b.len() as u64)
        }
        fn state_read(&mut self, r: &mut dyn Read, len: usize) -> io::Result<()> {
            self.state = vec![0; len];
            r.read_exact(&mut self.state)?;
            self.toks = self.state.chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
            self.calls.push(format!("load {}", self.toks.len()));
            Ok(())
        }
    }

    fn ckpts(end: bool, prefix: bool, interval: usize, stride: usize) -> Ckpts {
        Ckpts { end, prefix, interval, stride }
    }

    fn admit(s: &mut Sequence, ctx: &mut Fake, prompt: &[i32]) -> Admitted {
        let mut l = vec![0.0; V];
        let r = s.reuse_of(prompt);
        let a = s.admit(ctx, prompt, r, &mut l).unwrap();
        assert_eq!(s.history(), prompt);
        assert_eq!(ctx.toks, prompt);
        assert_eq!(l[*prompt.last().unwrap() as usize % V], 1.0, "logits after the prompt");
        a
    }

    /// A conversation: each turn extends the last prompt and its
    /// answer, so only the new part is prefilled.
    #[test]
    fn a_continued_conversation_prefills_the_new_turn_only() {
        let mut ctx = Fake::default();
        let mut s = Sequence::new(0, ckpts(true, false, 0, 0), None, None);
        let p1: Vec<i32> = (0..10).collect();
        let a = admit(&mut s, &mut ctx, &p1);
        assert_eq!((a.n_cached, a.how), (0, How::Fresh));
        // The answer, decoded one token at a time.
        let mut l = vec![0.0; V];
        for t in [20, 21] {
            s.eval(&mut ctx, &[t], &mut l).unwrap();
        }
        let mut p2 = s.history().to_vec();
        p2.extend([30, 31, 32]);
        ctx.calls.clear();
        let a = admit(&mut s, &mut ctx, &p2);
        assert_eq!((a.n_cached, a.how), (12, How::Whole));
        // One end checkpoint: the last prompt's goes.
        assert_eq!(ctx.calls, ["eval 12+3", "forget 10", "ckpt 15"]);
        assert_eq!(s.checkpoints().collect::<Vec<_>>(), [15]);
    }

    /// Regenerating an answer: the prompt's end checkpoint (with its
    /// logits) is restored, nothing is prefilled.
    #[test]
    fn a_repeated_prompt_restores_its_checkpoint_and_logits() {
        let mut ctx = Fake::default();
        let mut s = Sequence::new(0, ckpts(true, false, 0, 0), None, None);
        let p: Vec<i32> = (0..10).collect();
        admit(&mut s, &mut ctx, &p);
        let mut l = vec![0.0; V];
        s.eval(&mut ctx, &[5], &mut l).unwrap();
        ctx.calls.clear();
        let r = s.reuse_of(&p);
        assert_eq!(r, Reuse::Ckpt(10));
        let mut l = vec![0.0; V];
        let a = s.admit(&mut ctx, &p, r, &mut l).unwrap();
        assert_eq!((a.n_cached, a.how), (10, How::Ckpt));
        assert_eq!(ctx.calls, ["restore 10"]);
        assert_eq!(l[9 % V], 1.0, "the checkpoint's logits");
        assert_eq!(s.history(), &p[..]);
    }

    /// The same long text with a new question: the prefix checkpoint.
    #[test]
    fn a_new_tail_restores_the_prefix_checkpoint() {
        let mut ctx = Fake::default();
        let mut s = Sequence::new(0, ckpts(true, true, 0, 0), None, None);
        let doc: Vec<i32> = (0..700).collect();
        admit(&mut s, &mut ctx, &doc);
        assert_eq!(ctx.calls, ["eval 0+512", "ckpt 512", "eval 512+188", "ckpt 700"]);
        let mut q = doc[..600].to_vec();
        q.extend([1, 2, 3]);
        ctx.calls.clear();
        let a = admit(&mut s, &mut ctx, &q);
        assert_eq!((a.n_cached, a.how), (512, How::Ckpt));
        // The prompt's own prefix point is 512 too: no second one.
        assert_eq!(ctx.calls, ["restore 512", "eval 512+91", "ckpt 603"]);
    }

    /// Interval checkpoints along a long prompt; an edit restores the
    /// one before it; a full sequence drops a non-grid checkpoint first.
    #[test]
    fn interval_checkpoints_and_victims() {
        let mut ctx = Fake::default();
        // max = 1 end + 2 interval.
        let mut s = Sequence::new(0, ckpts(true, false, 2, 1024), None, None);
        let doc: Vec<i32> = (0..3000).collect();
        admit(&mut s, &mut ctx, &doc);
        assert_eq!(s.checkpoints().collect::<Vec<_>>(), [1024, 2048, 3000]);
        let mut e = doc.clone();
        e[1500] = -1;
        ctx.calls.clear();
        let a = admit(&mut s, &mut ctx, &e);
        assert_eq!((a.n_cached, a.how), (1024, How::Ckpt));
        // 2048 is recheckpointed on the new text; the old end (3000) went with the restore.
        assert_eq!(ctx.calls, ["restore 1024", "eval 1024+1024", "ckpt 2048", "eval 2048+952", "ckpt 3000"]);
        assert_eq!(s.checkpoints().collect::<Vec<_>>(), [1024, 2048, 3000]);
        // A longer prompt: 3072 is a new grid point, the full sequence drops
        // the old end (3000), the oldest off the grid.
        let mut longer = e.clone();
        longer.extend(0..200);
        ctx.calls.clear();
        admit(&mut s, &mut ctx, &longer);
        assert_eq!(ctx.calls, ["eval 3000+72", "forget 3000", "ckpt 3072", "eval 3072+128", "forget 1024",
                               "ckpt 3200"]);
        assert_eq!(s.checkpoints().collect::<Vec<_>>(), [2048, 3072, 3200]);
    }

    #[test]
    fn a_diverging_prompt_starts_over() {
        let mut ctx = Fake::default();
        let mut s = Sequence::new(0, ckpts(false, false, 0, 0), None, None);
        admit(&mut s, &mut ctx, &[1, 2, 3]);
        ctx.calls.clear();
        let a = admit(&mut s, &mut ctx, &[1, 9, 3, 4]);
        assert_eq!((a.n_cached, a.how), (0, How::Fresh));
        assert_eq!(ctx.calls, ["reset", "eval 0+4"]);
        assert_eq!(s.checkpoints().count(), 0);
    }

    #[test]
    fn a_failed_restore_prefills_from_zero() {
        let mut ctx = Fake::default();
        let mut s = Sequence::new(0, ckpts(true, false, 0, 0), None, None);
        admit(&mut s, &mut ctx, &[1, 2, 3]);
        let mut l = vec![0.0; V];
        s.eval(&mut ctx, &[4], &mut l).unwrap();
        ctx.fail_restore = true;
        ctx.calls.clear();
        let p = [1, 2, 3, 7];
        let r = s.reuse_of(&p);
        let a = s.admit(&mut ctx, &p, r, &mut l).unwrap();
        // Reported as a checkpoint reuse that fell back, as serve logs it.
        assert_eq!((a.n_cached, a.how), (0, How::Ckpt));
        assert_eq!(ctx.calls, ["restore 3", "reset", "eval 0+4", "ckpt 4"]);
    }

    #[test]
    fn a_failed_prefill_resets() {
        let mut ctx = Fake { fail_at: Some(2), ..Fake::default() };
        let mut s = Sequence::new(0, ckpts(true, false, 0, 0), None, None);
        let mut l = vec![0.0; V];
        let e = s.admit(&mut ctx, &[1, 2, 3], Reuse::Fresh, &mut l).unwrap_err();
        assert_eq!(e, "boom");
        assert!(s.history().is_empty());
        assert_eq!(ctx.calls, ["reset"]);
    }

    /// Only sequence 0 keeps checkpoints and a disk cache.
    #[test]
    fn other_sequences_have_no_checkpoints() {
        let s = Sequence::new(1, ckpts(true, true, 4, 4096), None, None);
        assert_eq!((s.end, s.prefix, s.stride, s.max), (false, false, 0, 0));
        let s = Sequence::new(0, ckpts(true, true, 4, 4096), None, None);
        assert_eq!((s.end, s.prefix, s.stride, s.max), (true, true, 4096, 6));
        let s = Sequence::new(0, ckpts(false, true, 4, 4096), None, None);
        assert_eq!(s.max, 0);
    }

    #[test]
    fn slot_choice_sees_the_sequence() {
        let mut ctx = Fake::default();
        let mut s = Sequence::new(0, ckpts(true, false, 0, 0), None, None);
        admit(&mut s, &mut ctx, &[1, 2, 3]);
        let views = [s.view(false, 1)];
        assert_eq!(choose_slot(&views, &[1, 2, 3, 4]), Some((0, Reuse::Whole(3))));
        assert_eq!(choose_slot(&views, &[1, 2, 3]), Some((0, Reuse::Ckpt(3))));
        assert_eq!(choose_slot(&[s.view(true, 1)], &[1, 2, 3, 4]), None);
    }

    /// A long prompt is saved at its prefix point and a later prompt
    /// starting with it (after a restart: a new sequence) loads it.
    #[test]
    fn disk_cache_saves_and_loads_a_long_prefix() {
        let dir = std::env::temp_dir().join(format!("smpc-seq-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let open = || DiskCache::open(&dir, 1 << 30, "fake model").unwrap();
        let doc: Vec<i32> = (0..1400).collect();
        {
            let mut ctx = Fake::default();
            let mut s = Sequence::new(0, ckpts(true, true, 0, 0), Some(open()), None);
            admit(&mut s, &mut ctx, &doc);
            assert_eq!(ctx.calls, ["eval 0+1280", "ckpt 1280", "eval 1280+120", "ckpt 1400"]);
            assert_eq!(s.cache().unwrap().len(), 1);
        }
        let mut ctx = Fake::default();
        let mut s = Sequence::new(0, ckpts(true, true, 0, 0), Some(open()), None);
        let mut q = doc[..1300].to_vec();
        q.extend([7, 7]);
        let a = admit(&mut s, &mut ctx, &q);
        assert_eq!(a.n_cached, 1280);
        assert!(matches!(a.how, How::Disk(_)));
        assert_eq!(ctx.calls, ["load 1280", "ckpt 1280", "eval 1280+22", "ckpt 1302"]);
        // Too little gain over what the sequence holds: not loaded.
        let mut more = q.clone();
        more.push(1);
        ctx.calls.clear();
        let a = admit(&mut s, &mut ctx, &more);
        assert_eq!((a.n_cached, a.how), (1302, How::Whole));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
