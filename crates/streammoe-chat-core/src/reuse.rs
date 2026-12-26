//! Prefix reuse along a prompt: which part of a new prompt a sequence
//! already holds, where to checkpoint a prefill, and which checkpoint
//! to drop. Pure planning on token ids and positions; the caller runs
//! the engine (`Ctx::restore_to`, `Ctx::checkpoint_pos`,
//! `Ctx::forget_pos`, `Ctx::state_read`).
//!
//! A sequence (a request slot) keeps its tokens after an answer. A new
//! prompt that starts with all of them prefills only the rest
//! ([`Reuse::Whole`]). The linear-attention / Mamba recurrence cannot be
//! cut back to an earlier position (docs/known-issues.md), so a prompt
//! that diverges earlier needs a checkpoint at or before its first
//! changed token ([`Reuse::Ckpt`]), else it starts over ([`Reuse::Fresh`]).
//! Checkpoints sit at a prompt's end (with its last logits: a repeated
//! prompt needs no prefill), at [`prefix_point`] (a new question after
//! the same long text), and every [`interval_plan`] stride of a long
//! prefill (an edit anywhere). [`split_points`] cuts a prefill at those
//! points; [`victim`] picks the checkpoint a full sequence drops.
//! [`choose_slot`] picks among several sequences (streammoe-serve's
//! `--parallel` slots) the one that reuses the most.

/// How much of a prompt a slot already holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reuse {
    /// Nothing: start from 0.
    Fresh,
    /// All the slot's tokens, this many; the prompt is longer.
    Whole(usize),
    /// Restore the slot's checkpoint at this position (serve: `-np 1`).
    Ckpt(usize),
}

/// The checkpoints a sequence keeps (serve: a `-np 1` slot).
#[derive(Clone, Copy, Debug, Default)]
pub struct Ckpts {
    /// At a prompt's end.
    pub end: bool,
    /// At [`prefix_point`].
    pub prefix: bool,
    /// Interval checkpoints ([`interval_plan`]): how many.
    pub interval: usize,
    /// Their stride.
    pub stride: usize,
}

/// A prompt shorter than this is not saved to disk.
pub const CACHE_MIN: usize = 1024;
/// A disk hit is loaded only when it holds more than this many tokens
/// beyond what the slot already reuses (a load costs about as much as
/// prefilling a few dozen tokens; this keeps clear of the break-even).
pub const DISK_MARGIN: usize = 256;

/// Prefix checkpoints sit on multiples of this (Nemotron-H's prefill
/// chunk: the split prefill runs the same chunks as one pass).
pub const PREFIX_ALIGN: usize = 256;
/// ... at least this many tokens before the prompt's end.
pub const PREFIX_TAIL: usize = 64;

/// Where a prompt of `n` tokens gets its prefix checkpoint: the last
/// multiple of [`PREFIX_ALIGN`] at least [`PREFIX_TAIL`] tokens before
/// its end; `None` for a prompt too short to have one.
pub fn prefix_point(n: usize) -> Option<usize> {
    let b = n.saturating_sub(PREFIX_TAIL) / PREFIX_ALIGN * PREFIX_ALIGN;
    (b > 0).then_some(b)
}

impl Reuse {
    /// Tokens reused (0 for [`Reuse::Fresh`]).
    #[allow(clippy::len_without_is_empty)]
    pub fn len(self) -> usize {
        match self {
            Reuse::Fresh => 0,
            Reuse::Whole(n) | Reuse::Ckpt(n) => n,
        }
    }
}

/// Interval checkpoints sit on multiples of this (a power of two at
/// least the prefill chunk, so a split prefill runs the same chunks).
pub const INTERVAL_ALIGN: usize = 1024;
/// Interval checkpoints get at most this share of the cap (the rest of
/// their room would come out of the hot tier).
pub const INTERVAL_CAP_SHARE: u64 = 16;

/// How many interval checkpoints to plan and their stride: enough to
/// cover `n_ctx` every `every` tokens, at most `1 / INTERVAL_CAP_SHARE`
/// of `cap` when a checkpoint's size `slot` is known; fewer buffers
/// spread out (the stride grows, on [`INTERVAL_ALIGN`]). `(0, 0)`: off.
pub fn interval_plan(n_ctx: usize, every: usize, cap: Option<u64>, slot: Option<usize>) -> (usize, usize) {
    if every == 0 || n_ctx <= every {
        return (0, 0);
    }
    let every = every.div_ceil(INTERVAL_ALIGN) * INTERVAL_ALIGN;
    let want = (n_ctx - 1) / every;
    let k = match (cap, slot) {
        (Some(c), Some(s)) if s > 0 => want.min((c / INTERVAL_CAP_SHARE / s as u64) as usize),
        _ => want,
    };
    (k, stride_for(n_ctx, every, k))
}

/// The stride `k` interval checkpoints need to cover `n_ctx`.
pub fn stride_for(n_ctx: usize, every: usize, k: usize) -> usize {
    if k == 0 {
        return 0;
    }
    every.max(n_ctx.div_ceil(k + 1).div_ceil(INTERVAL_ALIGN) * INTERVAL_ALIGN)
}

/// Where a prefill from `from` to `n` stops: every multiple of
/// `stride` in between (0: none) and `extra` points, ascending,
/// ending at `n`.
pub fn split_points(from: usize, n: usize, stride: usize, extra: &[Option<usize>]) -> Vec<usize> {
    let mut p: Vec<usize> = Vec::new();
    if stride > 0 {
        p.extend((from / stride + 1..).map(|i| i * stride).take_while(|&x| x < n));
    }
    p.extend(extra.iter().flatten().copied().filter(|&x| x > from && x < n));
    p.push(n);
    p.sort_unstable();
    p.dedup();
    p
}

/// Which of a full slot's checkpoints (positions, oldest first) to
/// drop for a new one: the oldest off the interval grid (an earlier
/// prompt's end or prefix point), else the oldest.
pub fn victim(ckpts: &[usize], stride: usize) -> Option<usize> {
    let on_grid = |p: usize| stride > 0 && p % stride == 0;
    ckpts.iter().position(|&p| !on_grid(p)).or((!ckpts.is_empty()).then_some(0))
}

/// What slot selection looks at.
pub struct SlotView<'a> {
    /// A request is running on it.
    pub busy: bool,
    /// Tokens evaluated into its KV cache.
    pub history: &'a [i32],
    /// Positions of the slot's checkpoints, and whether each kept the
    /// logits after it (a prompt ending exactly there needs them).
    pub ckpts: Vec<(usize, bool)>,
    /// When the slot was last used (larger is later).
    pub used: u64,
}

/// What `prompt` can reuse of a slot. All its tokens when they are a
/// prefix of a longer prompt (the prompt's last token must still be
/// evaluated for its logits); else its latest checkpoint the prompt
/// starts with (equal length too, if the checkpoint kept its logits).
pub fn reuse_of(s: &SlotView, prompt: &[i32]) -> Reuse {
    let h = s.history;
    if !h.is_empty() && prompt.len() > h.len() && prompt.starts_with(h) {
        return Reuse::Whole(h.len());
    }
    s.ckpts
        .iter()
        .copied()
        .filter(|&(p, l)| p > 0 && p <= h.len() && (prompt.len() > p || prompt.len() == p && l) && prompt[..p] == h[..p])
        .map(|(p, _)| p)
        .max()
        .map_or(Reuse::Fresh, Reuse::Ckpt)
}

/// The idle slot for `prompt`: the longest reusable prefix; else an
/// empty slot; else the one idle longest (its tokens are dropped).
/// `None` when every slot is busy.
pub fn choose_slot(slots: &[SlotView], prompt: &[i32]) -> Option<(usize, Reuse)> {
    let idle = || slots.iter().enumerate().filter(|(_, s)| !s.busy);
    let best = idle().map(|(k, s)| (k, reuse_of(s, prompt))).max_by_key(|&(k, r)| (r.len(), std::cmp::Reverse(k)));
    match best {
        Some((k, r)) if r.len() > 0 => Some((k, r)),
        None => None,
        Some(_) => idle().find(|(_, s)| s.history.is_empty()).or_else(|| idle().min_by_key(|(_, s)| s.used))
            .map(|(k, _)| (k, Reuse::Fresh)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v<'a>(busy: bool, history: &'a [i32], ckpt: Option<usize>, used: u64) -> SlotView<'a> {
        SlotView { busy, history, ckpts: ckpt.map(|p| (p, true)).into_iter().collect(), used }
    }

    #[test]
    fn whole_prefix_reuse_needs_a_longer_prompt() {
        let h = [1, 2, 3];
        assert_eq!(reuse_of(&v(false, &h, None, 0), &[1, 2, 3, 4]), Reuse::Whole(3));
        // Same prompt: its last token's logits are not kept.
        assert_eq!(reuse_of(&v(false, &h, None, 0), &[1, 2, 3]), Reuse::Fresh);
        // Diverges: the recurrence can't be cut back, so start over.
        assert_eq!(reuse_of(&v(false, &h, None, 0), &[1, 2, 9, 4]), Reuse::Fresh);
        assert_eq!(reuse_of(&v(false, &[], None, 0), &[1]), Reuse::Fresh);
    }

    #[test]
    fn checkpoint_reuse() {
        // Prompt [1 2 3] checkpointed at 3, then the answer 7 8.
        let h = [1, 2, 3, 7, 8];
        let s = v(false, &h, Some(3), 0);
        // The same prompt again: restore, no prefill.
        assert_eq!(reuse_of(&s, &[1, 2, 3]), Reuse::Ckpt(3));
        // A different answer in the history: restore, prefill the rest.
        assert_eq!(reuse_of(&s, &[1, 2, 3, 9, 9]), Reuse::Ckpt(3));
        // The whole history still wins when it matches.
        assert_eq!(reuse_of(&s, &[1, 2, 3, 7, 8, 5]), Reuse::Whole(5));
        // The checkpoint's prefix differs.
        assert_eq!(reuse_of(&s, &[1, 2, 4, 7]), Reuse::Fresh);
    }

    #[test]
    fn longest_prefix_slot_wins() {
        let (a, b, c) = ([1, 2], [1, 2, 3, 4], [5, 6]);
        let slots = [v(false, &a, None, 3), v(false, &b, None, 1), v(false, &c, None, 2)];
        assert_eq!(choose_slot(&slots, &[1, 2, 3, 4, 5]), Some((1, Reuse::Whole(4))));
        assert_eq!(choose_slot(&slots, &[1, 2, 9]), Some((0, Reuse::Whole(2))));
        assert_eq!(choose_slot(&slots, &[5, 6, 7]), Some((2, Reuse::Whole(2))));
        // A busy slot is never picked, even with the longest prefix.
        let slots = [v(false, &a, None, 3), v(true, &b, None, 1)];
        assert_eq!(choose_slot(&slots, &[1, 2, 3, 4, 5]), Some((0, Reuse::Whole(2))));
    }

    #[test]
    fn no_reuse_takes_an_empty_slot_then_the_least_recently_used() {
        let (a, b) = ([1, 2], [3, 4]);
        let slots = [v(false, &a, None, 5), v(false, &[], None, 9), v(false, &b, None, 2)];
        assert_eq!(choose_slot(&slots, &[7, 7]), Some((1, Reuse::Fresh)));
        let slots = [v(false, &a, None, 5), v(false, &b, None, 2)];
        assert_eq!(choose_slot(&slots, &[7, 7]), Some((1, Reuse::Fresh)));
        let slots = [v(true, &a, None, 5), v(true, &b, None, 2)];
        assert_eq!(choose_slot(&slots, &[7, 7]), None);
    }

    #[test]
    fn prefix_point_leaves_a_tail() {
        assert_eq!(prefix_point(0), None);
        assert_eq!(prefix_point(319), None);
        assert_eq!(prefix_point(320), Some(256));
        assert_eq!(prefix_point(575), Some(256));
        assert_eq!(prefix_point(576), Some(512));
        // 31,982 tokens: the checkpoint 46 + 64 before the end.
        assert_eq!(prefix_point(31_982), Some(31_744));
        for n in 1..2000 {
            if let Some(b) = prefix_point(n) {
                assert!(b % PREFIX_ALIGN == 0 && b + PREFIX_TAIL <= n && n < b + PREFIX_TAIL + PREFIX_ALIGN, "{n}");
            }
        }
    }

    /// The same long text with a new question: the prefix checkpoint is
    /// reused; the prompt's own end checkpoint wins when it repeats.
    #[test]
    fn prefix_checkpoint_reuse() {
        let doc: Vec<i32> = (0..700).collect();
        let b = prefix_point(doc.len()).unwrap();
        let mut h = doc.clone();
        h.extend([9000, 9001]);
        let s = SlotView { busy: false, history: &h, ckpts: vec![(b, false), (doc.len(), true)], used: 0 };
        let mut other = doc[..690].to_vec();
        other.extend([42, 43, 44]);
        assert_eq!(reuse_of(&s, &other), Reuse::Ckpt(b));
        assert_eq!(reuse_of(&s, &doc), Reuse::Ckpt(doc.len()));
        // Diverging before the prefix checkpoint: nothing.
        let mut early = doc.clone();
        early[b - 1] = -1;
        assert_eq!(reuse_of(&s, &early), Reuse::Fresh);
        assert_eq!(choose_slot(&[s], &other), Some((0, Reuse::Ckpt(b))));
    }

    const MIB: u64 = 1 << 20;

    #[test]
    fn interval_plan_fits_the_cap_share() {
        // Uncapped: every 4096 tokens over 33,000.
        assert_eq!(interval_plan(33_000, 4096, None, Some(48 << 20)), (8, 4096));
        // 4 GiB: 256 MiB holds 5 of 48 MiB, spread 6144 apart.
        assert_eq!(interval_plan(33_000, 4096, Some(4096 * MIB), Some(48 << 20)), (5, 6144));
        assert_eq!(interval_plan(33_000, 4096, Some(6144 * MIB), Some(48 << 20)), (8, 4096));
        // An unknown size: the count only.
        assert_eq!(interval_plan(33_000, 4096, Some(4096 * MIB), None), (8, 4096));
        // Off, too short, or too big for the cap.
        assert_eq!(interval_plan(33_000, 0, None, None), (0, 0));
        assert_eq!(interval_plan(4096, 4096, None, None), (0, 0));
        assert_eq!(interval_plan(33_000, 4096, Some(512 * MIB), Some(48 << 20)), (0, 0));
        // `every` is rounded up to the alignment.
        assert_eq!(interval_plan(10_000, 3000, None, None), (3, 3072));
        for n_ctx in [5000, 8192, 33_000, 131_072] {
            for k in 1..12 {
                let s = stride_for(n_ctx, 4096, k);
                assert!(s % INTERVAL_ALIGN == 0 && s * (k + 1) >= n_ctx, "{n_ctx} {k}");
            }
        }
    }

    #[test]
    fn split_points_cover_the_prefill() {
        assert_eq!(split_points(0, 10_000, 4096, &[Some(9728), None]), vec![4096, 8192, 9728, 10_000]);
        assert_eq!(split_points(5000, 10_000, 4096, &[Some(9728), Some(9728)]), vec![8192, 9728, 10_000]);
        assert_eq!(split_points(8192, 10_000, 4096, &[]), vec![10_000]);
        assert_eq!(split_points(0, 8192, 4096, &[]), vec![4096, 8192]);
        assert_eq!(split_points(0, 300, 0, &[Some(256), Some(0)]), vec![256, 300]);
        assert_eq!(split_points(9800, 10_000, 4096, &[Some(9728)]), vec![10_000]);
    }

    #[test]
    fn victim_keeps_the_grid() {
        assert_eq!(victim(&[4096, 7000, 8192, 9000], 4096), Some(1));
        assert_eq!(victim(&[4096, 8192], 4096), Some(0));
        assert_eq!(victim(&[300, 700], 0), Some(0));
        assert_eq!(victim(&[], 4096), None);
        // A slot of 2 + 5 buffers over a few longer prompts, each
        // extending the last (whole-history reuse keeps the earlier
        // checkpoints): every grid point of the latest prompt survives,
        // at most 7 are kept.
        let (stride, max) = (6144, 7);
        let mut ck: Vec<usize> = Vec::new();
        let add = |ck: &mut Vec<usize>, p: usize| {
            ck.retain(|&c| c != p);
            if ck.len() >= max {
                let i = victim(ck, stride).unwrap();
                ck.remove(i);
            }
            ck.push(p);
        };
        let mut from = 0;
        for n in [20_000usize, 31_982, 32_500] {
            for z in split_points(from, n, stride, &[prefix_point(n)]) {
                add(&mut ck, z);
            }
            from = n;
            assert!(ck.len() <= max);
            for g in (1..).map(|i| i * stride).take_while(|&g| g < n) {
                assert!(ck.contains(&g), "{n}: {g} kept");
            }
            assert!(ck.contains(&n), "{n}");
        }
    }

    /// A 32K document edited 16K tokens in: the latest interval
    /// checkpoint before the edit is reused, not 0.
    #[test]
    fn edit_reuses_the_checkpoint_before_it() {
        let doc: Vec<i32> = (0..32_000).collect();
        let stride = 6144;
        let mut ckpts: Vec<(usize, bool)> = (1..=5).map(|i| (i * stride, false)).collect();
        ckpts.push((prefix_point(doc.len()).unwrap(), false));
        ckpts.push((doc.len(), true));
        let s = SlotView { busy: false, history: &doc, ckpts, used: 0 };
        let mut edited = doc.clone();
        edited[16_000] = -5;
        edited.extend([1, 2, 3]);
        assert_eq!(reuse_of(&s, &edited), Reuse::Ckpt(12_288));
        // Right at a checkpoint: still reusable (the edit is the next token).
        let mut at = doc.clone();
        at[12_288] = -5;
        assert_eq!(reuse_of(&s, &at), Reuse::Ckpt(12_288));
        // A prompt ending exactly at an interval checkpoint has no logits there.
        assert_eq!(reuse_of(&s, &doc[..12_288]), Reuse::Ckpt(6144));
        assert_eq!(reuse_of(&s, &doc), Reuse::Ckpt(32_000));
    }
}
