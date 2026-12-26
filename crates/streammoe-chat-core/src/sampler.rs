//! Token sampling for one request: penalties and logit bias, then
//! temperature (0 = greedy), top-k, top-p and min-p, drawn from a
//! per-request seedable stream.
//!
//! Temperature is applied before the top-p / min-p cut (as in Hugging
//! Face and vLLM), so a low temperature also narrows the nucleus.
//! `tools/chat`'s old sampler is this one with penalties, bias and
//! min-p off and `top_k` at least 1.

use std::collections::HashMap;

/// xorshift64* — sampling only needs a cheap, seedable stream.
pub struct Rng(u64);

impl Rng {
    /// A stream from `seed`: the same seed gives the same draws.
    pub fn seeded(seed: u64) -> Self {
        // splitmix64 spreads small seeds (0, 1, 2 …) over the state;
        // xorshift needs it nonzero.
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Self((z ^ (z >> 31)) | 1)
    }

    /// A stream seeded from the clock (requests without `seed`).
    pub fn from_time() -> Self {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        Self::seeded(t)
    }

    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / (1u64 << 24) as f32
    }
}

/// A request's sampling settings (validated by the caller: no NaN,
/// `top_p` in (0, 1], `temperature` ≥ 0).
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// 0 is greedy.
    pub temperature: f32,
    /// 0 keeps every token.
    pub top_k: usize,
    /// 1 keeps every token.
    pub top_p: f32,
    /// 0 keeps every token.
    pub min_p: f32,
    /// OpenAI's penalties over the tokens generated so far:
    /// `logit -= frequency · count + presence · (count > 0)`.
    pub presence_penalty: f32,
    /// See `presence_penalty`.
    pub frequency_penalty: f32,
    /// Added to a token's logit (OpenAI `logit_bias`, −100..100).
    pub logit_bias: Vec<(i32, f32)>,
    /// Seed of the request's random stream (`None`: from the clock).
    pub seed: Option<u64>,
}

impl Default for Params {
    /// Qwen's recommended settings for non-thinking chat (and the chat
    /// page's defaults).
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 20,
            top_p: 0.8,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: Vec::new(),
            seed: None,
        }
    }
}

impl Params {
    /// Picks the argmax of the raw logits: no temperature, nothing that
    /// moves logits. Speculative decoding needs this.
    pub fn is_plain_greedy(&self) -> bool {
        self.temperature <= 0.0 && self.presence_penalty == 0.0 && self.frequency_penalty == 0.0
            && self.logit_bias.is_empty()
    }
}

/// Index of the largest value; the first one on ties (as
/// `lookup::argmax`, so speculative and plain greedy agree).
pub fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

/// The next token from `logits` (modified in place by penalties and
/// bias). `counts` holds how often each token was generated so far.
pub fn sample(logits: &mut [f32], p: &Params, counts: &HashMap<i32, u32>, rng: &mut Rng) -> i32 {
    if p.presence_penalty != 0.0 || p.frequency_penalty != 0.0 {
        for (&t, &c) in counts {
            if let Some(l) = logits.get_mut(t as usize) {
                *l -= p.frequency_penalty * c as f32 + if c > 0 { p.presence_penalty } else { 0.0 };
            }
        }
    }
    for &(t, b) in &p.logit_bias {
        if let Some(l) = logits.get_mut(t as usize) {
            *l += b;
        }
    }
    let best = argmax(logits);
    if p.temperature <= 0.0 {
        return best as i32;
    }
    let n = logits.len();
    let k = if p.top_k == 0 { n } else { p.top_k.min(n) };
    let mut idx: Vec<usize> = (0..n).collect();
    if k < n {
        idx.select_nth_unstable_by(k - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
        idx.truncate(k);
    }
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let mut probs: Vec<f32> = idx.iter().map(|&i| ((logits[i] - logits[best]) / p.temperature).exp()).collect();
    let sum: f32 = probs.iter().sum();
    for v in probs.iter_mut() {
        *v /= sum;
    }
    // Both cuts keep at least the most likely token.
    let mut keep = probs.len();
    if p.min_p > 0.0 {
        let floor = p.min_p * probs[0];
        keep = probs.iter().position(|&v| v < floor).unwrap_or(keep).max(1);
    }
    if p.top_p < 1.0 {
        let mut acc = 0.0;
        for (j, &v) in probs[..keep].iter().enumerate() {
            acc += v;
            if acc >= p.top_p {
                keep = j + 1;
                break;
            }
        }
    }
    let total: f32 = probs[..keep].iter().sum();
    let mut r = rng.next_f32() * total;
    for j in 0..keep {
        r -= probs[j];
        if r <= 0.0 {
            return idx[j] as i32;
        }
    }
    idx[keep - 1] as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(temperature: f32) -> Params {
        Params { temperature, top_k: 0, top_p: 1.0, min_p: 0.0, ..Params::default() }
    }

    fn draw(logits: &[f32], p: &Params, rng: &mut Rng) -> i32 {
        sample(&mut logits.to_vec(), p, &HashMap::new(), rng)
    }

    #[test]
    fn temperature_zero_is_argmax_first_on_ties() {
        let mut rng = Rng::seeded(1);
        let l = [0.1, 3.0, -1.0, 3.0];
        for _ in 0..10 {
            assert_eq!(draw(&l, &params(0.0), &mut rng), 1);
        }
        assert!(params(0.0).is_plain_greedy());
        assert!(!Params { presence_penalty: 0.5, ..params(0.0) }.is_plain_greedy());
    }

    #[test]
    fn same_seed_same_tokens() {
        let l: Vec<f32> = (0..50).map(|i| ((i * 37 % 11) as f32) * 0.3).collect();
        let p = Params { temperature: 1.0, ..Params::default() };
        let run = |seed| {
            let mut rng = Rng::seeded(seed);
            (0..40).map(|_| draw(&l, &p, &mut rng)).collect::<Vec<_>>()
        };
        assert_eq!(run(42), run(42));
        assert_ne!(run(42), run(43));
        // Small seeds still give distinct, nonzero states.
        assert_ne!(Rng::seeded(0).0, Rng::seeded(1).0);
    }

    #[test]
    fn top_k_one_is_greedy() {
        let mut rng = Rng::seeded(7);
        let l = [1.0, 2.0, 5.0, 4.9];
        let p = Params { temperature: 2.0, top_k: 1, ..params(2.0) };
        for _ in 0..50 {
            assert_eq!(draw(&l, &p, &mut rng), 2);
        }
    }

    #[test]
    fn top_k_limits_the_choice() {
        let mut rng = Rng::seeded(3);
        let l = [5.0, 4.9, 4.8, -10.0, 4.7];
        let p = Params { top_k: 2, ..params(5.0) };
        for _ in 0..200 {
            let t = draw(&l, &p, &mut rng);
            assert!(t == 0 || t == 1, "{t}");
        }
    }

    #[test]
    fn tiny_top_p_keeps_the_best_token() {
        let mut rng = Rng::seeded(9);
        let l = [1.0, 1.1, 0.9];
        let p = Params { top_p: 1e-6, ..params(1.0) };
        for _ in 0..50 {
            assert_eq!(draw(&l, &p, &mut rng), 1);
        }
    }

    #[test]
    fn top_p_cuts_the_tail() {
        // p ≈ [0.62, 0.23, 0.08, 0.03, …]: top_p 0.8 keeps two.
        let mut rng = Rng::seeded(5);
        let l = [3.0, 2.0, 1.0, 0.0, -1.0];
        let p = Params { top_p: 0.8, ..params(1.0) };
        let mut seen = [0; 5];
        for _ in 0..2000 {
            seen[draw(&l, &p, &mut rng) as usize] += 1;
        }
        assert!(seen[0] > 0 && seen[1] > 0);
        assert_eq!(&seen[2..], &[0, 0, 0]);
    }

    #[test]
    fn min_p_drops_unlikely_tokens() {
        // p(1) / p(0) = e^-1 ≈ 0.37 survives min_p 0.3; e^-3 does not.
        let mut rng = Rng::seeded(11);
        let l = [3.0, 2.0, 0.0, 0.0];
        let p = Params { min_p: 0.3, ..params(1.0) };
        for _ in 0..1000 {
            let t = draw(&l, &p, &mut rng);
            assert!(t == 0 || t == 1, "{t}");
        }
        // min_p 1 keeps only the best.
        let p = Params { min_p: 1.0, ..params(1.0) };
        assert_eq!(draw(&l, &p, &mut rng), 0);
    }

    #[test]
    fn penalties_and_bias_move_logits() {
        let mut rng = Rng::seeded(1);
        let mut counts = HashMap::new();
        counts.insert(0, 3);
        // 0 leads by 1.0; three repeats at frequency 0.5 cost it 1.5.
        let p = Params { frequency_penalty: 0.5, ..params(0.0) };
        assert_eq!(sample(&mut vec![2.0, 1.0], &p, &counts, &mut rng), 1);
        let p = Params { presence_penalty: 0.5, ..params(0.0) };
        assert_eq!(sample(&mut vec![2.0, 1.0], &p, &counts, &mut rng), 0);
        let p = Params { logit_bias: vec![(1, 100.0)], ..params(0.0) };
        assert_eq!(sample(&mut vec![2.0, 1.0], &p, &HashMap::new(), &mut rng), 1);
    }
}
