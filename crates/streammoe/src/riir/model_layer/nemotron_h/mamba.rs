//! The Mamba-2 mixer's math on the host: the reference the CPU backend
//! runs for [`super::engine_exec::FamOp`]s, and the chunked (SSD) form
//! of the scan, which the unit tests check the token-by-token form
//! against.
//!
//! Per token `t` (mlx-lm `nemotron_h.py` / `ssm.py`):
//!
//! ```text
//! [z | xBC | dt] = in_proj(x)
//! xBC   = silu(conv1d(xBC) + bias)         depthwise, 4 taps, causal (state: last 3 inputs)
//! [x | B | C] = xBC                        x [H, P], B / C [G, N]; head h reads group h / (H / G)
//! dt    = softplus(dt + dt_bias)           [H]  (time_step_limit (0, inf): no clip)
//! dA    = exp(-exp(A_log) · dt)
//! S_h   = dA · S_h + dt · x_h ⊗ B_g        [P, N]
//! y_h   = S_h · C_g + D_h · x_h
//! out   = out_proj(rms_norm_groups(silu(z) · y) · w)   groups of I / G
//! ```
//!
//! The chunked form (Mamba-2's SSD, mlx-lm's `ssm_attn`) computes a
//! chunk of `L` tokens at once from the cumulative log-decay
//! `a_t = Σ_{u ≤ t} dt_u · A`: inside the chunk
//! `y_t = Σ_{u ≤ t} (C_t · B_u) e^{a_t - a_u} dt_u x_u`, plus the
//! carried state `e^{a_t} (S · C_t)`, and the state moves on to
//! `e^{a_L} S + Σ_u e^{a_L - a_u} dt_u x_u ⊗ B_u`. It equals the step
//! form up to rounding.

/// `log(1 + e^x)`, MLX's `softplus` (`logaddexp(x, 0)`).
#[inline]
pub fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Shapes of one Mamba-2 mixer.
#[derive(Debug, Clone, Copy)]
pub struct MambaShape {
    pub heads: usize,
    pub head_dim: usize,
    pub groups: usize,
    pub state: usize,
}

impl MambaShape {
    pub fn inner(&self) -> usize {
        self.heads * self.head_dim
    }
    pub fn conv_dim(&self) -> usize {
        self.inner() + 2 * self.groups * self.state
    }
    fn group_of(&self, h: usize) -> usize {
        h / (self.heads / self.groups)
    }
}

/// Causal depthwise conv with bias and SiLU over `n` rows: row `t` of
/// the input is `src[t · stride + off ..][..channels]`; `state` holds
/// the previous 3 input rows (oldest first, `[3, channels]`) and is
/// moved on; `w` is `[channels, 4]`.
#[allow(clippy::too_many_arguments)]
pub fn conv_step(
    src: &[f32],
    off: usize,
    stride: usize,
    state: &mut [f32],
    w: &[f32],
    bias: &[f32],
    out: &mut [f32],
    channels: usize,
    n: usize,
) {
    let c = channels;
    for ch in 0..c {
        let (mut s0, mut s1, mut s2) = (state[ch], state[c + ch], state[2 * c + ch]);
        let k = &w[ch * 4..ch * 4 + 4];
        for t in 0..n {
            let x = src[t * stride + off + ch];
            let acc = bias[ch] + s0 * k[0] + s1 * k[1] + s2 * k[2] + x * k[3];
            out[t * c + ch] = silu(acc);
            s0 = s1;
            s1 = s2;
            s2 = x;
        }
        state[ch] = s0;
        state[c + ch] = s1;
        state[2 * c + ch] = s2;
    }
}

/// The scan, token by token. `xbc` is `[n, conv_dim]` (x | B | C, after
/// the conv), the raw `dt` of token `t` and head `h` is
/// `dt_src[t · dt_stride + dt_off + h]`; `state` is `[heads, head_dim,
/// state]` and moved on; `y` is `[n, inner]`.
#[allow(clippy::too_many_arguments)]
pub fn ssm_step(
    s: &MambaShape,
    xbc: &[f32],
    dt_src: &[f32],
    dt_off: usize,
    dt_stride: usize,
    a_log: &[f32],
    d: &[f32],
    dt_bias: &[f32],
    state: &mut [f32],
    y: &mut [f32],
    n: usize,
) {
    let (i_dim, cd, ns) = (s.inner(), s.conv_dim(), s.state);
    let gn = s.groups * ns;
    for t in 0..n {
        let row = &xbc[t * cd..(t + 1) * cd];
        for h in 0..s.heads {
            let g = s.group_of(h);
            let dt = softplus(dt_src[t * dt_stride + dt_off + h] + dt_bias[h]);
            let da = (-a_log[h].exp() * dt).exp();
            let b = &row[i_dim + g * ns..i_dim + (g + 1) * ns];
            let c = &row[i_dim + gn + g * ns..i_dim + gn + (g + 1) * ns];
            for p in 0..s.head_dim {
                let x = row[h * s.head_dim + p];
                let st = &mut state[(h * s.head_dim + p) * ns..(h * s.head_dim + p + 1) * ns];
                let mut acc = 0.0f32;
                for k in 0..ns {
                    st[k] = da * st[k] + x * dt * b[k];
                    acc += st[k] * c[k];
                }
                y[t * i_dim + h * s.head_dim + p] = acc + x * d[h];
            }
        }
    }
}

/// The scan in chunks of `chunk` tokens (the SSD form; see the module
/// docs), same arguments as [`ssm_step`]. Accumulates in f64.
#[allow(clippy::too_many_arguments)]
pub fn ssm_chunked(
    s: &MambaShape,
    xbc: &[f32],
    dt_src: &[f32],
    dt_off: usize,
    dt_stride: usize,
    a_log: &[f32],
    d: &[f32],
    dt_bias: &[f32],
    state: &mut [f32],
    y: &mut [f32],
    n: usize,
    chunk: usize,
) {
    let (i_dim, cd, ns, hd) = (s.inner(), s.conv_dim(), s.state, s.head_dim);
    let gn = s.groups * ns;
    let mut t0 = 0;
    while t0 < n {
        let l = chunk.min(n - t0);
        for h in 0..s.heads {
            let g = s.group_of(h);
            let a = -(a_log[h] as f64).exp();
            let dt: Vec<f64> =
                (0..l).map(|u| softplus(dt_src[(t0 + u) * dt_stride + dt_off + h] + dt_bias[h]) as f64).collect();
            // Cumulative log-decay a_t (inclusive).
            let mut cum = vec![0.0f64; l];
            let mut acc = 0.0;
            for u in 0..l {
                acc += dt[u] * a;
                cum[u] = acc;
            }
            let bv = |u: usize, k: usize| xbc[(t0 + u) * cd + i_dim + g * ns + k] as f64;
            let cv = |u: usize, k: usize| xbc[(t0 + u) * cd + i_dim + gn + g * ns + k] as f64;
            let xv = |u: usize, p: usize| xbc[(t0 + u) * cd + h * hd + p] as f64;
            // C_t · B_u for u <= t.
            let mut cb = vec![0.0f64; l * l];
            for t in 0..l {
                for u in 0..=t {
                    cb[t * l + u] = (0..ns).map(|k| cv(t, k) * bv(u, k)).sum();
                }
            }
            for p in 0..hd {
                let st = &mut state[(h * hd + p) * ns..(h * hd + p + 1) * ns];
                for t in 0..l {
                    let mut yt = 0.0f64;
                    for u in 0..=t {
                        yt += cb[t * l + u] * (cum[t] - cum[u]).exp() * dt[u] * xv(u, p);
                    }
                    let carried: f64 = (0..ns).map(|k| st[k] as f64 * cv(t, k)).sum();
                    yt += cum[t].exp() * carried;
                    y[(t0 + t) * i_dim + h * hd + p] = (yt + xv(t, p) * d[h] as f64) as f32;
                }
                let last = cum[l - 1];
                for k in 0..ns {
                    let mut nk = last.exp() * st[k] as f64;
                    for u in 0..l {
                        nk += (last - cum[u]).exp() * dt[u] * xv(u, p) * bv(u, k);
                    }
                    st[k] = nk as f32;
                }
            }
        }
        t0 += l;
    }
}

/// `out = rms_norm_groups(silu(z) · y) · w` over `n` rows of `dim`
/// (groups of `group`); `z` row `t` at `z[t · z_stride ..]`.
#[allow(clippy::too_many_arguments)]
pub fn gated_norm(
    y: &[f32],
    z: &[f32],
    z_stride: usize,
    w: &[f32],
    out: &mut [f32],
    dim: usize,
    group: usize,
    n: usize,
    eps: f32,
) {
    let mut v = vec![0.0f32; group];
    for t in 0..n {
        for g in 0..dim / group {
            let base = t * dim + g * group;
            let mut ss = 0.0f32;
            for i in 0..group {
                v[i] = y[base + i] * silu(z[t * z_stride + g * group + i]);
                ss += v[i] * v[i];
            }
            let inv = 1.0 / (ss / group as f32 + eps).sqrt();
            for i in 0..group {
                out[base + i] = v[i] * inv * w[g * group + i];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next() * scale).collect()
        }
    }

    fn rel(a: &[f32], b: &[f32]) -> f32 {
        let s = b.iter().fold(0.0f32, |m, &x| m.max(x.abs())).max(1e-12);
        a.iter().zip(b).fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs())) / s
    }

    /// Random scan inputs: `[n, conv_dim]` xBC, raw dt `[n, heads]`,
    /// A_log, D, dt_bias, a random starting state.
    fn inputs(s: &MambaShape, n: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut r = Lcg(seed);
        let xbc = r.vec(n * s.conv_dim(), 1.0);
        let dt = r.vec(n * s.heads, 2.0);
        let a_log: Vec<f32> = (0..s.heads).map(|_| (1.0 + 7.5 * (r.next() + 1.0)).ln()).collect();
        let d = r.vec(s.heads, 1.0);
        let dt_bias = r.vec(s.heads, 1.0);
        let st = r.vec(s.heads * s.head_dim * s.state, 0.5);
        (xbc, dt, a_log, d, dt_bias, st)
    }

    /// The step form and the chunked SSD form agree, over chunk sizes
    /// that do and do not divide the sequence, from a non-zero state:
    /// outputs and the final state.
    #[test]
    fn step_matches_chunked() {
        let s = MambaShape { heads: 4, head_dim: 8, groups: 2, state: 32 };
        let n = 45;
        let (xbc, dt, a_log, d, dt_bias, st0) = inputs(&s, n, 7);
        let mut st_a = st0.clone();
        let mut ya = vec![0.0f32; n * s.inner()];
        ssm_step(&s, &xbc, &dt, 0, s.heads, &a_log, &d, &dt_bias, &mut st_a, &mut ya, n);
        for chunk in [1, 8, 16, 45, 64] {
            let mut st_b = st0.clone();
            let mut yb = vec![0.0f32; n * s.inner()];
            ssm_chunked(&s, &xbc, &dt, 0, s.heads, &a_log, &d, &dt_bias, &mut st_b, &mut yb, n, chunk);
            let (ey, es) = (rel(&ya, &yb), rel(&st_a, &st_b));
            assert!(ey < 2e-5 && es < 2e-5, "chunk {chunk}: y rel {ey:.2e}, state rel {es:.2e}");
        }
    }

    /// Over thousands of tokens (MLX's prefill chunk of 128, the tiny
    /// model's state size) the step form the engine runs stays within
    /// rounding of the chunked form MLX prefills with: the error does
    /// not grow with the length (the decay keeps the state bounded).
    #[test]
    fn step_matches_chunked_long() {
        let s = MambaShape { heads: 4, head_dim: 8, groups: 2, state: 128 };
        let n = 4096;
        let (xbc, dt, a_log, d, dt_bias, st0) = inputs(&s, n, 5);
        let mut st_a = st0.clone();
        let mut ya = vec![0.0f32; n * s.inner()];
        ssm_step(&s, &xbc, &dt, 0, s.heads, &a_log, &d, &dt_bias, &mut st_a, &mut ya, n);
        let mut st_b = st0;
        let mut yb = vec![0.0f32; n * s.inner()];
        ssm_chunked(&s, &xbc, &dt, 0, s.heads, &a_log, &d, &dt_bias, &mut st_b, &mut yb, n, 128);
        let i = s.inner();
        for (lo, hi) in [(0, 256), (n - 256, n)] {
            let e = rel(&ya[lo * i..hi * i], &yb[lo * i..hi * i]);
            eprintln!("[mamba] {n} tokens, rows {lo}..{hi}: step vs chunked y rel {e:.2e}");
            assert!(e < 2e-5, "rows {lo}..{hi}: y rel {e:.2e}");
        }
        let es = rel(&st_a, &st_b);
        eprintln!("[mamba] {n} tokens: final state rel {es:.2e}");
        assert!(es < 2e-5, "state rel {es:.2e}");
    }

    /// Splitting a sequence and carrying the state gives the same
    /// outputs as one pass (what decode after prefill relies on).
    #[test]
    fn step_state_carries() {
        let s = MambaShape { heads: 4, head_dim: 8, groups: 4, state: 32 };
        let n = 20;
        let (xbc, dt, a_log, d, dt_bias, _) = inputs(&s, n, 11);
        let z = vec![0.0f32; s.heads * s.head_dim * s.state];
        let (mut st, mut y) = (z.clone(), vec![0.0f32; n * s.inner()]);
        ssm_step(&s, &xbc, &dt, 0, s.heads, &a_log, &d, &dt_bias, &mut st, &mut y, n);
        let (mut st2, mut y2) = (z, vec![0.0f32; n * s.inner()]);
        let cut = 13;
        let (i, cd) = (s.inner(), s.conv_dim());
        ssm_step(&s, &xbc, &dt, 0, s.heads, &a_log, &d, &dt_bias, &mut st2, &mut y2[..cut * i], cut);
        ssm_step(&s, &xbc[cut * cd..], &dt[cut * s.heads..], 0, s.heads, &a_log, &d, &dt_bias, &mut st2,
                 &mut y2[cut * i..], n - cut);
        assert_eq!(y, y2);
        assert_eq!(st, st2);
    }

    /// The conv over a sequence equals the conv token by token, the
    /// state carrying the last three inputs.
    #[test]
    fn conv_state_carries() {
        let mut r = Lcg(3);
        let (c, n) = (24, 9);
        let src = r.vec(n * (c + 5), 1.0);
        let w = r.vec(c * 4, 0.5);
        let b = r.vec(c, 0.1);
        let st0 = r.vec(3 * c, 1.0);
        let (mut st_a, mut out_a) = (st0.clone(), vec![0.0f32; n * c]);
        conv_step(&src, 2, c + 5, &mut st_a, &w, &b, &mut out_a, c, n);
        let (mut st_b, mut out_b) = (st0, vec![0.0f32; n * c]);
        for t in 0..n {
            conv_step(&src[t * (c + 5)..], 2, c + 5, &mut st_b, &w, &b, &mut out_b[t * c..], c, 1);
        }
        assert_eq!(out_a, out_b);
        assert_eq!(st_a, st_b);
        // The state is the last three input rows.
        for k in 0..3 {
            let t = n - 3 + k;
            assert_eq!(&st_a[k * c..(k + 1) * c], &src[t * (c + 5) + 2..t * (c + 5) + 2 + c]);
        }
    }

    #[test]
    fn softplus_matches_log1p_exp() {
        for x in [-30.0f32, -3.0, -0.5, 0.0, 0.7, 4.0, 25.0] {
            let want = (1.0f64 + (x as f64).exp()).ln() as f32;
            assert!((softplus(x) - want).abs() <= 1e-6 * want.abs().max(1.0), "{x}");
        }
    }
}
