//! Startup banner: the logo (three stacked layers: cold SSD, warm SSD,
//! hot RAM; `docs/media/logo.svg`) on a dark card with the name beside
//! it, the plates dropping into place bottom to top.
//!
//! The card's background is known, so every pixel is anti-aliased: a
//! half-block character holds two pixels (foreground top, background
//! bottom), each the average of 4 x 4 samples.
//!
//! Animated only on a color terminal (about 0.7 s). Piped output,
//! `NO_COLOR`, `TERM=dumb` get one plain line; `STREAMMOE_NO_ANIM=1`
//! draws the last frame without the animation. 24-bit color when
//! `COLORTERM` says so, else the nearest xterm-256 colors (Apple
//! Terminal).

use std::io::{IsTerminal, Write};
use std::time::Duration;

type Rgb = (u8, u8, u8);

/// One plate: colors of its top face and two sides; `c` is the y of
/// the top face's centre in logo units (the SVG's viewBox, 0..120).
struct Plate {
    c: f32,
    top: Rgb,
    left: Rgb,
    right: Rgb,
}

/// Bottom to top, in the dark-theme colors (`logo-dark.svg`).
const PLATES: [Plate; 3] = [
    Plate { c: 90.0, top: (0x8b, 0x90, 0x98), left: (0x6f, 0x74, 0x7c), right: (0x5b, 0x60, 0x68) },
    Plate { c: 66.0, top: (0xc4, 0xc8, 0xce), left: (0x9c, 0xa1, 0xa9), right: (0x86, 0x8b, 0x93) },
    Plate { c: 42.0, top: (0x14, 0xb8, 0xa6), left: (0x0f, 0x9d, 0x8f), right: (0x0b, 0x7f, 0x74) },
];

/// The card, as in `docs/media/social-preview.svg`.
const BG: Rgb = (0x0d, 0x11, 0x17);
const NAME: Rgb = (0xf0, 0xf3, 0xf6);
const DIM: Rgb = (0x9c, 0xa1, 0xa9);
const INFO: Rgb = (0xc4, 0xc8, 0xce);

/// The logo is `PX x PX` square pixels, two per text line: the window
/// `(X0, Y0)` + 96 x 96 logo units.
const PX: usize = 32;
pub const LINES: usize = PX / 2;
const X0: f32 = 12.0;
const Y0: f32 = 21.0;
const UNIT: f32 = 96.0 / PX as f32;
/// Side thickness in logo units: 6 in the SVG, 8 here so the sides
/// stay visible at this size.
const SIDE: f32 = 8.0;
/// Samples per pixel side.
const SS: usize = 4;
/// Card layout in columns: margin, logo, gap, text.
const PAD: usize = 2;
const TEXT: usize = 42;
#[allow(dead_code)]
pub const WIDTH: usize = PAD + PX + PAD + TEXT;

const FRAME: Duration = Duration::from_millis(40);
/// Plate `k` starts dropping at `k * STAGGER` seconds, for `DROP` s.
const STAGGER: f32 = 0.16;
const DROP: f32 = 0.24;
const END: f32 = 2.0 * STAGGER + DROP;
/// How far above its place a plate starts, in logo units.
const FALL: f32 = 36.0;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mode {
    TrueColor,
    Ansi256,
}

fn inside(x: f32, y: f32, poly: &[(f32, f32)]) -> bool {
    let mut hit = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let ((xi, yi), (xj, yj)) = (poly[i], poly[j]);
        if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi {
            hit = !hit;
        }
        j = i;
    }
    hit
}

/// The color at `(x, y)` of a plate whose top-face centre is at `c`.
fn plate_at(p: &Plate, c: f32, x: f32, y: f32) -> Option<Rgb> {
    let top = [(60.0, c - 18.0), (96.0, c), (60.0, c + 18.0), (24.0, c)];
    let left = [(24.0, c), (60.0, c + 18.0), (60.0, c + 18.0 + SIDE), (24.0, c + SIDE)];
    let right = [(60.0, c + 18.0), (96.0, c), (96.0, c + SIDE), (60.0, c + 18.0 + SIDE)];
    if inside(x, y, &top) {
        Some(p.top)
    } else if inside(x, y, &left) {
        Some(p.left)
    } else if inside(x, y, &right) {
        Some(p.right)
    } else {
        None
    }
}

/// Each plate's vertical offset at time `t`, `None` before it starts.
fn offsets(t: f32) -> [Option<f32>; 3] {
    std::array::from_fn(|k| {
        let start = k as f32 * STAGGER;
        (t >= start).then(|| {
            let p = ((t - start) / DROP).min(1.0);
            -FALL * (1.0 - p).powi(3)
        })
    })
}

/// The `PX x PX` pixels at time `t`, each the mean of `SS x SS`
/// samples; later (higher) plates draw over earlier ones.
fn pixels(t: f32) -> Vec<Rgb> {
    let off = offsets(t);
    let mut px = Vec::with_capacity(PX * PX);
    for j in 0..PX {
        for i in 0..PX {
            let mut sum = [0u32; 3];
            for sj in 0..SS {
                for si in 0..SS {
                    let x = X0 + (i as f32 + (si as f32 + 0.5) / SS as f32) * UNIT;
                    let y = Y0 + (j as f32 + (sj as f32 + 0.5) / SS as f32) * UNIT;
                    let mut c = BG;
                    for (k, p) in PLATES.iter().enumerate() {
                        if let Some(hit) = off[k].and_then(|dy| plate_at(p, p.c + dy, x, y)) {
                            c = hit;
                        }
                    }
                    sum[0] += c.0 as u32;
                    sum[1] += c.1 as u32;
                    sum[2] += c.2 as u32;
                }
            }
            let n = (SS * SS) as u32;
            px.push(((sum[0] / n) as u8, (sum[1] / n) as u8, (sum[2] / n) as u8));
        }
    }
    px
}

fn dist(a: Rgb, b: Rgb) -> i32 {
    let d = |x: u8, y: u8| (x as i32 - y as i32).pow(2);
    d(a.0, b.0) + d(a.1, b.1) + d(a.2, b.2)
}

/// The nearest xterm-256 color: the 6x6x6 cube or the 24-step gray
/// ramp, whichever is closer.
fn rgb256(c: Rgb) -> u8 {
    const LEVELS: [u8; 6] = [0, 95, 135, 175, 215, 255];
    let near = |v: u8| (0..6).min_by_key(|&i| (LEVELS[i] as i32 - v as i32).abs()).unwrap();
    let (r, g, b) = (near(c.0), near(c.1), near(c.2));
    let cube = (LEVELS[r], LEVELS[g], LEVELS[b]);
    let avg = (c.0 as i32 + c.1 as i32 + c.2 as i32) / 3;
    let k = ((avg - 8 + 5) / 10).clamp(0, 23);
    let g8 = (8 + 10 * k) as u8;
    if dist(c, (g8, g8, g8)) < dist(c, cube) {
        232 + k as u8
    } else {
        (16 + 36 * r + 6 * g + b) as u8
    }
}

/// Writes text runs with colors, emitting an escape only on change.
struct Line {
    s: String,
    mode: Mode,
    fg: Option<Rgb>,
    bg: Option<Rgb>,
}

impl Line {
    fn new(mode: Mode) -> Self {
        Line { s: String::new(), mode, fg: None, bg: None }
    }
    fn color(&mut self, layer: u8, c: Rgb) {
        let cur = if layer == 38 { &mut self.fg } else { &mut self.bg };
        if *cur == Some(c) {
            return;
        }
        *cur = Some(c);
        self.s += &match self.mode {
            Mode::TrueColor => format!("\x1b[{layer};2;{};{};{}m", c.0, c.1, c.2),
            Mode::Ansi256 => format!("\x1b[{layer};5;{}m", rgb256(c)),
        };
    }
    fn push(&mut self, fg: Rgb, bg: Rgb, text: &str) {
        self.color(38, fg);
        self.color(48, bg);
        self.s += text;
    }
    fn end(mut self) -> String {
        self.s += "\x1b[0m";
        self.s
    }
}

/// `text` cut or padded to exactly `w` columns.
fn fit(text: &str, w: usize) -> String {
    let n = text.chars().count();
    if n > w {
        text.chars().take(w - 1).chain(['…']).collect()
    } else {
        format!("{text}{}", " ".repeat(w - n))
    }
}

/// One frame as `LINES` text lines, each `WIDTH` columns: the logo,
/// and beside it the name and `info` lines once every plate has landed.
pub fn frame(t: f32, mode: Mode, info: &[String]) -> Vec<String> {
    let px = pixels(t);
    let landed = t >= END;
    let pad = " ".repeat(PAD);
    (0..LINES)
        .map(|r| {
            let mut l = Line::new(mode);
            l.push(NAME, BG, &pad);
            for i in 0..PX {
                l.push(px[2 * r * PX + i], px[(2 * r + 1) * PX + i], "▀");
            }
            l.push(NAME, BG, &pad);
            let (text, fg, bold) = match r {
                5 if landed => ("streamoe", NAME, true),
                6 if landed => ("Big models. Small machines. Hard limits.", DIM, false),
                _ => match r.checked_sub(8).and_then(|k| info.get(k)) {
                    Some(s) if landed => (s.as_str(), INFO, false),
                    _ => ("", INFO, false),
                },
            };
            if bold {
                l.s += "\x1b[1m";
            }
            l.push(fg, BG, &fit(text, TEXT));
            if bold {
                // Reset bold only; colors are reset at the end.
                l.s += "\x1b[22m";
            }
            l.end()
        })
        .collect()
}

fn color_mode() -> Option<Mode> {
    let env = |k: &str| std::env::var(k).unwrap_or_default();
    if !std::io::stdout().is_terminal() || std::env::var_os("NO_COLOR").is_some() || env("TERM") == "dumb" {
        return None;
    }
    let ct = env("COLORTERM");
    Some(if ct.contains("truecolor") || ct.contains("24bit") { Mode::TrueColor } else { Mode::Ansi256 })
}

/// Print the banner with up to 4 `info` lines (version, address, …)
/// beside the logo; one plain line when stdout is not a color terminal.
pub fn show(info: &[String]) {
    let Some(mode) = color_mode() else {
        println!("streamoe · {}", info.join(" · "));
        return;
    };
    let animate = std::env::var_os("STREAMMOE_NO_ANIM").is_none();
    let mut out = std::io::stdout().lock();
    let steps = if animate { (END / FRAME.as_secs_f32()).ceil() as usize } else { 0 };
    let _ = write!(out, "\x1b[?25l");
    for f in 0..=steps {
        let t = if f == steps { END } else { f as f32 * FRAME.as_secs_f32() };
        if f > 0 {
            let _ = write!(out, "\x1b[{LINES}A");
        }
        for line in frame(t, mode, info) {
            let _ = writeln!(out, "{line}");
        }
        let _ = out.flush();
        if f < steps {
            std::thread::sleep(FRAME);
        }
    }
    let _ = writeln!(out, "\x1b[?25h");
    let _ = out.flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn visible(s: &str) -> String {
        let mut out = String::new();
        let mut esc = false;
        for ch in s.chars() {
            match (esc, ch) {
                (false, '\x1b') => esc = true,
                (false, _) => out.push(ch),
                (true, 'm') => esc = false,
                _ => {}
            }
        }
        out
    }

    #[test]
    fn landed_logo_shows_each_top_face_on_the_card() {
        let px = pixels(END);
        assert!(px.contains(&BG));
        for p in &PLATES {
            assert!(px.contains(&p.top), "{:?} missing from the landed logo", p.top);
            // Sides are 2 pixels thick: some pixel is close to the color.
            for c in [p.left, p.right] {
                assert!(px.iter().any(|&q| dist(q, c) < 300), "{c:?} side missing");
            }
        }
    }

    #[test]
    fn plates_land_in_order() {
        assert_eq!(offsets(0.0).iter().filter(|o| o.is_some()).count(), 1);
        assert!(offsets(STAGGER).iter().take(2).all(Option::is_some));
        assert!(offsets(END).iter().all(|o| *o == Some(0.0)));
        // The hot (top) plate is still falling just before the end.
        assert!(offsets(END - FRAME.as_secs_f32())[2].unwrap() < 0.0);
    }

    #[test]
    fn every_frame_is_a_fixed_card() {
        let info = vec!["v1".to_string(), "x".repeat(100)];
        for t in [0.0, 0.3, END] {
            let f = frame(t, Mode::TrueColor, &info);
            assert_eq!(f.len(), LINES);
            for line in &f {
                assert_eq!(visible(line).chars().count(), WIDTH, "{:?}", visible(line));
            }
        }
        assert!(!frame(0.3, Mode::Ansi256, &info).concat().contains("streamoe"));
        let last = frame(END, Mode::Ansi256, &info).concat();
        assert!(last.contains("streamoe") && last.contains("v1") && last.contains('…'));
    }

    #[test]
    fn rgb256_uses_cube_and_gray_ramp() {
        assert_eq!(rgb256((0, 0, 0)), 16);
        assert_eq!(rgb256((255, 255, 255)), 231);
        assert_eq!(rgb256((255, 0, 0)), 196);
        assert_eq!(rgb256((128, 128, 128)), 244);
    }
}
