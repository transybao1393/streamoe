//! nhdump <model dir> <ids file: comma-separated> <decode N> <out.bin> [cap GiB]
//!
//! Token by token over the prompt (every row's logits), then N greedy
//! decode tokens, then a fresh `eval_prompt` over the prompt (its last
//! row). Writes rows as f32 little-endian: [prompt rows][decode rows]
//! [eval_prompt last row]; prints the greedy tokens.
use std::io::Write;
use std::path::Path;

use streammoe::{Ctx, OpenConfig};

fn put(l: &[f32], out: &mut std::fs::File) {
    let b: Vec<u8> = l.iter().flat_map(|x| x.to_le_bytes()).collect();
    out.write_all(&b).unwrap();
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let model = Path::new(&a[1]);
    let ids: Vec<i32> =
        std::fs::read_to_string(&a[2]).unwrap().trim().split(',').map(|s| s.trim().parse().unwrap()).collect();
    let ndec: usize = a[3].parse().unwrap();
    let cap: f64 = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(4.0);
    let art = model.join("artifacts");
    let cfg = OpenConfig { n_ctx: 4096, mem_cap: Some((cap * (1u64 << 30) as f64) as u64), ..OpenConfig::default() };
    let mut ctx = Ctx::open_with(
        &art.join("model_weights.bin"),
        &art.join("model_weights.json"),
        &art.join("vocab.bin"),
        &model.join("root"),
        false,
        &cfg,
    )
    .expect("open");
    let v = ctx.n_vocab();
    let mut out = std::fs::File::create(&a[4]).unwrap();
    let mut logits = vec![0.0f32; v];
    for (p, &t) in ids.iter().enumerate() {
        ctx.eval_token(t, p, 0, &mut logits).unwrap();
        put(&logits, &mut out);
    }
    let mut toks = vec![];
    for k in 0..ndec {
        let tok = logits.iter().enumerate().fold((0usize, f32::MIN), |m, (i, &x)| if x > m.1 { (i, x) } else { m }).0;
        toks.push(tok as i32);
        ctx.eval_token(tok as i32, ids.len() + k, 0, &mut logits).unwrap();
        put(&logits, &mut out);
    }
    ctx.memory_clear();
    ctx.eval_prompt(&ids, 0, 0, &mut logits).unwrap();
    put(&logits, &mut out);
    println!("vocab {v} prompt {} greedy {:?}", ids.len(), toks);
}
