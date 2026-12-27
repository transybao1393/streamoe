//! Per-step cost of the structured-output mask on a real tokenizer
//! (no model needed):
//!
//!   cargo run --release -p streammoe-chat-core --example constrain_bench -- ~/models/nemotron-h-30b-a3b nh
//!
//! Builds the vocabulary trie, then runs random walks through the
//! allowed tokens under a few response formats, timing every mask
//! (trie walks and cache hits), and checks that the tokenizer decodes
//! each walk to exactly its tokens' bytes and that the text parses.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use serde_json::{Value, json};
use streammoe_chat_core::constrain::{Constraint, Grammar, Vocab, parse_response_format};
use streammoe_chat_core::sampler::Rng;
use streammoe_chat_core::template::Kind;
use streammoe_chat_core::tok::Tok;

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p) as usize]
}

const USAGE: &str = "\
constrain_bench: the structured-output mask's cost on a model's vocabulary (no weights read)

usage: constrain_bench MODEL_DIR [nh|qwen]
";

fn main() {
    streammoe_chat_core::cli::check(&streammoe_chat_core::cli::Spec {
        name: "constrain_bench",
        usage: USAGE,
        values: &[],
        switches: &[],
        required: &[],
        positional: 2,
    });
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprint!("{USAGE}");
        std::process::exit(2);
    }
    let dir = a.get(1).expect("usage: constrain_bench MODEL_DIR [nh|qwen]");
    let kind = if a.get(2).map(String::as_str) == Some("nh") { Kind::Nemotron } else { Kind::Think };
    let tok = Tok::load(Path::new(dir), kind).expect("tokenizer");
    let t0 = Instant::now();
    let v = Arc::new(Vocab::from_tokenizer(&tok.tok, &[tok.im_end, tok.eos]));
    let excluded = (0..v.len() as i32).filter(|&t| v.bytes(t).is_none()).count();
    println!("vocab {} tokens ({} never allowed), trie {} nodes, built in {:.0} ms", v.len(), excluded, v.nodes(),
             t0.elapsed().as_secs_f64() * 1e3);
    let person = json!({"type": "json_schema", "json_schema": {"name": "p", "strict": true, "schema": {
        "type": "object", "properties": {
            "name": {"type": "string"}, "age": {"type": "integer"},
            "role": {"enum": ["engineer", "manager", "designer"]},
            "skills": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
            "address": {"type": "object", "properties": {"city": {"type": "string"}, "zip": {"type": "string",
                        "maxLength": 10}}, "required": ["city", "zip"], "additionalProperties": false}},
        "required": ["name", "age", "role", "skills", "address"], "additionalProperties": false}}});
    let formats: [(&str, Value); 3] = [
        ("json_object", json!({"type": "json_object"})),
        ("person schema", person),
        ("array of numbers", json!({"type": "json_schema", "json_schema": {"name": "n", "schema":
            {"type": "array", "items": {"anyOf": [{"type": "number"}, {"type": "null"}]}}}})),
    ];
    for (name, f) in formats {
        let g = Arc::new(parse_response_format(&f).unwrap().unwrap());
        let (mut walks, mut hits, mut steps) = (Vec::new(), Vec::new(), 0);
        let mut logits = vec![0f32; v.len()];
        let (mut done, mut parsed) = (0, 0);
        for seed in 0..20u64 {
            let mut rng = Rng::seeded(seed);
            let mut c = Constraint::new(g.clone(), v.clone());
            let mut ids = Vec::new();
            let mut bytes = Vec::new();
            for step in 0..300 {
                // Random logits, so the walk wanders like a sampler would;
                // past 150 steps, prefer short tokens so it ends.
                for (i, l) in logits.iter_mut().enumerate() {
                    *l = rng.next_f32() - if step > 150 { v.bytes(i as i32).map_or(0, |b| b.len()) as f32 } else { 0.0 };
                }
                let before = c.stats();
                c.apply(&mut logits);
                let after = c.stats();
                let ms = after.total_ms - before.total_ms;
                if after.walks > before.walks { walks.push(ms) } else { hits.push(ms) }
                steps += 1;
                let t = streammoe_chat_core::sampler::argmax(&logits) as i32;
                if v.is_end(t) {
                    done += 1;
                    break;
                }
                c.accept(t).expect("an allowed token is accepted");
                ids.push(t);
                bytes.extend_from_slice(v.bytes(t).unwrap());
            }
            let text = tok.decode(&ids).unwrap();
            // (A walk cut off inside a character decodes it as U+FFFD.)
            assert_eq!(text, String::from_utf8_lossy(&bytes), "decode == concatenated token bytes");
            if c.must_end() || c.can_end() {
                assert!(g.matches(&bytes));
                serde_json::from_slice::<Value>(&bytes).expect("parses");
                parsed += 1;
            }
        }
        let n_w = walks.len();
        let n_h = hits.len();
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        println!("{name:>17}: {steps} steps, {done}/20 walks ended, {parsed} complete values parsed; \
                  trie walks {n_w}: mean {:.2} ms, p50 {:.2}, p99 {:.2}, max {:.2}; cache hits {n_h}: mean {:.3} ms",
                 mean(&walks), pct(&mut walks, 0.5), pct(&mut walks, 0.99), pct(&mut walks, 1.0), mean(&hits));
    }
    // The worst state for the walk: inside a free string.
    let g = Arc::new(Grammar::json_object());
    let mut c = Constraint::new(g, v.clone());
    let open: Vec<i32> = tok.encode("{\"text\":\"");
    for &t in &open {
        c.accept(t).unwrap();
    }
    let mut logits = vec![0f32; v.len()];
    let t = Instant::now();
    let n = 20;
    for _ in 0..n {
        let mut c2 = Constraint::new(Arc::new(Grammar::json_object()), v.clone());
        for &t in &open {
            c2.accept(t).unwrap();
        }
        c2.apply(&mut logits);
    }
    let allowed = logits.iter().filter(|l| l.is_finite()).count();
    println!("inside a string (uncached): {:.2} ms per mask, {allowed} tokens allowed",
             t.elapsed().as_secs_f64() * 1e3 / n as f64);
}
