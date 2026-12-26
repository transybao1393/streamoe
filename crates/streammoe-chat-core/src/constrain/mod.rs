//! Structured output: the answer constrained to JSON, any object
//! (`json_object`) or one that validates against a JSON schema
//! (`json_schema`).
//!
//! - [`Grammar`]: a schema compiled into a grammar (the supported
//!   subset is [`schema::SUPPORTED`]; [`parse_response_format`] reads
//!   OpenAI's `response_format`).
//! - [`Vocab`]: the tokenizer's tokens as byte strings
//!   ([`token_bytes`]; byte-fallback tokens and tokens holding part of
//!   a UTF-8 character are their raw bytes), in a trie. Built once per
//!   tokenizer.
//! - [`Grammar::tool_calls`]: tool calls in the Qwen3.x /
//!   Nemotron-3-Nano XML format, each call's arguments under its
//!   tool's parameter schema (`crate::tools` plans and parses them).
//! - [`Constraint`]: one answer's recognizer state. Per step,
//!   [`Constraint::apply`] sets the logit of every token that would
//!   break the JSON to −∞ (end-of-answer tokens only once the value is
//!   complete), then the caller samples as usual (penalties, bias,
//!   temperature, top-k / top-p / min-p see only allowed tokens) and
//!   feeds the token back with [`Constraint::accept`].
//!
//! The recognizer is a pushdown automaton over bytes (`machine.rs`);
//! the mask walks the vocabulary trie with it, skipping a refused
//! byte's whole subtree, and is cached by recognizer state (inside a
//! string the state repeats). The text it accepts has at most 32
//! whitespace bytes between two JSON tokens (none after the value, none
//! between a key and its colon), properties come in the schema's order,
//! numbers have at most 16 integer, 16 fraction and 2 exponent digits,
//! and additional properties are never written.
//!
//! ```
//! use streammoe_chat_core::constrain::{Constraint, Grammar, Vocab};
//! use std::sync::Arc;
//!
//! let schema = serde_json::json!({"type": "object", "properties": {
//!     "ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": false});
//! let g = Arc::new(Grammar::from_schema(&schema, true).unwrap());
//! assert!(g.matches(br#"{"ok":true}"#) && !g.matches(br#"{"ok":1}"#));
//!
//! // Tokens: 0 `{"ok":`, 1 `true`, 2 `}`, 3 `x`; 4 ends the answer.
//! let toks = ["{\"ok\":", "true", "}", "x", ""].map(|s| Some(s.as_bytes().to_vec()));
//! let v = Arc::new(Vocab::new(toks.to_vec(), &[4]));
//! let mut c = Constraint::new(g, v);
//! let mut logits = vec![0.0f32; 5];
//! c.apply(&mut logits);
//! assert_eq!(logits.iter().map(|l| l.is_finite()).collect::<Vec<_>>(), [true, false, false, false, false]);
//! for t in [0, 1, 2] { c.accept(t).unwrap(); }
//! assert!(c.must_end());
//! ```

mod machine;
pub mod schema;
mod vocab;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use serde_json::Value;

pub use schema::{CallStart, Grammar, SchemaError, ToolSpec, raw_string_param};
pub use vocab::{Vocab, token_bytes};

use machine::{Machine, State};
use vocab::Walk;

/// Masks kept per answer, by recognizer state.
const CACHE: usize = 64;

/// OpenAI's `response_format` (or `None` / `{"type": "text"}`): the
/// grammar the answer must follow, or `None` for free text.
///
/// - `{"type": "json_object"}`: any JSON object (with a `schema` beside
///   it, as llama.cpp accepts: that schema, not strict).
/// - `{"type": "json_schema", "json_schema": {"name", "schema",
///   "strict"}}`: the schema; with `strict: true` an unsupported keyword
///   is an error, else it is ignored.
pub fn parse_response_format(v: &Value) -> Result<Option<Grammar>, SchemaError> {
    let e = |path: &str, m: &str| SchemaError { path: path.into(), message: m.into() };
    if v.is_null() {
        return Ok(None);
    }
    if !v.is_object() {
        return Err(e("", "response_format must be an object"));
    }
    match v["type"].as_str() {
        None => Err(e("/type", "response_format.type is required (text, json_object or json_schema)")),
        Some("text") => Ok(None),
        Some("json_object") => match &v["schema"] {
            Value::Null => Ok(Some(Grammar::json_object())),
            s => Grammar::from_schema(s, false).map(Some).map_err(|x| SchemaError { path: format!("/schema{}", x.path), ..x }),
        },
        Some("json_schema") => {
            let js = &v["json_schema"];
            if !js.is_object() {
                return Err(e("/json_schema", "json_schema must be an object with a schema"));
            }
            let strict = match &js["strict"] {
                Value::Null => false,
                Value::Bool(b) => *b,
                _ => return Err(e("/json_schema/strict", "strict must be a boolean")),
            };
            let s = &js["schema"];
            if s.is_null() {
                return Err(e("/json_schema/schema", "json_schema.schema is required"));
            }
            Grammar::from_schema(s, strict).map(Some)
                .map_err(|x| SchemaError { path: format!("/json_schema/schema{}", x.path), ..x })
        }
        Some(t) => Err(e("/type", &format!("response_format type {t:?} is not supported (text, json_object, json_schema)"))),
    }
}

/// The mask's cost over an answer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    /// Masks applied.
    pub steps: u64,
    /// Of which computed by walking the trie (the rest came from the
    /// cache).
    pub walks: u64,
    /// Time in [`Constraint::apply`], ms.
    pub total_ms: f64,
    /// The slowest step, ms.
    pub max_ms: f64,
}

/// A token the constraint refuses ([`Constraint::accept`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Refused(pub i32);

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "token {} breaks the response format", self.0)
    }
}

/// One answer under a grammar.
pub struct Constraint {
    g: Arc<Grammar>,
    v: Arc<Vocab>,
    m: Machine,
    walk: Walk,
    cache: HashMap<State, Arc<[u64]>>,
    stats: Stats,
}

impl Constraint {
    /// At the answer's start.
    pub fn new(g: Arc<Grammar>, v: Arc<Vocab>) -> Self {
        let m = Machine::new(&g);
        Self { g, v, m, walk: Walk::default(), cache: HashMap::new(), stats: Stats::default() }
    }

    /// The allowed tokens now, as a bitset over token ids (bit `t % 64`
    /// of word `t / 64`).
    pub fn allowed(&mut self) -> Arc<[u64]> {
        if let Some(m) = self.cache.get(&self.m.state) {
            return m.clone();
        }
        let mut bits = vec![0u64; self.v.len().div_ceil(64)];
        self.v.walk(&self.g, &self.m.state, &mut self.walk, &mut bits);
        if self.m.state.can_end(&self.g) {
            for &t in self.v.ends() {
                if let Some(w) = bits.get_mut((t >> 6) as usize) {
                    *w |= 1 << (t & 63);
                }
            }
        }
        self.stats.walks += 1;
        let bits: Arc<[u64]> = bits.into();
        if self.cache.len() >= CACHE {
            self.cache.clear();
        }
        self.cache.insert(self.m.state.clone(), bits.clone());
        bits
    }

    /// Set every refused token's logit to −∞ (and every logit past the
    /// vocabulary). At least one token stays allowed while the answer
    /// can go on.
    pub fn apply(&mut self, logits: &mut [f32]) {
        let t0 = Instant::now();
        let bits = self.allowed();
        for (w, chunk) in logits.chunks_mut(64).enumerate() {
            let word = bits.get(w).copied().unwrap_or(0);
            if word == u64::MAX {
                continue;
            }
            for (j, l) in chunk.iter_mut().enumerate() {
                if word >> j & 1 == 0 {
                    *l = f32::NEG_INFINITY;
                }
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        self.stats.steps += 1;
        self.stats.total_ms += ms;
        self.stats.max_ms = self.stats.max_ms.max(ms);
    }

    /// Advance past token `t` (an end token: only once the value is
    /// complete). A refused token leaves the state as it was.
    pub fn accept(&mut self, t: i32) -> Result<(), Refused> {
        if self.v.is_end(t) {
            return if self.can_end() { Ok(()) } else { Err(Refused(t)) };
        }
        let bytes = self.v.bytes(t).ok_or(Refused(t))?;
        let mut m = Machine::at(self.m.state.clone());
        if bytes.iter().all(|&b| m.push(&self.g, b)) {
            self.m = m;
            Ok(())
        } else {
            Err(Refused(t))
        }
    }

    /// The text so far is a complete value: an end token is allowed.
    pub fn can_end(&self) -> bool {
        self.m.state.can_end(&self.g)
    }

    /// Nothing but the end may follow: the answer is complete.
    pub fn must_end(&self) -> bool {
        self.m.state.must_end(&self.g)
    }

    /// Advance past `bytes` (text the model wrote before the constraint
    /// started, such as the rest of the token that opened a tool call).
    /// `false`, and the state unchanged, if the grammar refuses them.
    pub fn accept_bytes(&mut self, bytes: &[u8]) -> bool {
        let mut m = Machine::at(self.m.state.clone());
        if bytes.iter().all(|&b| m.push(&self.g, b)) {
            self.m = m;
            true
        } else {
            false
        }
    }

    /// What the masks cost so far.
    pub fn stats(&self) -> Stats {
        self.stats
    }
}
