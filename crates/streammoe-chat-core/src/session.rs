//! `engine` feature: [`Session`], one conversation on a model, for a
//! program that embeds streammoe.
//!
//! ```no_run
//! use streammoe_chat_core::session::{Params, Session, SessionConfig};
//! use streammoe_chat_core::template::{Message, Role};
//!
//! let mut s = Session::open("/Users/me/models/nemotron-h-30b-a3b",
//!                           SessionConfig { cap_gib: Some(4.0), n_ctx: 8192, ..Default::default() })?;
//! let mut messages = vec![Message::new(Role::User, "What is the capital of France?")];
//! let out = s.chat(&messages, &Params { temperature: 0.7, ..Default::default() }, |delta| print!("{delta}"))?;
//! messages.push(Message::new(Role::Assistant, out.text.clone()));
//! // The next turn prefills only the new message.
//! messages.push(Message::new(Role::User, "And of Italy?"));
//! let out = s.chat(&messages, &Params::default(), |delta| print!("{delta}"))?;
//! assert!(out.cached_tokens > 0);
//! # Ok::<(), streammoe_chat_core::session::Error>(())
//! ```
//!
//! A session owns the `Ctx`, the tokenizer and one [`Sequence`]: each
//! call renders the chat template, reuses what the sequence holds (the
//! earlier turns, a checkpoint along a long prompt, a state saved on
//! disk), prefills the rest and decodes with an [`Answer`] (sampling,
//! stop strings, `response_format`, cancellation), splitting a think
//! block into reasoning. streammoe-serve runs the same [`Sequence`] and
//! [`Answer`] for each of its slots.
//!
//! Tool calling: put the tools in [`Params::tools`] (and a
//! [`Params::tool_choice`]); the answer's calls come back in
//! [`Output::tool_calls`] (finish [`Finish::ToolCalls`]). Run them,
//! append [`Message::calls`] and a [`Message::tool_result`] per call,
//! and call [`Session::chat`] again:
//!
//! ```no_run
//! # use streammoe_chat_core::session::{Params, Session, SessionConfig};
//! # use streammoe_chat_core::template::{Message, Role};
//! use streammoe_chat_core::tools::Tool;
//! # let mut s = Session::open("/m", SessionConfig::default())?;
//! let add = Tool::function("add", "Add two integers.", serde_json::json!({"type": "object",
//!     "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}));
//! let p = Params { tools: vec![add], ..Params::greedy() };
//! let mut messages = vec![Message::new(Role::User, "What is 17 + 25?")];
//! loop {
//!     let out = s.chat(&messages, &p, |_| ())?;
//!     if out.tool_calls.is_empty() {
//!         println!("{}", out.text);
//!         break;
//!     }
//!     messages.push(Message::calls(out.text.clone(), out.tool_calls.clone()));
//!     for c in &out.tool_calls {
//!         let a: serde_json::Value = serde_json::from_str(&c.arguments).unwrap();
//!         let sum = a["a"].as_i64().unwrap() + a["b"].as_i64().unwrap();
//!         messages.push(Message::tool_result(c.id.clone(), sum.to_string()));
//!     }
//! }
//! # Ok::<(), streammoe_chat_core::session::Error>(())
//! ```

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use streammoe::riir::VARIANT;
use streammoe::{Ctx, KvFormat, OpenConfig};

use crate::answer::{Answer, Finish};
use crate::cache::DiskCache;
use crate::constrain::{Constraint, Grammar, Vocab};
use crate::engine::cache_identity;
use crate::reuse::{self, Ckpts};
use crate::sampler;
use crate::sequence::{How, Sequence};
use crate::stop::Reasoning;
use crate::template::{self, Kind, Message};
use crate::tok::Tok;
use crate::tools::{self, CallParser, Event, Tool, ToolCall, ToolChoice};

const GIB: f64 = (1u64 << 30) as f64;

/// How to open a [`Session`]. The defaults are streammoe-serve's with
/// one slot.
#[derive(Clone, Debug)]
pub struct SessionConfig {
    /// Hard memory cap, GiB (`None`: no cap).
    pub cap_gib: Option<f64>,
    /// Context length, tokens (prompt plus answer).
    pub n_ctx: usize,
    /// Expert bits: 4 reads `root/`, 3 `root-3bit/`.
    pub precision: u32,
    /// KV cache format.
    pub kv: KvFormat,
    /// Experts read ahead per layer (`None`: 2 for Nemotron-H, 4 for
    /// Qwen3-Next / Qwen3.8, else 6).
    pub prefetch: Option<usize>,
    /// Checkpoint each prompt's end (a repeated or regenerated prompt
    /// needs no prefill).
    pub checkpoint: bool,
    /// Also checkpoint 64–320 tokens before a prompt's end (`None`: on
    /// for Nemotron-H, whose checkpoints are small).
    pub prefix_checkpoint: Option<bool>,
    /// Also checkpoint a long prompt every this many tokens, as many as
    /// 1/16 of the cap holds (`None`: 4096 for Nemotron-H, else off; 0:
    /// off).
    pub checkpoint_every: Option<usize>,
    /// Save long prompts' states here and reuse them, also in a later
    /// process.
    pub cache_dir: Option<PathBuf>,
    /// `cache_dir`'s size limit, GiB.
    pub cache_gib: f64,
    /// Open a think block by default ([`Params::think`] overrides).
    pub think: bool,
    /// The chat template (`None`: from the engine's model).
    pub kind: Option<Kind>,
    /// Print what the session does (reuse, checkpoints, cache) to stderr.
    pub verbose: bool,
    /// The engine settings to start from; the fields above replace
    /// theirs (`n_ctx`, `mem_cap`, `kv_format`, `max_checkpoints`,
    /// `prefetch_experts`, one request).
    pub engine: OpenConfig,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            cap_gib: None,
            n_ctx: 8192,
            precision: 4,
            kv: KvFormat::F32,
            prefetch: None,
            checkpoint: true,
            prefix_checkpoint: None,
            checkpoint_every: None,
            cache_dir: None,
            cache_gib: 8.0,
            think: false,
            kind: None,
            verbose: false,
            engine: OpenConfig::default(),
        }
    }
}

/// One request's settings: sampling, length, stop strings, thinking,
/// structured output, cancellation.
#[derive(Clone, Debug)]
pub struct Params {
    /// 0 is greedy.
    pub temperature: f32,
    /// 0 keeps every token.
    pub top_k: usize,
    /// 1 keeps every token.
    pub top_p: f32,
    /// 0 keeps every token.
    pub min_p: f32,
    /// OpenAI's presence penalty.
    pub presence_penalty: f32,
    /// OpenAI's frequency penalty.
    pub frequency_penalty: f32,
    /// Added to a token's logit.
    pub logit_bias: Vec<(i32, f32)>,
    /// Seed of the random stream (`None`: from the clock).
    pub seed: Option<u64>,
    /// At most this many answer tokens (`None`: the rest of the context).
    pub max_tokens: Option<usize>,
    /// The answer ends before the first of these (never in its text).
    pub stop: Vec<String>,
    /// Open a think block (`None`: [`SessionConfig::think`]).
    pub think: Option<bool>,
    /// Structured output: the answer follows this grammar
    /// ([`crate::constrain::parse_response_format`],
    /// [`Grammar::from_schema`]).
    pub format: Option<Arc<Grammar>>,
    /// Another thread may set this to end the answer.
    pub cancel: Option<Arc<AtomicBool>>,
    /// Functions the model may call ([`crate::tools`]; not with
    /// `format`).
    pub tools: Vec<Tool>,
    /// Whether and which tools to call (default: auto).
    pub tool_choice: ToolChoice,
    /// More than one call per answer (default: on).
    pub parallel_tool_calls: bool,
}

impl Default for Params {
    /// [`sampler::Params::default`]'s sampling, no limits.
    fn default() -> Self {
        let s = sampler::Params::default();
        Self {
            temperature: s.temperature,
            top_k: s.top_k,
            top_p: s.top_p,
            min_p: s.min_p,
            presence_penalty: s.presence_penalty,
            frequency_penalty: s.frequency_penalty,
            logit_bias: s.logit_bias,
            seed: s.seed,
            max_tokens: None,
            stop: Vec::new(),
            think: None,
            format: None,
            cancel: None,
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            parallel_tool_calls: true,
        }
    }
}

impl Params {
    /// Greedy decoding (temperature 0), the rest default.
    pub fn greedy() -> Self {
        Self { temperature: 0.0, ..Self::default() }
    }

    /// The sampler's part.
    pub fn sampling(&self) -> sampler::Params {
        sampler::Params {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            logit_bias: self.logit_bias.clone(),
            seed: self.seed,
        }
    }
}

/// A piece of the answer, as it streams.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Delta<'a> {
    /// The answer's text.
    Content(&'a str),
    /// The think block's text (the answer started inside one).
    Reasoning(&'a str),
    /// A tool call starts.
    ToolCall {
        /// Its index among the answer's calls.
        index: usize,
        /// Its id.
        id: &'a str,
        /// The function.
        name: &'a str,
    },
    /// More of a call's arguments (JSON text).
    ToolArgs {
        /// The call's index.
        index: usize,
        /// The next piece.
        json: &'a str,
    },
}

impl Delta<'_> {
    /// Its text (reasoning or content; "" for a tool-call piece).
    pub fn text(&self) -> &str {
        match self {
            Delta::Content(t) | Delta::Reasoning(t) => t,
            Delta::ToolCall { .. } | Delta::ToolArgs { .. } => "",
        }
    }
}

impl fmt::Display for Delta<'_> {
    /// The text, reasoning or content.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.text())
    }
}

/// What the `on_delta` callback returns: go on or stop the answer.
/// `()` goes on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    /// Keep decoding.
    Continue,
    /// End the answer now ([`Finish::Cancelled`]).
    Stop,
}

impl From<()> for Flow {
    fn from(_: ()) -> Self {
        Flow::Continue
    }
}

/// A finished answer.
#[derive(Clone, Debug)]
pub struct Output {
    /// The answer's text (after the think block, if any).
    pub text: String,
    /// The think block's text, when the answer started inside one.
    pub reasoning: Option<String>,
    /// The tool calls the answer made ([`Finish::ToolCalls`]); `text`
    /// is what it wrote before them.
    pub tool_calls: Vec<ToolCall>,
    /// Why it ended.
    pub finish: Finish,
    /// Prompt tokens.
    pub prompt_tokens: usize,
    /// Of which reused (not prefilled).
    pub cached_tokens: usize,
    /// Where the reused tokens came from.
    pub reuse: How,
    /// Answer tokens.
    pub completion_tokens: usize,
    /// Time prefilling the new prompt tokens, ms.
    pub prefill_ms: f64,
    /// Time decoding the answer, ms.
    pub decode_ms: f64,
}

impl Output {
    /// Prompt tokens prefilled.
    pub fn prefilled_tokens(&self) -> usize {
        self.prompt_tokens - self.cached_tokens
    }

    /// Decode speed, tokens per second.
    pub fn decode_tok_s(&self) -> f64 {
        self.completion_tokens as f64 / (self.decode_ms / 1e3).max(1e-9)
    }
}

/// A [`Session`] error.
#[derive(Debug)]
pub enum Error {
    /// The model folder, its tokenizer or the engine did not open.
    Open(String),
    /// The prompt is empty or does not fit the context.
    Prompt(String),
    /// An evaluation failed (the session is empty afterwards).
    Engine(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Open(e) => write!(f, "open: {e}"),
            Error::Prompt(e) => write!(f, "prompt: {e}"),
            Error::Engine(e) => write!(f, "engine: {e}"),
        }
    }
}

impl std::error::Error for Error {}

/// One conversation on a model: the `Ctx`, its tokenizer and one
/// [`Sequence`].
pub struct Session {
    ctx: Ctx,
    tok: Tok,
    kind: Kind,
    seq: Sequence,
    vocab: Option<Arc<Vocab>>,
    think: bool,
    n_ctx: usize,
    verbose: bool,
}

/// Checkpoint settings for `cfg` and the model: `(end, prefix,
/// every)`. Nemotron-H's checkpoints hold its Mamba state only (48 MiB
/// at any length), so the prefix and interval ones are on there.
fn checkpoint_defaults(cfg: &SessionConfig, nh: bool) -> (bool, bool, usize) {
    let end = cfg.checkpoint;
    let prefix = end && cfg.prefix_checkpoint.unwrap_or(nh);
    let every = if end { cfg.checkpoint_every.unwrap_or(if nh { 4096 } else { 0 }) } else { 0 };
    (end, prefix, every)
}

impl Session {
    /// Open the model folder `model` (its `artifacts/`, `root/` or
    /// `root-3bit/`, and tokenizer), as streammoe-serve does with one
    /// slot. When the checkpoints do not fit the cap it opens with
    /// fewer (interval ones halved, then the prefix one, then the end
    /// one), as serve does.
    pub fn open(model: impl AsRef<Path>, cfg: SessionConfig) -> Result<Self, Error> {
        let model = model.as_ref();
        let name = VARIANT.name;
        let nh = name.contains("Nemotron");
        let kind = cfg.kind.unwrap_or_else(|| Kind::for_model_name(name));
        let art = model.join("artifacts");
        let root = model.join(if cfg.precision == 3 { "root-3bit" } else { "root" });
        for p in [&art, &root] {
            if !p.is_dir() {
                return Err(Error::Open(format!("{} not found", p.display())));
            }
        }
        let tok = Tok::load(model, kind).map_err(Error::Open)?;
        let mem_cap = cfg.cap_gib.map(|g| (g * GIB) as u64);
        let (end, prefix, every) = checkpoint_defaults(&cfg, nh);
        let (interval, _) = reuse::interval_plan(cfg.n_ctx, every, mem_cap, Ctx::checkpoint_slot_size(cfg.n_ctx));
        let prefetch = cfg.prefetch.unwrap_or(if nh {
            2
        } else if name.starts_with("Qwen3-Next") || name.starts_with("Qwen3-Coder-Next") || name.starts_with("Qwen3.8")
            || name.starts_with("Qwen4")
        {
            4
        } else {
            6
        });
        let mut oc = OpenConfig {
            n_ctx: cfg.n_ctx,
            mem_cap,
            kv_format: cfg.kv,
            max_checkpoints: end as usize + prefix as usize + interval,
            max_requests: 1,
            max_decode_tokens: 1,
            prefetch_experts: Some(prefetch),
            ..cfg.engine.clone()
        };
        let open = |oc: &OpenConfig| Ctx::open_with(&art.join("model_weights.bin"), &art.join("model_weights.json"),
                                                    &art.join("vocab.bin"), &root, false, oc);
        let say = |m: String| {
            if cfg.verbose {
                eprintln!("[session] {m}");
            }
        };
        let (mut end, mut prefix, mut interval) = (end, prefix, interval);
        let mut opened = open(&oc);
        while interval > 0 {
            match opened {
                Err(e) => {
                    let fewer = interval / 2;
                    say(format!("open with {interval} interval checkpoints failed ({e}): trying {fewer}"));
                    interval = fewer;
                    oc.max_checkpoints = end as usize + prefix as usize + interval;
                    opened = open(&oc);
                }
                Ok(_) => break,
            }
        }
        if opened.is_err() && prefix {
            say("open with a prefix checkpoint failed: opening with the prompt checkpoint only".into());
            prefix = false;
            oc.max_checkpoints = end as usize;
            opened = open(&oc);
        }
        if opened.is_err() && end {
            say("open with a prompt checkpoint failed: opening without".into());
            (end, prefix) = (false, false);
            oc.max_checkpoints = 0;
            opened = open(&oc);
        }
        let ctx = opened.map_err(|e| Error::Open(e.to_string()))?;
        let stride = reuse::stride_for(cfg.n_ctx, every.div_ceil(reuse::INTERVAL_ALIGN) * reuse::INTERVAL_ALIGN,
                                       interval);
        let cache = match &cfg.cache_dir {
            Some(d) => {
                let id = cache_identity(&ctx, &art, cfg.precision, cfg.kv);
                let c = DiskCache::open(d, (cfg.cache_gib * GIB) as u64, &id)
                    .map_err(|e| Error::Open(format!("cache_dir {}: {e}", d.display())))?;
                Some(c)
            }
            None => None,
        };
        say(format!("{name}: ctx {}, cap {:?} GiB, checkpoints end {end} prefix {prefix} interval {interval} \
                     (every {stride}), cache {}", cfg.n_ctx, cfg.cap_gib, cache.is_some()));
        let log = cfg.verbose.then(|| "[session]".to_string());
        let seq = Sequence::new(0, Ckpts { end, prefix, interval, stride }, cache, log);
        Ok(Self { ctx, tok, kind, seq, vocab: None, think: cfg.think, n_ctx: cfg.n_ctx, verbose: cfg.verbose })
    }

    /// Answer the conversation `messages` (ending on a user or system
    /// message; ending on an assistant message continues it), streaming
    /// the answer to `on_delta`. What the session holds of an earlier
    /// call is reused: pass the whole conversation each time, with the
    /// earlier answers as they came back, and only the new messages
    /// are prefilled.
    ///
    /// With [`Params::tools`] the tools are listed in the prompt as the
    /// model's template lists them, and the calls the answer makes come
    /// back in [`Output::tool_calls`] (see [`crate::tools`] for what
    /// each [`ToolChoice`] does).
    pub fn chat<R: Into<Flow>>(&mut self, messages: &[Message], params: &Params,
                               on_delta: impl FnMut(Delta<'_>) -> R) -> Result<Output, Error> {
        let plan = tools::plan(self.kind, &params.tools, &params.tool_choice, params.parallel_tool_calls)
            .map_err(|e| Error::Prompt(e.to_string()))?;
        if plan.calls() && params.format.is_some() {
            return Err(Error::Prompt("format (response_format) and tool calls together are not supported".into()));
        }
        let think = params.think.unwrap_or(self.think) && plan.think;
        let opens = template::opens_think(self.kind, messages, think);
        let listed: &[Tool] = if plan.prompt { &params.tools } else { &[] };
        let prompt = self.tok.encode(&template::render_tools(self.kind, messages, listed, think));
        let calls = plan.calls().then(|| (plan, CallParser::new(&params.tools)));
        self.run(&prompt, opens, params, calls, on_delta)
    }

    /// Continue the raw text `prompt` (no chat template).
    pub fn complete<R: Into<Flow>>(&mut self, prompt: &str, params: &Params,
                                   on_delta: impl FnMut(Delta<'_>) -> R) -> Result<Output, Error> {
        let prompt = self.tok.encode(prompt);
        self.run(&prompt, false, params, None, on_delta)
    }

    /// Continue the token ids `prompt`.
    pub fn complete_tokens<R: Into<Flow>>(&mut self, prompt: &[i32], params: &Params,
                                          on_delta: impl FnMut(Delta<'_>) -> R) -> Result<Output, Error> {
        if self.tok.decode(prompt).is_none() {
            return Err(Error::Prompt("a token id is outside the vocabulary".into()));
        }
        self.run(prompt, false, params, None, on_delta)
    }

    fn run<R: Into<Flow>>(&mut self, prompt: &[i32], think: bool, params: &Params,
                          calls: Option<(tools::Plan, CallParser)>,
                          mut on_delta: impl FnMut(Delta<'_>) -> R) -> Result<Output, Error> {
        if prompt.is_empty() {
            return Err(Error::Prompt("the prompt is empty".into()));
        }
        if prompt.len() >= self.n_ctx {
            return Err(Error::Prompt(format!("the prompt is {} tokens; the context is {}", prompt.len(), self.n_ctx)));
        }
        let room = self.n_ctx - prompt.len();
        let max_tokens = params.max_tokens.map_or(room, |m| m.min(room));
        let (plan, mut parser) = match calls {
            Some((p, c)) => (Some(p), Some(c)),
            None => (None, None),
        };
        let start = params.format.clone().or_else(|| plan.as_ref().and_then(|p| p.start.clone()));
        let constraint = start.map(|g| Constraint::new(g, self.vocab()));
        let trigger = plan.as_ref().and_then(|p| p.trigger.clone()).map(|g| (g, self.vocab()));
        let mut logits = vec![0f32; self.ctx.n_vocab()];
        let reuse = self.seq.reuse_of(prompt);
        let a = self.seq.admit(&mut self.ctx, prompt, reuse, &mut logits).map_err(Error::Engine)?;
        if self.verbose {
            eprintln!("[session] prompt {} tok, {} reused ({}), {} prefilled in {:.0} ms", prompt.len(), a.n_cached,
                      a.how, prompt.len() - a.n_cached, a.prefill_ms);
        }
        let mut ans = Answer::new(params.sampling(), max_tokens, params.stop.clone(), constraint, params.cancel.clone());
        if let Some((g, v)) = trigger {
            ans.tool_trigger(g, v, think);
        }
        let mut split = Reasoning::new(think);
        let (mut reasoning, mut text) = (String::new(), String::new());
        let mut emit = |piece: &str, ans: &Answer, last: bool| {
            let (r, c) = split.feed(piece);
            let r = if last { r + &split.finish() } else { r };
            let mut go = |d: Delta<'_>| {
                if on_delta(d).into() == Flow::Stop {
                    ans.cancel();
                }
            };
            if !r.is_empty() {
                reasoning.push_str(&r);
                go(Delta::Reasoning(&r));
            }
            let events = match &mut parser {
                None => vec![Event::Content(c)],
                Some(p) => {
                    let mut ev = p.feed(&c);
                    if last {
                        ev.extend(p.finish());
                    }
                    ev
                }
            };
            for e in &events {
                match e {
                    Event::Content(c) if !c.is_empty() => {
                        text.push_str(c);
                        go(Delta::Content(c));
                    }
                    Event::Content(_) => {}
                    Event::Start { index, id, name } => go(Delta::ToolCall { index: *index, id, name }),
                    Event::Args { index, json } => go(Delta::ToolArgs { index: *index, json }),
                }
            }
        };
        let t1 = Instant::now();
        loop {
            let n = ans.next(&self.tok, &mut logits);
            if let Some(e) = ans.take_refused() {
                if self.verbose {
                    eprintln!("[session] {e}; answer ended");
                }
            }
            emit(&n.text, &ans, false);
            let Some(t) = n.token else { break };
            if let Err(e) = self.seq.eval(&mut self.ctx, &[t], &mut logits) {
                self.seq.reset(&mut self.ctx);
                return Err(Error::Engine(format!("decode failed: {e}")));
            }
        }
        let rest = ans.rest(&self.tok);
        emit(&rest, &ans, true);
        let decode_ms = t1.elapsed().as_secs_f64() * 1e3;
        let tool_calls = parser.as_ref().map(|p| p.calls().to_vec()).unwrap_or_default();
        let mut finish = ans.finish().unwrap_or(Finish::Stop);
        if finish == Finish::Stop && !tool_calls.is_empty() {
            finish = Finish::ToolCalls;
        }
        if self.verbose {
            eprintln!("[session] {}, {} tok at {:.2} tok/s", finish.as_str(), ans.generated().len(),
                      ans.generated().len() as f64 / (decode_ms / 1e3).max(1e-9));
        }
        Ok(Output {
            text,
            reasoning: think.then_some(reasoning),
            tool_calls,
            finish,
            prompt_tokens: prompt.len(),
            cached_tokens: a.n_cached,
            reuse: a.how,
            completion_tokens: ans.generated().len(),
            prefill_ms: a.prefill_ms,
            decode_ms,
        })
    }

    /// The vocabulary as byte strings for structured output, built on
    /// first use (~0.1–0.25 s).
    fn vocab(&mut self) -> Arc<Vocab> {
        let tok = &self.tok;
        self.vocab.get_or_insert_with(|| Arc::new(Vocab::from_tokenizer(&tok.tok, &[tok.im_end, tok.eos]))).clone()
    }

    /// Forget the conversation (the next call prefills from 0).
    pub fn reset(&mut self) {
        self.seq.reset(&mut self.ctx);
    }

    /// The tokenizer.
    pub fn tok(&self) -> &Tok {
        &self.tok
    }

    /// The chat template in use.
    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// The context length.
    pub fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    /// The tokens the session holds (the last prompt and answer).
    pub fn history(&self) -> &[i32] {
        self.seq.history()
    }

    /// The sequence (its checkpoints, its disk cache).
    pub fn sequence(&self) -> &Sequence {
        &self.seq
    }

    /// The engine, for what the session does not wrap (expert-I/O
    /// stats, footprint). Evaluating on it directly desynchronizes the
    /// session: call [`Session::reset`] afterwards.
    pub fn ctx_mut(&mut self) -> &mut Ctx {
        &mut self.ctx
    }

    /// The engine.
    pub fn ctx(&self) -> &Ctx {
        &self.ctx
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_defaults_follow_serve() {
        let c = SessionConfig::default();
        assert_eq!(checkpoint_defaults(&c, true), (true, true, 4096));
        assert_eq!(checkpoint_defaults(&c, false), (true, false, 0));
        let off = SessionConfig { checkpoint: false, prefix_checkpoint: Some(true), ..SessionConfig::default() };
        assert_eq!(checkpoint_defaults(&off, true), (false, false, 0));
        let mine = SessionConfig { prefix_checkpoint: Some(true), checkpoint_every: Some(0), ..SessionConfig::default() };
        assert_eq!(checkpoint_defaults(&mine, false), (true, true, 0));
    }

    #[test]
    fn params_map_to_the_sampler() {
        let p = Params { temperature: 0.2, seed: Some(3), stop: vec!["x".into()], ..Params::default() };
        let s = p.sampling();
        assert_eq!((s.temperature, s.seed, s.top_k), (0.2, Some(3), 20));
        assert!(Params::greedy().sampling().is_plain_greedy());
        assert_eq!(Flow::from(()), Flow::Continue);
        assert_eq!(format!("{}", Delta::Reasoning("hm")), "hm");
    }
}
