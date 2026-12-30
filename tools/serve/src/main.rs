//! streammoe-serve — an OpenAI-compatible local inference server for a
//! streammoe model under a hard memory cap, in the spirit of
//! llama.cpp's `llama-server`.
//!
//!   cargo run --release -- --model ~/models/qwen3-6-35b-a3b --cap-gib 4
//!
//! then point any OpenAI client at http://127.0.0.1:8080/v1. Endpoints:
//! `/v1/chat/completions` and `/v1/completions` (streaming and not),
//! `/v1/models`, `/health`, `/tokenize`, `/detokenize`, `/slots`,
//! `/metrics`; flags and details in docs/serve.md. No web page.
//!
//! The main thread opens the model and runs the engine (`engine.rs`),
//! which owns the `Ctx`; an acceptor thread hands each connection a
//! thread of its own, which parses, validates and tokenizes requests
//! and talks to the engine over channels. `/slots`, `/metrics`,
//! `/health` and the tokenizer endpoints answer from the HTTP threads,
//! also while requests decode.
//!
//! The template, sampler, tokenizer, stop-string, prompt-lookup and
//! prompt-cache code, and the prefix-reuse planning, live in the
//! `streammoe-chat-core` crate (crates/streammoe-chat-core), shared with
//! `tools/chat`.

mod api;
mod banner;
mod engine;
mod http;
mod mem;
mod status;

use streammoe_chat_core::{cache, constrain, lookup, reuse, sampler, stop, template, tok, tools};

use std::io::{BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use streammoe::riir::budget;
use streammoe::riir::MAX_DECODE_TOKENS;
use streammoe::{Ctx, KvFormat, OpenConfig, PrefetchGuess, ReqId};

use api::{ApiError, Defaults, Head, Prompt};
use engine::{Engine, Event, Job};
use status::Status;
use tok::Tok;

const GIB: f64 = (1u64 << 30) as f64;
/// The chat template of the model this binary is built for.
const KIND: template::Kind = template::Kind::for_build(cfg!(feature = "qnext"), cfg!(feature = "nh"), cfg!(feature = "q4"));
/// Connections served at once; more get a 503.
const MAX_CONNECTIONS: usize = 64;
const FAVICON: &str = include_str!("../../../docs/media/favicon.svg");

/// streammoe's version, from the workspace manifest (the engine crate
/// exports no constant for it).
fn engine_version() -> &'static str {
    include_str!("../../../Cargo.toml").lines()
        .find_map(|l| l.trim().strip_prefix("version").map(str::trim).and_then(|l| l.strip_prefix('=')))
        .map_or("?", |v| v.trim().trim_matches('"'))
}

const USAGE: &str = "\
streammoe-serve: OpenAI-compatible server for a streammoe model (docs/serve.md)

  --model DIR          model folder: artifacts/, root/ (root-3bit/), tokenizer
  --precision 4|3      expert bits (3 reads DIR/root-3bit)          [4]
  --cap-gib N          hard memory cap, GiB                          [none]
  --cap auto           cap = reclaimable memory - 1.5 GiB, at most --cap-max
  --cap-max N          bound for --cap auto, GiB                     [16]
  -c, --ctx-size N     context per slot, tokens                      [8192]
  -np, --parallel N    request slots decoded together, 1..4          [1]
  --host ADDR          bind address                                  [127.0.0.1]
  --port N             port                                          [8080]
  --api-key KEY        require `Authorization: Bearer KEY`
  --alias NAME         model name the API reports                    [folder name]
  --kv f32|f16|turbo4|turbo3   KV cache format                       [f32]
  --prefetch N         experts read ahead per layer                  [6; 4 q38/qnext; 2 nh]
  --guess cross|prev   prefetch guess                                [cross]
  --spec               speculative decoding for greedy requests (-np 1)
  --spec-min-match N   lookup match needed to draft                  [8]
  --fast-dir DIR       second, faster disk holding DIR/root (or root-3bit)
  --attn-threads N     CPU attention threads
  --overhead-mib N     room the plan keeps for what it doesn't itemize [512]
  --reserve-mib N      room left above the footprint measured at open [320]
  --no-prompt-checkpoint  -np 1: don't checkpoint prompts (more hot tier)
  --prefix-checkpoint  -np 1: also checkpoint a prompt 64-320 tokens before its end,
                       so a prompt that changes only there reuses the rest [on for nh]
  --no-prefix-checkpoint
  --checkpoint-every N -np 1: also checkpoint a long prompt every N tokens (as many as
                       1/16 of the cap holds), so an edit anywhere reuses the
                       text before it; 0 = off                       [4096 for nh, else 0]
  --cache-dir DIR      -np 1: save long prompts' states in DIR and reuse them, also
                       after a restart                                [off]
  --cache-size GIB     --cache-dir's size limit, least recently used files go first [8]
  --think              thinking on by default (chat_template_kwargs.enable_thinking)
  --temp X --top-k N --top-p X --min-p X   sampling defaults        [0.7 20 0.8 0]
  --no-banner          skip the startup logo (STREAMMOE_NO_ANIM=1: no animation)
";

/// How to set the memory cap.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Cap {
    None,
    Gib(f64),
    Auto,
}

#[derive(Debug)]
struct Opts {
    model: PathBuf,
    precision: u32,
    cap: Cap,
    cap_max: f64,
    n_ctx: usize,
    host: String,
    port: u16,
    parallel: usize,
    api_key: Option<String>,
    alias: Option<String>,
    kv: KvFormat,
    prefetch: Option<usize>,
    guess: PrefetchGuess,
    spec: bool,
    spec_min_match: usize,
    fast_dir: Option<PathBuf>,
    attn_threads: Option<usize>,
    overhead_mib: Option<u64>,
    reserve_mib: Option<u64>,
    checkpoint: bool,
    /// `None`: on where a checkpoint is small (Nemotron-H).
    prefix_checkpoint: Option<bool>,
    /// `None`: 4096 where a checkpoint is small (Nemotron-H), else 0.
    checkpoint_every: Option<usize>,
    cache_dir: Option<PathBuf>,
    cache_gib: f64,
    think: bool,
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    banner: bool,
}

fn parse_opts(args: &[String]) -> Result<Opts, String> {
    let home = std::env::var("HOME").unwrap_or_default();
    let mut o = Opts {
        model: PathBuf::from(format!("{home}/models/qwen3-6-35b-a3b")),
        precision: 4,
        cap: Cap::None,
        cap_max: 16.0,
        n_ctx: 8192,
        host: "127.0.0.1".into(),
        port: 8080,
        parallel: 1,
        api_key: None,
        alias: None,
        kv: KvFormat::F32,
        prefetch: None,
        guess: PrefetchGuess::CrossLayer,
        spec: false,
        spec_min_match: 8,
        fast_dir: None,
        attn_threads: None,
        overhead_mib: None,
        reserve_mib: None,
        checkpoint: true,
        prefix_checkpoint: None,
        checkpoint_every: None,
        cache_dir: None,
        cache_gib: 8.0,
        think: false,
        temp: 0.7,
        top_k: 20,
        top_p: 0.8,
        min_p: 0.0,
        banner: true,
    };
    let mut it = args.iter().skip(1);
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or_else(|| format!("{a} needs a value"));
        fn num<T: std::str::FromStr>(flag: &str, v: String) -> Result<T, String> {
            v.parse().map_err(|_| format!("{flag} {v}: not a valid number"))
        }
        match a.as_str() {
            "-h" | "--help" => return Err(String::new()),
            "--model" | "-m" => o.model = PathBuf::from(val()?),
            "--precision" => o.precision = num(a, val()?)?,
            "--cap-gib" => o.cap = Cap::Gib(num(a, val()?)?),
            "--cap" => {
                let v = val()?;
                o.cap = if v == "auto" { Cap::Auto } else { Cap::Gib(num(a, v)?) };
            }
            "--cap-max" => o.cap_max = num(a, val()?)?,
            "-c" | "--ctx-size" | "--n-ctx" => o.n_ctx = num(a, val()?)?,
            "--host" => o.host = val()?,
            "--port" => o.port = num(a, val()?)?,
            "-np" | "--parallel" => o.parallel = num(a, val()?)?,
            "--api-key" => o.api_key = Some(val()?),
            "--alias" | "-a" => o.alias = Some(val()?),
            "--kv" => {
                o.kv = match val()?.as_str() {
                    "f32" => KvFormat::F32,
                    "f16" => KvFormat::F16,
                    "turbo4" => KvFormat::Turbo4,
                    "turbo3" => KvFormat::Turbo3,
                    v => return Err(format!("--kv {v}: expected f32|f16|turbo4|turbo3")),
                }
            }
            "--prefetch" => o.prefetch = Some(num(a, val()?)?),
            "--guess" => {
                o.guess = match val()?.as_str() {
                    "cross" => PrefetchGuess::CrossLayer,
                    "prev" => PrefetchGuess::PrevToken,
                    v => return Err(format!("--guess {v}: expected cross|prev")),
                }
            }
            "--spec" => o.spec = true,
            "--spec-min-match" => o.spec_min_match = num(a, val()?)?,
            "--fast-dir" => o.fast_dir = Some(PathBuf::from(val()?)),
            "--attn-threads" => o.attn_threads = Some(num(a, val()?)?),
            "--overhead-mib" => o.overhead_mib = Some(num(a, val()?)?),
            "--reserve-mib" => o.reserve_mib = Some(num(a, val()?)?),
            "--no-prompt-checkpoint" => o.checkpoint = false,
            "--prefix-checkpoint" => o.prefix_checkpoint = Some(true),
            "--no-prefix-checkpoint" => o.prefix_checkpoint = Some(false),
            "--checkpoint-every" => o.checkpoint_every = Some(num(a, val()?)?),
            "--cache-dir" => o.cache_dir = Some(PathBuf::from(val()?)),
            "--cache-size" => o.cache_gib = num(a, val()?)?,
            "--think" => o.think = true,
            "--temp" => o.temp = num(a, val()?)?,
            "--top-k" => o.top_k = num(a, val()?)?,
            "--top-p" => o.top_p = num(a, val()?)?,
            "--min-p" => o.min_p = num(a, val()?)?,
            "--no-banner" => o.banner = false,
            _ => return Err(format!("unknown option {a}")),
        }
    }
    if !(1..=MAX_DECODE_TOKENS).contains(&o.parallel) {
        return Err(format!("--parallel {}: expected 1..={MAX_DECODE_TOKENS}", o.parallel));
    }
    if ![3, 4].contains(&o.precision) {
        return Err(format!("--precision {}: expected 4 or 3", o.precision));
    }
    if o.n_ctx < 16 {
        return Err(format!("--ctx-size {}: too small", o.n_ctx));
    }
    if let Cap::Gib(g) = o.cap {
        if g <= 0.0 {
            return Err(format!("--cap-gib {g}: must be above 0"));
        }
    }
    Ok(o)
}

/// What every HTTP thread shares.
struct Server {
    tok: Arc<Tok>,
    status: Arc<Mutex<Status>>,
    jobs: Mutex<mpsc::Sender<Job>>,
    alias: String,
    n_ctx: usize,
    api_key: Option<String>,
    defaults: Defaults,
    /// `/v1/models` metadata, filled in once the model is open.
    info: Mutex<Value>,
    created: u64,
    ids: AtomicUsize,
    connections: AtomicUsize,
    /// The vocabulary as byte strings, for `response_format`; built on
    /// the first request that needs it.
    vocab: OnceLock<Arc<constrain::Vocab>>,
}

fn now_secs() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

impl Server {
    fn ready(&self) -> bool {
        self.status.lock().unwrap().ready
    }

    fn vocab(&self) -> Arc<constrain::Vocab> {
        self.vocab.get_or_init(|| {
            let t = Instant::now();
            let v = constrain::Vocab::from_tokenizer(&self.tok.tok, &[self.tok.im_end, self.tok.eos]);
            eprintln!("[serve] response_format: vocabulary of {} tokens as a {}-node trie in {:.0} ms", v.len(),
                      v.nodes(), t.elapsed().as_secs_f64() * 1e3);
            Arc::new(v)
        }).clone()
    }

    /// A response id: `prefix`-<24 hex digits>.
    fn new_id(&self, prefix: &str) -> String {
        let n = self.ids.fetch_add(1, Ordering::Relaxed) as u64;
        let mut r = sampler::Rng::seeded(now_secs() ^ (n << 32) ^ std::process::id() as u64);
        format!("{prefix}-{:016x}{:08x}", r.next_u64(), r.next_u64() as u32)
    }

    fn authorized(&self, req: &http::Request) -> bool {
        let Some(key) = &self.api_key else { return true };
        let got = req.header("authorization").and_then(|h| h.strip_prefix("Bearer ")).unwrap_or("");
        // Compare without an early exit.
        got.len() == key.len() && got.bytes().zip(key.bytes()).fold(0, |acc, (a, b)| acc | (a ^ b)) == 0
    }

    /// Answer one request; `false` closes the connection.
    fn route(&self, req: &http::Request, s: &mut TcpStream) -> bool {
        let keep = req.keep_alive;
        if req.method == "OPTIONS" {
            return http::preflight(s, keep).is_ok() && keep;
        }
        let public = matches!(req.path.as_str(), "/" | "/health" | "/v1/health" | "/favicon.ico" | "/favicon.svg");
        if !public && !self.authorized(req) {
            let e = ApiError::new(401, "authentication_error", "invalid or missing API key (Authorization: Bearer …)")
                .code("invalid_api_key");
            return http::error(s, &e, keep).is_ok() && keep;
        }
        let r = match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/") => http::json(s, 200, &json!({
                "server": "streammoe-serve",
                "model": self.alias,
                "api": "OpenAI-compatible, base URL /v1",
                "endpoints": ["POST /v1/chat/completions", "POST /v1/completions", "GET /v1/models",
                              "GET /health", "POST /tokenize", "POST /detokenize", "GET /slots", "GET /metrics"],
                "docs": "docs/serve.md",
            }), keep),
            ("GET", "/favicon.ico" | "/favicon.svg") => http::respond(s, 200, "image/svg+xml", FAVICON.as_bytes(), keep),
            ("GET", "/health" | "/v1/health") => {
                if self.ready() {
                    http::json(s, 200, &json!({"status": "ok"}), keep)
                } else {
                    http::error(s, &ApiError::new(503, "unavailable_error", "Loading model").code("model_loading"), keep)
                }
            }
            ("GET", "/v1/models" | "/models") => {
                let info = self.info.lock().unwrap().clone();
                http::json(s, 200, &json!({"object": "list", "data": [{
                    "id": self.alias, "object": "model", "created": self.created, "owned_by": "streammoe",
                    "meta": info,
                }]}), keep)
            }
            ("POST", "/v1/chat/completions" | "/chat/completions") => return self.generate(req, s, true),
            ("POST", "/v1/completions" | "/completions") => return self.generate(req, s, false),
            ("POST", "/tokenize") => self.tokenize(req, s),
            ("POST", "/detokenize") => self.detokenize(req, s),
            ("GET", "/slots") => {
                let v = self.status.lock().unwrap().slots_json(self.n_ctx);
                http::json(s, 200, &v, keep)
            }
            ("GET", "/metrics") => {
                let fp = budget::footprint().map(|f| (f.current, f.peak));
                let text = self.status.lock().unwrap().metrics(fp, mem::host_reclaimable());
                http::respond(s, 200, "text/plain; version=0.0.4", text.as_bytes(), keep)
            }
            (_, "/" | "/health" | "/v1/health" | "/v1/models" | "/models" | "/v1/chat/completions"
                | "/chat/completions" | "/v1/completions" | "/completions" | "/tokenize" | "/detokenize"
                | "/slots" | "/metrics") => {
                let e = ApiError::new(405, "invalid_request_error", format!("{} not allowed on {}", req.method, req.path));
                http::error(s, &e, keep)
            }
            _ => http::error(s, &ApiError::new(404, "not_found_error", format!("no endpoint {}", req.path)), keep),
        };
        r.is_ok() && keep
    }

    fn body(req: &http::Request) -> Result<Value, ApiError> {
        serde_json::from_slice(&req.body).map_err(|e| ApiError::bad("body", format!("invalid JSON: {e}")))
    }

    /// `POST /tokenize` `{content, with_pieces?}` → `{tokens}`
    /// (llama-server's shape).
    fn tokenize(&self, req: &http::Request, s: &mut TcpStream) -> std::io::Result<()> {
        let v = match Self::body(req) {
            Ok(v) => v,
            Err(e) => return http::error(s, &e, req.keep_alive),
        };
        let Some(text) = v["content"].as_str() else {
            return http::error(s, &ApiError::bad("content", "content must be a string"), req.keep_alive);
        };
        let ids = self.tok.encode(text);
        let tokens: Value = if v["with_pieces"].as_bool() == Some(true) {
            ids.iter().map(|&i| json!({"id": i, "piece": self.tok.piece(i)})).collect()
        } else {
            json!(ids)
        };
        http::json(s, 200, &json!({"tokens": tokens}), req.keep_alive)
    }

    /// `POST /detokenize` `{tokens}` → `{content}`.
    fn detokenize(&self, req: &http::Request, s: &mut TcpStream) -> std::io::Result<()> {
        let v = match Self::body(req) {
            Ok(v) => v,
            Err(e) => return http::error(s, &e, req.keep_alive),
        };
        let ids: Option<Vec<i32>> = v["tokens"].as_array()
            .and_then(|a| a.iter().map(|t| t.as_i64().map(|t| t as i32)).collect());
        match ids.and_then(|ids| self.tok.decode(&ids)) {
            Some(text) => http::json(s, 200, &json!({"content": text}), req.keep_alive),
            None => http::error(s, &ApiError::bad("tokens", "tokens must be an array of token ids in the vocabulary"),
                                req.keep_alive),
        }
    }

    /// The chat and completions endpoints: validate, tokenize, queue on
    /// the engine, then stream or collect its events.
    fn generate(&self, req: &http::Request, s: &mut TcpStream, chat: bool) -> bool {
        let keep = req.keep_alive;
        let fail = |s: &mut TcpStream, e: ApiError| http::error(s, &e, keep).is_ok() && keep;
        let g = match Self::body(req).and_then(|v| {
            if chat { api::parse_chat(&v, &self.defaults) } else { api::parse_completion(&v, &self.defaults) }
        }) {
            Ok(g) => g,
            Err(e) => return fail(s, e),
        };
        if !self.ready() {
            return fail(s, ApiError::new(503, "unavailable_error", "Loading model").code("model_loading"));
        }
        let mut think = false;
        let listed: &[tools::Tool] = g.tools.as_ref().map_or(&[], |r| &r.tools);
        let prompt = match &g.prompt {
            Prompt::Chat { messages, think: t } => {
                think = template::opens_think(KIND, messages, *t);
                self.tok.encode(&template::render_tools(KIND, messages, listed, *t))
            }
            Prompt::Text(text) => self.tok.encode(text),
            Prompt::Tokens(ids) => {
                if self.tok.decode(ids).is_none() {
                    return fail(s, ApiError::bad("prompt", "a prompt token id is outside the vocabulary"));
                }
                ids.clone()
            }
        };
        if prompt.is_empty() {
            return fail(s, ApiError::bad(if chat { "messages" } else { "prompt" }, "the prompt is empty"));
        }
        if prompt.len() >= self.n_ctx {
            return fail(s, ApiError::bad(if chat { "messages" } else { "prompt" }, format!(
                "the prompt is {} tokens; this server's context is {} tokens per slot (--ctx-size)",
                prompt.len(), self.n_ctx)).code("context_length_exceeded"));
        }
        let room = self.n_ctx - prompt.len();
        let max_tokens = g.max_tokens.map_or(room, |m| m.min(room));
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let plan = g.tools.as_ref().map(|r| &r.plan);
        let start = g.format.clone().or_else(|| plan.and_then(|p| p.start.clone()));
        let constraint = start.map(|f| constrain::Constraint::new(f, self.vocab()));
        let trigger = plan.and_then(|p| p.trigger.clone()).map(|t| (t, self.vocab(), think));
        // The answer's calls, read out of its content as it streams.
        let mut calls = g.tools.as_ref().filter(|r| r.plan.calls()).map(|r| tools::CallParser::new(&r.tools));
        let job = Job { prompt, params: g.params, max_tokens, stop: g.stop, constraint, trigger, events: tx,
                        cancel: cancel.clone() };
        if self.jobs.lock().unwrap().send(job).is_err() {
            return fail(s, ApiError::new(503, "unavailable_error", "the engine stopped"));
        }
        let id = self.new_id(if chat { "chatcmpl" } else { "cmpl" });
        let h = Head { id: &id, created: now_secs(), model: &self.alias };
        let mut split = stop::Reasoning::new(think);
        // Waits for the engine's next event; `None` if the client went
        // away meanwhile (the engine is told) or the engine stopped.
        let next = |s: &TcpStream| -> Option<Event> {
            loop {
                match rx.recv_timeout(Duration::from_millis(250)) {
                    Ok(ev) => return Some(ev),
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if http::peer_closed(s) {
                            cancel.store(true, Ordering::Relaxed);
                            eprintln!("[serve] client went away: request {} cancelled", h.id);
                            return None;
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => return None,
                }
            }
        };
        if !g.stream {
            let (mut reasoning, mut content) = (String::new(), String::new());
            loop {
                match next(s) {
                    Some(Event::Text(t)) => {
                        let (r, c) = split.feed(&t);
                        reasoning += &r;
                        content += &c;
                    }
                    Some(Event::Done { finish, timings }) => {
                        reasoning += &split.finish();
                        let (content, found) = match &mut calls {
                            Some(p) => {
                                p.feed(&content);
                                p.finish();
                                (p.content().to_string(), p.calls().to_vec())
                            }
                            None => (content, Vec::new()),
                        };
                        let finish = if finish == "stop" && !found.is_empty() { "tool_calls" } else { finish };
                        let v = if chat {
                            api::chat_response(&h, &content, split.is_on().then_some(reasoning.as_str()), &found,
                                               finish, &timings)
                        } else {
                            api::completion_response(&h, &content, finish, &timings)
                        };
                        return http::json(s, 200, &v, keep).is_ok() && keep;
                    }
                    Some(Event::Error(e)) => return fail(s, e),
                    None => return false,
                }
            }
        }
        // Streaming: the connection closes at the end of the stream.
        let write = |s: &mut TcpStream, text: &str| -> bool {
            s.write_all(text.as_bytes()).and_then(|()| s.flush()).is_ok()
        };
        let gone = || {
            cancel.store(true, Ordering::Relaxed);
            false
        };
        if http::sse_head(s).is_err() {
            return gone();
        }
        if chat && !write(s, &api::sse(&api::chat_chunk(&h, json!({"role": "assistant", "content": ""}), None))) {
            return gone();
        }
        loop {
            match next(s) {
                Some(Event::Text(t)) => {
                    let (r, c) = split.feed(&t);
                    let mut ok = true;
                    if chat {
                        if !r.is_empty() {
                            ok &= write(s, &api::sse(&api::chat_chunk(&h, json!({"reasoning_content": r}), None)));
                        }
                        match &mut calls {
                            Some(p) => {
                                for e in p.feed(&c) {
                                    ok &= write(s, &api::sse(&api::chat_chunk(&h, api::tool_delta(e), None)));
                                }
                            }
                            None if !c.is_empty() => {
                                ok &= write(s, &api::sse(&api::chat_chunk(&h, json!({"content": c}), None)));
                            }
                            None => {}
                        }
                    } else {
                        ok = write(s, &api::sse(&api::completion_chunk(&h, &c, None)));
                    }
                    if !ok {
                        return gone();
                    }
                }
                Some(Event::Done { finish, timings }) => {
                    let r = split.finish();
                    if chat && !r.is_empty() {
                        write(s, &api::sse(&api::chat_chunk(&h, json!({"reasoning_content": r}), None)));
                    }
                    let mut finish = finish;
                    if let Some(p) = &mut calls {
                        for e in p.finish() {
                            write(s, &api::sse(&api::chat_chunk(&h, api::tool_delta(e), None)));
                        }
                        if finish == "stop" && !p.calls().is_empty() {
                            finish = "tool_calls";
                        }
                    }
                    let mut last = if chat {
                        api::chat_chunk(&h, json!({}), Some(finish))
                    } else {
                        api::completion_chunk(&h, "", Some(finish))
                    };
                    last["timings"] = timings.to_json();
                    write(s, &api::sse(&last));
                    if g.include_usage {
                        let object = if chat { "chat.completion.chunk" } else { "text_completion" };
                        write(s, &api::sse(&api::usage_chunk(&h, object, &timings)));
                    }
                    write(s, api::SSE_DONE);
                    return false;
                }
                Some(Event::Error(e)) => {
                    write(s, &api::sse(&e.to_json()));
                    return false;
                }
                None => return false,
            }
        }
    }
}

/// One connection: requests until it closes (keep-alive).
fn serve_connection(server: &Server, stream: TcpStream) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(120)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_nodelay(true);
    let Ok(mut out) = stream.try_clone() else { return };
    let mut r = BufReader::new(stream);
    loop {
        match http::read_request(&mut r) {
            Ok(req) => {
                if !server.route(&req, &mut out) {
                    return;
                }
            }
            Err(http::ReadError::Closed) => return,
            Err(http::ReadError::Bad(e)) => {
                let _ = http::error(&mut out, &e, false);
                return;
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let o = match parse_opts(&args) {
        Ok(o) => o,
        Err(e) if e.is_empty() => {
            print!("{USAGE}");
            return;
        }
        Err(e) => {
            eprintln!("[serve] {e}\n\n{USAGE}");
            std::process::exit(2);
        }
    };
    let art = o.model.join("artifacts");
    let root = o.model.join(if o.precision == 3 { "root-3bit" } else { "root" });
    for p in [&art, &root] {
        if !p.is_dir() {
            eprintln!("[serve] {} not found (--model {}, --precision {})", p.display(), o.model.display(), o.precision);
            std::process::exit(2);
        }
    }
    let tok = Arc::new(Tok::load(&o.model, KIND).unwrap_or_else(|e| {
        eprintln!("[serve] {e}");
        std::process::exit(2)
    }));
    let cap = match o.cap {
        Cap::None => None,
        Cap::Gib(g) => Some(g),
        Cap::Auto => {
            let free = mem::host_reclaimable().unwrap_or(0);
            match mem::auto_cap(free, mem::AUTO_SPARE_GIB, o.cap_max, mem::AUTO_MIN_GIB) {
                Ok(g) => {
                    eprintln!("[serve] --cap auto: {:.2} GiB reclaimable → cap {g} GiB", free as f64 / GIB);
                    Some(g)
                }
                Err(e) => {
                    eprintln!("[serve] {e}");
                    std::process::exit(2);
                }
            }
        }
    };
    let alias = o.alias.clone().unwrap_or_else(|| {
        o.model.file_name().map_or("streammoe".into(), |n| n.to_string_lossy().into_owned())
    });

    if o.banner {
        let cap_s = cap.map_or("no cap".into(), |g| format!("cap {g} GiB"));
        banner::show(&[
            format!("streammoe v{} · {alias} · {}-bit experts · {cap_s}", engine_version(), o.precision),
            format!("listening on http://{}:{}/v1 · {} slot(s) × {} tokens", o.host, o.port, o.parallel, o.n_ctx),
        ]);
    }

    // Bind before the model opens, so /health can say it is loading.
    let listener = TcpListener::bind((o.host.as_str(), o.port)).unwrap_or_else(|e| {
        eprintln!("[serve] bind {}:{}: {e}", o.host, o.port);
        std::process::exit(2)
    });
    if !matches!(o.host.as_str(), "127.0.0.1" | "localhost" | "::1") {
        eprintln!("[serve] WARNING: listening on {} — reachable from other machines{}", o.host,
                  if o.api_key.is_none() { ", with no --api-key" } else { "" });
    }
    let status = Arc::new(Mutex::new(Status::default()));
    let (jobs, rx) = mpsc::channel::<Job>();
    let server = Arc::new(Server {
        tok: tok.clone(),
        status: status.clone(),
        jobs: Mutex::new(jobs),
        alias: alias.clone(),
        n_ctx: o.n_ctx,
        api_key: o.api_key.clone(),
        defaults: Defaults {
            params: sampler::Params { temperature: o.temp, top_k: o.top_k, top_p: o.top_p, min_p: o.min_p,
                                      ..sampler::Params::default() },
            think: o.think,
            kind: KIND,
        },
        info: Mutex::new(json!({})),
        created: now_secs(),
        ids: AtomicUsize::new(0),
        connections: AtomicUsize::new(0),
        vocab: OnceLock::new(),
    });
    {
        let server = server.clone();
        std::thread::Builder::new().name("serve-accept".into()).spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                if server.connections.fetch_add(1, Ordering::SeqCst) >= MAX_CONNECTIONS {
                    server.connections.fetch_sub(1, Ordering::SeqCst);
                    let e = ApiError::new(503, "unavailable_error", "too many connections");
                    let _ = http::error(&mut stream, &e, false);
                    continue;
                }
                let server = server.clone();
                let spawned = std::thread::Builder::new().name("serve-conn".into()).spawn(move || {
                    serve_connection(&server, stream);
                    server.connections.fetch_sub(1, Ordering::SeqCst);
                });
                if spawned.is_err() {
                    eprintln!("[serve] could not start a connection thread");
                }
            }
        }).unwrap();
    }
    eprintln!("[serve] listening on http://{}:{}/v1 (loading the model)", o.host, o.port);

    // Open the model, as tools/chat does.
    let ckpt = o.checkpoint && o.parallel == 1;
    // Nemotron-H's checkpoints hold its Mamba state only (48 MiB at any
    // length); a Qwen hybrid's hold the whole KV cache, so a second one
    // is opt-in there.
    let prefix = ckpt && o.prefix_checkpoint.unwrap_or(cfg!(feature = "nh"));
    // Interval checkpoints: on where a checkpoint is small, within
    // 1/16 of the cap.
    let every = if ckpt { o.checkpoint_every.unwrap_or(if cfg!(feature = "nh") { 4096 } else { 0 }) } else { 0 };
    let (interval, _) = reuse::interval_plan(o.n_ctx, every, cap.map(|g| (g * GIB) as u64),
                                              Ctx::checkpoint_slot_size(o.n_ctx));
    let mut cfg = OpenConfig {
        n_ctx: o.n_ctx,
        mem_cap: cap.map(|g| (g * GIB) as u64),
        kv_format: o.kv,
        max_checkpoints: ckpt as usize + prefix as usize + interval,
        max_requests: o.parallel,
        max_decode_tokens: o.parallel,
        prefetch_guess: o.guess,
        ..OpenConfig::default()
    };
    let spec = if o.spec && o.parallel > 1 {
        eprintln!("[serve] --spec is off: it needs --parallel 1");
        None
    } else if o.spec {
        // A verify pass is the sampled token plus three drafts.
        cfg.max_decode_tokens = MAX_DECODE_TOKENS;
        Some(lookup::Guard { min_match: o.spec_min_match, ..lookup::Guard::default() })
    } else {
        None
    };
    if let Some(n) = o.attn_threads {
        cfg.attn_threads = n;
    }
    if let Some(m) = o.reserve_mib {
        cfg.growth_reserve = m << 20;
    }
    if let Some(m) = o.overhead_mib {
        cfg.runtime_overhead = m << 20;
    }
    // Qwen3-Next and Qwen3.8-Flash-Next read 4 ahead (docs/design-notes.md);
    // Nemotron-H 2 (its MoE layer's guess for the next one, docs/technical.md).
    let prefetch_default = if cfg!(feature = "nh") {
        2
    } else if cfg!(any(feature = "qnext", feature = "q38")) {
        4
    } else {
        6
    };
    cfg.prefetch_experts = Some(o.prefetch.unwrap_or(prefetch_default));
    let fast_dir = o.fast_dir.as_ref()
        .map(|d| d.join(root.file_name().expect("root dir name")))
        .filter(|d| {
            let ok = d.is_dir();
            if !ok {
                eprintln!("[serve] --fast-dir: {} not found, reading every expert from {}", d.display(), root.display());
            }
            ok
        });
    cfg.fast_experts_dir = fast_dir.clone();
    eprintln!("[serve] opening {} ({}-bit experts, cap {:?} GiB, ctx {} × {} slots, kv {:?})",
              o.model.display(), o.precision, cap, o.n_ctx, o.parallel, o.kv);
    let t = Instant::now();
    let open = |cfg: &OpenConfig| Ctx::open_with(
        &art.join("model_weights.bin"),
        &art.join("model_weights.json"),
        &art.join("vocab.bin"),
        &root,
        false,
        cfg,
    );
    let (mut ckpt, mut prefix, mut interval) = (ckpt, prefix, interval);
    let mut opened = open(&cfg);
    // Fewer interval checkpoints while they don't fit the cap.
    while interval > 0 {
        match opened {
            Err(e) => {
                let fewer = interval / 2;
                eprintln!("[serve] open with {interval} interval checkpoints failed ({e}): trying {fewer}");
                interval = fewer;
                cfg.max_checkpoints = ckpt as usize + prefix as usize + interval;
                opened = open(&cfg);
            }
            Ok(_) => break,
        }
    }
    let first = match opened {
        Err(e) if prefix => {
            eprintln!("[serve] open with a prefix checkpoint failed ({e}): opening with the prompt checkpoint only");
            prefix = false;
            cfg.max_checkpoints = 1;
            open(&cfg)
        }
        r => r,
    };
    let mut ctx = match first {
        Err(e) if ckpt => {
            eprintln!("[serve] open with a prompt checkpoint failed ({e}): opening without");
            (ckpt, prefix) = (false, false);
            cfg.max_checkpoints = 0;
            open(&cfg)
        }
        r => r,
    }
    .unwrap_or_else(|e| {
        eprintln!("[serve] open failed: {e}");
        std::process::exit(2)
    });
    for i in 1..o.parallel {
        ctx.admit_request(ReqId(i as u64)).expect("admit_request");
    }
    let info = json!({
        "engine_model": ctx.model_name(),
        "precision": o.precision,
        "cap_gib": cap,
        "n_ctx": o.n_ctx,
        "parallel": o.parallel,
        "kv_format": format!("{:?}", o.kv),
        "prefetch_experts": cfg.prefetch_experts,
        "prefetch_guess": format!("{:?}", cfg.prefetch_guess),
        "spec": spec.is_some(),
        "prompt_checkpoint": ckpt,
        "prefix_checkpoint": prefix,
        "interval_checkpoints": interval,
        "cache_dir": o.cache_dir.as_ref().map(|d| d.display().to_string()),
        "fast_dir": fast_dir.as_ref().map(|d| d.display().to_string()),
        "warm_experts": ctx.warm_experts(),
        "n_vocab": ctx.n_vocab(),
        "open_secs": t.elapsed().as_secs_f64(),
    });
    let fp = ctx.footprint().map(|f| f.current as f64 / GIB);
    eprintln!("[serve] {info} — open in {:.1} s, footprint {fp:.2?} GiB", t.elapsed().as_secs_f64());
    *server.info.lock().unwrap() = info;
    {
        let mut st = status.lock().unwrap();
        st.mem_cap = ctx.mem_cap();
    }
    let stride = reuse::stride_for(o.n_ctx, every.div_ceil(reuse::INTERVAL_ALIGN) * reuse::INTERVAL_ALIGN, interval);
    if interval > 0 {
        eprintln!("[serve] interval checkpoints: {interval}, every {stride} tokens");
    }
    let cache = o.cache_dir.as_ref().filter(|_| o.parallel == 1).and_then(|d| {
        let id = streammoe_chat_core::engine::cache_identity(&ctx, &art, o.precision, o.kv);
        match cache::DiskCache::open(d, (o.cache_gib * GIB) as u64, &id) {
            Ok(c) => {
                eprintln!("[serve] cache: {} ({} prompts of this model, {:.2} GiB of {} GiB)", d.display(), c.len(),
                          c.total_bytes() as f64 / GIB, o.cache_gib);
                Some(c)
            }
            Err(e) => {
                eprintln!("[serve] --cache-dir {}: {e}; prompt cache on disk off", d.display());
                None
            }
        }
    });
    if o.cache_dir.is_some() && o.parallel > 1 {
        eprintln!("[serve] --cache-dir is off: it needs --parallel 1");
    }
    let ckpts = reuse::Ckpts { end: ckpt, prefix, interval, stride };
    let mut engine = Engine::new(ctx, tok, o.parallel, ckpts, cache, spec, status.clone());
    status.lock().unwrap().ready = true;
    eprintln!("[serve] ready: http://{}:{}/v1 (model \"{alias}\")", o.host, o.port);
    drop(server);
    engine.run(rx);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(a: &[&str]) -> Result<Opts, String> {
        let mut v = vec!["streammoe-serve".to_string()];
        v.extend(a.iter().map(|s| s.to_string()));
        parse_opts(&v)
    }

    #[test]
    fn flags() {
        let o = opts(&["--model", "/m", "--cap", "auto", "--cap-max", "6", "-c", "4096", "-np", "2",
                       "--port", "9000", "--api-key", "k", "--alias", "qwen", "--spec", "--prefetch", "4"]).unwrap();
        assert_eq!(o.model, PathBuf::from("/m"));
        assert_eq!((o.cap, o.cap_max, o.n_ctx, o.parallel, o.port), (Cap::Auto, 6.0, 4096, 2, 9000));
        assert_eq!((o.api_key.as_deref(), o.alias.as_deref(), o.spec, o.prefetch), (Some("k"), Some("qwen"), true, Some(4)));
        assert_eq!(o.host, "127.0.0.1");
        assert_eq!(opts(&["--cap-gib", "4.5"]).unwrap().cap, Cap::Gib(4.5));
        assert_eq!(opts(&["--cap", "3"]).unwrap().cap, Cap::Gib(3.0));
        assert_eq!(opts(&[]).unwrap().cap, Cap::None);
    }

    #[test]
    fn bad_flags() {
        assert!(opts(&["--parallel", "5"]).is_err());
        assert!(opts(&["-np", "0"]).is_err());
        assert!(opts(&["--precision", "2"]).is_err());
        assert!(opts(&["--cap-gib", "x"]).is_err());
        assert!(opts(&["--port"]).is_err());
        assert!(opts(&["--bogus"]).is_err());
        assert_eq!(opts(&["--help"]).unwrap_err(), "");
        assert!(!opts(&["--no-banner"]).unwrap().banner);
    }

    #[test]
    fn engine_version_is_read() {
        let v = engine_version();
        assert!(v.chars().next().is_some_and(|c| c.is_ascii_digit()), "{v}");
        assert!(FAVICON.contains("<svg"));
    }
}
