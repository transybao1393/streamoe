//! The decode side of one request: sampler state, the stop-string
//! scan, `max_tokens`, cancellation, an optional `response_format`
//! constraint and an optional prompt-lookup drafter. It is fed one row
//! of logits at a time ([`Answer::next`]) and says which token to
//! evaluate next, so the caller decides how tokens are evaluated
//! (streammoe-serve decodes several answers in one
//! `Ctx::eval_requests` pass; [`crate::session::Session`] one at a
//! time).

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::constrain::{Constraint, Grammar, Refused, Vocab};
use crate::lookup::Drafter;
use crate::sampler::{self, Params, Rng};
use crate::stop::{self, Scan};
use crate::tok::Tok;

/// What [`Answer`] needs of a tokenizer: the end-of-answer tokens and
/// decoding. [`Tok`] is one; tests use a table.
pub trait Decode {
    /// `t` ends an answer.
    fn is_end(&self, t: i32) -> bool;
    /// Text of `ids` (special tokens included); `None` for an id
    /// outside the vocabulary.
    fn decode(&self, ids: &[i32]) -> Option<String>;
}

impl Decode for Tok {
    fn is_end(&self, t: i32) -> bool {
        Tok::is_end(self, t)
    }

    fn decode(&self, ids: &[i32]) -> Option<String> {
        Tok::decode(self, ids)
    }
}

/// Why an answer ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// An end-of-answer token, a stop string, or a complete
    /// `response_format` value.
    Stop,
    /// `max_tokens` (or the context) ran out.
    Length,
    /// The caller cancelled it ([`Answer::cancel`], the cancel flag).
    Cancelled,
    /// The answer is tool calls (`finish_reason: "tool_calls"`). The
    /// front end decides it from the parsed calls; [`Answer`] itself
    /// ends with [`Finish::Stop`].
    ToolCalls,
}

impl Finish {
    /// OpenAI's `finish_reason` (`cancelled` has none there; serve
    /// reports it as `stop`).
    pub fn as_str(self) -> &'static str {
        match self {
            Finish::Stop => "stop",
            Finish::Length => "length",
            Finish::Cancelled => "cancelled",
            Finish::ToolCalls => "tool_calls",
        }
    }
}

/// One step of [`Answer::next`].
#[derive(Debug, Default, PartialEq)]
pub struct Next {
    /// Text that became final with this step (often empty: a partial
    /// stop string or a split character is held back).
    pub text: String,
    /// The token to evaluate next; `None` once the answer ended
    /// ([`Answer::finish`] says why). An ending token is never
    /// evaluated.
    pub token: Option<i32>,
}

/// One answer from its first logits to its end.
pub struct Answer {
    params: Params,
    max_tokens: usize,
    stop: Vec<String>,
    constraint: Option<Constraint>,
    /// Prompt-lookup drafting (streammoe-serve `--spec`); the caller
    /// runs the verify pass and feeds each kept row to [`Answer::next`].
    pub spec: Option<Drafter>,
    rng: Rng,
    generated: Vec<i32>,
    counts: HashMap<i32, u32>,
    /// Bytes of the decoded answer already handed out.
    sent: usize,
    finish: Option<Finish>,
    /// The answer ended at a stop string (its text is cut there).
    cut: bool,
    cancel: Arc<AtomicBool>,
    refused: Option<Refused>,
    trigger: Option<Trigger>,
}

/// `tool_choice: auto`: free text until the model writes `<tool_call>`
/// (outside a think block), then the call grammar.
struct Trigger {
    grammar: Arc<Grammar>,
    vocab: Arc<Vocab>,
    /// The answer starts inside a think block: look after `</think>`.
    think: bool,
    /// Where the search goes on (bytes of the text before it were
    /// looked at).
    from: usize,
    /// The end of the think block, once seen.
    body: Option<usize>,
}

fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    hay.get(from..)?.windows(needle.len()).position(|w| w == needle).map(|i| from + i)
}

impl Trigger {
    /// Where the text after a `<tool_call>` in `text` starts, if one
    /// is there now.
    fn find(&mut self, text: &[u8]) -> Option<usize> {
        const THINK_END: &[u8] = b"</think>";
        let open = crate::tools::OPEN.as_bytes();
        let body = match self.body {
            Some(b) => b,
            None if !self.think => {
                self.body = Some(0);
                0
            }
            None => match find(text, THINK_END, self.from) {
                Some(i) => {
                    self.body = Some(i + THINK_END.len());
                    self.from = i + THINK_END.len();
                    i + THINK_END.len()
                }
                None => {
                    self.from = text.len().saturating_sub(THINK_END.len() - 1);
                    return None;
                }
            },
        };
        let from = self.from.max(body);
        match find(text, open, from) {
            Some(i) => Some(i + open.len()),
            None => {
                self.from = text.len().saturating_sub(open.len() - 1).max(body);
                None
            }
        }
    }
}

impl Answer {
    /// An answer of at most `max_tokens` tokens, cut at the first of
    /// `stop`, under `constraint` if any. `cancel`, when given, is a
    /// flag another thread may set to end the answer (else a fresh
    /// one, see [`Answer::cancel_flag`]). The random stream is seeded
    /// from `params.seed`, else from the clock.
    pub fn new(params: Params, max_tokens: usize, stop: Vec<String>, constraint: Option<Constraint>,
               cancel: Option<Arc<AtomicBool>>) -> Self {
        let rng = params.seed.map_or_else(Rng::from_time, Rng::seeded);
        Self {
            params, max_tokens, stop, constraint, spec: None, rng, generated: Vec::new(), counts: HashMap::new(),
            sent: 0, finish: None, cut: false, cancel: cancel.unwrap_or_default(), refused: None, trigger: None,
        }
    }

    /// `tool_choice: auto` ([`crate::tools::Plan::trigger`]): once the
    /// answer writes `<tool_call>` — after `</think>` when it starts
    /// inside a think block (`think`) — the rest follows `grammar`
    /// (built with [`crate::constrain::CallStart::AfterOpen`]). Before
    /// that the answer is free text, as without tools. Not with a
    /// constraint from the start.
    pub fn tool_trigger(&mut self, grammar: Arc<Grammar>, vocab: Arc<Vocab>, think: bool) {
        self.trigger = Some(Trigger { grammar, vocab, think, from: 0, body: None });
    }

    /// A tool call started and is constrained now (or the answer was
    /// constrained from the start).
    pub fn constrained(&self) -> bool {
        self.constraint.is_some()
    }

    /// The next token from `logits` (the row after the last evaluated
    /// token; changed in place by the mask, penalties and bias), and the
    /// text that became final. Ends the answer at an end token, a stop
    /// string, a complete constrained value, `max_tokens`, or when
    /// cancelled; after that it returns no token.
    pub fn next(&mut self, tok: &impl Decode, logits: &mut [f32]) -> Next {
        let mut out = Next::default();
        if self.finish.is_some() {
            return out;
        }
        if self.cancel.load(Ordering::Relaxed) {
            self.finish = Some(Finish::Cancelled);
            return out;
        }
        if self.generated.len() >= self.max_tokens {
            self.finish = Some(Finish::Length);
            return out;
        }
        if let Some(c) = &mut self.constraint {
            c.apply(logits);
        }
        let t = sampler::sample(logits, &self.params, &self.counts, &mut self.rng);
        if tok.is_end(t) {
            self.finish = Some(Finish::Stop);
            return out;
        }
        if let Some(c) = &mut self.constraint {
            if let Err(e) = c.accept(t) {
                // Cannot happen: the mask allowed it.
                self.refused = Some(e);
                self.finish = Some(Finish::Stop);
                return out;
            }
        }
        self.generated.push(t);
        *self.counts.entry(t).or_insert(0) += 1;
        let text = tok.decode(&self.generated).unwrap_or_default();
        if self.constraint.is_none() {
            if let Some(tr) = &mut self.trigger {
                if let Some(at) = tr.find(text.as_bytes()) {
                    let tr = self.trigger.take().expect("just found");
                    let mut c = Constraint::new(tr.grammar, tr.vocab);
                    // The rest of the token that wrote `<tool_call>`.
                    if !c.accept_bytes(&text.as_bytes()[at..]) {
                        self.refused = Some(Refused(t));
                        self.finish = Some(Finish::Stop);
                    }
                    self.constraint = Some(c);
                }
            }
        }
        match stop::scan(&text, self.sent, &self.stop) {
            Scan::Stop(at) => {
                if at > self.sent {
                    out.text = text[self.sent..at].to_string();
                }
                self.sent = at;
                self.cut = true;
                self.finish = Some(Finish::Stop);
            }
            Scan::Emit(end) => {
                if end > self.sent {
                    out.text = text[self.sent..end].to_string();
                    self.sent = end;
                }
                // The value is complete: end now, without evaluating
                // the token only an end token could follow.
                if self.constraint.as_ref().is_some_and(Constraint::must_end) {
                    self.finish = Some(Finish::Stop);
                } else {
                    out.token = Some(t);
                }
            }
        }
        if self.finish.is_some() {
            out.token = None;
        }
        out
    }

    /// The text not handed out yet, once the answer ended: what a
    /// partial stop string or a split character held back (nothing
    /// after a stop string). Each byte is handed out once.
    pub fn rest(&mut self, tok: &impl Decode) -> String {
        if self.cut {
            return String::new();
        }
        let text = tok.decode(&self.generated).unwrap_or_default();
        if text.len() <= self.sent {
            return String::new();
        }
        let piece = text[self.sent..].to_string();
        self.sent = text.len();
        piece
    }

    /// End the answer: the next [`Answer::next`] returns no token.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    /// The flag [`Answer::cancel`] sets (another thread may set it too).
    pub fn cancel_flag(&self) -> &Arc<AtomicBool> {
        &self.cancel
    }

    /// Why it ended (`None` while it runs).
    pub fn finish(&self) -> Option<Finish> {
        self.finish
    }

    /// The tokens sampled so far (without an end token).
    pub fn generated(&self) -> &[i32] {
        &self.generated
    }

    /// Tokens it may still generate.
    pub fn room(&self) -> usize {
        self.max_tokens.saturating_sub(self.generated.len())
    }

    /// The request's sampling settings.
    pub fn params(&self) -> &Params {
        &self.params
    }

    /// The `response_format` constraint, if any (its mask stats).
    pub fn constraint(&self) -> Option<&Constraint> {
        self.constraint.as_ref()
    }

    /// The token the constraint refused, once: it ended the answer
    /// (never expected: the mask allows only accepted tokens).
    pub fn take_refused(&mut self) -> Option<Refused> {
        self.refused.take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constrain::{Grammar, Vocab};

    /// Token `i` is `PIECES[i]`; 0 is the end token.
    const PIECES: &[&str] = &["<end>", "Hel", "lo", " wor", "ld", " EN", "D", "{", "}", "\"a\"", ":", "1", "é",
                              "Sure.", "<tool_call>", "\n<function=f>\n", "</function>\n</tool_call>", "</think>"];

    struct Table;

    impl Decode for Table {
        fn is_end(&self, t: i32) -> bool {
            t == 0
        }
        fn decode(&self, ids: &[i32]) -> Option<String> {
            let bytes: Vec<u8> = ids.iter().map(|&i| PIECES.get(i as usize).map(|p| p.as_bytes()))
                .collect::<Option<Vec<_>>>()?.concat();
            Some(String::from_utf8_lossy(&bytes).into_owned())
        }
    }

    fn greedy() -> Params {
        Params { temperature: 0.0, ..Params::default() }
    }

    /// A row whose argmax is `t`.
    fn row(t: i32) -> Vec<f32> {
        let mut l = vec![0.0; PIECES.len()];
        l[t as usize] = 5.0;
        l
    }

    /// Feed the answer the rows `script` picks, as a caller would:
    /// stop when it returns no token. Returns the text and the tokens
    /// it asked to evaluate.
    fn drive(a: &mut Answer, script: &[i32]) -> (String, Vec<i32>) {
        let (mut text, mut evaluated) = (String::new(), Vec::new());
        for &t in script {
            let n = a.next(&Table, &mut row(t));
            text += &n.text;
            match n.token {
                Some(t) => evaluated.push(t),
                None => break,
            }
        }
        text += &a.rest(&Table);
        (text, evaluated)
    }

    #[test]
    fn ends_at_the_end_token_without_evaluating_it() {
        let mut a = Answer::new(greedy(), 100, vec![], None, None);
        let (text, ev) = drive(&mut a, &[1, 2, 3, 4, 0, 1]);
        assert_eq!(text, "Hello world");
        assert_eq!(ev, [1, 2, 3, 4]);
        assert_eq!(a.finish(), Some(Finish::Stop));
        assert_eq!(a.generated(), [1, 2, 3, 4]);
        // Ended: no more tokens, no more text.
        assert_eq!(a.next(&Table, &mut row(1)), Next::default());
        assert_eq!(a.rest(&Table), "");
    }

    #[test]
    fn max_tokens_is_length() {
        let mut a = Answer::new(greedy(), 2, vec![], None, None);
        let (text, ev) = drive(&mut a, &[1, 2, 3]);
        assert_eq!((text.as_str(), ev.as_slice(), a.finish()), ("Hello", &[1, 2][..], Some(Finish::Length)));
        assert_eq!(a.room(), 0);
    }

    #[test]
    fn stop_string_across_tokens_is_cut_and_not_evaluated() {
        let mut a = Answer::new(greedy(), 100, vec!["END".into()], None, None);
        let mut text = String::new();
        // "EN" may start the stop: held back.
        for (t, want) in [(1, "Hel"), (2, "lo"), (5, " ")] {
            let n = a.next(&Table, &mut row(t));
            assert_eq!((n.text.as_str(), n.token), (want, Some(t)));
            text += &n.text;
        }
        let n = a.next(&Table, &mut row(6));
        assert_eq!(n.token, None);
        text += &(n.text + &a.rest(&Table));
        assert_eq!(text, "Hello ");
        assert_eq!(a.finish(), Some(Finish::Stop));
        // The token that completed the stop string was sampled, not evaluated.
        assert_eq!(a.generated(), [1, 2, 5, 6]);
    }

    #[test]
    fn held_back_text_comes_out_at_the_end() {
        let mut a = Answer::new(greedy(), 3, vec!["ENDX".into()], None, None);
        let (text, _) = drive(&mut a, &[1, 5, 6, 2]);
        assert_eq!((text.as_str(), a.finish()), ("Hel END", Some(Finish::Length)));
    }

    #[test]
    fn cancel_flag_ends_before_sampling() {
        let flag = Arc::new(AtomicBool::new(false));
        let mut a = Answer::new(greedy(), 100, vec![], None, Some(flag.clone()));
        assert_eq!(a.next(&Table, &mut row(1)).token, Some(1));
        flag.store(true, Ordering::Relaxed);
        assert_eq!(a.next(&Table, &mut row(2)).token, None);
        assert_eq!(a.finish(), Some(Finish::Cancelled));
        // "Hel" was handed out already.
        assert_eq!(a.rest(&Table), "");
        let b = Answer::new(greedy(), 1, vec![], None, None);
        b.cancel();
        assert!(b.cancel_flag().load(Ordering::Relaxed));
    }

    #[test]
    fn constraint_masks_and_ends_on_a_complete_value() {
        let bytes = PIECES.iter().enumerate().map(|(i, p)| (i > 0).then(|| p.as_bytes().to_vec())).collect();
        let v = Arc::new(Vocab::new(bytes, &[0]));
        let schema = serde_json::json!({"type": "object", "properties": {"a": {"type": "integer"}},
                                        "required": ["a"], "additionalProperties": false});
        let g = Arc::new(Grammar::from_schema(&schema, true).unwrap());
        let mut a = Answer::new(greedy(), 100, vec![], Some(Constraint::new(g.clone(), v)), None);
        // The model would say "Hello": the mask makes it '{' first.
        let mut l = row(1);
        let n = a.next(&Table, &mut l);
        assert_eq!((n.text.as_str(), n.token), ("{", Some(7)));
        assert_eq!(l[1], f32::NEG_INFINITY);
        let (text, ev) = drive(&mut a, &[9, 10, 11, 8, 8]);
        assert_eq!(text, "\"a\":1}");
        // '}' completed the value: the answer ends without evaluating it.
        assert_eq!(ev, [9, 10, 11]);
        assert_eq!(a.finish(), Some(Finish::Stop));
        assert!(g.matches(b"{\"a\":1}"));
        assert_eq!(a.constraint().unwrap().stats().steps, 5);
        assert!(a.take_refused().is_none());
    }

    #[test]
    fn split_character_is_held_until_complete() {
        // A table whose token 12 decodes to half of 'é' alone would show
        // U+FFFD; here 'é' is whole, so it streams at once.
        let mut a = Answer::new(greedy(), 100, vec![], None, None);
        let (text, _) = drive(&mut a, &[12, 2, 0]);
        assert_eq!(text, "élo");
    }

    /// `tool_choice: auto`: free text (nothing masked) until the
    /// answer writes `<tool_call>` after the think block, then the call
    /// grammar, and the end once the call is complete.
    #[test]
    fn tool_trigger_switches_to_the_call_grammar() {
        use crate::constrain::{CallStart, ToolSpec};
        let bytes: Vec<_> = PIECES.iter().enumerate().map(|(i, p)| (i > 0).then(|| p.as_bytes().to_vec())).collect();
        let v = Arc::new(Vocab::new(bytes, &[0]));
        let none = serde_json::Value::Null;
        let g = Arc::new(Grammar::tool_calls(&[ToolSpec { name: "f", parameters: &none }], CallStart::AfterOpen,
                                             false, false).unwrap());
        let mut a = Answer::new(greedy(), 100, vec![], None, None);
        a.tool_trigger(g.clone(), v.clone(), false);
        // Free text: "Hel" is not masked.
        let mut l = row(1);
        assert_eq!(a.next(&Table, &mut l).token, Some(1));
        assert!(l.iter().all(|x| x.is_finite()) && !a.constrained());
        assert_eq!(a.next(&Table, &mut row(14)).token, Some(14));
        assert!(a.constrained());
        // The model would say "Hel": the mask makes it the call.
        let mut l = row(1);
        assert_eq!(a.next(&Table, &mut l).token, Some(15));
        assert_eq!(l[1], f32::NEG_INFINITY);
        let (text, ev) = drive(&mut a, &[16, 1]);
        assert_eq!(ev, [16]);
        assert_eq!(a.finish(), Some(Finish::Stop));
        assert_eq!(text, "</function>\n</tool_call>");
        assert_eq!(a.generated(), [1, 14, 15, 16]);
        // In a think block a `<tool_call>` is reasoning: no switch.
        let mut a = Answer::new(greedy(), 100, vec![], None, None);
        a.tool_trigger(g.clone(), v.clone(), true);
        drive(&mut a, &[13, 14, 15]);
        assert!(!a.constrained());
        let mut a = Answer::new(greedy(), 100, vec![], None, None);
        a.tool_trigger(g, v, true);
        drive(&mut a, &[13, 17, 14]);
        assert!(a.constrained());
        assert_eq!(Finish::ToolCalls.as_str(), "tool_calls");
    }

    #[test]
    fn seeded_sampling_repeats() {
        let p = Params { temperature: 1.0, top_k: 0, top_p: 1.0, seed: Some(7), ..Params::default() };
        let flat = vec![1.0; PIECES.len()];
        let run = || {
            let mut a = Answer::new(p.clone(), 8, vec![], None, None);
            (0..8).filter_map(|_| a.next(&Table, &mut flat.clone()).token).collect::<Vec<_>>()
        };
        assert_eq!(run(), run());
    }
}
