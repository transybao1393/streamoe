//! `engine` feature: [`EvalCtx`] for `streammoe::Ctx`, and the prompt
//! cache's model identity.

use std::io::{self, Read, Write};
use std::path::Path;

use streammoe::{Ctx, KvFormat, ReqId, StageInput, StageOutput};

use crate::sequence::EvalCtx;

impl EvalCtx for Ctx {
    /// Sequence 0 runs the single-sequence path (`eval_token` for one
    /// token, `eval_prompt` for several), another id `eval_request`.
    fn eval(&mut self, seq: u64, toks: &[i32], start: usize, logits: &mut [f32]) -> Result<(), String> {
        let r = if seq != ReqId::DEFAULT.0 {
            // One token is `eval_token`'s path, several `eval_prompt`'s.
            self.eval_request(ReqId(seq), StageInput::Tokens(toks), start, StageOutput::Logits(logits))
        } else if toks.len() == 1 {
            self.eval_token(toks[0], start, 0, logits)
        } else {
            self.eval_prompt(toks, start, 0, logits)
        };
        r.map_err(|e| e.to_string())
    }

    /// The default sequence clears; another gives its slot back and
    /// takes it again, which resets it (nothing is allocated).
    fn reset(&mut self, seq: u64) {
        if seq == ReqId::DEFAULT.0 {
            self.memory_clear();
        } else {
            self.drop_request(ReqId(seq));
            self.admit_request(ReqId(seq)).expect("re-admit a just released slot");
        }
    }

    fn checkpoint_pos(&mut self, pos: usize) -> Result<(), String> {
        Ctx::checkpoint_pos(self, pos as i32).map_err(|e| e.to_string())
    }

    fn restore_to(&mut self, pos: usize) -> Result<(), String> {
        Ctx::restore_to(self, pos as i32).map_err(|e| e.to_string())
    }

    fn forget_pos(&mut self, pos: usize) {
        Ctx::forget_pos(self, pos as i32);
    }

    fn state_size(&self) -> usize {
        Ctx::state_size(self)
    }

    fn state_write(&mut self, w: &mut dyn Write) -> io::Result<u64> {
        Ctx::state_write(self, w)
    }

    fn state_read(&mut self, r: &mut dyn Read, len: usize) -> io::Result<()> {
        Ctx::state_read(self, r, len)
    }
}

/// What a prompt-cache file ([`crate::cache::DiskCache`]) must match
/// to be loaded: the variant, the expert precision, the KV format, the
/// vocabulary and the weight file in `art` (its size and time).
pub fn cache_identity(ctx: &Ctx, art: &Path, precision: u32, kv: KvFormat) -> String {
    let w = std::fs::metadata(art.join("model_weights.bin")).ok();
    let mtime = w.as_ref().and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
    format!("{}|{precision}-bit|kv {kv:?}|vocab {}|weights {}:{mtime}|state v1", ctx.model_name(), ctx.n_vocab(),
            w.map_or(0, |m| m.len()))
}
