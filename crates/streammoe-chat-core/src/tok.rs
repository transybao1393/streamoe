//! The model's tokenizer, loaded from the model folder, with the
//! special tokens that end an answer.

use std::path::{Path, PathBuf};

use tokenizers::Tokenizer;

use crate::template::Kind;

/// A loaded tokenizer and its end-of-answer tokens.
pub struct Tok {
    /// The Hugging Face tokenizer, for what this type does not wrap.
    pub tok: Tokenizer,
    /// `<|im_end|>`: the end of an answer.
    pub im_end: i32,
    /// `<|endoftext|>` (Nemotron-H: `</s>`; [`Kind::eos_token`]).
    pub eos: i32,
    /// Vocabulary size, added tokens included. Kept here because
    /// tokenizers' `get_vocab_size(true)` builds the whole vocabulary
    /// map (~248K entries for Qwen) on every call: called per decoded
    /// token, it cost the server 16-27 ms per token (2026-12-28).
    n_vocab: i32,
}

/// The tokenizer file of the model folder `model`: the MLX download's
/// (`mlx-4bit/tokenizer.json`), or the copy next to a converted model.
pub fn tokenizer_path(model: &Path) -> Option<PathBuf> {
    [model.join("mlx-4bit/tokenizer.json"), model.join("tokenizer.json")].into_iter().find(|p| p.exists())
}

impl Tok {
    /// The tokenizer of the model folder `model` ([`tokenizer_path`]),
    /// for a model whose template is `kind`.
    pub fn load(model: &Path, kind: Kind) -> Result<Self, String> {
        let path = tokenizer_path(model)
            .ok_or_else(|| format!("no tokenizer.json in {} or its mlx-4bit/", model.display()))?;
        let tok = Tokenizer::from_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_tokenizer(tok, kind)
    }

    /// Wrap an already loaded tokenizer.
    pub fn from_tokenizer(tok: Tokenizer, kind: Kind) -> Result<Self, String> {
        let id = |s: &str| tok.token_to_id(s).map(|i| i as i32).ok_or_else(|| format!("tokenizer has no {s}"));
        let n_vocab = tok.get_vocab_size(true) as i32;
        Ok(Self { im_end: id("<|im_end|>")?, eos: id(kind.eos_token())?, n_vocab, tok })
    }

    /// `tok` ends an answer (`<|im_end|>` or the end of text).
    pub fn is_end(&self, tok: i32) -> bool {
        tok == self.im_end || tok == self.eos
    }

    /// The id of the token `name` (such as `<|im_start|>`), if the
    /// vocabulary has it.
    pub fn id(&self, name: &str) -> Option<i32> {
        self.tok.token_to_id(name).map(|i| i as i32)
    }

    /// Token ids of `text`; special tokens written in the text (such as
    /// `<|im_start|>`) are matched. Nothing is added (Qwen has no BOS).
    pub fn encode(&self, text: &str) -> Vec<i32> {
        match self.tok.encode(text, false) {
            Ok(e) => e.get_ids().iter().map(|&i| i as i32).collect(),
            Err(_) => Vec::new(),
        }
    }

    /// Text of `ids`, special tokens included (`</think>` must show for
    /// the reasoning split). `None` for an id outside the vocabulary.
    pub fn decode(&self, ids: &[i32]) -> Option<String> {
        if ids.iter().any(|&i| i < 0 || i >= self.n_vocab) {
            return None;
        }
        let ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        self.tok.decode(&ids, false).ok()
    }

    /// One token's text (a byte of a multi-byte character shows as
    /// U+FFFD), as serve's `/tokenize` `with_pieces` shows it.
    pub fn piece(&self, id: i32) -> String {
        self.decode(&[id]).unwrap_or_default()
    }
}
