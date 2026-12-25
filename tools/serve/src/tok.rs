//! The model's tokenizer: loaded from the model folder as `tools/chat`
//! does, with the special tokens the server needs.

use std::path::Path;

use tokenizers::Tokenizer;

pub struct Tok {
    pub tok: Tokenizer,
    /// `<|im_end|>`: the end of an answer.
    pub im_end: i32,
    /// `<|endoftext|>` (Nemotron-H: `</s>`).
    pub eos: i32,
}

/// The end-of-text token's name in the model's vocabulary.
pub const EOS: &str = if cfg!(feature = "nh") { "</s>" } else { "<|endoftext|>" };

impl Tok {
    /// The MLX download's tokenizer, or the copy next to a converted
    /// model.
    pub fn load(model: &Path) -> Result<Self, String> {
        let path = [model.join("mlx-4bit/tokenizer.json"), model.join("tokenizer.json")]
            .into_iter().find(|p| p.exists())
            .ok_or_else(|| format!("no tokenizer.json in {} or its mlx-4bit/", model.display()))?;
        let tok = Tokenizer::from_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let id = |s: &str| tok.token_to_id(s).map(|i| i as i32).ok_or_else(|| format!("tokenizer has no {s}"));
        Ok(Self { im_end: id("<|im_end|>")?, eos: id(EOS)?, tok })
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
        let n = self.tok.get_vocab_size(true) as i32;
        if ids.iter().any(|&i| i < 0 || i >= n) {
            return None;
        }
        let ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        self.tok.decode(&ids, false).ok()
    }

    /// One token's text, for `/tokenize`'s `with_pieces` (a byte of a
    /// multi-byte character shows as U+FFFD).
    pub fn piece(&self, id: i32) -> String {
        self.decode(&[id]).unwrap_or_default()
    }
}
