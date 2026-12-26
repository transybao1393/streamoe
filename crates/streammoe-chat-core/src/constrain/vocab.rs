//! The vocabulary as byte strings, in a trie walked with the
//! recognizer to find every token that keeps the answer valid.

use tokenizers::Tokenizer;
use tokenizers::DecoderWrapper;

use super::machine::{Frame, State, Step};
use super::schema::Grammar;

/// Every token's bytes in a trie, nodes in preorder, so the walk is a
/// forward scan that skips a refused node's whole subtree.
pub struct Vocab {
    /// Token ids `0..n_tokens` (the model's logits row may be longer:
    /// the rest is never allowed).
    n_tokens: usize,
    /// The end-of-answer tokens, allowed once the value is complete.
    ends: Vec<u32>,
    /// Each token's bytes (`None`: never generated under a constraint,
    /// such as special tokens).
    bytes: Vec<Option<Box<[u8]>>>,
    byte: Vec<u8>,
    depth: Vec<u16>,
    /// One past the node's subtree.
    end: Vec<u32>,
    /// The tokens whose bytes end at node `i`:
    /// `toks[first[i]..first[i + 1]]`.
    first: Vec<u32>,
    toks: Vec<u32>,
    max_depth: usize,
    /// Tokens an unbounded string's body takes whole: printable bytes
    /// but `"` and `\`, and well-formed UTF-8 (the last character may
    /// be cut off). A bitset over token ids.
    clean: Vec<u64>,
    /// Nodes holding a `"` or `\` after a clean path that ends on a
    /// character boundary: inside a string, the only subtrees that
    /// still need a walk.
    frontier: Vec<u32>,
}

/// Where a path stands as string-body text (`Vocab::clean`).
#[derive(Clone, Copy, PartialEq)]
enum Clean {
    Boundary,
    /// Inside a character: `need` continuation bytes left, the next in
    /// `lo..=hi`.
    Mid { need: u8, lo: u8, hi: u8 },
    Dirty,
}

impl Clean {
    fn step(self, b: u8) -> Clean {
        match self {
            Clean::Dirty => Clean::Dirty,
            Clean::Mid { need, lo, hi } => {
                if !(lo..=hi).contains(&b) {
                    Clean::Dirty
                } else if need == 1 {
                    Clean::Boundary
                } else {
                    Clean::Mid { need: need - 1, lo: 0x80, hi: 0xbf }
                }
            }
            // The same classes as `machine.rs`'s string body.
            Clean::Boundary => match b {
                b'"' | b'\\' | 0x00..=0x1f => Clean::Dirty,
                0x20..=0x7f => Clean::Boundary,
                0xc2..=0xdf => Clean::Mid { need: 1, lo: 0x80, hi: 0xbf },
                0xe0 => Clean::Mid { need: 2, lo: 0xa0, hi: 0xbf },
                0xed => Clean::Mid { need: 2, lo: 0x80, hi: 0x9f },
                0xe1..=0xef => Clean::Mid { need: 2, lo: 0x80, hi: 0xbf },
                0xf0 => Clean::Mid { need: 3, lo: 0x90, hi: 0xbf },
                0xf1..=0xf3 => Clean::Mid { need: 3, lo: 0x80, hi: 0xbf },
                0xf4 => Clean::Mid { need: 3, lo: 0x80, hi: 0x8f },
                _ => Clean::Dirty,
            },
        }
    }
}

impl Vocab {
    /// A vocabulary from each token's bytes (`None` or empty: never
    /// allowed) and the end-of-answer token ids.
    pub fn new(bytes: Vec<Option<Vec<u8>>>, ends: &[i32]) -> Self {
        let bytes: Vec<Option<Box<[u8]>>> = bytes.into_iter()
            .map(|b| b.filter(|b| !b.is_empty()).map(Vec::into_boxed_slice)).collect();
        let mut order: Vec<u32> = (0..bytes.len() as u32).filter(|&i| bytes[i as usize].is_some()).collect();
        order.sort_by(|&a, &b| bytes[a as usize].cmp(&bytes[b as usize]));
        let mut v = Self {
            n_tokens: bytes.len(),
            ends: ends.iter().filter(|&&e| e >= 0).map(|&e| e as u32).collect(),
            bytes: Vec::new(),
            byte: Vec::new(),
            depth: Vec::new(),
            end: Vec::new(),
            first: Vec::new(),
            toks: Vec::new(),
            max_depth: 0,
            clean: Vec::new(),
            frontier: Vec::new(),
        };
        // Sorted strings give the trie in preorder: each one adds the
        // nodes past its common prefix with the one before.
        let mut path: Vec<u32> = Vec::new();
        let mut prev: &[u8] = &[];
        for &id in &order {
            let s = bytes[id as usize].as_deref().expect("filtered");
            let l = prev.iter().zip(s).take_while(|(a, b)| a == b).count();
            while path.len() > l {
                let nd = path.pop().expect("nonempty");
                v.end[nd as usize] = v.byte.len() as u32;
            }
            for (d, &b) in s.iter().enumerate().skip(l) {
                path.push(v.byte.len() as u32);
                v.byte.push(b);
                v.depth.push((d + 1).min(u16::MAX as usize) as u16);
                v.end.push(0);
                v.first.push(v.toks.len() as u32);
            }
            v.max_depth = v.max_depth.max(s.len());
            // The token ends at the last node of its path (a duplicate
            // byte string lands on the same node: still the last one).
            v.toks.push(id);
            prev = s;
        }
        while let Some(nd) = path.pop() {
            v.end[nd as usize] = v.byte.len() as u32;
        }
        v.first.push(v.toks.len() as u32);
        v.bytes = bytes;
        // The string-body classes, along the trie in preorder.
        v.clean = vec![0; v.n_tokens.div_ceil(64)];
        let mut at = vec![Clean::Boundary; v.max_depth + 1];
        for i in 0..v.byte.len() {
            let d = v.depth[i] as usize;
            let (parent, b) = (at[d - 1], v.byte[i]);
            if parent == Clean::Boundary && (b == b'"' || b == b'\\') {
                v.frontier.push(i as u32);
            }
            at[d] = parent.step(b);
            if at[d] != Clean::Dirty {
                for &t in &v.toks[v.first[i] as usize..v.first[i + 1] as usize] {
                    v.clean[(t >> 6) as usize] |= 1 << (t & 63);
                }
            }
        }
        v
    }

    /// The vocabulary of a Hugging Face tokenizer: [`token_bytes`], and
    /// `ends` the tokens that end an answer.
    pub fn from_tokenizer(tok: &Tokenizer, ends: &[i32]) -> Self {
        Self::new(token_bytes(tok), ends)
    }

    /// Token ids covered (the tokenizer's vocabulary size).
    pub fn len(&self) -> usize {
        self.n_tokens
    }

    /// No tokens.
    pub fn is_empty(&self) -> bool {
        self.n_tokens == 0
    }

    /// Trie nodes.
    pub fn nodes(&self) -> usize {
        self.byte.len()
    }

    /// The bytes of token `t` (`None`: never allowed).
    pub fn bytes(&self, t: i32) -> Option<&[u8]> {
        self.bytes.get(usize::try_from(t).ok()?)?.as_deref()
    }

    /// `t` ends an answer.
    pub fn is_end(&self, t: i32) -> bool {
        t >= 0 && self.ends.contains(&(t as u32))
    }

    pub(crate) fn ends(&self) -> &[u32] {
        &self.ends
    }

    /// Set in `out` (a bitset over token ids, cleared by the caller)
    /// every token whose bytes `state` accepts. `walk` holds reusable
    /// buffers.
    pub(crate) fn walk(&self, g: &Grammar, state: &State, w: &mut Walk, out: &mut [u64]) {
        if w.states.len() < self.max_depth + 1 {
            w.states.resize_with(self.max_depth + 1, State::default);
            w.src.resize(self.max_depth + 1, 0);
        }
        w.states[0].copy_from(state);
        w.src[0] = 0;
        if state.in_free_string(g) {
            // Every clean token leaves the state as it is; only the
            // subtrees that close the string or escape need the walk.
            for (o, c) in out.iter_mut().zip(&self.clean) {
                *o |= c;
            }
            for &f in &self.frontier {
                self.walk_range(g, w, out, f as usize, self.end[f as usize] as usize);
            }
        } else {
            self.walk_range(g, w, out, 0, self.byte.len());
        }
    }

    /// Walk the nodes `lo..hi` (a subtree, or the whole trie) from the
    /// state in `w.states[0]`, which stands at `lo`'s parent.
    fn walk_range(&self, g: &Grammar, w: &mut Walk, out: &mut [u64], lo: usize, hi: usize) {
        let base = self.depth[lo] as usize - 1;
        let mut i = lo;
        while i < hi {
            let d = self.depth[i] as usize - base;
            let p = w.src[d - 1];
            let (lo, hi) = w.states.split_at_mut(d);
            match lo[p].step(g, self.byte[i], &mut hi[0], &mut w.scratch) {
                Step::Dead => {
                    i = self.end[i] as usize;
                    continue;
                }
                Step::Same => w.src[d] = p,
                Step::New => w.src[d] = d,
            }
            for &t in &self.toks[self.first[i] as usize..self.first[i + 1] as usize] {
                out[(t >> 6) as usize] |= 1 << (t & 63);
            }
            i += 1;
        }
    }
}

/// Buffers for [`Vocab::walk`]: a state per trie depth.
#[derive(Default)]
pub(crate) struct Walk {
    states: Vec<State>,
    /// `src[d]`: which buffer holds the state at depth `d` (a byte that
    /// changes nothing keeps its parent's).
    src: Vec<usize>,
    scratch: Vec<Frame>,
}

/// GPT-2's byte-to-character map (byte-level BPE): printable bytes map
/// to themselves, the others to U+0100 onward.
fn byte_level_inverse() -> std::collections::HashMap<char, u8> {
    let mut bs: Vec<u32> = Vec::new();
    bs.extend(b'!' as u32..=b'~' as u32);
    bs.extend(0xa1..=0xac);
    bs.extend(0xae..=0xff);
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    bs.into_iter().zip(cs).map(|(b, c)| (char::from_u32(c).expect("valid"), b as u8)).collect()
}

/// Each token's bytes as the tokenizer's decoder writes them, so that
/// a sequence's decoded text is the concatenation of its tokens'
/// bytes. Special added tokens are `None` (never generated under a
/// constraint); other added tokens are their text.
///
/// Byte-level BPE (Qwen, Nemotron-H) maps each character back to its
/// byte. Other tokenizers are handled on a best-effort basis:
/// SentencePiece's `▁` is a space and `<0xNN>` byte-fallback tokens are
/// that byte.
pub fn token_bytes(tok: &Tokenizer) -> Vec<Option<Vec<u8>>> {
    let n = tok.get_vocab_size(true);
    let added = tok.get_added_tokens_decoder();
    let byte_level = matches!(tok.get_decoder(), Some(DecoderWrapper::ByteLevel(_)))
        || matches!(tok.get_decoder(), Some(DecoderWrapper::Sequence(_)) if is_byte_level_seq(tok));
    let inv = byte_level_inverse();
    (0..n as u32).map(|id| {
        if let Some(a) = added.get(&id) {
            return (!a.special).then(|| a.content.clone().into_bytes());
        }
        let s = tok.id_to_token(id)?;
        if byte_level {
            s.chars().map(|c| inv.get(&c).copied()).collect()
        } else if let Some(h) = s.strip_prefix("<0x").and_then(|h| h.strip_suffix('>')).filter(|h| h.len() == 2) {
            u8::from_str_radix(h, 16).ok().map(|b| vec![b])
        } else {
            Some(s.replace('\u{2581}', " ").into_bytes())
        }
    }).collect()
}

/// A decoder sequence that holds a byte-level step.
fn is_byte_level_seq(tok: &Tokenizer) -> bool {
    serde_json::to_value(tok.get_decoder()).ok()
        .and_then(|v| v["decoders"].as_array().map(|d| d.iter().any(|x| x["type"] == "ByteLevel")))
        .unwrap_or(false)
}
