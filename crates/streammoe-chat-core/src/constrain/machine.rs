//! The byte recognizer: a pushdown automaton over a [`Grammar`].
//!
//! A *stack* is a list of [`Frame`]s, innermost last: the values being
//! written and where each one is. A [`State`] is a small set of stacks
//! (more than one only while an `anyOf` has not decided yet). Feeding a
//! byte maps every stack to its successors; a byte no stack accepts is
//! refused. Frames are small `Copy` values and a state reuses its
//! buffers, so stepping allocates nothing in the common case.

use super::schema::{Grammar, MAX_DIGITS, MAX_EXP_DIGITS, NONE, Node, NodeId, UNBOUNDED};

/// Deepest nesting of values (objects, arrays, strings) accepted.
pub(crate) const MAX_DEPTH: usize = 128;
/// Most `anyOf` alternatives kept alive at once.
pub(crate) const MAX_STACKS: usize = 32;
/// Most whitespace bytes in one gap between tokens of the JSON text
/// (enough for pretty-printing a few levels deep, too few to wander).
pub(crate) const MAX_WS: u8 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ObjSt {
    /// After `{` (listed keys): a key from `next` on, or `}`.
    Open { next: u16 },
    /// After `,`: a key from `next` on.
    Comma { next: u16 },
    /// In a key: `matched` bytes of `props[cand].key` so far; the
    /// candidates are `from..` up to the first required one.
    Key { from: u16, cand: u16, matched: u16 },
    /// After a value: `,` or `}`; `next` is the next property.
    Value { next: u16 },
    /// Free keys: after `{`, a key or `}`.
    FOpen,
    /// Free keys: after `,`, a key.
    FComma,
    /// Free keys: after the key, `:`.
    FColon,
    /// Free keys: after a value, `,` or `}`.
    FValue,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ArrSt {
    /// After `[`: an item or `]`.
    Open,
    /// After `,`: an item.
    Comma,
    /// After an item: `,` or `]`.
    Item,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum StrSt {
    Body,
    /// After `\`.
    Esc,
    /// In `\uXXXX`: `k` hex digits read; `d`: the first was `d`/`D`.
    Hex { k: u8, d: bool },
    /// In a multi-byte character: `need` continuation bytes left, the
    /// next one in `lo..=hi`.
    Utf8 { need: u8, lo: u8, hi: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum NumSt {
    Minus,
    Zero,
    Int,
    Dot,
    Frac,
    E,
    ESign,
    Exp,
}

/// Where a [`Node::Keyed`] stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum KSt {
    /// Before a key: the candidates are `Keyed::cands(next)`.
    Next { next: u16 },
    /// In a key: `matched` bytes of `keys[cand]` so far.
    Key { from: u16, cand: u16, matched: u16 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Frame {
    /// A value of the node is next (nothing of it read yet).
    Value(NodeId),
    Obj { node: NodeId, st: ObjSt },
    Arr { node: NodeId, n: u32, st: ArrSt },
    /// `len`: code points so far (counted only when the node bounds it).
    Str { node: NodeId, len: u32, st: StrSt },
    Num { integer: bool, st: NumSt, digits: u8 },
    /// At a node of a literal trie.
    Lit { at: u32 },
    /// Whitespace in a gap between tokens: `n` bytes so far.
    Ws(u8),
    /// In a [`Node::Seq`]: item `i` is next.
    Seq { node: NodeId, i: u16 },
    Keyed { node: NodeId, st: KSt },
    /// In a [`Node::Text`] of end marker `t`: `k` bytes of the marker
    /// matched; `need` continuation bytes of a character left, the next
    /// one in `lo..=hi`.
    Text { t: u16, k: u16, need: u8, lo: u8, hi: u8 },
}

/// A set of stacks, deduplicated; the buffers stay allocated.
#[derive(Clone, Debug, Default)]
pub(crate) struct State {
    stacks: Vec<Vec<Frame>>,
    n: usize,
}

impl PartialEq for State {
    fn eq(&self, o: &Self) -> bool {
        self.n == o.n && self.stacks[..self.n] == o.stacks[..o.n]
    }
}

impl Eq for State {}

impl std::hash::Hash for State {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.stacks[..self.n].hash(h)
    }
}

/// What one byte did to a state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Step {
    /// Refused.
    Dead,
    /// Accepted, the state unchanged (`dst` not written).
    Same,
    /// Accepted, the new state in `dst`.
    New,
}

/// A plain string byte: printable ASCII but `"` and `\`.
#[inline]
fn plain(b: u8) -> bool {
    (0x20..0x7f).contains(&b) && b != b'"' && b != b'\\'
}

impl State {
    /// The state before the first byte: the root value is next.
    pub(crate) fn start(g: &Grammar) -> Self {
        let mut s = Self::default();
        s.push(&[Frame::Value(g.root)]);
        s
    }

    pub(crate) fn copy_from(&mut self, o: &State) {
        while self.stacks.len() < o.n {
            self.stacks.push(Vec::new());
        }
        for i in 0..o.n {
            self.stacks[i].clone_from(&o.stacks[i]);
        }
        self.n = o.n;
    }

    fn push(&mut self, s: &[Frame]) {
        if self.n >= MAX_STACKS || self.stacks[..self.n].iter().any(|t| t.as_slice() == s) {
            return;
        }
        if self.n == self.stacks.len() {
            self.stacks.push(Vec::new());
        }
        let t = &mut self.stacks[self.n];
        t.clear();
        t.extend_from_slice(s);
        self.n += 1;
    }

    /// The answer may end here: some stack holds a complete value
    /// (nothing left, or a top-level number or literal that may stop).
    pub(crate) fn can_end(&self, g: &Grammar) -> bool {
        if !g.nullable.is_empty() {
            return self.stacks[..self.n].iter().any(|s| raw_end(g, s).0);
        }
        self.stacks[..self.n].iter().any(|s| match s.as_slice() {
            [] => true,
            [Frame::Num { st, .. }] => matches!(st, NumSt::Zero | NumSt::Int | NumSt::Frac | NumSt::Exp),
            [Frame::Lit { at }] => g.lits[*at as usize].terminal,
            _ => false,
        })
    }

    /// A single stack inside an unbounded string's body, the state a
    /// clean byte leaves as it is.
    pub(crate) fn in_free_string(&self, g: &Grammar) -> bool {
        self.n == 1 && matches!(self.stacks[0].last(), Some(Frame::Str { node, st: StrSt::Body, .. })
            if g.nodes[*node as usize] == Node::Str { min: 0, max: UNBOUNDED })
    }

    /// Nothing but the end may follow.
    pub(crate) fn must_end(&self, g: &Grammar) -> bool {
        if !g.nullable.is_empty() {
            return self.stacks[..self.n].iter().all(|s| raw_end(g, s) == (true, true));
        }
        self.stacks[..self.n].iter().all(Vec::is_empty)
    }

    /// Feed `b`: the successors go to `dst` (unless [`Step::Same`]).
    /// `scratch` is a reusable buffer.
    #[inline]
    pub(crate) fn step(&self, g: &Grammar, b: u8, dst: &mut State, scratch: &mut Vec<Frame>) -> Step {
        // The hot case, a plain byte inside an unbounded string, leaves
        // the state as it is.
        if self.n == 1 && plain(b) {
            if let Some(Frame::Str { node, st: StrSt::Body, .. }) = self.stacks[0].last() {
                if let Node::Str { min: 0, max: UNBOUNDED } = g.nodes[*node as usize] {
                    return Step::Same;
                }
            }
        }
        dst.n = 0;
        for i in 0..self.n {
            scratch.clone_from(&self.stacks[i]);
            feed(g, scratch, b, dst);
        }
        if dst.n == 0 { Step::Dead } else { Step::New }
    }
}

/// A tool-call grammar's stack: (it may end here, nothing else may
/// follow).
fn raw_end(g: &Grammar, s: &[Frame]) -> (bool, bool) {
    let mut must = true;
    for f in s.iter().rev() {
        match *f {
            Frame::Lit { at } => {
                let l = &g.lits[at as usize];
                if !l.terminal {
                    return (false, false);
                }
                must &= l.children.is_empty();
            }
            Frame::Seq { node, i } => {
                let Node::Seq(items) = &g.nodes[node as usize] else { unreachable!("a seq frame's node is a seq") };
                let rest = &items[(i as usize).min(items.len())..];
                if !rest.iter().all(|&a| g.nullable[a as usize]) {
                    return (false, false);
                }
                must &= rest.is_empty();
            }
            Frame::Value(n) => {
                if !g.nullable[n as usize] {
                    return (false, false);
                }
                must = false;
            }
            _ => return (false, false),
        }
    }
    (true, must)
}

/// Feed `b` to the stack `s` (consumed): every successor is pushed to
/// `out`.
fn feed(g: &Grammar, s: &mut Vec<Frame>, b: u8, out: &mut State) {
    loop {
        let depth = s.len();
        let Some(top) = s.last_mut() else { return };
        // Whitespace between tokens: before a value, after `{` `[` `,`
        // `:` and before `,` `}` `]` (strings, numbers and literals see
        // it below; a key's bytes run to its colon without any).
        if matches!(b, b' ' | b'\n' | b'\t' | b'\r') {
            match *top {
                Frame::Ws(n) => {
                    if n < MAX_WS {
                        *top = Frame::Ws(n + 1);
                        out.push(s);
                    }
                    return;
                }
                // Not before the root value: the answer starts with it.
                // Tool-call markup takes no whitespace but its own.
                Frame::Value(n) if g.is_raw(n) => {}
                Frame::Value(_) if depth == 1 => return,
                Frame::Value(_) | Frame::Arr { .. } => {
                    s.push(Frame::Ws(1));
                    out.push(s);
                    return;
                }
                Frame::Obj { st, .. } if !matches!(st, ObjSt::Key { .. }) => {
                    s.push(Frame::Ws(1));
                    out.push(s);
                    return;
                }
                _ => {}
            }
        } else if let Frame::Ws(_) = top {
            s.pop();
            continue;
        }
        match *top {
            Frame::Ws(_) => unreachable!("handled above"),
            Frame::Value(n) => {
                s.pop();
                if s.len() >= MAX_DEPTH {
                    return;
                }
                match &g.nodes[n as usize] {
                    Node::AnyOf(alts) | Node::Alt(alts) => {
                        for &a in alts {
                            let mut t = s.clone();
                            t.push(Frame::Value(a));
                            feed(g, &mut t, b, out);
                        }
                        return;
                    }
                    Node::Object(o) => {
                        if b != b'{' {
                            return;
                        }
                        let st = if o.props.is_empty() { ObjSt::FOpen } else { ObjSt::Open { next: 0 } };
                        s.push(Frame::Obj { node: n, st });
                        out.push(s);
                        return;
                    }
                    Node::Array { .. } => {
                        if b != b'[' {
                            return;
                        }
                        s.push(Frame::Arr { node: n, n: 0, st: ArrSt::Open });
                        out.push(s);
                        return;
                    }
                    Node::Str { .. } => {
                        if b != b'"' {
                            return;
                        }
                        s.push(Frame::Str { node: n, len: 0, st: StrSt::Body });
                        out.push(s);
                        return;
                    }
                    &Node::Num { integer } => {
                        let st = match b {
                            b'-' => NumSt::Minus,
                            b'0' => NumSt::Zero,
                            b'1'..=b'9' => NumSt::Int,
                            _ => return,
                        };
                        s.push(Frame::Num { integer, st, digits: (st == NumSt::Int) as u8 });
                        out.push(s);
                        return;
                    }
                    &Node::Lit(root) | &Node::Tag(root) => {
                        s.push(Frame::Lit { at: root });
                        continue;
                    }
                    Node::Seq(_) => {
                        s.push(Frame::Seq { node: n, i: 0 });
                        continue;
                    }
                    Node::Keyed(_) => {
                        s.push(Frame::Keyed { node: n, st: KSt::Next { next: 0 } });
                        continue;
                    }
                    &Node::Text(t) => {
                        s.push(Frame::Text { t: t as u16, k: 0, need: 0, lo: 0, hi: 0 });
                        continue;
                    }
                }
            }
            Frame::Seq { node, i } => {
                let Node::Seq(items) = &g.nodes[node as usize] else { unreachable!("a seq frame's node is a seq") };
                let i = i as usize;
                if i >= items.len() {
                    s.pop();
                    continue;
                }
                // The last item replaces the frame, so a repeated tail
                // (parallel calls) does not deepen the stack.
                if i + 1 == items.len() {
                    s.pop();
                } else {
                    *top = Frame::Seq { node, i: i as u16 + 1 };
                }
                s.push(Frame::Value(items[i]));
                continue;
            }
            Frame::Keyed { node, st } => {
                let Node::Keyed(k) = &g.nodes[node as usize] else { unreachable!("a keyed frame's node is keyed") };
                match st {
                    KSt::Next { next } => {
                        let Some(cand) = k.cands(next).next() else { return };
                        *top = Frame::Keyed { node, st: KSt::Key { from: next, cand, matched: 0 } };
                        continue;
                    }
                    KSt::Key { from, cand, matched } => {
                        let m = matched as usize;
                        let prefix = &k.keys[cand as usize][..m];
                        let Some(j) = k.cands(from).filter(|&j| j >= cand).find(|&j| {
                            let key = &k.keys[j as usize];
                            key.len() > m && key[m] == b && key.starts_with(prefix)
                        }) else {
                            return;
                        };
                        if m + 1 < k.keys[j as usize].len() {
                            *top = Frame::Keyed { node, st: KSt::Key { from, cand: j, matched: matched + 1 } };
                        } else if k.one {
                            *top = Frame::Value(k.nodes[j as usize]);
                        } else if j as usize == k.nodes.len() {
                            s.pop();
                        } else {
                            *top = Frame::Keyed { node, st: KSt::Next { next: j + 1 } };
                            s.push(Frame::Value(k.nodes[j as usize]));
                        }
                        out.push(s);
                        return;
                    }
                }
            }
            Frame::Text { t, k, need, lo, hi } => {
                if need > 0 {
                    if !(lo..=hi).contains(&b) {
                        return;
                    }
                    *top = Frame::Text { t, k: 0, need: need - 1, lo: 0x80, hi: 0xbf };
                    out.push(s);
                    return;
                }
                let te = &g.texts[t as usize];
                let k2 = te.step(k as usize, b);
                if k2 == te.end.len() {
                    s.pop();
                } else if b < 0x80 {
                    *top = Frame::Text { t, k: k2 as u16, need: 0, lo: 0, hi: 0 };
                } else {
                    let (need, lo, hi) = match b {
                        0xc2..=0xdf => (1, 0x80, 0xbf),
                        0xe0 => (2, 0xa0, 0xbf),
                        0xed => (2, 0x80, 0x9f),
                        0xe1..=0xef => (2, 0x80, 0xbf),
                        0xf0 => (3, 0x90, 0xbf),
                        0xf1..=0xf3 => (3, 0x80, 0xbf),
                        0xf4 => (3, 0x80, 0x8f),
                        _ => return,
                    };
                    *top = Frame::Text { t, k: 0, need, lo, hi };
                }
                out.push(s);
                return;
            }
            Frame::Lit { at } => {
                let node = &g.lits[at as usize];
                if let Some(&(_, c)) = node.children.iter().find(|c| c.0 == b) {
                    *top = Frame::Lit { at: c };
                    out.push(s);
                    return;
                }
                if !node.terminal {
                    return;
                }
                s.pop();
                continue;
            }
            Frame::Num { integer, st, digits } => {
                enum T {
                    To(NumSt, u8),
                    Dead,
                    /// The number ended before `b`: the parent reads it.
                    End,
                }
                let frac = !integer;
                let t = match (st, b) {
                    // No `-0` integer: some parsers read it as a float.
                    (NumSt::Minus, b'0') if integer => T::Dead,
                    (NumSt::Minus, b'0') => T::To(NumSt::Zero, 0),
                    (NumSt::Minus, b'1'..=b'9') => T::To(NumSt::Int, 1),
                    (NumSt::Minus, _) => T::Dead,
                    (NumSt::Zero, b'0'..=b'9') => T::Dead,
                    (NumSt::Int | NumSt::Frac, b'0'..=b'9') if digits < MAX_DIGITS => T::To(st, digits + 1),
                    (NumSt::Int | NumSt::Frac, b'0'..=b'9') => T::Dead,
                    (NumSt::Zero | NumSt::Int, b'.') if frac => T::To(NumSt::Dot, 0),
                    (NumSt::Zero | NumSt::Int | NumSt::Frac, b'e' | b'E') if frac => T::To(NumSt::E, 0),
                    (NumSt::Dot, b'0'..=b'9') => T::To(NumSt::Frac, 1),
                    (NumSt::Dot, _) => T::Dead,
                    (NumSt::E, b'+' | b'-') => T::To(NumSt::ESign, 0),
                    (NumSt::E | NumSt::ESign, b'0'..=b'9') => T::To(NumSt::Exp, 1),
                    (NumSt::E | NumSt::ESign, _) => T::Dead,
                    (NumSt::Exp, b'0'..=b'9') if digits < MAX_EXP_DIGITS => T::To(st, digits + 1),
                    (NumSt::Exp, b'0'..=b'9') => T::Dead,
                    (NumSt::Zero | NumSt::Int | NumSt::Frac | NumSt::Exp, _) => T::End,
                };
                match t {
                    T::To(st2, d2) => {
                        *top = Frame::Num { integer, st: st2, digits: d2 };
                        out.push(s);
                        return;
                    }
                    T::Dead => return,
                    T::End => {
                        s.pop();
                        continue;
                    }
                }
            }
            Frame::Str { node, len, st } => {
                let (min, max) = match g.nodes[node as usize] {
                    Node::Str { min, max } => (min, max),
                    _ => unreachable!("a string frame's node is a string"),
                };
                let counted = min > 0 || max != UNBOUNDED;
                // One more code point (if it fits).
                let more = |len: u32| -> Option<u32> {
                    if !counted {
                        Some(0)
                    } else if len < max {
                        Some(len + 1)
                    } else {
                        None
                    }
                };
                let next = match st {
                    StrSt::Body => match b {
                        b'"' => {
                            if len < min {
                                return;
                            }
                            s.pop();
                            out.push(s);
                            return;
                        }
                        b'\\' => {
                            if counted && len >= max {
                                return;
                            }
                            Frame::Str { node, len, st: StrSt::Esc }
                        }
                        0x00..=0x1f => return,
                        0x20..=0x7f => match more(len) {
                            Some(l) => Frame::Str { node, len: l, st: StrSt::Body },
                            None => return,
                        },
                        _ => {
                            let (need, lo, hi) = match b {
                                0xc2..=0xdf => (1, 0x80, 0xbf),
                                0xe0 => (2, 0xa0, 0xbf),
                                0xed => (2, 0x80, 0x9f),
                                0xe1..=0xef => (2, 0x80, 0xbf),
                                0xf0 => (3, 0x90, 0xbf),
                                0xf1..=0xf3 => (3, 0x80, 0xbf),
                                0xf4 => (3, 0x80, 0x8f),
                                _ => return,
                            };
                            match more(len) {
                                Some(l) => Frame::Str { node, len: l, st: StrSt::Utf8 { need, lo, hi } },
                                None => return,
                            }
                        }
                    },
                    StrSt::Utf8 { need, lo, hi } => {
                        if !(lo..=hi).contains(&b) {
                            return;
                        }
                        let st = if need == 1 { StrSt::Body } else { StrSt::Utf8 { need: need - 1, lo: 0x80, hi: 0xbf } };
                        Frame::Str { node, len, st }
                    }
                    StrSt::Esc => match b {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                            Frame::Str { node, len: more(len).expect("checked at the backslash"), st: StrSt::Body }
                        }
                        b'u' => Frame::Str { node, len, st: StrSt::Hex { k: 0, d: false } },
                        _ => return,
                    },
                    StrSt::Hex { k, d } => {
                        if !b.is_ascii_hexdigit() {
                            return;
                        }
                        // No surrogates (\uD800..\uDFFF): a lone one is
                        // not a character, and parsers refuse it.
                        if k == 1 && d && b > b'7' {
                            return;
                        }
                        if k == 3 {
                            Frame::Str { node, len: more(len).expect("checked at the backslash"), st: StrSt::Body }
                        } else {
                            Frame::Str { node, len, st: StrSt::Hex { k: k + 1, d: k == 0 && (b == b'd' || b == b'D') } }
                        }
                    }
                };
                *top = next;
                out.push(s);
                return;
            }
            Frame::Arr { node, n, st } => {
                let (items, min, max) = match g.nodes[node as usize] {
                    Node::Array { items, min, max } => (items, min, max),
                    _ => unreachable!("an array frame's node is an array"),
                };
                match st {
                    ArrSt::Open | ArrSt::Comma => {
                        if st == ArrSt::Open && b == b']' {
                            if min > 0 {
                                return;
                            }
                            s.pop();
                            out.push(s);
                            return;
                        }
                        if n >= max {
                            return;
                        }
                        *top = Frame::Arr { node, n: n + 1, st: ArrSt::Item };
                        s.push(Frame::Value(items));
                        continue;
                    }
                    ArrSt::Item => match b {
                        b',' if n < max => {
                            *top = Frame::Arr { node, n, st: ArrSt::Comma };
                            out.push(s);
                            return;
                        }
                        b']' if n >= min => {
                            s.pop();
                            out.push(s);
                            return;
                        }
                        _ => return,
                    },
                }
            }
            Frame::Obj { node, st } => {
                let o = match &g.nodes[node as usize] {
                    Node::Object(o) => o,
                    _ => unreachable!("an object frame's node is an object"),
                };
                let np = o.props.len() as u16;
                match st {
                    ObjSt::Open { next } | ObjSt::Value { next } if b == b'}' => {
                        if o.req_from[next as usize] != np {
                            return;
                        }
                        s.pop();
                        out.push(s);
                        return;
                    }
                    ObjSt::Value { next } => {
                        if b != b',' || next >= np {
                            return;
                        }
                        *top = Frame::Obj { node, st: ObjSt::Comma { next } };
                        out.push(s);
                        return;
                    }
                    ObjSt::Open { next } | ObjSt::Comma { next } => {
                        if next >= np {
                            return;
                        }
                        *top = Frame::Obj { node, st: ObjSt::Key { from: next, cand: next, matched: 0 } };
                        continue;
                    }
                    ObjSt::Key { from, cand, matched } => {
                        let last = o.req_from[from as usize].min(np - 1);
                        let m = matched as usize;
                        let prefix = &o.props[cand as usize].key[..m];
                        let Some(j) = (cand..=last).find(|&j| {
                            let k = &o.props[j as usize].key;
                            k.len() > m && k[m] == b && k.starts_with(prefix)
                        }) else {
                            return;
                        };
                        if m + 1 == o.props[j as usize].key.len() {
                            *top = Frame::Obj { node, st: ObjSt::Value { next: j + 1 } };
                            s.push(Frame::Value(o.props[j as usize].node));
                        } else {
                            *top = Frame::Obj { node, st: ObjSt::Key { from, cand: j, matched: matched + 1 } };
                        }
                        out.push(s);
                        return;
                    }
                    ObjSt::FOpen | ObjSt::FComma => {
                        if st == ObjSt::FOpen && b == b'}' {
                            s.pop();
                            out.push(s);
                            return;
                        }
                        if b != b'"' || o.extra == NONE {
                            return;
                        }
                        *top = Frame::Obj { node, st: ObjSt::FColon };
                        s.push(Frame::Str { node: g.key, len: 0, st: StrSt::Body });
                        out.push(s);
                        return;
                    }
                    ObjSt::FColon => {
                        if b != b':' {
                            return;
                        }
                        *top = Frame::Obj { node, st: ObjSt::FValue };
                        s.push(Frame::Value(o.extra));
                        out.push(s);
                        return;
                    }
                    ObjSt::FValue => match b {
                        b',' => {
                            *top = Frame::Obj { node, st: ObjSt::FComma };
                            out.push(s);
                            return;
                        }
                        b'}' => {
                            s.pop();
                            out.push(s);
                            return;
                        }
                        _ => return,
                    },
                }
            }
        }
    }
}

/// One state stepped byte by byte (accepting tokens, tests).
pub(crate) struct Machine {
    pub(crate) state: State,
    tmp: State,
    scratch: Vec<Frame>,
}

impl Machine {
    pub(crate) fn new(g: &Grammar) -> Self {
        Self::at(State::start(g))
    }

    pub(crate) fn at(state: State) -> Self {
        Self { state, tmp: State::default(), scratch: Vec::new() }
    }

    /// Feed `b`; `false` (and the state unchanged) if it is refused.
    pub(crate) fn push(&mut self, g: &Grammar, b: u8) -> bool {
        match self.state.step(g, b, &mut self.tmp, &mut self.scratch) {
            Step::Dead => false,
            Step::Same => true,
            Step::New => {
                std::mem::swap(&mut self.state, &mut self.tmp);
                true
            }
        }
    }
}
