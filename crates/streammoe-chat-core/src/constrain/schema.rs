//! A JSON schema (the supported subset) compiled into a grammar: a
//! graph of [`Node`]s the byte recognizer (`machine.rs`) walks.
//!
//! Everything the grammar accepts is a valid JSON text that validates
//! against the schema, with an object's properties in the schema's
//! order and at most `MAX_WS` whitespace bytes between two tokens. It accepts a subset of
//! the valid texts, never more: additional properties are never
//! generated, numbers have bounded digits, `\u` escapes of surrogates
//! are refused.

use std::collections::HashMap;

use serde_json::Value;

/// A node of the grammar graph.
pub(crate) type NodeId = u32;

/// No node (`Obj::extra` of an object that allows no keys).
pub(crate) const NONE: NodeId = u32::MAX;

/// No length bound.
pub(crate) const UNBOUNDED: u32 = u32::MAX;

/// Most digits of a number's integer part and of its fraction.
pub(crate) const MAX_DIGITS: u8 = 16;
/// Most digits of a number's exponent: 2 keeps every number inside
/// f64's range (parsers such as serde_json refuse `1e400`).
pub(crate) const MAX_EXP_DIGITS: u8 = 2;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Node {
    /// One of the alternatives (also a type array, `$ref`, `allOf` of one).
    AnyOf(Vec<NodeId>),
    Object(Obj),
    Array { items: NodeId, min: u32, max: u32 },
    /// A string of `min..=max` code points.
    Str { min: u32, max: u32 },
    /// A number; `integer`: no fraction or exponent.
    Num { integer: bool },
    /// One of a set of literal texts (`enum`, `const`, booleans, null):
    /// the root of its trie in `Grammar::lits`.
    Lit(u32),
    // The raw-text nodes of a tool-call grammar (`Grammar::tool_calls`):
    // markup around JSON values, never with whitespace of their own.
    /// One of a set of literal texts (an empty one makes it optional).
    Tag(u32),
    /// These nodes one after another.
    Seq(Vec<NodeId>),
    /// One of the alternatives.
    Alt(Vec<NodeId>),
    /// Free text (well-formed UTF-8) up to and including the end marker
    /// `Grammar::texts[i]`, which it never holds before.
    Text(u32),
    /// Keyed items, each a literal key and then its node.
    Keyed(Keyed),
}

/// [`Node::Keyed`]: a tool call's parameters (`one` false: keys in
/// order, each at most once, the required ones always, then the
/// closing key `keys[nodes.len()]`) or its function (`one`: exactly one
/// key of all, no closing key). No key is a prefix of another.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Keyed {
    pub keys: Vec<Vec<u8>>,
    pub nodes: Vec<NodeId>,
    /// As `Obj::req_from` (`one`: unused).
    pub req_from: Vec<u16>,
    pub one: bool,
}

impl Keyed {
    /// The keys that may come next after the items before `from`, in
    /// order (the closing key is `nodes.len()`).
    pub(crate) fn cands(&self, from: u16) -> impl Iterator<Item = u16> + '_ {
        let np = self.nodes.len() as u16;
        let (props, close) = if self.one {
            (0..np, false)
        } else if from >= np {
            (np..np, true)
        } else {
            let r = self.req_from[from as usize];
            (from..r.min(np - 1) + 1, r == np)
        };
        props.chain(close.then_some(np))
    }
}

/// [`Node::Text`]'s end marker (ASCII) and its KMP failure table.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TextEnd {
    pub end: Vec<u8>,
    pub fail: Vec<u16>,
}

impl TextEnd {
    fn new(end: &[u8]) -> Self {
        assert!(end.is_ascii() && !end.is_empty(), "an ASCII end marker");
        let mut fail = vec![0u16; end.len()];
        let mut k = 0usize;
        for i in 1..end.len() {
            while k > 0 && end[i] != end[k] {
                k = fail[k - 1] as usize;
            }
            if end[i] == end[k] {
                k += 1;
            }
            fail[i] = k as u16;
        }
        Self { end: end.to_vec(), fail }
    }

    /// Bytes of the marker matched after `k` matched and then `b`.
    pub(crate) fn step(&self, mut k: usize, b: u8) -> usize {
        while k > 0 && self.end[k] != b {
            k = self.fail[k - 1] as usize;
        }
        if self.end[k] == b { k + 1 } else { 0 }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Obj {
    /// The listed properties, in the schema's order. Non-empty: only
    /// these keys, in this order.
    pub props: Vec<Prop>,
    /// `req_from[i]`: the first required property at or after `i`
    /// (`props.len()` if none); `props.len() + 1` entries.
    pub req_from: Vec<u16>,
    /// No listed properties: the schema of every value under a free
    /// key (`NONE`: no keys, only `{}`).
    pub extra: NodeId,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Prop {
    /// The key as it is written, with its colon: `"name":`.
    pub key: Vec<u8>,
    pub node: NodeId,
    pub required: bool,
}

/// A node of a literal trie.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct LitNode {
    pub children: Vec<(u8, u32)>,
    /// A literal ends here.
    pub terminal: bool,
}

/// A compiled `response_format`: what the answer must be.
#[derive(Clone, Debug, PartialEq)]
pub struct Grammar {
    pub(crate) nodes: Vec<Node>,
    pub(crate) lits: Vec<LitNode>,
    pub(crate) root: NodeId,
    /// The unconstrained string (an object's free keys).
    pub(crate) key: NodeId,
    /// [`Node::Text`] end markers.
    pub(crate) texts: Vec<TextEnd>,
    /// A tool-call grammar's nodes that match the empty text (empty
    /// for a JSON schema's grammar, whose end is decided as before).
    pub(crate) nullable: Vec<bool>,
}

/// A schema the compiler refuses: where (a JSON pointer into the
/// schema) and why.
#[derive(Clone, Debug, PartialEq)]
pub struct SchemaError {
    /// JSON pointer to the offending part of the schema (`""`: the root).
    pub path: String,
    /// What is wrong.
    pub message: String,
}

impl std::fmt::Display for SchemaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.path.is_empty() {
            write!(f, "{}", self.message)
        } else {
            write!(f, "at {}: {}", self.path, self.message)
        }
    }
}

impl std::error::Error for SchemaError {}

/// Keywords that only describe and never constrain: always accepted.
const ANNOTATIONS: &[&str] = &[
    "title", "description", "$schema", "$id", "$comment", "examples", "default", "deprecated", "readOnly",
    "writeOnly", "$defs", "definitions",
];

/// The keywords this compiler implements.
pub const SUPPORTED: &[&str] = &[
    "type", "properties", "required", "additionalProperties", "items", "enum", "const", "anyOf", "allOf",
    "minItems", "maxItems", "minLength", "maxLength", "$ref",
];

fn err(path: &str, message: impl Into<String>) -> SchemaError {
    SchemaError { path: path.to_string(), message: message.into() }
}

/// RFC 6901 escaping of one path segment.
fn seg(path: &str, s: &str) -> String {
    format!("{path}/{}", s.replace('~', "~0").replace('/', "~1"))
}

struct Compiler<'a> {
    doc: &'a Value,
    strict: bool,
    nodes: Vec<Node>,
    lits: Vec<LitNode>,
    refs: HashMap<String, NodeId>,
    any: Option<NodeId>,
    key: Option<NodeId>,
}

impl Grammar {
    /// Any JSON object (`{"type": "json_object"}`).
    pub fn json_object() -> Self {
        Self::from_schema(&serde_json::json!({"type": "object"}), true).expect("the object schema compiles")
    }

    /// The grammar of `schema`. `strict` refuses every keyword outside
    /// [`SUPPORTED`] (annotations such as `description` are always
    /// fine); otherwise unsupported keywords are ignored, and the
    /// answer then validates against the schema without them.
    pub fn from_schema(schema: &Value, strict: bool) -> Result<Self, SchemaError> {
        let mut c = Compiler { doc: schema, strict, nodes: Vec::new(), lits: Vec::new(), refs: HashMap::new(),
                               any: None, key: None };
        let root = c.compile(schema, "")?;
        let key = match c.key {
            Some(k) => k,
            None => c.push(Node::Str { min: 0, max: UNBOUNDED }),
        };
        let mut g = Grammar { nodes: c.nodes, lits: c.lits, root, key, texts: Vec::new(), nullable: Vec::new() };
        g.check_loops()?;
        g.prune()?;
        Ok(g)
    }

    /// Node `n` is markup of a tool-call grammar: no whitespace before
    /// it.
    pub(crate) fn is_raw(&self, n: NodeId) -> bool {
        matches!(self.nodes[n as usize], Node::Tag(_) | Node::Seq(_) | Node::Alt(_) | Node::Text(_) | Node::Keyed(_))
    }

    /// The grammar of tool calls in the XML format of Qwen3.x's and
    /// Nemotron-3-Nano's chat templates:
    ///
    /// ```text
    /// <tool_call>
    /// <function=NAME>
    /// <parameter=KEY>
    /// VALUE
    /// </parameter>
    /// </function>
    /// </tool_call>
    /// ```
    ///
    /// `NAME` one of `tools`' names; then that tool's parameters in its
    /// schema's order, each at most once, every required one; a string
    /// parameter's value is raw text (any text without
    /// `\n</parameter>\n`), a string `enum` one of its values, any other
    /// value JSON under that parameter's schema. `start`: where the
    /// answer stands (before the first call, or just after a
    /// `<tool_call>` the model wrote). After a call's `</tool_call>` an
    /// optional newline, then (`parallel`) another call or the end.
    /// `py_literals`: also `True` / `False` / `None` for a boolean or
    /// null parameter (Nemotron-H's template writes Python's).
    pub fn tool_calls(tools: &[ToolSpec<'_>], start: CallStart, parallel: bool, py_literals: bool)
                      -> Result<Self, SchemaError> {
        if tools.is_empty() {
            return Err(err("", "no tools"));
        }
        let none = Value::Null;
        let mut c = Compiler { doc: &none, strict: false, nodes: Vec::new(), lits: Vec::new(), refs: HashMap::new(),
                               any: None, key: None };
        let mut texts = Vec::new();
        texts.push(TextEnd::new(b"\n</parameter>\n"));
        let mut fns = Vec::with_capacity(tools.len());
        let mut names = Vec::with_capacity(tools.len());
        for (i, t) in tools.iter().enumerate() {
            let path = format!("/{i}");
            if t.name.is_empty() || t.name.contains(['>', '\n', '<']) {
                return Err(err(&path, format!("tool name {:?} cannot be written in a tool call", t.name)));
            }
            if names.contains(&t.name) {
                return Err(err(&path, format!("two tools are named {:?}", t.name)));
            }
            names.push(t.name);
            c.doc = t.parameters;
            c.refs.clear();
            fns.push(c.tool_params(t.parameters, &format!("{path}/parameters"), py_literals)?);
        }
        let keys = names.iter().map(|n| format!("<function={n}>\n").into_bytes()).collect();
        let f = c.push(Node::Keyed(Keyed { keys, nodes: fns, req_from: Vec::new(), one: true }));
        let nl = c.tag(&[b"\n"]);
        let call = c.push(Node::Seq(vec![nl, f]));
        let opt_nl = c.tag(&[b"", b"\n"]);
        let open = c.tag(&[b"<tool_call>"]);
        let tail = if parallel {
            let tail = c.push(Node::Seq(Vec::new()));
            let empty = c.push(Node::Seq(Vec::new()));
            let more = c.push(Node::Seq(vec![open, call, tail]));
            let alt = c.push(Node::Alt(vec![empty, more]));
            c.nodes[tail as usize] = Node::Seq(vec![opt_nl, alt]);
            tail
        } else {
            opt_nl
        };
        let root = match start {
            CallStart::Open => c.push(Node::Seq(vec![opt_nl, open, call, tail])),
            CallStart::AfterOpen => c.push(Node::Seq(vec![call, tail])),
        };
        let key = c.key_str();
        let mut g = Grammar { nodes: c.nodes, lits: c.lits, root, key, texts, nullable: Vec::new() };
        g.check_loops()?;
        g.prune()?;
        g.nullable = g.nullable_nodes();
        Ok(g)
    }

    /// Which nodes match the empty text (a fixed point).
    fn nullable_nodes(&self) -> Vec<bool> {
        let n = self.nodes.len();
        let mut z = vec![false; n];
        loop {
            let mut changed = false;
            for i in 0..n {
                if z[i] {
                    continue;
                }
                let e = match &self.nodes[i] {
                    Node::Tag(l) => self.lits[*l as usize].terminal,
                    Node::Seq(items) => items.iter().all(|&a| z[a as usize]),
                    Node::Alt(alts) | Node::AnyOf(alts) => alts.iter().any(|&a| z[a as usize]),
                    _ => false,
                };
                if e {
                    z[i] = true;
                    changed = true;
                }
            }
            if !changed {
                return z;
            }
        }
    }

    /// Refuse an `anyOf` / `$ref` cycle that never reaches a value
    /// (`{"$ref": "#"}` at the root): expanding it would not end.
    fn check_loops(&self) -> Result<(), SchemaError> {
        // 0 unvisited, 1 on the path, 2 done.
        let mut mark = vec![0u8; self.nodes.len()];
        fn visit(g: &Grammar, n: NodeId, mark: &mut [u8]) -> bool {
            match mark[n as usize] {
                1 => return false,
                2 => return true,
                _ => {}
            }
            mark[n as usize] = 1;
            if let Node::AnyOf(alts) | Node::Alt(alts) = &g.nodes[n as usize] {
                for &a in alts {
                    if !visit(g, a, mark) {
                        return false;
                    }
                }
            }
            mark[n as usize] = 2;
            true
        }
        for n in 0..self.nodes.len() as NodeId {
            if !visit(self, n, &mut mark) {
                return Err(err("", "the schema refers to itself without a value in between ($ref / anyOf loop)"));
            }
        }
        Ok(())
    }

    /// Drop what no finite text satisfies (a required property whose
    /// schema needs itself, forever), so that every state the recognizer
    /// reaches can still be completed. A root that cannot be completed
    /// is an error.
    fn prune(&mut self) -> Result<(), SchemaError> {
        let n = self.nodes.len();
        let mut ok = vec![false; n];
        loop {
            let mut changed = false;
            for i in 0..n {
                if ok[i] {
                    continue;
                }
                let good = match &self.nodes[i] {
                    Node::AnyOf(alts) => alts.iter().any(|&a| ok[a as usize]),
                    Node::Object(o) => o.props.iter().all(|p| !p.required || ok[p.node as usize]),
                    Node::Array { items, min, .. } => *min == 0 || ok[*items as usize],
                    Node::Str { .. } | Node::Num { .. } | Node::Lit(_) | Node::Tag(_) | Node::Text(_) => true,
                    Node::Seq(items) => items.iter().all(|&a| ok[a as usize]),
                    Node::Alt(alts) => alts.iter().any(|&a| ok[a as usize]),
                    Node::Keyed(k) if k.one => k.nodes.iter().any(|&a| ok[a as usize]),
                    Node::Keyed(k) => (0..k.nodes.len()).all(|j| k.req_from[j] as usize != j || ok[k.nodes[j] as usize]),
                };
                if good {
                    ok[i] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if !ok[self.root as usize] {
            return Err(err("", "no finite JSON value satisfies the schema (a required value needs itself)"));
        }
        for node in &mut self.nodes {
            match node {
                Node::AnyOf(alts) | Node::Alt(alts) => alts.retain(|&a| ok[a as usize]),
                Node::Object(o) => {
                    if o.props.iter().any(|p| !ok[p.node as usize]) {
                        o.props.retain(|p| ok[p.node as usize]);
                        o.req_from = req_from(&o.props);
                    }
                    if o.extra != NONE && !ok[o.extra as usize] {
                        o.extra = NONE;
                    }
                }
                Node::Array { items, max, .. } => {
                    if !ok[*items as usize] {
                        *max = 0;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// The whole text `bytes` is one complete value of the grammar
    /// (the recognizer, without a vocabulary).
    pub fn matches(&self, bytes: &[u8]) -> bool {
        let mut m = super::machine::Machine::new(self);
        bytes.iter().all(|&b| m.push(self, b)) && m.state.can_end(self)
    }
}

fn req_from(props: &[Prop]) -> Vec<u16> {
    let n = props.len();
    let mut r = vec![n as u16; n + 1];
    for i in (0..n).rev() {
        r[i] = if props[i].required { i as u16 } else { r[i + 1] };
    }
    r
}

impl Compiler<'_> {
    fn push(&mut self, n: Node) -> NodeId {
        self.nodes.push(n);
        (self.nodes.len() - 1) as NodeId
    }

    /// A literal trie for `texts` (non-empty, distinct): its root.
    fn lit(&mut self, texts: &[Vec<u8>]) -> u32 {
        let root = self.lits.len() as u32;
        self.lits.push(LitNode::default());
        for t in texts {
            let mut at = root;
            for &b in t {
                let next = self.lits[at as usize].children.iter().find(|c| c.0 == b).map(|c| c.1);
                at = match next {
                    Some(n) => n,
                    None => {
                        let n = self.lits.len() as u32;
                        self.lits.push(LitNode::default());
                        self.lits[at as usize].children.push((b, n));
                        n
                    }
                };
            }
            self.lits[at as usize].terminal = true;
        }
        root
    }

    /// Any JSON value.
    fn any(&mut self) -> NodeId {
        if let Some(a) = self.any {
            return a;
        }
        let a = self.push(Node::AnyOf(Vec::new()));
        self.any = Some(a);
        let obj = self.push(Node::Object(Obj { props: Vec::new(), req_from: vec![0], extra: a }));
        let arr = self.push(Node::Array { items: a, min: 0, max: UNBOUNDED });
        let s = self.key_str();
        let num = self.push(Node::Num { integer: false });
        let l = self.lit(&[b"true".to_vec(), b"false".to_vec(), b"null".to_vec()]);
        let lit = self.push(Node::Lit(l));
        self.nodes[a as usize] = Node::AnyOf(vec![obj, arr, s, num, lit]);
        a
    }

    fn key_str(&mut self) -> NodeId {
        if let Some(k) = self.key {
            return k;
        }
        let k = self.push(Node::Str { min: 0, max: UNBOUNDED });
        self.key = Some(k);
        k
    }

    fn refuse(&self, path: &str, k: &str) -> Result<(), SchemaError> {
        if self.strict {
            Err(err(&seg(path, k), format!("keyword {k} is not supported (supported: {})", SUPPORTED.join(", "))))
        } else {
            Ok(())
        }
    }

    fn uint(v: &Value, path: &str, k: &str) -> Result<Option<u32>, SchemaError> {
        match v.get(k) {
            None => Ok(None),
            Some(x) => x.as_u64().filter(|&n| n < UNBOUNDED as u64).map(|n| Some(n as u32))
                .ok_or_else(|| err(&seg(path, k), format!("{k} must be a non-negative integer"))),
        }
    }

    /// Resolve a local `$ref` (`#`, `#/$defs/X`, `#/definitions/X`, any
    /// JSON pointer into the schema).
    fn reference(&mut self, r: &str, path: &str) -> Result<NodeId, SchemaError> {
        if let Some(&id) = self.refs.get(r) {
            return Ok(id);
        }
        let Some(ptr) = r.strip_prefix('#') else {
            return Err(err(&seg(path, "$ref"), format!("only local references (#/...) are supported, got {r:?}")));
        };
        let target = self.doc.pointer(ptr)
            .ok_or_else(|| err(&seg(path, "$ref"), format!("{r:?} points at nothing in the schema")))?;
        // A placeholder first, so a recursive schema refers back to it.
        let id = self.push(Node::AnyOf(Vec::new()));
        self.refs.insert(r.to_string(), id);
        let t = self.compile(target, ptr)?;
        self.nodes[id as usize] = Node::AnyOf(vec![t]);
        Ok(id)
    }

    fn compile(&mut self, s: &Value, path: &str) -> Result<NodeId, SchemaError> {
        let m = match s {
            Value::Bool(true) => return Ok(self.any()),
            Value::Bool(false) => return Err(err(path, "schema false accepts nothing")),
            Value::Object(m) => m,
            _ => return Err(err(path, "a schema must be an object or a boolean")),
        };
        for k in m.keys() {
            if !SUPPORTED.contains(&k.as_str()) && !ANNOTATIONS.contains(&k.as_str()) {
                self.refuse(path, k)?;
            }
        }
        let constraining = |skip: &[&str]| m.keys().any(|k| SUPPORTED.contains(&k.as_str()) && !skip.contains(&k.as_str()));
        if let Some(r) = m.get("$ref") {
            let r = r.as_str().ok_or_else(|| err(&seg(path, "$ref"), "$ref must be a string"))?;
            if self.strict && constraining(&["$ref"]) {
                return Err(err(path, "$ref with other constraining keywords is not supported"));
            }
            return self.reference(r, path);
        }
        if let Some(all) = m.get("allOf") {
            match all.as_array().map(Vec::as_slice) {
                Some([one]) if !constraining(&["allOf"]) => return self.compile(one, &format!("{path}/allOf/0")),
                _ => return Err(err(&seg(path, "allOf"), "allOf is supported only with one schema and nothing beside it")),
            }
        }
        let types: Option<Vec<&str>> = match m.get("type") {
            None => None,
            Some(Value::String(t)) => Some(vec![t.as_str()]),
            Some(Value::Array(a)) => Some(a.iter().map(|t| t.as_str()).collect::<Option<Vec<_>>>()
                .filter(|v| !v.is_empty())
                .ok_or_else(|| err(&seg(path, "type"), "type must be a string or a non-empty array of strings"))?),
            Some(_) => return Err(err(&seg(path, "type"), "type must be a string or an array of strings")),
        };
        if let Some(c) = m.get("const") {
            return self.literals(std::slice::from_ref(c), types.as_deref(), &seg(path, "const"));
        }
        if let Some(e) = m.get("enum") {
            let e = e.as_array().filter(|a| !a.is_empty())
                .ok_or_else(|| err(&seg(path, "enum"), "enum must be a non-empty array"))?;
            return self.literals(e, types.as_deref(), &seg(path, "enum"));
        }
        if let Some(alts) = m.get("anyOf") {
            let alts = alts.as_array().filter(|a| !a.is_empty())
                .ok_or_else(|| err(&seg(path, "anyOf"), "anyOf must be a non-empty array"))?;
            if self.strict && constraining(&["anyOf"]) {
                return Err(err(path, "anyOf with other constraining keywords beside it is not supported \
                                      (put them inside each alternative)"));
            }
            let id = self.push(Node::AnyOf(Vec::new()));
            let mut v = Vec::with_capacity(alts.len());
            for (i, a) in alts.iter().enumerate() {
                v.push(self.compile(a, &format!("{path}/anyOf/{i}"))?);
            }
            self.nodes[id as usize] = Node::AnyOf(v);
            return Ok(id);
        }
        let types = match types {
            Some(t) => t,
            None => {
                // No type: infer one from the keywords, else any value.
                let has = |ks: &[&str]| ks.iter().any(|k| m.contains_key(*k));
                let mut t = Vec::new();
                if has(&["properties", "required", "additionalProperties"]) {
                    t.push("object");
                }
                if has(&["items", "minItems", "maxItems"]) {
                    t.push("array");
                }
                if has(&["minLength", "maxLength"]) {
                    t.push("string");
                }
                match t.len() {
                    0 => return Ok(self.any()),
                    1 => t,
                    _ => return Err(err(path, "keywords of several types without a type")),
                }
            }
        };
        let mut ids = Vec::with_capacity(types.len());
        for t in &types {
            ids.push(self.typed(m, t, path)?);
        }
        if ids.len() == 1 {
            Ok(ids[0])
        } else {
            Ok(self.push(Node::AnyOf(ids)))
        }
    }

    fn typed(&mut self, m: &serde_json::Map<String, Value>, t: &str, path: &str) -> Result<NodeId, SchemaError> {
        let v = Value::Object(m.clone());
        Ok(match t {
            "object" => {
                let props_v = match m.get("properties") {
                    None => None,
                    Some(Value::Object(p)) => Some(p),
                    Some(_) => return Err(err(&seg(path, "properties"), "properties must be an object")),
                };
                let required: Vec<&str> = match m.get("required") {
                    None => Vec::new(),
                    Some(r) => r.as_array().and_then(|a| a.iter().map(Value::as_str).collect::<Option<Vec<_>>>())
                        .ok_or_else(|| err(&seg(path, "required"), "required must be an array of strings"))?,
                };
                let id = self.push(Node::AnyOf(Vec::new()));
                let mut props = Vec::new();
                if let Some(p) = props_v {
                    if p.len() > u16::MAX as usize - 1 {
                        return Err(err(&seg(path, "properties"), "too many properties"));
                    }
                    let pp = seg(path, "properties");
                    for (k, s) in p {
                        let node = self.compile(s, &seg(&pp, k))?;
                        let mut key = serde_json::to_string(k).expect("a string serializes").into_bytes();
                        key.push(b':');
                        props.push(Prop { key, node, required: required.contains(&k.as_str()) });
                    }
                }
                for r in &required {
                    if !props_v.is_some_and(|p| p.contains_key(*r)) {
                        return Err(err(&seg(path, "required"), format!(
                            "required property {r:?} is not under properties (only listed properties are generated)")));
                    }
                }
                let extra = if !props.is_empty() {
                    // Never generated: every listed-only object is valid
                    // whatever additionalProperties says.
                    if let Some(a) = m.get("additionalProperties") {
                        if !a.is_boolean() {
                            self.compile(a, &seg(path, "additionalProperties"))?;
                        }
                    }
                    NONE
                } else {
                    match m.get("additionalProperties") {
                        None | Some(Value::Bool(true)) => self.any(),
                        Some(Value::Bool(false)) => NONE,
                        Some(a) => self.compile(a, &seg(path, "additionalProperties"))?,
                    }
                };
                let req_from = req_from(&props);
                self.nodes[id as usize] = Node::Object(Obj { props, req_from, extra });
                id
            }
            "array" => {
                let min = Self::uint(&v, path, "minItems")?.unwrap_or(0);
                let max = Self::uint(&v, path, "maxItems")?.unwrap_or(UNBOUNDED);
                if min > max {
                    return Err(err(path, "minItems is above maxItems"));
                }
                let id = self.push(Node::AnyOf(Vec::new()));
                let items = match m.get("items") {
                    None => self.any(),
                    Some(Value::Array(_)) => return Err(err(&seg(path, "items"), "tuple items (an array) are not supported")),
                    Some(s) => self.compile(s, &seg(path, "items"))?,
                };
                self.nodes[id as usize] = Node::Array { items, min, max };
                id
            }
            "string" => {
                let min = Self::uint(&v, path, "minLength")?.unwrap_or(0);
                let max = Self::uint(&v, path, "maxLength")?.unwrap_or(UNBOUNDED);
                if min > max {
                    return Err(err(path, "minLength is above maxLength"));
                }
                if min == 0 && max == UNBOUNDED {
                    self.key_str()
                } else {
                    self.push(Node::Str { min, max })
                }
            }
            "number" => self.push(Node::Num { integer: false }),
            "integer" => self.push(Node::Num { integer: true }),
            "boolean" => {
                let l = self.lit(&[b"true".to_vec(), b"false".to_vec()]);
                self.push(Node::Lit(l))
            }
            "null" => {
                let l = self.lit(&[b"null".to_vec()]);
                self.push(Node::Lit(l))
            }
            t => return Err(err(&seg(path, "type"), format!("unknown type {t:?}"))),
        })
    }

    /// `enum` / `const`: the values written compactly. With a `type`
    /// beside it, every value must have one of those types.
    fn literals(&mut self, vals: &[Value], types: Option<&[&str]>, path: &str) -> Result<NodeId, SchemaError> {
        let mut texts: Vec<Vec<u8>> = Vec::new();
        for (i, v) in vals.iter().enumerate() {
            if let Some(ts) = types {
                let ok = ts.iter().any(|t| match *t {
                    "object" => v.is_object(),
                    "array" => v.is_array(),
                    "string" => v.is_string(),
                    "number" => v.is_number(),
                    "integer" => v.is_i64() || v.is_u64() || v.as_f64().is_some_and(|f| f.fract() == 0.0),
                    "boolean" => v.is_boolean(),
                    "null" => v.is_null(),
                    _ => false,
                });
                if !ok {
                    return Err(err(&format!("{path}/{i}"), "the value does not have the schema's type"));
                }
            }
            let t = serde_json::to_vec(v).expect("a value serializes");
            if !texts.contains(&t) {
                texts.push(t);
            }
        }
        let l = self.lit(&texts);
        Ok(self.push(Node::Lit(l)))
    }
}

/// One tool of a [`Grammar::tool_calls`]: its name and its parameters'
/// JSON schema (`null`: no parameters).
#[derive(Clone, Copy, Debug)]
pub struct ToolSpec<'a> {
    /// The function's name.
    pub name: &'a str,
    /// An object schema (`properties`, `required`), or null.
    pub parameters: &'a Value,
}

/// Where a tool-call grammar starts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CallStart {
    /// The answer is the calls (`tool_choice` `required` or a named
    /// function): an optional newline, then `<tool_call>`.
    Open,
    /// The model wrote `<tool_call>` in free text (`tool_choice`
    /// `auto`): the rest of that call.
    AfterOpen,
}

/// A parameter whose value a tool call writes as raw text, not JSON:
/// a string (`type` `"string"`, or `["string", "null"]`) or a string
/// `enum` / `const`. [`Grammar::tool_calls`] and the call parser
/// (`crate::tools`) agree on it.
pub fn raw_string_param(s: &Value) -> bool {
    let Some(m) = s.as_object() else { return false };
    let strings = |v: &Value| v.as_array().is_some_and(|a| !a.is_empty() && a.iter().all(Value::is_string));
    if let Some(e) = m.get("enum") {
        return strings(e);
    }
    if let Some(c) = m.get("const") {
        return c.is_string();
    }
    if m.contains_key("anyOf") || m.contains_key("$ref") || m.contains_key("allOf") {
        return false;
    }
    match m.get("type") {
        Some(Value::String(t)) => t == "string",
        Some(Value::Array(a)) => a.iter().any(|t| t == "string") && a.iter().all(|t| t == "string" || t == "null"),
        _ => false,
    }
}

impl Compiler<'_> {
    /// A [`Node::Tag`] of `texts`.
    fn tag(&mut self, texts: &[&[u8]]) -> NodeId {
        let texts: Vec<Vec<u8>> = texts.iter().map(|t| t.to_vec()).collect();
        let l = self.lit(&texts);
        self.push(Node::Tag(l))
    }

    /// A tool's parameters: a [`Node::Keyed`] of `<parameter=KEY>\n`
    /// keys closed by `</function>\n</tool_call>`.
    fn tool_params(&mut self, p: &Value, path: &str, py: bool) -> Result<NodeId, SchemaError> {
        let props = match p {
            Value::Null => None,
            Value::Object(m) => match m.get("properties") {
                None => None,
                Some(Value::Object(props)) => Some(props),
                Some(_) => return Err(err(&seg(path, "properties"), "properties must be an object")),
            },
            _ => return Err(err(path, "parameters must be a JSON schema object")),
        };
        if let Some(t) = p.get("type") {
            if t != "object" {
                return Err(err(&seg(path, "type"), "a tool's parameters must be of type object"));
            }
        }
        let required: Vec<&str> = match p.get("required") {
            None | Some(Value::Null) => Vec::new(),
            Some(r) => r.as_array().and_then(|a| a.iter().map(Value::as_str).collect::<Option<Vec<_>>>())
                .ok_or_else(|| err(&seg(path, "required"), "required must be an array of strings"))?,
        };
        let end = self.tag(&[b"\n</parameter>\n"]);
        let (mut keys, mut nodes, mut req) = (Vec::new(), Vec::new(), Vec::new());
        let empty = serde_json::Map::new();
        let pp = seg(path, "properties");
        for (k, s) in props.unwrap_or(&empty) {
            let at = seg(&pp, k);
            if k.is_empty() || k.contains(['>', '\n', '<']) {
                return Err(err(&at, format!("parameter name {k:?} cannot be written in a tool call")));
            }
            let node = if raw_string_param(s) {
                let vals: Option<Vec<Vec<u8>>> = match (s.get("enum"), s.get("const")) {
                    (Some(e), _) => Some(e.as_array().expect("checked").iter()
                        .map(|v| v.as_str().expect("checked").as_bytes().to_vec()).collect()),
                    (None, Some(c)) => Some(vec![c.as_str().expect("checked").as_bytes().to_vec()]),
                    _ => None,
                };
                match vals {
                    Some(mut v) => {
                        v.sort();
                        v.dedup();
                        let l = self.lit(&v);
                        let t = self.push(Node::Tag(l));
                        self.push(Node::Seq(vec![t, end]))
                    }
                    None => self.push(Node::Text(0)),
                }
            } else {
                let plain = s.get("enum").is_none() && s.get("const").is_none();
                let v = match s.get("type").and_then(Value::as_str) {
                    Some("boolean") if py && plain => {
                        let l = self.lit(&[b"true".to_vec(), b"false".to_vec(), b"True".to_vec(), b"False".to_vec()]);
                        self.push(Node::Lit(l))
                    }
                    Some("null") if py && plain => {
                        let l = self.lit(&[b"null".to_vec(), b"None".to_vec()]);
                        self.push(Node::Lit(l))
                    }
                    _ => self.compile(s, &at)?,
                };
                self.push(Node::Seq(vec![v, end]))
            };
            keys.push(format!("<parameter={k}>\n").into_bytes());
            nodes.push(node);
            req.push(required.contains(&k.as_str()));
        }
        for r in &required {
            if !props.is_some_and(|p| p.contains_key(*r)) {
                return Err(err(&seg(path, "required"), format!("required parameter {r:?} is not under properties")));
            }
        }
        if nodes.len() > u16::MAX as usize - 1 {
            return Err(err(&pp, "too many parameters"));
        }
        keys.push(b"</function>\n</tool_call>".to_vec());
        let n = nodes.len();
        let mut req_from = vec![n as u16; n + 1];
        for i in (0..n).rev() {
            req_from[i] = if req[i] { i as u16 } else { req_from[i + 1] };
        }
        Ok(self.push(Node::Keyed(Keyed { keys, nodes, req_from, one: false })))
    }
}
