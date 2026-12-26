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
        let mut g = Grammar { nodes: c.nodes, lits: c.lits, root, key };
        g.check_loops()?;
        g.prune()?;
        Ok(g)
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
            if let Node::AnyOf(alts) = &g.nodes[n as usize] {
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
                    Node::Str { .. } | Node::Num { .. } | Node::Lit(_) => true,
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
                Node::AnyOf(alts) => alts.retain(|&a| ok[a as usize]),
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
