use std::sync::Arc;

use serde_json::{Value, json};

use super::machine::Machine;
use super::schema::{CallStart, ToolSpec};
use super::*;
use crate::sampler::Rng;

fn schema(s: Value) -> Grammar {
    Grammar::from_schema(&s, true).unwrap_or_else(|e| panic!("{e}"))
}

fn ok(g: &Grammar, t: &str) {
    assert!(g.matches(t.as_bytes()), "should accept {t}");
}

fn no(g: &Grammar, t: &str) {
    assert!(!g.matches(t.as_bytes()), "should refuse {t}");
}

/// An independent validator for the supported subset (the tests' oracle).
fn valid(root: &Value, s: &Value, v: &Value) -> bool {
    match s {
        Value::Bool(b) => return *b,
        Value::Object(_) => {}
        _ => return false,
    }
    if let Some(r) = s["$ref"].as_str() {
        return valid(root, root.pointer(&r[1..]).unwrap(), v);
    }
    if let Some(c) = s.get("const") {
        return c == v;
    }
    if let Some(e) = s["enum"].as_array() {
        return e.contains(v);
    }
    if let Some(a) = s["anyOf"].as_array() {
        return a.iter().any(|a| valid(root, a, v));
    }
    let types: Vec<&str> = match &s["type"] {
        Value::String(t) => vec![t],
        Value::Array(a) => a.iter().map(|t| t.as_str().unwrap()).collect(),
        _ => return true,
    };
    types.iter().any(|t| match *t {
        "null" => v.is_null(),
        "boolean" => v.is_boolean(),
        "integer" => v.is_i64() || v.is_u64(),
        "number" => v.is_number(),
        "string" => v.as_str().is_some_and(|x| {
            let n = x.chars().count() as u64;
            s["minLength"].as_u64().is_none_or(|m| n >= m) && s["maxLength"].as_u64().is_none_or(|m| n <= m)
        }),
        "array" => v.as_array().is_some_and(|a| {
            let n = a.len() as u64;
            s["minItems"].as_u64().is_none_or(|m| n >= m) && s["maxItems"].as_u64().is_none_or(|m| n <= m)
                && a.iter().all(|x| s.get("items").is_none_or(|i| valid(root, i, x)))
        }),
        "object" => v.as_object().is_some_and(|o| {
            let props = s["properties"].as_object();
            let req = s["required"].as_array().cloned().unwrap_or_default();
            req.iter().all(|r| o.contains_key(r.as_str().unwrap()))
                && o.iter().all(|(k, x)| match props.and_then(|p| p.get(k)) {
                    Some(ps) => valid(root, ps, x),
                    None => match &s["additionalProperties"] {
                        Value::Bool(false) => false,
                        Value::Null | Value::Bool(true) => true,
                        a => valid(root, a, x),
                    },
                })
        }),
        _ => false,
    })
}

#[test]
fn json_object_accepts_json() {
    let g = Grammar::json_object();
    for t in [
        "{}", r#"{"a":1}"#, r#"{"a":[1,2,{"b":null}],"c":"x"}"#, r#"{"":""}"#, r#"{"a":-0.5e+10}"#,
        r#"{"a":"\"\\\/\b\f\n\r\téꯍ"}"#, r#"{"é":"日本語 🎉"}"#, r#"{"a":true,"b":false}"#, r#"{"a":{}}"#,
        r#"{"a":[]}"#, r#"{"a":0}"#, r#"{"a":1E5}"#, r#"{"a":12.25}"#, "{\"a\":\"\x7f\"}",
        r#"{ "a":1}"#, r#"{"a": 1}"#, "{\"a\": [1 , 2],\n  \"b\": {\"c\" : null}\n}", "{\n\t\"a\": -1.5e3 }",
        "{\r\n}",
    ] {
        ok(&g, t);
    }
    for t in [
        "", "[]", "1", r#""a""#, "{", r#"{"a"}"#, r#"{"a":}"#, r#"{"a":1,}"#, r#"{a:1}"#, r#"{"a":01}"#,
        r#"{"a":1.}"#, r#"{"a":.5}"#, r#"{"a":1e}"#, r#"{"a":+1}"#, r#"{"a":"\x"}"#, r#"{"a":"\u12"}"#,
        "{\"a\":\"\n\"}", r#"{"a":tru}"#, r#"{"a":nul}"#, r#"{"a":1} "#, "{\"a\":1}\n", " {}",
        r#"{"a":1}{}"#, r#"{"a":1 2}"#, r#"{"a":t rue}"#, r#"{"a":- 1}"#, r#"{"a":--1}"#, r#"{"a":[1,]}"#, r#"{"a":"x"#,
    ] {
        no(&g, t);
    }
    // At most 32 whitespace bytes in a gap.
    ok(&g, &format!("{{{}\"a\":1}}", " ".repeat(32)));
    no(&g, &format!("{{{}\"a\":1}}", " ".repeat(33)));
    // `\u` escapes of surrogates (a pair too: write the character).
    let u = "\\u";
    ok(&g, &format!("{{\"a\":\"{u}00e9{u}ABCD\"}}"));
    no(&g, &format!("{{\"a\":\"{u}D83D{u}DE00\"}}"));
    no(&g, &format!("{{\"a\":\"{u}dfff\"}}"));
    ok(&g, &format!("{{\"a\":\"{u}D7FF{u}E000\"}}"));
    // Invalid UTF-8 inside a string: a lone continuation, an overlong
    // form, a surrogate, a truncated character.
    for b in [&b"{\"a\":\"\x80\"}"[..], b"{\"a\":\"\xc0\xaf\"}", b"{\"a\":\"\xed\xa0\x80\"}", b"{\"a\":\"\xe4\xbd\"}",
              b"{\"a\":\"\xf5\x80\x80\x80\"}"] {
        assert!(!g.matches(b), "{b:?}");
    }
    assert!(g.matches("{\"a\":\"\u{10FFFF}\"}".as_bytes()));
}

#[test]
fn numbers() {
    let g = schema(json!({"type": "number"}));
    for t in ["0", "-0", "1", "-12.5", "1e9", "1E+9", "2.5e-3", "1234567890123456", "0.1234567890123456", "1e99", "-1E-99"] {
        ok(&g, t);
    }
    for t in ["01", "-", "1.", "1e", "1e+", "12345678901234567", "1e100", "--1", "1.2.3", ".1", "1e1.5", "+1"] {
        no(&g, t);
    }
    let i = schema(json!({"type": "integer"}));
    ok(&i, "-42");
    ok(&i, "0");
    no(&i, "1.5");
    no(&i, "1e3");
}

#[test]
fn schema_objects_in_order() {
    let s = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 1},
            "age": {"type": "integer"},
            "tags": {"type": "array", "items": {"enum": ["a", "b", 3]}, "maxItems": 2},
            "kind": {"enum": ["person", "org"]},
            "note": {"type": ["string", "null"]},
        },
        "required": ["name", "kind"],
        "additionalProperties": false,
    });
    let g = schema(s);
    ok(&g, r#"{"name":"Al","kind":"org"}"#);
    ok(&g, r#"{"name":"Al","age":3,"tags":["a",3],"kind":"person","note":null}"#);
    ok(&g, r#"{"name":"Al","tags":[],"kind":"person","note":"x"}"#);
    no(&g, r#"{"kind":"org","name":"Al"}"#); // schema order
    no(&g, r#"{"name":"","kind":"org"}"#); // minLength
    no(&g, r#"{"name":"Al"}"#); // required kind
    no(&g, r#"{"name":"Al","kind":"cat"}"#); // enum
    no(&g, r#"{"name":"Al","tags":["a","b","a"],"kind":"org"}"#); // maxItems
    no(&g, r#"{"name":"Al","tags":["c"],"kind":"org"}"#);
    no(&g, r#"{"name":"Al","kind":"org","x":1}"#); // additional
    no(&g, r#"{"name":"Al","age":1.5,"kind":"org"}"#);
    no(&g, r#"{"name":"Al","name":"B","kind":"org"}"#); // a key twice
}

#[test]
fn nested_anyof_const_ref_and_lengths() {
    let s = json!({
        "$defs": {"node": {"type": "object", "properties": {
            "v": {"type": "integer"},
            "kids": {"type": "array", "items": {"$ref": "#/$defs/node"}}},
            "required": ["v"], "additionalProperties": false}},
        "type": "object",
        "properties": {
            "tree": {"$ref": "#/$defs/node"},
            "x": {"anyOf": [{"type": "string", "maxLength": 3}, {"type": "number"},
                            {"type": "object", "properties": {"a": {"const": 1}}, "required": ["a"]},
                            {"type": "object", "properties": {"a": {"const": "1"}}, "required": ["a"]}]},
            "pair": {"type": "array", "items": {"type": "boolean"}, "minItems": 2, "maxItems": 2},
            "code": {"type": "string", "minLength": 2, "maxLength": 2},
        },
        "required": ["tree", "x", "pair", "code"],
    });
    let g = schema(s.clone());
    ok(&g, r#"{"tree":{"v":1,"kids":[{"v":2},{"v":3,"kids":[]}]},"x":"abc","pair":[true,false],"code":"é\n"}"#);
    ok(&g, r#"{"tree":{"v":1},"x":{"a":1},"pair":[true,true],"code":"日本"}"#);
    ok(&g, r#"{"tree":{"v":1},"x":{"a":"1"},"pair":[true,true],"code":"Ab"}"#);
    ok(&g, r#"{"tree":{"v":1},"x":-2.5,"pair":[true,true],"code":"ab"}"#);
    no(&g, r#"{"tree":{"v":1},"x":"abcd","pair":[true,false],"code":"ab"}"#);
    no(&g, r#"{"tree":{"v":1},"x":{"a":2},"pair":[true,false],"code":"ab"}"#);
    no(&g, r#"{"tree":{"v":1},"x":1,"pair":[true],"code":"ab"}"#);
    no(&g, r#"{"tree":{"v":1},"x":1,"pair":[true,true],"code":"abc"}"#);
    no(&g, r#"{"tree":{"kids":[]},"x":1,"pair":[true,true],"code":"ab"}"#);
    // Each accepted text validates (the oracle agrees).
    let t = r#"{"tree":{"v":1,"kids":[{"v":2}]},"x":{"a":"1"},"pair":[false,true],"code":"🎉!"}"#;
    ok(&g, t);
    assert!(valid(&s, &s, &serde_json::from_str(t).unwrap()));
}

#[test]
fn compile_errors_and_lenient_mode() {
    let strict = |s: Value| Grammar::from_schema(&s, true);
    for (s, path) in [
        (json!({"type": "string", "pattern": "^a$"}), "/pattern"),
        (json!({"type": "object", "properties": {"a": {"type": "string", "format": "email"}}}), "/properties/a/format"),
        (json!({"type": "integer", "minimum": 0}), "/minimum"),
        (json!({"oneOf": [{"type": "string"}]}), "/oneOf"),
        (json!({"type": "array", "items": [{"type": "string"}]}), "/items"),
        (json!({"$ref": "https://example.com/s.json"}), "/$ref"),
        (json!({"$ref": "#/$defs/missing"}), "/$ref"),
        (json!({"type": "wat"}), "/type"),
        (json!({"enum": []}), "/enum"),
        (json!({"type": "string", "minLength": 3, "maxLength": 2}), ""),
        (json!({"type": "object", "properties": {"a": {}}, "required": ["b"]}), "/required"),
    ] {
        let e = strict(s.clone()).expect_err(&s.to_string());
        assert_eq!(e.path, path, "{s}: {e}");
    }
    // A required value that needs itself forever; a pure $ref loop.
    let inf = json!({"$defs": {"n": {"type": "object", "properties": {"n": {"$ref": "#/$defs/n"}}, "required": ["n"]}},
                     "$ref": "#/$defs/n"});
    assert!(strict(inf).is_err());
    assert!(strict(json!({"$defs": {"a": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"})).is_err());
    // Not strict: unsupported keywords are ignored.
    let g = Grammar::from_schema(&json!({"type": "string", "pattern": "^a$", "format": "email"}), false).unwrap();
    ok(&g, r#""zzz""#);
    // Annotations are always fine.
    let g = strict(json!({"type": "boolean", "title": "t", "description": "d", "default": true})).unwrap();
    ok(&g, "false");
    no(&g, "null");
    // An optional property whose schema cannot finish is dropped.
    let g = strict(json!({"$defs": {"n": {"type": "object", "properties": {"n": {"$ref": "#/$defs/n"}}, "required": ["n"]}},
                         "type": "object", "properties": {"a": {"$ref": "#/$defs/n"}, "b": {"type": "null"}}})).unwrap();
    ok(&g, r#"{"b":null}"#);
    no(&g, r#"{"a":{"n":{"#);
}

#[test]
fn response_format_parsing() {
    assert_eq!(parse_response_format(&Value::Null), Ok(None));
    assert_eq!(parse_response_format(&json!({"type": "text"})), Ok(None));
    assert_eq!(parse_response_format(&json!({"type": "json_object"})), Ok(Some(Grammar::json_object())));
    let js = json!({"type": "json_schema", "json_schema": {"name": "x", "strict": true,
                    "schema": {"type": "object", "properties": {"a": {"type": "string", "pattern": "x"}}}}});
    let e = parse_response_format(&js).unwrap_err();
    assert_eq!(e.path, "/json_schema/schema/properties/a/pattern");
    assert!(e.to_string().contains("pattern is not supported"), "{e}");
    let mut lax = js.clone();
    lax["json_schema"]["strict"] = json!(false);
    assert!(parse_response_format(&lax).unwrap().is_some());
    for bad in [json!({"type": "grammar"}), json!({}), json!("json"), json!({"type": "json_schema"}),
                json!({"type": "json_schema", "json_schema": {"name": "x"}})] {
        assert!(parse_response_format(&bad).is_err(), "{bad}");
    }
    // llama.cpp's form: json_object with a schema.
    let g = parse_response_format(&json!({"type": "json_object", "schema": {"type": "array"}})).unwrap().unwrap();
    ok(&g, "[1]");
}

/// A small vocabulary of JSON-ish pieces, some splitting UTF-8
/// characters, with every single byte the grammar needs.
fn small_vocab() -> Vec<Option<Vec<u8>>> {
    let mut v: Vec<Option<Vec<u8>>> = Vec::new();
    // Every printable ASCII byte (a real byte-level vocabulary has all 256).
    for b in 0x20..0x7f {
        v.push(Some(vec![b]));
    }
    for s in [
        &b"{\""[..], b"\":", b"\",\"", b"\"}", b"}]", b"],\"", b"true", b"null", b"false", b"\"name\":", b"\"age\":",
        b"\"kind\":", b"\"org\"", b"\"person\"", b"\"pers", b"on\"", b"12", b"3.5", b"e-7", b"\\n", b"\\u00", b"e9",
        b"\xc3", b"\xa9", b"\xc3\xa9", b"\xe4", b"\xbd\xa0", b"\xe4\xbd", b"\xa0\"", b"\xf0\x9f", b"\x8e\x89", b"\xff",
        b"\x80", b"\"tags\":[", b"\"a\"", b"\"b\",", b"},{", b"\":{\"", b"\"\"", b"  ", b"\n", b"\"v\":", b"\"kids\":[",
    ] {
        v.push(Some(s.to_vec()));
    }
    v.push(None); // a special token
    v.push(Some(Vec::new())); // an empty one
    v
}

const END: i32 = 1000;

fn vocab() -> Arc<Vocab> {
    let mut v = small_vocab();
    v.resize(END as usize + 1, None);
    Arc::new(Vocab::new(v, &[END]))
}

fn bit(bits: &[u64], t: usize) -> bool {
    bits[t / 64] >> (t % 64) & 1 == 1
}

/// The mask from the trie walk is the brute-force one (each token's
/// bytes fed from the state), at every step of random walks.
#[test]
fn mask_matches_brute_force() {
    let v = vocab();
    for s in [json!({"type": "object"}), person(), json!({"type": "array", "items": {"type": "number"}, "maxItems": 3}),
              json!({"type": "string", "maxLength": 2})] {
        let g = Arc::new(schema(s));
        for seed in 0..40 {
            let mut c = Constraint::new(g.clone(), v.clone());
            let mut rng = Rng::seeded(seed);
            for _ in 0..60 {
                let bits = c.allowed();
                for t in 0..v.len() {
                    let want = if v.is_end(t as i32) {
                        c.can_end()
                    } else {
                        v.bytes(t as i32).is_some_and(|b| {
                            let mut m = Machine::at(c.m.state.clone());
                            b.iter().all(|&x| m.push(&g, x))
                        })
                    };
                    assert_eq!(bit(&bits, t), want, "token {t} {:?}", v.bytes(t as i32));
                }
                let allowed: Vec<i32> = (0..v.len()).filter(|&t| bit(&bits, t)).map(|t| t as i32).collect();
                assert!(!allowed.is_empty(), "a live state allows something: {:?}", c.m.state);
                let t = allowed[(rng.next_u64() % allowed.len() as u64) as usize];
                if v.is_end(t) {
                    break;
                }
                c.accept(t).unwrap();
            }
        }
    }
}

fn person() -> Value {
    json!({"type": "object", "properties": {
        "name": {"type": "string", "maxLength": 12},
        "age": {"type": "integer"},
        "kind": {"enum": ["person", "org"]},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        "home": {"type": "object", "properties": {"x": {"type": "number"}, "ok": {"type": "boolean"}},
                 "required": ["x"], "additionalProperties": false},
    }, "required": ["name", "kind", "home"], "additionalProperties": false})
}

#[test]
fn partial_utf8_tokens() {
    let v = vocab();
    let g = Arc::new(schema(json!({"type": "string"})));
    let id = |b: &[u8]| (0..v.len() as i32).find(|&t| v.bytes(t) == Some(b)).unwrap();
    let mut c = Constraint::new(g.clone(), v.clone());
    c.accept(id(b"\"")).unwrap();
    // 你 = E4 BD A0, split over two tokens.
    c.accept(id(b"\xe4")).unwrap();
    let bits = c.allowed();
    assert!(bit(&bits, id(b"\xbd\xa0") as usize));
    assert!(!bit(&bits, id(b"\"") as usize), "a string cannot end inside a character");
    assert!(!bit(&bits, id(b"\xc3") as usize));
    assert!(!bit(&bits, id(b"a") as usize));
    assert_eq!(c.accept(id(b"\"")), Err(Refused(id(b"\""))));
    c.accept(id(b"\xbd\xa0")).unwrap();
    // A token that finishes the character and closes the string.
    let mut c2 = Constraint::new(g.clone(), v.clone());
    for t in [&b"\""[..], b"\xe4\xbd", b"\xa0\""] {
        c2.accept(id(t)).unwrap();
    }
    assert!(c2.must_end());
    // 0xFF and a lone continuation byte are never allowed.
    let bits = c.allowed();
    assert!(!bit(&bits, id(b"\xff") as usize) && !bit(&bits, id(b"\x80") as usize));
}

#[test]
fn end_only_when_complete() {
    let v = vocab();
    let g = Arc::new(schema(json!({"type": "number"})));
    let id = |b: &[u8]| (0..v.len() as i32).find(|&t| v.bytes(t) == Some(b)).unwrap();
    let mut c = Constraint::new(g, v.clone());
    assert!(!bit(&c.allowed(), END as usize));
    c.accept(id(b"-")).unwrap();
    assert!(!bit(&c.allowed(), END as usize));
    assert_eq!(c.accept(END), Err(Refused(END)));
    c.accept(id(b"12")).unwrap();
    // A top-level number may end or go on.
    assert!(bit(&c.allowed(), END as usize) && bit(&c.allowed(), id(b"3") as usize));
    assert!(c.can_end() && !c.must_end());
    c.accept(END).unwrap();
    // An object: the end only after `}`, and then nothing else.
    let mut c = Constraint::new(Arc::new(Grammar::json_object()), v.clone());
    c.accept(id(b"{")).unwrap();
    assert!(!bit(&c.allowed(), END as usize));
    c.accept(id(b"}")).unwrap();
    let bits = c.allowed();
    let n = (0..v.len()).filter(|&t| bit(&bits, t)).count();
    assert_eq!((n, bit(&bits, END as usize), c.must_end()), (1, true, true));
    // Special and empty tokens are never allowed.
    let mut c = Constraint::new(Arc::new(Grammar::json_object()), v.clone());
    c.accept(id(b"{\"")).unwrap();
    let special = small_vocab().len() as i32 - 2;
    assert!(!bit(&c.allowed(), special as usize) && !bit(&c.allowed(), special as usize + 1));
    assert!(c.accept(special).is_err());
}

#[test]
fn apply_sets_refused_logits_to_minus_infinity() {
    let v = vocab();
    let mut c = Constraint::new(Arc::new(Grammar::json_object()), v.clone());
    // The logits row may be longer than the vocabulary.
    let mut logits = vec![1.0f32; v.len() + 70];
    c.apply(&mut logits);
    let allowed: Vec<usize> = (0..logits.len()).filter(|&t| logits[t].is_finite()).collect();
    let toks: Vec<&[u8]> = allowed.iter().map(|&t| v.bytes(t as i32).unwrap()).collect();
    assert!(toks.iter().all(|b| b[0] == b'{'), "{toks:?}");
    assert!(toks.contains(&&b"{"[..]) && toks.contains(&&b"{\""[..]));
    let s = c.stats();
    assert_eq!((s.steps, s.walks), (1, 1));
    c.apply(&mut logits);
    assert_eq!(c.stats().walks, 1, "the same state's mask is cached");
}

/// Random walks through allowed tokens always give text that parses
/// and validates, once the walk ends (or is forced to finish).
#[test]
fn random_walks_parse_and_validate() {
    let v = vocab();
    let schemas = [
        json!({"type": "object"}),
        person(),
        json!({"type": "array", "items": {"anyOf": [{"type": "null"}, {"type": "number"}, {"enum": ["org", 12]}]},
               "minItems": 1, "maxItems": 4}),
        json!({"$defs": {"n": {"type": "object", "properties": {"v": {"type": "integer"},
               "kids": {"type": "array", "items": {"$ref": "#/$defs/n"}, "maxItems": 2}},
               "required": ["v"], "additionalProperties": false}}, "$ref": "#/$defs/n"}),
        json!({"type": "object", "additionalProperties": {"type": "boolean"}}),
        json!({"type": ["string", "integer"], "minLength": 1, "maxLength": 3}),
    ];
    let mut done = 0;
    for s in &schemas {
        let g = Arc::new(schema(s.clone()));
        for seed in 0..300 {
            let mut rng = Rng::seeded(seed);
            let mut c = Constraint::new(g.clone(), v.clone());
            let mut text = Vec::new();
            let mut ended = false;
            for step in 0..400 {
                let bits = c.allowed();
                let mut allowed: Vec<i32> = (0..v.len()).filter(|&t| bit(&bits, t)).map(|t| t as i32).collect();
                assert!(!allowed.is_empty());
                // Past a while, prefer closing bytes so walks finish.
                if step > 60 {
                    let closing: Vec<i32> = allowed.iter().copied().filter(|&t| v.is_end(t)
                        || v.bytes(t).is_some_and(|b| b.iter().all(|c| b"}]\"0".contains(c)))).collect();
                    if !closing.is_empty() {
                        allowed = closing;
                    }
                }
                let t = allowed[(rng.next_u64() % allowed.len() as u64) as usize];
                if v.is_end(t) {
                    ended = true;
                    break;
                }
                c.accept(t).unwrap();
                text.extend_from_slice(v.bytes(t).unwrap());
            }
            if !ended {
                continue;
            }
            done += 1;
            let val: Value = serde_json::from_slice(&text)
                .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&text)));
            assert!(valid(s, s, &val), "{s} rejects {}", String::from_utf8_lossy(&text));
            assert!(g.matches(&text));
        }
    }
    assert!(done > 1000, "{done} walks finished");
}

// Tool calls (`Grammar::tool_calls`).

fn weather() -> Value {
    json!({"type": "object", "properties": {
        "city": {"type": "string"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        "days": {"type": "integer"}},
        "required": ["city"]})
}

fn add() -> Value {
    json!({"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "number"},
           "opts": {"type": "object", "properties": {"round": {"type": "boolean"}}, "additionalProperties": false},
           "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 2}},
           "required": ["a", "b"], "additionalProperties": false})
}

fn tools_grammar(start: CallStart, parallel: bool, py: bool) -> Grammar {
    let (w, a, n) = (weather(), add(), Value::Null);
    let specs = [ToolSpec { name: "get_weather", parameters: &w }, ToolSpec { name: "add", parameters: &a },
                 ToolSpec { name: "now", parameters: &n }];
    Grammar::tool_calls(&specs, start, parallel, py).unwrap_or_else(|e| panic!("{e}"))
}

fn call(name: &str, params: &[(&str, &str)]) -> String {
    let mut s = format!("<tool_call>\n<function={name}>\n");
    for (k, v) in params {
        s += &format!("<parameter={k}>\n{v}\n</parameter>\n");
    }
    s + "</function>\n</tool_call>"
}

#[test]
fn tool_call_grammar_accepts_the_template_format() {
    let g = tools_grammar(CallStart::Open, false, false);
    let paris = call("get_weather", &[("city", "Paris")]);
    ok(&g, &paris);
    ok(&g, &format!("\n{paris}\n"));
    ok(&g, &call("get_weather", &[("city", "New\nYork </parameter> x"), ("unit", "celsius"), ("days", "3")]));
    ok(&g, &call("add", &[("a", "2"), ("b", "-0.5"), ("opts", "{\"round\": true}"), ("tags", "[\"x\"]")]));
    ok(&g, &call("now", &[]));
    ok(&g, &call("get_weather", &[("city", "")]));
    ok(&g, &call("get_weather", &[("city", "Zürich — 東京")]));
    no(&g, &call("get_time", &[]));
    no(&g, &call("get_weather", &[]));
    no(&g, &call("get_weather", &[("unit", "celsius"), ("city", "Paris")]));
    no(&g, &call("get_weather", &[("city", "Paris"), ("unit", "kelvin")]));
    no(&g, &call("get_weather", &[("city", "Paris"), ("days", "2.5")]));
    no(&g, &call("get_weather", &[("city", "Paris"), ("wind", "1")]));
    no(&g, &call("add", &[("a", "2")]));
    no(&g, &call("add", &[("a", "2"), ("b", "1"), ("opts", "{\"x\": 1}")]));
    no(&g, &call("add", &[("a", "true"), ("b", "1")]));
    no(&g, &format!("{paris}{paris}"));
    no(&g, &format!("Sure. {paris}"));
    no(&g, &format!("{paris}\nDone."));
    no(&g, &paris[..paris.len() - 1]);
    // Parallel: more calls, an optional newline between.
    let gp = tools_grammar(CallStart::Open, true, false);
    let now = call("now", &[]);
    ok(&gp, &format!("{paris}\n{now}\n{paris}\n"));
    ok(&gp, &format!("{paris}{now}"));
    no(&gp, &format!("{paris}\n\n{now}"));
    // After a `<tool_call>` the model wrote.
    let ga = tools_grammar(CallStart::AfterOpen, true, false);
    ok(&ga, &paris["<tool_call>".len()..]);
    no(&ga, &paris);
    // Python's literals for Nemotron-H (its template writes them).
    let gy = tools_grammar(CallStart::Open, false, true);
    ok(&gy, &call("add", &[("a", "1"), ("b", "2"), ("opts", "{\"round\": false}")]));
    no(&g, &call("add", &[("a", "1"), ("b", "2"), ("opts", "{\"round\": False}")]));
}

#[test]
fn tool_call_grammar_errors() {
    let bad = |p: Value| Grammar::tool_calls(&[ToolSpec { name: "f", parameters: &p }], CallStart::Open, false, false);
    assert!(bad(json!({"type": "string"})).is_err());
    assert!(bad(json!({"type": "object", "properties": {"a>b": {}}})).is_err());
    assert!(bad(json!({"type": "object", "properties": {}, "required": ["x"]})).is_err());
    assert!(bad(json!({"type": "object", "properties": {"x": {"type": "wat"}}})).is_err());
    assert!(Grammar::tool_calls(&[], CallStart::Open, false, false).is_err());
    let p = json!({});
    let two = [ToolSpec { name: "f", parameters: &p }, ToolSpec { name: "f", parameters: &p }];
    assert!(Grammar::tool_calls(&two, CallStart::Open, false, false).is_err());
    // A tool without properties, and unknown keywords, are fine.
    assert!(bad(json!({"type": "object"})).is_ok());
    assert!(bad(json!({"type": "object", "properties": {"x": {"type": "string", "format": "email"}}})).is_ok());
}

/// The vocabulary of [`vocab`] plus tool-call pieces.
fn tool_vocab() -> Arc<Vocab> {
    let mut v = small_vocab();
    for s in ["<tool_call>", "\n<function=", "get_weather>\n", "add>\n", "now>\n", "<parameter=", "city>\n",
              "unit>\n", "days>\n", "a>\n", "b>\n", "opts>\n", "tags>\n", "\n</parameter>\n", "</parameter>",
              "\n</", "</function>\n</tool_call>", "</function>", "</tool_call>", "Paris", " York", "celsius",
              "\n\n", "\t", "ü", "東京"] {
        v.push(Some(s.as_bytes().to_vec()));
    }
    v.resize(END as usize + 1, None);
    Arc::new(Vocab::new(v, &[END]))
}

#[test]
fn tool_call_mask_matches_brute_force() {
    let v = tool_vocab();
    for g in [tools_grammar(CallStart::Open, true, false), tools_grammar(CallStart::AfterOpen, false, true)] {
        let g = Arc::new(g);
        for seed in 0..30 {
            let mut c = Constraint::new(g.clone(), v.clone());
            let mut rng = Rng::seeded(seed);
            for _ in 0..80 {
                let bits = c.allowed();
                for t in 0..v.len() {
                    let want = if v.is_end(t as i32) {
                        c.can_end()
                    } else {
                        v.bytes(t as i32).is_some_and(|b| {
                            let mut m = Machine::at(c.m.state.clone());
                            b.iter().all(|&x| m.push(&g, x))
                        })
                    };
                    assert_eq!(bit(&bits, t), want, "token {t} {:?}", v.bytes(t as i32));
                }
                let allowed: Vec<i32> = (0..v.len()).filter(|&t| bit(&bits, t)).map(|t| t as i32).collect();
                assert!(!allowed.is_empty(), "a live state allows something");
                let t = allowed[(rng.next_u64() % allowed.len() as u64) as usize];
                if v.is_end(t) {
                    break;
                }
                c.accept(t).unwrap();
            }
        }
    }
}

/// Random walks through the allowed tokens of `required` / named /
/// `auto` grammars give calls that parse (`tools::parse_calls`), name a
/// tool, and whose arguments validate against its parameters.
#[test]
fn tool_call_random_walks_parse_and_validate() {
    use crate::tools::{Tool, parse_calls};
    let v = tool_vocab();
    let tools = [Tool::function("get_weather", "", weather()), Tool::function("add", "", add()),
                 Tool::function("now", "", Value::Null)];
    let schemas: std::collections::HashMap<&str, Value> =
        [("get_weather", weather()), ("add", add()), ("now", json!({"type": "object"}))].into_iter().collect();
    let mut done = 0;
    let mut n_calls = 0;
    for (start, parallel, py) in [(CallStart::Open, false, false), (CallStart::Open, true, true),
                                  (CallStart::AfterOpen, true, false)] {
        let g = Arc::new(tools_grammar(start, parallel, py));
        for seed in 0..400 {
            let mut rng = Rng::seeded(seed);
            let mut c = Constraint::new(g.clone(), v.clone());
            let mut text = if start == CallStart::AfterOpen { b"<tool_call>".to_vec() } else { Vec::new() };
            let mut ended = false;
            for step in 0..600 {
                if c.must_end() {
                    ended = true;
                    break;
                }
                let bits = c.allowed();
                let mut allowed: Vec<i32> = (0..v.len()).filter(|&t| bit(&bits, t)).map(|t| t as i32).collect();
                assert!(!allowed.is_empty());
                // Past a while, prefer markup and closing bytes so walks
                // finish.
                if step > 40 {
                    let closing: Vec<i32> = allowed.iter().copied().filter(|&t| v.is_end(t)
                        || v.bytes(t).is_some_and(|b| b.contains(&b'<') || b.contains(&b'>')
                            || b.iter().all(|c| b"}]\"0\n".contains(c)))).collect();
                    if !closing.is_empty() {
                        allowed = closing;
                    }
                }
                let t = allowed[(rng.next_u64() % allowed.len() as u64) as usize];
                if v.is_end(t) {
                    ended = true;
                    break;
                }
                c.accept(t).unwrap();
                text.extend_from_slice(v.bytes(t).unwrap());
            }
            if !ended {
                continue;
            }
            done += 1;
            let s = String::from_utf8(text.clone()).expect("UTF-8");
            let body = s.strip_prefix("<tool_call>").unwrap_or(&s);
            if start == CallStart::AfterOpen {
                assert!(g.matches(body.as_bytes()), "{s:?}");
            } else {
                assert!(g.matches(&text), "{s:?}");
            }
            let (content, calls) = parse_calls(&s, &tools);
            assert_eq!(content, "", "{s:?}");
            assert!(!calls.is_empty() && (parallel || calls.len() == 1), "{s:?}");
            for c in &calls {
                let schema = &schemas[c.name.as_str()];
                let args: Value = serde_json::from_str(&c.arguments).unwrap_or_else(|e| panic!("{e}: {}", c.arguments));
                assert!(valid(schema, schema, &args), "{} rejects {} (from {s:?})", c.name, c.arguments);
            }
            n_calls += calls.len();
        }
    }
    assert!(done > 800 && n_calls > done, "{done} walks finished, {n_calls} calls");
}
