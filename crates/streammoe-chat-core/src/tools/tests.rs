use serde_json::{Value, json};

use super::*;
use crate::template::{self, Message, Role};

/// A request's `messages` as [`Message`]s (as streammoe-serve reads
/// them).
fn messages(v: &Value) -> Vec<Message> {
    v.as_array().unwrap().iter().enumerate().map(|(i, m)| {
        let role = match m["role"].as_str().unwrap() {
            "system" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            r => panic!("role {r}"),
        };
        Message {
            role,
            content: m["content"].as_str().unwrap_or_default().into(),
            tool_calls: parse_message_calls(&m["tool_calls"], i).unwrap(),
            tool_call_id: m["tool_call_id"].as_str().map(str::to_string),
        }
    }).collect()
}

/// Every conversation of `fixtures/tool_templates.json` renders byte
/// for byte as the model's own `chat_template.jinja` does (Hugging
/// Face's `apply_chat_template`, generation prompt on).
#[test]
fn tool_templates_match_the_models_own() {
    let doc: Value = serde_json::from_str(include_str!("../../fixtures/tool_templates.json")).unwrap();
    let cases = doc["cases"].as_array().unwrap();
    assert!(cases.len() >= 19);
    for c in cases {
        let kind = match c["model"].as_str().unwrap() {
            "nemotron" => Kind::Nemotron,
            "qwen36" => Kind::Think,
            "qwen4" => Kind::Qwen4,
            m => panic!("model {m}"),
        };
        let tools = parse_tools(&c["tools"]).unwrap();
        let msgs = messages(&c["messages"]);
        let got = template::render_tools(kind, &msgs, &tools, c["think"].as_bool().unwrap());
        let want = c["expected"].as_str().unwrap();
        if got != want {
            let at = got.bytes().zip(want.bytes()).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
            panic!("{} {}: differs at byte {at}\n got: {:?}\nwant: {:?}", c["name"], c["model"],
                   &got[at.saturating_sub(60)..(at + 60).min(got.len())],
                   &want[at.saturating_sub(60)..(at + 60).min(want.len())]);
        }
    }
}

#[test]
fn tool_free_render_is_unchanged() {
    let m = [Message::new(Role::User, "Hi")];
    for kind in [Kind::Think, Kind::Plain, Kind::Nemotron, Kind::Qwen4] {
        assert_eq!(template::render_tools(kind, &m, &[], true), template::render(kind, &m, true));
    }
}

fn weather() -> Tool {
    Tool::function("get_weather", "Weather in a city.", json!({"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        "detail": {"type": "object"}, "metric": {"type": "boolean"}}, "required": ["city"]}))
}

#[test]
fn request_tools_and_choice() {
    let t = parse_tools(&json!([{"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}}}}])).unwrap();
    assert_eq!((t.len(), t[0].name.as_str()), (1, "get_weather"));
    assert_eq!(parse_tools(&Value::Null).unwrap(), vec![]);
    for bad in [json!({}), json!([{"type": "function"}]), json!([{"type": "x", "function": {"name": "f"}}]),
                json!([{"type": "function", "function": {"name": "bad name"}}]),
                json!([{"type": "function", "function": {"name": "f", "parameters": 3}}]),
                json!([{"type": "function", "function": {"name": "f"}}, {"type": "function", "function": {"name": "f"}}])] {
        assert_eq!(parse_tools(&bad).unwrap_err().param, "tools", "{bad}");
    }
    let c = |v: Value| parse_tool_choice(&v, &t);
    assert_eq!(c(Value::Null).unwrap(), ToolChoice::Auto);
    assert_eq!(c(json!("none")).unwrap(), ToolChoice::None);
    assert_eq!(c(json!("required")).unwrap(), ToolChoice::Required);
    assert_eq!(c(json!({"type": "function", "function": {"name": "get_weather"}})).unwrap(),
               ToolChoice::Function("get_weather".into()));
    for bad in [json!("sometimes"), json!(3), json!({"type": "function", "function": {"name": "other"}}),
                json!({"type": "function"})] {
        assert_eq!(c(bad.clone()).unwrap_err().param, "tool_choice", "{bad}");
    }
    assert!(parse_tool_choice(&json!("required"), &[]).is_err());
    assert_eq!(parse_tool_choice(&json!("auto"), &[]).unwrap(), ToolChoice::Auto);
}

#[test]
fn plans_per_choice() {
    let tools = [weather(), Tool::function("now", "", Value::Null)];
    let p = plan(Kind::Nemotron, &tools, &ToolChoice::Auto, true).unwrap();
    assert!(p.prompt && p.trigger.is_some() && p.start.is_none() && p.think && p.calls());
    let p = plan(Kind::Nemotron, &tools, &ToolChoice::Required, false).unwrap();
    assert!(p.prompt && p.start.is_some() && !p.think);
    let g = p.start.unwrap();
    assert!(g.matches(b"<tool_call>\n<function=now>\n</function>\n</tool_call>"));
    let p = plan(Kind::Think, &tools, &ToolChoice::Function("now".into()), true).unwrap();
    let g = p.start.unwrap();
    assert!(g.matches(b"<tool_call>\n<function=now>\n</function>\n</tool_call>"));
    assert!(!g.matches(b"<tool_call>\n<function=get_weather>\n<parameter=city>\nx\n</parameter>\n</function>\n</tool_call>"));
    // Named: one call, even with parallel_tool_calls.
    assert!(!g.matches(b"<tool_call>\n<function=now>\n</function>\n</tool_call>\n<tool_call>\n<function=now>\n</function>\n</tool_call>"));
    for (choice, tools) in [(ToolChoice::None, &tools[..]), (ToolChoice::Auto, &[][..])] {
        let p = plan(Kind::Nemotron, tools, &choice, true).unwrap();
        assert!(!p.prompt && !p.calls() && p.think);
    }
    assert_eq!(plan(Kind::Plain, &tools, &ToolChoice::Auto, true).unwrap_err().param, "tools");
    let bad = Tool::function("f", "", json!({"type": "object", "properties": {"x": {"type": "wat"}}}));
    let e = plan(Kind::Think, &[weather(), bad], &ToolChoice::Auto, true).unwrap_err();
    assert!(e.message.contains("tools[1].function.parameters/properties/x"), "{}", e.message);
}

const TWO: &str = "Let me check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nNew York\n</parameter>\n\
<parameter=days>\n3\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n<parameter=detail>\n{\"wind\": true}\n\
</parameter>\n<parameter=metric>\nTrue\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=now>\n\
</function>\n</tool_call>\n";

#[test]
fn calls_parse_from_text() {
    let tools = [weather(), Tool::function("now", "", Value::Null)];
    let (content, calls) = parse_calls(TWO, &tools);
    assert_eq!(content, "Let me check.");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].name, "get_weather");
    let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
    assert_eq!(args, json!({"city": "New York", "days": 3, "unit": "celsius", "detail": {"wind": true}, "metric": true}));
    assert_eq!((calls[1].name.as_str(), calls[1].arguments.as_str()), ("now", "{}"));
    assert!(calls[0].id.starts_with("call_") && calls[0].id.len() == 29 && calls[0].id != calls[1].id);
    // A string parameter stays text even when it looks like JSON; a
    // multi-line value keeps its lines.
    let t = "<tool_call>\n<function=get_weather>\n<parameter=city>\n42\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(parse_calls(t, &tools).1[0].arguments, r#"{"city":"42"}"#);
    let t = "<tool_call>\n<function=get_weather>\n<parameter=city>\na\nb\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(parse_calls(t, &tools).1[0].arguments, r#"{"city":"a\nb"}"#);
    // No call: all content; a cut-off call is dropped.
    assert_eq!(parse_calls("Just text.", &tools), ("Just text.".into(), vec![]));
    let (c, calls) = parse_calls("Hm. <tool_call>\n<function=get_weather>\n<parameter=city>\nPar", &tools);
    assert_eq!((c.as_str(), calls.len()), ("Hm.", 0));
    // Not the call format: text.
    let (c, calls) = parse_calls("a <tool_call> b", &tools);
    assert_eq!((c.as_str(), calls.len()), ("a<tool_call> b", 0));
}

/// Fed one character at a time, the parser gives the same content and
/// calls, each call's `Start` before its argument pieces, and the
/// pieces concatenate to its arguments (OpenAI's streamed deltas).
#[test]
fn streaming_deltas_assemble() {
    let tools = [weather(), Tool::function("now", "", Value::Null)];
    let (whole_content, whole) = parse_calls(TWO, &tools);
    for split in [1usize, 2, 3, 7, 1000] {
        let mut p = CallParser::new(&tools);
        let mut ev = Vec::new();
        let chars: Vec<char> = TWO.chars().collect();
        for chunk in chars.chunks(split) {
            ev.extend(p.feed(&chunk.iter().collect::<String>()));
        }
        ev.extend(p.finish());
        let (mut content, mut names, mut args) = (String::new(), Vec::<String>::new(), Vec::<String>::new());
        for e in ev {
            match e {
                Event::Content(t) => {
                    assert!(names.is_empty(), "content after a call: {t:?}");
                    content += &t;
                }
                Event::Start { index, name, id } => {
                    assert_eq!(index, names.len());
                    assert_eq!(id, p.calls()[index].id);
                    names.push(name);
                    args.push(String::new());
                }
                Event::Args { index, json } => args[index] += &json,
            }
        }
        assert_eq!(content, whole_content, "split {split}");
        assert_eq!(names, whole.iter().map(|c| c.name.clone()).collect::<Vec<_>>());
        assert_eq!(args, whole.iter().map(|c| c.arguments.clone()).collect::<Vec<_>>());
        // Trailing whitespace before a call is never streamed.
        assert!(!content.ends_with('\n'));
    }
    // A partial tag is held back, then let go when it is not one.
    let mut p = CallParser::new(&tools);
    assert_eq!(p.feed("Hi <tool_"), vec![Event::Content("Hi".into())]);
    assert_eq!(p.feed("x"), vec![Event::Content(" <tool_x".into())]);
}

#[test]
fn python_literals_as_the_templates_print_them() {
    for (v, j, s) in [(json!(1.5), "1.5", "1.5"), (json!(2), "2", "2"), (json!(1e-5), "1e-05", "1e-05"),
                      (json!(1e16), "1e+16", "1e+16"), (json!(123456.0), "123456.0", "123456.0"),
                      (json!(0.0001), "0.0001", "0.0001"), (json!(-2.5e-7), "-2.5e-07", "-2.5e-07"),
                      (json!(null), "null", "None"), (json!(true), "true", "True"),
                      (json!(["a", "it's"]), "[\"a\", \"it's\"]", "['a', \"it's\"]"),
                      (json!({"k": [1, {"x": null}]}), "{\"k\": [1, {\"x\": null}]}", "{'k': [1, {'x': None}]}"),
                      (json!("é\n\"q\""), "\"é\\n\\\"q\\\"\"", "é\n\"q\"")] {
        assert_eq!(py_json(&v), j, "{v}");
        assert_eq!(py_str(&v), s, "{v}");
    }
}

#[test]
fn message_calls_from_a_request() {
    let v = json!([{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}}]);
    let c = parse_message_calls(&v, 0).unwrap();
    assert_eq!(c[0], ToolCall { id: "call_1".into(), name: "f".into(), arguments: "{\"a\": 1}".into() });
    assert_eq!(c[0].to_json()["function"]["arguments"], "{\"a\": 1}");
    for bad in [json!([{"function": {"name": "f", "arguments": "{oops"}}]),
                json!([{"function": {"name": "f", "arguments": "[1]"}}]), json!([{"function": {}}]), json!(3)] {
        assert!(parse_message_calls(&bad, 2).is_err(), "{bad}");
    }
}
