"""The shared runner of the per-family model checks (`tools/model_check/<family>.py`).

A check builds `streammoe-serve` for the family's feature, starts it on a
real model under a memory cap and runs groups of requests against it:

- `short`: three short prompts (a fact, a function, a summary), greedy;
- `json`: structured output (`response_format` `json_schema` strict and
  `json_object`, greedy, temperature 0.7, streamed); every answer must
  parse and, where a schema is given, validate;
- `tools`: tool calling (auto, streamed, answering from a tool result,
  required, a named tool, none, two tools in parallel, a question that
  needs no tool), or, for a family that does not support tools yet, a
  check that the server refuses them with a 400;
- `long`: a document with a passphrase hidden in it, sized with the
  server's `/tokenize`, then the same document with a new question
  (the prefix reuse);
- `multi`: a three-turn conversation (only the new turn is prefilled).

Each answer is saved as JSON in the run's folder with a `summary.json`.
`--compare DIR` reports, for every greedy answer, whether it is word for
word the one in an earlier run's folder (after an engine change, the
answers should not move).

Host rules (a shared Mac): one build and one model run at a time, through
`tmp/locks/build.lock` and `tmp/locks/model.lock` (created exclusively,
waited for at most 15 minutes); the run starts only when free + inactive
memory is at least the cap + 1.3 GiB; a guard stops the server if its
memory passes the cap + 1 GiB or swap grows by more than 0.25 GiB.

Python 3.9+, standard library only; `jsonschema`, when installed,
validates the JSON answers and the tool arguments against their schemas
(otherwise they are only parsed).
"""

import argparse
import datetime
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    import jsonschema
except ImportError:  # parse-only checks
    jsonschema = None

REPO = Path(__file__).resolve().parents[2]
LOCKS = REPO / "tmp" / "locks"
GIB = 1 << 30

ALL_CHECKS = ["short", "json", "tools", "long", "multi", "cancel", "parallel"]


# --- host ---------------------------------------------------------------


def free_gib():
    """Free + inactive memory (what a new process can take without swapping)."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", out).group(1))
    pages = sum(int(m) for m in re.findall(r"Pages (?:free|inactive):\s+(\d+)", out))
    return pages * page / GIB


def swap_used():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", out)
    return float(m.group(1)) / 1024 if m else 0.0


class Lock:
    """`tmp/locks/<name>.lock`, created exclusively; waits at most `wait_s`."""

    def __init__(self, name, what, wait_s=900):
        self.path = LOCKS / f"{name}.lock"
        self.what, self.wait_s = what, wait_s

    def __enter__(self):
        LOCKS.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{self.what} (pid {os.getpid()})\n".encode())
                os.close(fd)
                return self
            except FileExistsError:
                if time.time() - t0 > self.wait_s:
                    sys.exit(f"[check] gave up: {self.path.name} held by {self.path.read_text().strip()} for 15 min")
                print(f"[check] {self.path.name} busy: {self.path.read_text().strip()}", flush=True)
                time.sleep(10)

    def __exit__(self, *_):
        self.path.unlink(missing_ok=True)


def tree_rss_gib(root):
    """RSS of `root` and its descendants."""
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True).stdout
    kids, rss = {}, {}
    for line in out.splitlines():
        f = line.split()
        if len(f) == 3:
            pid, ppid, r = map(int, f)
            kids.setdefault(ppid, []).append(pid)
            rss[pid] = r
    total, todo = 0, [root]
    while todo:
        p = todo.pop()
        total += rss.get(p, 0)
        todo += kids.get(p, [])
    return total * 1024 / GIB


# --- the server ---------------------------------------------------------


class Server:
    """`streammoe-serve` in its own process group, watched by a guard thread."""

    def __init__(self, binary, model, cap, ctx, port, extra, log_path):
        self.port, self.limit = port, cap + 1.0
        self.log = open(log_path, "w")
        cmd = [str(binary), "--model", str(model), "--cap-gib", str(cap), "--port", str(port),
               "-c", str(ctx), "--no-banner", *extra]
        print(f"[check] {' '.join(cmd)}", flush=True)
        self.swap0 = swap_used()
        self.peak = 0.0
        self.killed = None
        self.p = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        threading.Thread(target=self._guard, daemon=True).start()

    def _guard(self):
        while self.p.poll() is None:
            g = tree_rss_gib(self.p.pid)
            self.peak = max(self.peak, g)
            grew = swap_used() - self.swap0
            if g > self.limit or grew > 0.25:
                self.killed = f"rss {g:.2f} GiB (limit {self.limit:.1f})" if g > self.limit else f"swap +{grew:.2f} GiB"
                print(f"[guard] stopping the server: {self.killed}", flush=True)
                self.stop()
                return
            time.sleep(1.0)

    def wait_ready(self, timeout=600):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.p.poll() is not None:
                return False
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2)
                return True
            except (urllib.error.URLError, OSError):
                time.sleep(1)
        return False

    def stop(self):
        if self.p.poll() is None:
            try:
                os.killpg(self.p.pid, signal.SIGTERM)
                self.p.wait(timeout=30)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self.log.flush()


class FootprintLog:
    """The server's `phys_footprint` (/metrics `memory_bytes`) every
    `ms` ms into DIR/footprint.csv: time, MiB, the peak so far
    (`memory_peak_bytes`, which catches spikes shorter than `ms`), the
    check group running, rows done. Finds when in a suite the memory
    grows: a spike shows as a step in the peak, not in the footprint."""

    def __init__(self, port, path, ms):
        self.url, self.ms, self.group, self.rows = f"http://127.0.0.1:{port}/metrics", ms, "", None
        self.f = open(path, "w")
        self.f.write("t,footprint_mib,peak_mib,group,rows_done\n")
        self.stopped = False
        threading.Thread(target=self._poll, daemon=True).start()

    def _poll(self):
        while not self.stopped:
            try:
                text = urllib.request.urlopen(self.url, timeout=2).read().decode()
                m = re.search(r"^\S*memory_bytes\s+(\S+)", text, re.M)
                pk = re.search(r"^\S*memory_peak_bytes\s+(\S+)", text, re.M)
                if m:
                    done = len(self.rows) if self.rows is not None else 0
                    peak = f"{float(pk.group(1)) / 2**20:.1f}" if pk else ""
                    self.f.write(f"{time.time():.3f},{float(m.group(1)) / 2**20:.1f},{peak},{self.group},{done}\n")
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(self.ms / 1000)

    def stop(self):
        self.stopped = True
        time.sleep(self.ms / 1000 * 2)
        self.f.close()


def port_free(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


# --- requests -----------------------------------------------------------


class Client:
    def __init__(self, port, out, serve_args=()):
        self.base = f"http://127.0.0.1:{port}"
        self.out = Path(out)
        self.serve_args = list(serve_args)
        self.rows = []

    def footprint_peak_gib(self):
        """The server's peak `phys_footprint` (what the cap holds), from /metrics."""
        try:
            text = urllib.request.urlopen(self.base + "/metrics", timeout=10).read().decode()
        except (urllib.error.URLError, OSError):
            return None
        m = re.search(r"^\S*memory_peak_bytes\s+(\S+)", text, re.M)
        return float(m.group(1)) / GIB if m else None

    def post(self, path, body, stream=False, timeout=3600):
        req = urllib.request.Request(self.base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            r = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")
        if not stream:
            return r.status, json.load(r)
        content, calls, last = "", {}, {}
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            last = {**last, **{k: v for k, v in ev.items() if k != "choices"}}
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                content += d.get("content") or ""
                for tc in d.get("tool_calls") or []:
                    c = calls.setdefault(tc["index"], {"type": "function", "function": {"name": "", "arguments": ""}})
                    if tc.get("id"):
                        c["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    c["function"]["name"] += fn.get("name") or ""
                    c["function"]["arguments"] += fn.get("arguments") or ""
                if ch.get("finish_reason"):
                    last["finish_reason"] = ch["finish_reason"]
        msg = {"role": "assistant", "content": content, "tool_calls": [calls[i] for i in sorted(calls)] or None}
        return 200, {**last, "choices": [{"message": msg, "finish_reason": last.get("finish_reason")}]}

    def chat(self, name, messages, max_tokens, greedy=True, **extra):
        body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0 if greedy else 0.7, **extra}
        if not greedy:
            body.setdefault("seed", 7)
        t0 = time.time()
        status, r = self.post("/v1/chat/completions", body, stream=bool(extra.get("stream")))
        secs = time.time() - t0
        (self.out / f"{name}.json").write_text(json.dumps(r, indent=1))
        return status, r, secs

    def tokens(self, text):
        return len(self.post("/tokenize", {"content": text})[1]["tokens"])

    def record(self, group, name, ok, detail, r=None, secs=None, greedy=True, quiet=False):
        tm = (r or {}).get("timings") or {}
        row = {"group": group, "name": name, "ok": ok, "detail": detail, "greedy": greedy, "secs": secs,
               "prompt_tok_s": tm.get("prompt_per_second"), "answer_tok_s": tm.get("predicted_per_second"),
               "answer_tokens": tm.get("predicted_n")}
        self.rows.append(row)
        speed = f" {row['answer_tok_s']:.2f} tok/s" if row["answer_tok_s"] else ""
        if quiet:
            return
        print(f"{'OK  ' if ok else 'FAIL'} {group}/{name}:{speed} {detail}", flush=True)


def text_of(r):
    return ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""


def validate(value, schema):
    """None when `value` fits `schema` (or only parsing is possible), else the error."""
    if jsonschema is None or schema is None:
        return None
    try:
        jsonschema.validate(value, schema)
        return None
    except jsonschema.ValidationError as e:
        return e.message[:160]


def short_one_line(s, n=90):
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1] + "…"


# --- check groups -------------------------------------------------------

SUMMARY_TEXT = (Path(__file__).parent / "summary_text.txt")

SHORT = [
    ("fact", 40, "What is the capital of France? Answer in one sentence."),
    ("code", 250, "Write a Python function is_prime(n) that returns True if n is a prime number. Code only, with a short docstring."),
    ("summary", 120, None),  # SUMMARY_TEXT
]


def check_cancel(c, fam):
    """A streamed request dropped after a few tokens, then a normal one:
    the server must free the slot and answer the next request as before."""
    q = [{"role": "user", "content": SHORT[0][2]}]
    status, before, _ = c.chat("cancel-before", q, SHORT[0][1])
    body = {"messages": [{"role": "user", "content": "Write a long story about a lighthouse keeper."}],
            "max_tokens": 400, "temperature": 0, "stream": True}
    req = urllib.request.Request(c.base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    got = 0
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            if line.startswith(b"data: ") and b'"content"' in line:
                got += 1
                if got >= 12:
                    break  # closing the connection cancels the request
    time.sleep(2)
    status2, after, secs = c.chat("cancel-after", q, SHORT[0][1])
    same = text_of(before) == text_of(after)
    ok = status == 200 and status2 == 200 and got >= 12 and same
    c.record("cancel", "drop-then-ask", ok,
             f"dropped after {got} chunks; next answer {'unchanged' if same else 'CHANGED'}: {short_one_line(text_of(after))}",
             after, secs)


def check_parallel(c, fam):
    """Two requests at once (needs `--serve-args '-np 2'`): both answer, and
    greedy answers match the same prompts asked one at a time."""
    prompts = [("p1", "Name three primary colors, one per line."),
               ("p2", "Write one sentence about the moon.")]
    solo = {n: text_of(c.chat(f"parallel-solo-{n}", [{"role": "user", "content": t}], 60)[1]) for n, t in prompts}
    out = {}

    def ask(n, t):
        st, r, secs = c.chat(f"parallel-{n}", [{"role": "user", "content": t}], 60)
        out[n] = (st, text_of(r), secs)

    th = [threading.Thread(target=ask, args=nt) for nt in prompts]
    for t in th:
        t.start()
    for t in th:
        t.join()
    ok = all(out[n][0] == 200 and out[n][1].strip() for n, _ in prompts)
    same = all(out[n][1] == solo[n] for n, _ in prompts)
    c.record("parallel", "two-at-once", ok and same,
             f"both answered: {ok}; same as one at a time: {same}", None, max(v[2] for v in out.values()))


def open_memory(log_text):
    """From a capped server's log: unplanned GiB at open (footprint
    before the hot tier less what the plan itemizes) and the footprint
    when open returned."""
    un = re.search(r"unplanned ([+-][\d.]+) GiB", log_text)
    fp = re.search(r"\[budget\] open footprint ([\d.]+) GiB of cap [\d.]+ GiB(?: \((\d+) MiB\))?", log_text)
    at_open = (int(fp.group(2)) / 1024 if fp.group(2) else float(fp.group(1))) if fp else None
    return (float(un.group(1)) if un else None), at_open


def check_short(c, fam):
    for name, mt, prompt in SHORT:
        prompt = prompt or SUMMARY_TEXT.read_text().rstrip("\n")
        status, r, secs = c.chat(f"short-{name}", [{"role": "user", "content": prompt}], mt)
        text = text_of(r)
        ok = status == 200 and bool(text.strip())
        expect = fam.get("short_expect", {}).get(name)
        if ok and expect and not re.search(expect, text, re.I):
            ok = False
        c.record("short", name, ok, short_one_line(text) if status == 200 else f"HTTP {status}: {r}", r, secs)


PARA = ("Maria Chen, 34, joined Northwind Analytics in Seattle as a senior data engineer in March 2021. "
        "She leads a team of five, works mostly in Python, SQL and Rust, and is the on-call lead for the "
        "billing pipeline. Before that she spent six years at a logistics startup in Portland. Her manager "
        "describes her as calm under pressure; she prefers remote work two days a week.")
PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "employer": {"type": "object", "properties": {
            "company": {"type": "string"}, "city": {"type": "string"}, "since_year": {"type": "integer"}},
            "required": ["company", "city", "since_year"], "additionalProperties": False},
        "seniority": {"enum": ["junior", "mid", "senior", "principal"]},
        "languages": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        "team_size": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "remote_days": {"type": "integer"},
    },
    "required": ["name", "age", "employer", "seniority", "languages", "team_size", "remote_days"],
    "additionalProperties": False,
}
# A schema no model would follow on its own: the grammar has to force it.
ODD = {
    "type": "object",
    "properties": {
        "zz_score": {"type": "number"},
        "verdict": {"enum": ["QX-1", "QX-2", "QX-3"]},
        "codes": {"type": "array", "items": {"type": "string", "maxLength": 4}, "minItems": 3, "maxItems": 3},
        "ok": {"type": "boolean"},
    },
    "required": ["zz_score", "verdict", "codes", "ok"],
    "additionalProperties": False,
}


def check_json(c, fam):
    js = lambda name, s: {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": s}}
    ex = f"Extract the person's details from this paragraph as JSON.\n\n{PARA}"
    cases = []
    for greedy in (True, False):
        tag = "greedy" if greedy else "t07"
        cases += [
            (f"extract-{tag}", ex, js("person", PERSON), PERSON, greedy, False),
            (f"object-{tag}", "Describe three fruits and their colors as a JSON object.", {"type": "json_object"}, None, greedy, False),
            (f"odd-{tag}", "What is the capital of France?", js("odd", ODD), ODD, greedy, False),
        ]
    cases.append(("extract-stream", ex, js("person", PERSON), PERSON, True, True))
    for name, prompt, rf, schema, greedy, stream in cases:
        extra = {"response_format": rf, **({"stream": True} if stream else {})}
        status, r, secs = c.chat(f"json-{name}", [{"role": "user", "content": prompt}], 300, greedy, **extra)
        if status != 200:
            c.record("json", name, False, f"HTTP {status}: {r}", r, secs, greedy)
            continue
        text = text_of(r)
        try:
            v = json.loads(text)
            err = validate(v, schema) if schema else (None if isinstance(v, dict) else "not an object")
        except json.JSONDecodeError as e:
            err = f"does not parse: {e}"
        how = "valid" if jsonschema or not schema else "parses"
        c.record("json", name, err is None, how if err is None else err, r, secs, greedy)
    # A keyword the grammar does not support, under strict: a 400 naming it.
    bad = js("bad", {"type": "string", "pattern": "^[a-z]+$"})
    status, r, _ = c.chat("json-unsupported", [{"role": "user", "content": "Hi"}], 20, response_format=bad)
    c.record("json", "unsupported-keyword", status == 400, f"HTTP {status}", greedy=False)


def tool(name, desc):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": False}}}


WEATHER = tool("get_weather", "Current weather for a city")
TIME = tool("get_time", "Current local time in a city")
TOOL_SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in (WEATHER, TIME)}


def calls_of(r):
    return ((r.get("choices") or [{}])[0].get("message") or {}).get("tool_calls") or []


def check_tools(c, fam):
    msgs = [{"role": "user", "content": "What's the weather in Paris right now?"}]
    if fam.get("tools") == "refused":
        status, r, _ = c.chat("tools-refused", msgs, 50, tools=[WEATHER])
        c.record("tools", "refused", status == 400, f"HTTP {status}: {short_one_line(json.dumps(r))}", greedy=False)
        return
    weather_r = None

    def case(name, messages, want, max_tokens=200, quiet=False, **extra):
        nonlocal weather_r
        status, r, secs = c.chat(f"tools-{name}", messages, max_tokens, **extra)
        if status != 200:
            c.record("tools", name, False, f"HTTP {status}: {r}", r, secs)
            return r
        calls = calls_of(r)
        errs = []
        for tc in calls:
            fn = tc["function"]
            try:
                e = validate(json.loads(fn["arguments"]), TOOL_SCHEMAS.get(fn["name"]))
            except json.JSONDecodeError as ex:
                e = f"arguments do not parse: {ex}"
            if fn["name"] not in TOOL_SCHEMAS:
                e = f"unknown tool {fn['name']}"
            if e:
                errs.append(f"{fn['name']}: {e}")
        n_ok = (len(calls) == 0) if want == 0 else (len(calls) >= want)
        desc = "; ".join(f"{t['function']['name']} {t['function']['arguments']}" for t in calls) or repr(short_one_line(text_of(r), 70))
        ok = n_ok and not errs
        # One call where two were asked is judged after the next turn.
        c.record("tools", name, ok, desc + (f" ({'; '.join(errs)})" if errs else ""), r, secs,
                 quiet=quiet and not ok and len(calls) == 1 and not errs)
        return r

    weather_r = case("auto", msgs, 1, tools=[WEATHER])
    case("auto-stream", msgs, 1, tools=[WEATHER], stream=True)
    calls = calls_of(weather_r or {})
    if calls:
        tc = calls[0]
        follow = msgs + [{"role": "assistant", "content": None, "tool_calls": [tc]},
                         {"role": "tool", "tool_call_id": tc.get("id", "call_0"),
                          "content": json.dumps({"temp_c": 18, "conditions": "light rain"})}]
        r = case("result", follow, 0, 80, tools=[WEATHER])
        if r and not re.search(r"18|rain", text_of(r), re.I):
            c.rows[-1]["ok"] = False
            c.rows[-1]["detail"] += " (does not use the tool result)"
            print("FAIL tools/result: the answer does not use the tool result", flush=True)
    case("required", [{"role": "user", "content": "Planning a picnic in Rome this afternoon."}], 1,
         tools=[WEATHER, TIME], tool_choice="required")
    case("named", [{"role": "user", "content": "Hello!"}], 1, 100, tools=[WEATHER, TIME],
         tool_choice={"type": "function", "function": {"name": "get_weather"}})
    case("none", msgs, 0, 60, tools=[WEATHER], tool_choice="none")
    both = [{"role": "user", "content": "What's the weather in Paris and the local time in Tokyo?"}]
    r = case("parallel", both, 2, 300, quiet=True, tools=[WEATHER, TIME], parallel_tool_calls=True)
    first = calls_of(r or {})
    if len(first) == 1:
        # One call per turn is allowed too (parallel_tool_calls permits
        # several, it does not require them): send its result, and the
        # other tool must come next.
        tc = first[0]
        follow = both + [{"role": "assistant", "content": None, "tool_calls": [tc]},
                         {"role": "tool", "tool_call_id": tc.get("id", "call_0"),
                          "content": json.dumps({"temp_c": 18} if tc["function"]["name"] == "get_weather" else {"time": "21:40"})}]
        r2 = case("parallel-next", follow, 1, 200, tools=[WEATHER, TIME], parallel_tool_calls=True)
        names = {tc["function"]["name"]} | {t["function"]["name"] for t in calls_of(r2 or {})}
        ok = c.rows[-1]["ok"] and names == {"get_weather", "get_time"}
        c.rows[-2]["ok"] = ok
        c.rows[-2]["detail"] += " (one call per turn; the other came next)" if ok else " (the other tool never came)"
        print(f"{'OK  ' if ok else 'FAIL'} tools/parallel: {c.rows[-2]['detail']}", flush=True)
    r = case("no-tool-needed", [{"role": "user", "content": "What is 2 + 2? Answer with the number only."}], 0, 40, tools=[WEATHER])
    if r and c.rows[-1]["ok"] and not re.search(r"\b4\b|four", text_of(r), re.I):
        c.rows[-1]["ok"] = False
        c.rows[-1]["detail"] += " (wrong answer: 2 + 2)"
        print("FAIL tools/no-tool-needed: wrong answer to 2 + 2", flush=True)


NEEDLE = "Important: the passphrase for the archive room is violet-harbor-42."
QUESTION = "\n\nQuestion: What is the passphrase for the archive room? Answer with the passphrase only."
FOLLOW_UP = "\n\nWrite a short story of about 100 words about the harbor."


def needle_prompt(c, target, depth, seed=0):
    """Filler sentences + the passphrase at `depth`, about `target` tokens (sized with /tokenize)."""
    import random
    rng = random.Random(target + seed)
    subj = ["The harbor council", "A visiting botanist", "The night ferry", "Our village baker", "The old lighthouse keeper",
            "A group of students", "The museum curator", "The railway office", "A travelling musician", "The weather station"]
    verb = ["reported", "noted", "argued", "remembered", "complained", "explained", "suggested", "wrote"]
    obj = ["that the tides were higher than usual this spring", "that the market moved to the north square",
           "that the bridge repairs would take another month", "that the orchard produced fewer apples",
           "that the library extended its evening hours", "that fog delayed the morning boats twice",
           "that the school choir won a regional prize", "that the river path flooded after the storm",
           "that the new bakery opens before dawn", "that the town clock ran four minutes slow"]
    sents = [f"{rng.choice(subj)} {rng.choice(verb)} {rng.choice(obj)}." for _ in range(max(1, target // 11))]
    per = c.tokens(" ".join(sents[:200])) / min(200, len(sents))
    n = int((target - c.tokens(NEEDLE + QUESTION) - 60) / per)
    sents = (sents * (n // len(sents) + 1))[:n]
    sents.insert(int(len(sents) * depth), NEEDLE)
    return " ".join(sents)


def check_long(c, fam, sizes):
    for target in sizes:
        doc = needle_prompt(c, target, 0.5)
        status, r, secs = c.chat(f"long-{target}-needle", [{"role": "user", "content": doc + QUESTION}], 20)
        text = text_of(r)
        ok = status == 200 and "violet-harbor-42" in text
        tm = r.get("timings") or {}
        n = (r.get("usage") or {}).get("prompt_tokens")
        c.record("long", f"{target}-needle", ok,
                 f"{n} tokens read at {tm.get('prompt_per_second', 0):.0f} tok/s ({secs:.0f} s): {short_one_line(text, 40)}",
                 r, secs)
        status, r, secs = c.chat(f"long-{target}-again", [{"role": "user", "content": doc + FOLLOW_UP}], 120)
        tm = r.get("timings") or {}
        reused = tm.get("cache_n") or 0
        # The prefix checkpoint (on by default only where the family says
        # so) is what lets a changed question reuse the document.
        want_reuse = fam.get("prefix_reuse", False) or "--prefix-checkpoint" in c.serve_args
        ok = status == 200 and bool(text_of(r).strip()) and (reused > 0 or not want_reuse)
        note = "" if want_reuse else " (no prefix checkpoint by default for this family: --serve-args --prefix-checkpoint)"
        c.record("long", f"{target}-again", ok,
                 f"same document, new question: {reused} tokens reused, {tm.get('prompt_n', '?')} read, {secs:.1f} s total{note}",
                 r, secs)


def check_multi(c, fam):
    msgs = []
    for i, q in enumerate(["What is the capital of France? Answer in one sentence.",
                           "And roughly how many people live there? One sentence.",
                           "Name two famous museums in that city. Be brief."]):
        msgs.append({"role": "user", "content": q})
        status, r, secs = c.chat(f"multi-{i + 1}", msgs, 60)
        text = text_of(r)
        tm = r.get("timings") or {}
        cached = tm.get("cache_n")
        ok = status == 200 and bool(text.strip()) and (i == 0 or not cached or cached > 0)
        c.record("multi", f"turn{i + 1}", ok,
                 f"{tm.get('prompt_n', '?')} new tokens{f', {cached} reused' if cached is not None else ''}: {short_one_line(text, 60)}",
                 r, secs)
        msgs.append({"role": "assistant", "content": text})


# --- compare ------------------------------------------------------------


def compare(out, prev):
    """Greedy answers of this run against `prev`'s files of the same name."""
    same, diff = [], []
    for f in sorted(Path(out).glob("*.json")):
        if f.name == "summary.json" or "-t07" in f.name:
            continue
        p = Path(prev) / f.name
        if not p.exists():
            continue
        a, b = json.loads(f.read_text()), json.loads(p.read_text())
        ka = (text_of(a), json.dumps([t["function"] for t in calls_of(a)]))
        kb = (text_of(b), json.dumps([t["function"] for t in calls_of(b)]))
        (same if ka == kb else diff).append(f.stem)
    print(f"[compare] {len(same)} answers word for word as in {prev}; {len(diff)} differ{': ' + ', '.join(diff) if diff else ''}")
    return {"same": same, "different": diff}


# --- main ---------------------------------------------------------------


def build_canary():
    """tools/chat's gpu_canary (no model): a fixed GPU / CPU check."""
    cmd = ["cargo", "build", "--release", "--manifest-path", str(REPO / "tools/chat/Cargo.toml"), "--bin", "gpu_canary"]
    with Lock("build", "gpu_canary"):
        env = {**os.environ, "CARGO_BUILD_JOBS": os.environ.get("CARGO_BUILD_JOBS", "4")}
        r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"gpu_canary build failed:\n{r.stderr[-3000:]}")
    return REPO / "tools/chat/target/release/gpu_canary"


def host_state(canary):
    """The canary's line (`canary` from `build_canary`, or None for
    none), `pmset -g therm`, power source and Low Power Mode, free memory
    and swap, and the GPU's active frequency when `sudo powermetrics`
    runs without a password."""
    st = {"t": time.strftime("%H:%M:%S"), "load_avg": [round(x, 2) for x in os.getloadavg()]}
    batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.splitlines()
    st["power"] = batt[0].strip() if batt else None
    st["low_power_mode"] = "lowpowermode 1" in subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout.replace("  ", " ")
    st["free_inactive_gib"] = round(free_gib(), 2)
    st["swap_used_gib"] = round(swap_used(), 2)
    if canary is None:
        st["canary"] = None
    else:
        try:
            r = subprocess.run([str(canary)], capture_output=True, text=True, timeout=60)
            st["canary"] = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception as e:  # noqa: BLE001 - recorded, the run goes on
            st["canary"] = None
            st["canary_error"] = f"{type(e).__name__}: {e}"
    r = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True)
    st["therm"] = " ".join(l.strip() for l in r.stdout.splitlines() if l.strip() and "No " not in l) or "none"
    r = subprocess.run(["sudo", "-n", "powermetrics", "--samplers", "gpu_power", "-n", "1", "-i", "500"],
                       capture_output=True, text=True)
    m = re.search(r"GPU HW active frequency: (\d+) MHz", r.stdout)
    st["gpu_mhz"] = int(m.group(1)) if m else None
    return st


def host_line(st):
    """One line of a `host_state` record."""
    c = st.get("canary") or {}
    can = " ".join(f"{k} {v:.3g}" for k, v in c.items() if isinstance(v, (int, float))) or st.get("canary_error", "none")
    return (f"canary {can}; therm {st['therm']}; {st['power']}; low power {st['low_power_mode']}; "
            f"load {st['load_avg']}; free + inactive {st['free_inactive_gib']} GiB, swap {st['swap_used_gib']} GiB"
            + (f"; GPU {st['gpu_mhz']} MHz" if st.get("gpu_mhz") else ""))


def build(feature):
    cmd = ["cargo", "build", "--release", "--manifest-path", str(REPO / "tools/serve/Cargo.toml"),
           "--no-default-features", "--features", feature]
    with Lock("build", f"model_check build {feature}"):
        print(f"[check] building streammoe-serve --features {feature}", flush=True)
        env = {**os.environ, "CARGO_BUILD_JOBS": os.environ.get("CARGO_BUILD_JOBS", "4")}
        r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"[check] build failed:\n{r.stderr[-3000:]}")
    return REPO / "tools/serve/target/release/streammoe-serve"


def main(fam):
    """Run the checks of family `fam` (a dict, see the family files)."""
    ap = argparse.ArgumentParser(description=f"Checks of {fam['name']} on a real model.")
    ap.add_argument("--model", help=f"model folder [{fam['model']}]")
    variants = fam.get("variants")
    if variants:
        ap.add_argument("--variant", choices=sorted(variants), default=fam["default_variant"],
                        help="which build of the family [%(default)s]")
    ap.add_argument("--cap", type=float, default=fam["cap"], help="memory cap, GiB [%(default)s]")
    ap.add_argument("--checks", default=",".join(c for c in fam["checks"] if c != "long"),
                    help=f"comma-separated, of {','.join(ALL_CHECKS)} [%(default)s]")
    ap.add_argument("--long", default=",".join(map(str, fam.get("long_sizes", [8000]))),
                    help="document sizes for the long check, tokens [%(default)s]")
    ap.add_argument("--bin", help="a built streammoe-serve (skips the build; must have the family's feature)")
    ap.add_argument("--serve-args", default="", help="extra streammoe-serve arguments, e.g. '--kv f16'")
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--out", help="results folder [tmp/model_check/<family>-<time>]")
    ap.add_argument("--compare", help="an earlier run's folder: report which greedy answers changed")
    ap.add_argument("--footprint-log-ms", type=float, default=0,
                    help="log the server's footprint every this many ms to footprint.csv [off]")
    ap.add_argument("--no-canary", action="store_true",
                    help="skip the gpu_canary in the host state recorded before and after the run")
    ap.add_argument("--growth-limit-mib", type=float, default=256,
                    help="fail if the footprint grows more than this from open to peak: the default 320 MiB "
                         "growth reserve less a 64 MiB margin [%(default)s]")
    a = ap.parse_args()

    if variants:
        fam = {**fam, **variants[a.variant]}
    checks = [x for x in a.checks.split(",") if x]
    unknown = set(checks) - set(ALL_CHECKS)
    if unknown:
        sys.exit(f"unknown checks {sorted(unknown)}")
    sizes = [int(s) for s in a.long.split(",") if s] if "long" in checks else []
    model = Path(os.path.expanduser(a.model or fam["model"]))
    if not (model / "artifacts").is_dir():
        sys.exit(f"[check] {model} has no artifacts/: get and convert the model first (README: Get a model)")
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(a.out or REPO / "tmp" / "model_check" / f"{fam['slug']}-{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    ctx = max(fam.get("ctx", 4096), max(sizes, default=0) + 1500)

    binary = Path(a.bin) if a.bin else build(fam["feature"])
    canary = None if a.no_canary else build_canary()
    extra = fam.get("serve_args", []) + a.serve_args.split()
    with Lock("model", f"model_check {fam['slug']} cap {a.cap}"):
        need = a.cap + 1.3
        t0 = time.time()
        while free_gib() < need:
            if time.time() - t0 > 900:
                sys.exit(f"[check] gave up after 15 min: free + inactive {free_gib():.2f} GiB < {need:.1f} for cap {a.cap}")
            print(f"[check] waiting for memory: {free_gib():.2f} < {need:.1f} GiB", flush=True)
            time.sleep(10)
        if not port_free(a.port):
            sys.exit(f"[check] port {a.port} in use")
        host_before = host_state(canary)
        print(f"[check] host before: {host_line(host_before)}", flush=True)
        print(f"[check] {fam['name']}, {model}, cap {a.cap} GiB, ctx {ctx}, checks {checks}, "
              f"free + inactive {free_gib():.2f} GiB, results {out}", flush=True)
        srv = Server(binary, model, a.cap, ctx, a.port, extra, out / "serve.log")
        footprint, flog = None, None
        try:
            if not srv.wait_ready():
                print((out / "serve.log").read_text()[-2000:])
                sys.exit("[check] the server did not come up")
            if a.footprint_log_ms:
                flog = FootprintLog(a.port, out / "footprint.csv", a.footprint_log_ms)
            c = Client(a.port, out, extra)
            if flog:
                flog.rows = c.rows
            for g in checks:
                if flog:
                    flog.group = g
                if g == "long":
                    check_long(c, fam, sizes)
                else:
                    globals()[f"check_{g}"](c, fam)
                if srv.killed:
                    break
            footprint = c.footprint_peak_gib()
        finally:
            if flog:
                flog.stop()
            srv.stop()
        host_after = host_state(canary)
        print(f"[check] host after: {host_line(host_after)}", flush=True)
    passed = sum(r["ok"] for r in c.rows)
    failed = [f"{r['group']}/{r['name']}" for r in c.rows if not r["ok"]]
    over = footprint is not None and footprint > a.cap
    if over:
        failed.append("memory/peak-footprint")
    unplanned, at_open = open_memory((out / "serve.log").read_text(errors="replace"))
    growth = (footprint - at_open) * 1024 if footprint and at_open else None
    if growth is not None and growth > a.growth_limit_mib:
        failed.append("memory/growth")
    summary = {"family": fam["name"], "feature": fam["feature"], "model": str(model), "cap_gib": a.cap, "ctx": ctx,
               "checks": checks, "rows": c.rows, "failed": failed,
               "host_before": host_before, "host_after": host_after,
               "peak_footprint_gib": round(footprint, 3) if footprint else None, "peak_rss_gib": round(srv.peak, 2),
               "guard": srv.killed, "jsonschema": jsonschema is not None,
               "unplanned_at_open_gib": unplanned, "footprint_at_open_gib": at_open,
               "growth_open_to_peak_mib": round(growth) if growth is not None else None}
    if a.compare:
        summary["compare"] = compare(out, a.compare)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    fp = f"{footprint:.2f} GiB" if footprint else "unknown"
    if growth is not None:
        print(f"[check] memory: unplanned at open {unplanned:+.2f} GiB, footprint at open {at_open:.2f} GiB, "
              f"peak {footprint:.2f} GiB, growth {growth:.0f} MiB (limit {a.growth_limit_mib:.0f})", flush=True)
    print(f"[check] {passed} of {len(c.rows)} passed, peak footprint {fp} of cap {a.cap}"
          f"{' (OVER THE CAP)' if over else ''} (process RSS with mapped files {srv.peak:.2f} GiB)"
          f"{f', guard: {srv.killed}' if srv.killed else ''}; {out}", flush=True)
    if failed:
        print(f"[check] failed: {', '.join(failed)}")
    sys.exit(1 if failed or srv.killed else 0)
