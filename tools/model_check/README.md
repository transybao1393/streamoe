# Model checks

One script per model family that checks `streammoe-serve` on the real
model: it builds the server with the family's feature, starts it under
a memory cap and runs requests against it.

| File | Family | Feature | Default model folder | Cap | Tools |
| --- | --- | --- | --- | --- | --- |
| `qwen3_6.py` | Qwen3.6-35B-A3B | `a3b` | `~/models/qwen3-6-35b-a3b` | 4 | yes |
| `qwen3_next.py` | Qwen3-Next-80B-A3B, Qwen3-Coder-Next (`--variant qcn`) | `qnext`, `qcn` | `~/models/qwen3-next-80b-a3b`, `~/models/qwen3-coder-next` | 6 | refused (400) |
| `qwen3_8_flash.py` | Qwen3.8-Flash-Next | `q38` | `~/models/qwen3-8-flash-next` | 7 | yes |
| `qwen4.py` | Qwen4-35B-A3B (experimental) | `q4` | `~/models/qwen4-35b-a3b` | 6 | yes |
| `qwen3_5.py` | Qwen3.5-397B-A17B | `a17b` | `~/models/qwen3-5-397b-a17b` | 9 | yes |
| `nemotron_h.py` | NVIDIA-Nemotron-3-Nano-30B-A3B (experimental) | `nh` | `~/models/nemotron-h-30b-a3b` | 4 | yes |

```bash
python3 tools/model_check/nemotron_h.py                       # short, json, tools, multi
python3 tools/model_check/nemotron_h.py --checks long --long 8000,32000
python3 tools/model_check/qwen3_6.py --compare tmp/model_check/qwen3_6-20261227-120000
```

The checks (`--checks`, comma-separated):

| Check | What it sends | Passes when |
| --- | --- | --- |
| `short` | a fact, a function, a summary of a 1,058-token text; greedy | each answers (the fact names Paris) |
| `json` | `response_format` `json_schema` strict (a nested extraction, a schema no model follows on its own) and `json_object`, greedy, temperature 0.7 and streamed; a strict schema with an unsupported keyword | every answer parses and validates; the unsupported keyword is a 400 |
| `tools` | auto (streamed and not), answering from a tool result, `required`, a named tool, `none`, two tools in parallel (in one turn, or one per turn), a question that needs no tool (2 + 2) | each call's arguments validate against the tool's schema, the right number of calls, the tool result and the right sum in the answers; for Qwen3-Next, tools are a 400 |
| `long` | a document with a passphrase 50% deep (sizes with `--long`, tokens), then the same document with a new question | the passphrase is found; for Nemotron-H (prefix checkpoint on by default) the second request reuses the document; other families reuse it only with `--serve-args --prefix-checkpoint` |
| `multi` | a three-turn conversation | each turn answers and reuses the earlier turns |

Each run writes every answer as JSON, the server log and a
`summary.json` (pass / fail, speeds, the server's peak memory footprint from `/metrics`, which must stay under the cap, and the host state before and after the run: `tools/chat`'s `gpu_canary`, `pmset -g therm`, power, Low Power Mode, load, free memory and swap; `--no-canary` skips the canary) to
`tmp/model_check/<family>-<time>/` (or `--out`). `--compare DIR` reports
which greedy answers differ from an earlier run's; after an engine
change that should not alter the output, none should.

The runner keeps the shared host's rules: one build and one model run at
a time (`tmp/locks/build.lock`, `tmp/locks/model.lock`, waited for at
most 15 minutes), a start only when free + inactive memory is at least
the cap + 1.3 GiB, and a guard that stops the server past the cap +
1 GiB or when swap grows by 0.25 GiB. Python 3.9+ and the standard
library; with `jsonschema` installed the JSON answers and tool arguments
are validated against their schemas, otherwise only parsed.
