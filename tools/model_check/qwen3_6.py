#!/usr/bin/env python3
"""Qwen3.6-35B-A3B (feature `a3b`, the default build): checks on the real model.

Qwen3.5 / 3.6 MoE with gated linear attention; the think template (thinking
off unless a request asks). Tools in Qwen3.6's format (JSON tool list,
`<tool_call>` / `<function=…>` calls).

    python3 tools/model_check/qwen3_6.py [--model DIR] [--cap GiB] [--checks short,json,tools,multi,long]

See common.py for the checks and the host rules.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import main  # noqa: E402

FAMILY = {   'name': 'Qwen3.6-35B-A3B',
    'slug': 'qwen3_6',
    'feature': 'a3b',
    'model': '~/models/qwen3-6-35b-a3b',
    'cap': 4,
    'checks': ['short', 'json', 'tools', 'multi', 'long'],
    'long_sizes': [8000],
    'tools': 'supported',
    'short_expect': {'fact': 'Paris', 'code': 'def is_prime'}}

if __name__ == "__main__":
    main(FAMILY)
