#!/usr/bin/env python3
"""Qwen3.5-397B-A17B (feature `a17b`): checks on the real model.

The biggest model: 208 GiB on disk, 0.5 tok/s at 9 GiB from an external SSD,
so the default checks are `short` and `json` only; add the others with
`--checks`.

    python3 tools/model_check/qwen3_5.py [--model DIR] [--cap GiB] [--checks short,json,tools,multi,long]

See common.py for the checks and the host rules.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import main  # noqa: E402

FAMILY = {   'name': 'Qwen3.5-397B-A17B',
    'slug': 'qwen3_5',
    'feature': 'a17b',
    'model': '~/models/qwen3-5-397b-a17b',
    'cap': 9,
    'checks': ['short', 'json'],
    'long_sizes': [4000],
    'tools': 'supported',
    'short_expect': {'fact': 'Paris'}}

if __name__ == "__main__":
    main(FAMILY)
