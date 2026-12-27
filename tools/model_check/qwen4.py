#!/usr/bin/env python3
"""Qwen4-35B-A3B (feature `q4`, experimental): checks on the real model.

Runs the Qwen3.8-Flash-Next code path with group-64 quantization and a BF16
router. Its tool prompt is not copied exactly from the model's template, so a
tool check that fails here is a template gap before it is an engine bug.

    python3 tools/model_check/qwen4.py [--model DIR] [--cap GiB] [--checks short,json,tools,multi,long]

See common.py for the checks and the host rules.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import main  # noqa: E402

FAMILY = {   'name': 'Qwen4-35B-A3B',
    'slug': 'qwen4',
    'feature': 'q4',
    'model': '~/models/qwen4-35b-a3b',
    'cap': 6,
    'checks': ['short', 'json', 'tools', 'multi', 'long'],
    'long_sizes': [8000],
    'tools': 'supported',
    'short_expect': {'fact': 'Paris'}}

if __name__ == "__main__":
    main(FAMILY)
