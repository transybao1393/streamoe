#!/usr/bin/env python3
"""Qwen3-Next-80B-A3B (`qnext`) and Qwen3-Coder-Next (`qcn`): checks on the real model.

Qwen3-Next: hybrid gated DeltaNet + gated attention, 512 experts. The plain
template (no think block). Tools are refused with a 400 for now (no template
on disk for its tool format), which the tools check expects.

    python3 tools/model_check/qwen3_next.py [--model DIR] [--cap GiB] [--checks short,json,tools,multi,long] [--variant qnext|qcn]

See common.py for the checks and the host rules.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import main  # noqa: E402

FAMILY = {   'name': 'Qwen3-Next',
    'slug': 'qwen3_next',
    'feature': 'qnext',
    'model': '~/models/qwen3-next-80b-a3b',
    'cap': 6,
    'checks': ['short', 'json', 'tools', 'multi', 'long'],
    'long_sizes': [8000],
    'tools': 'refused',
    'short_expect': {'fact': 'Paris', 'code': 'def is_prime'},
    'default_variant': 'qnext',
    'variants': {   'qnext': {   'name': 'Qwen3-Next-80B-A3B',
                                 'slug': 'qwen3_next',
                                 'feature': 'qnext'},
                    'qcn': {   'name': 'Qwen3-Coder-Next',
                               'slug': 'qwen3_coder_next',
                               'feature': 'qcn',
                               'model': '~/models/qwen3-coder-next'}}}

if __name__ == "__main__":
    main(FAMILY)
