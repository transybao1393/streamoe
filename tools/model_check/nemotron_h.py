#!/usr/bin/env python3
"""NVIDIA-Nemotron-3-Nano-30B-A3B (feature `nh`, experimental): checks on the real model.

Nemotron-H: 23 Mamba-2, 23 MoE and 6 attention layers, its own engine and
attention kernels. Long prompts are its strength: the `long` check runs by
adding it to --checks (8K and 32K documents by default, `--long 128000` for
the big one, with `--serve-args '--kv f16'` to fit 4 GiB comfortably).

    python3 tools/model_check/nemotron_h.py [--model DIR] [--cap GiB] [--checks short,json,tools,multi,long]

See common.py for the checks and the host rules.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import main  # noqa: E402

FAMILY = {   'name': 'NVIDIA-Nemotron-3-Nano-30B-A3B',
    'slug': 'nemotron_h',
    'feature': 'nh',
    'model': '~/models/nemotron-h-30b-a3b',
    'cap': 4,
    'checks': ['short', 'json', 'tools', 'multi', 'long'],
    'long_sizes': [8000, 32000],
    'tools': 'supported',
    'prefix_reuse': True,
    'short_expect': {'fact': 'Paris', 'code': 'def is_prime'}}

if __name__ == "__main__":
    main(FAMILY)
