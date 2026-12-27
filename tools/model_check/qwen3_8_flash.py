#!/usr/bin/env python3
"""Qwen3.8-Flash-Next (feature `q38`): checks on the real model.

The Flash-Next path (QSA attention, 103 GiB on disk); slow under a small cap
(about 1.5 tok/s at 6 GiB in 3-bit), so the default checks skip `long`.

    python3 tools/model_check/qwen3_8_flash.py [--model DIR] [--cap GiB] [--checks short,json,tools,multi,long]

See common.py for the checks and the host rules.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import main  # noqa: E402

FAMILY = {   'name': 'Qwen3.8-Flash-Next',
    'slug': 'qwen3_8_flash',
    'feature': 'q38',
    'model': '~/models/qwen3-8-flash-next',
    'cap': 7,
    'checks': ['short', 'json', 'tools', 'multi'],
    'long_sizes': [4000],
    'tools': 'supported',
    'short_expect': {'fact': 'Paris'}}

if __name__ == "__main__":
    main(FAMILY)
