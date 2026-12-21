#!/usr/bin/env python3
"""Clone-and-run shim: `python scripts/run_eval.py ...`.

After `pip install -e .` the same CLI is available as `veridrift-eval`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from veridrift.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
