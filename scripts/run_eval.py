#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
# No override: a key exported in your shell (export OPENAI_API_KEY=...) wins
# over .env; .env only fills in values that are not already set.
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT / "src"))

from veridrift.runner import run_eval  # noqa: E402

def main() -> None:
    parser = argparse.ArgumentParser(description="Run Veridrift questions against an OpenAI-compatible model.")
    parser.add_argument(
        
        "--questions",
        type=Path,
        default=ROOT / "questions" / "sample.jsonl",
        help="JSONL file of {id, question, gold, aliases?, tags?}",
    )
    parser.add_argument("--limit", type=int, default=None, help="Grade only the first N questions")
    parser.add_argument("--model", default=None, help="Override MODEL env")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results",
        help="Directory for per-item JSONL and summary JSON",
    )
    args = parser.parse_args()

    try:
        summary_path = run_eval(
            args.questions,
            out_dir=args.out_dir,
            model=args.model,
            limit=args.limit,
        )
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(1) from None
    summary = json.loads(summary_path.read_text())
    print(json.dumps(summary, indent=2))
    jsonl_path = summary_path.with_name(f"{summary['run_id']}.jsonl")
    print(f"wrote {summary_path}")
    print(f"wrote {jsonl_path}")


if __name__ == "__main__":
    main()
