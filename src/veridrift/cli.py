from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from veridrift.runner import run_eval


def _in_tree_root() -> Path:
    # src/veridrift/cli.py -> repo root, when running from a checkout.
    return Path(__file__).resolve().parents[2]


def _load_env() -> None:
    # No override: a key exported in your shell wins over .env.
    cwd_env = Path.cwd() / ".env"
    if cwd_env.is_file():
        load_dotenv(cwd_env)
    else:
        load_dotenv(_in_tree_root() / ".env")


def _default_questions() -> Path:
    in_tree = _in_tree_root() / "questions" / "sample.jsonl"
    return in_tree if in_tree.is_file() else Path("questions") / "sample.jsonl"


def _default_out_dir() -> Path:
    return _in_tree_root() / "results" if (_in_tree_root() / "questions").is_dir() else Path("results")


def main(argv: list[str] | None = None) -> None:
    _load_env()
    parser = argparse.ArgumentParser(
        description="Run Veridrift questions against an OpenAI-compatible model."
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=_default_questions(),
        help="JSONL file of {id, question, gold, aliases?, tags?} or multi-turn {turns, ...}",
    )
    parser.add_argument("--limit", type=int, default=None, help="Grade only the first N questions")
    parser.add_argument("--model", default=None, help="Override MODEL env")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_default_out_dir(),
        help="Directory for per-item JSONL and summary JSON",
    )
    args = parser.parse_args(argv)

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
