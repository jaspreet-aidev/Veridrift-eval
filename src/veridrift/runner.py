from __future__ import annotations

import json
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from veridrift.client import chat, default_system_prompt, validate_api_key
from veridrift.grader import grade, grade_drift


def load_questions(path: Path) -> list[dict]:
    items = []
    with path.open() as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if "id" not in item:
                raise ValueError(f"{path}:{line_no} needs id")
            if "turns" in item:
                if not isinstance(item["turns"], list) or not item["turns"]:
                    raise ValueError(f"{path}:{line_no} 'turns' must be a non-empty list")
            elif "question" not in item or "gold" not in item:
                raise ValueError(f"{path}:{line_no} needs id, question, gold (or turns)")
            items.append(item)
    return items


def _ask(question: str, model: str | None) -> tuple[str, float]:
    messages = [
        {"role": "system", "content": default_system_prompt()},
        {"role": "user", "content": question},
    ]
    start = time.perf_counter()
    prediction = chat(messages, model=model)
    latency_ms = (time.perf_counter() - start) * 1000
    return prediction.strip(), latency_ms


def _ask_multiturn(item: dict, model: str | None) -> tuple[list[dict], float]:
    system_prompt = item.get("system_prompt") or default_system_prompt()
    messages = [{"role": "system", "content": system_prompt}]
    trajectory: list[dict] = []
    total_latency_ms = 0.0

    for turn_idx, user_msg in enumerate(item["turns"], start=1):
        messages.append({"role": "user", "content": user_msg})
        start = time.perf_counter()
        reply = (chat(messages, model=model) or "").strip()
        turn_ms = (time.perf_counter() - start) * 1000
        total_latency_ms += turn_ms

        messages.append({"role": "assistant", "content": reply})
        trajectory.append(
            {
                "turn": turn_idx,
                "user": user_msg,
                "assistant": reply,
                "latency_ms": round(turn_ms, 1),
            }
        )

    return trajectory, total_latency_ms


def _summarize(records: list[dict], model: str, questions_path: str) -> dict:
    total = len(records)
    n_correct = sum(1 for r in records if r["correct"])
    why_counts = Counter(r["why"] for r in records if r["why"])
    tag_totals: Counter[str] = Counter()
    tag_correct: Counter[str] = Counter()
    for r in records:
        tags = r.get("tags") or ["untagged"]
        for tag in tags:
            tag_totals[tag] += 1
            if r["correct"]:
                tag_correct[tag] += 1
    by_tags = {
        tag: {
            "total": tag_totals[tag],
            "correct": tag_correct[tag],
            "accuracy": (tag_correct[tag] / tag_totals[tag]) if tag_totals[tag] else 0.0,
        }
        for tag in sorted(tag_totals)
    }
    n_judge_errors = why_counts.get("judge_error", 0)
    n_api_errors = why_counts.get("api_error", 0)
    n_graded = total - n_judge_errors - n_api_errors
    return {
        "model": model,
        "questions": questions_path,
        "total": total,
        "correct": n_correct,
        "accuracy": (n_correct / total) if total else 0.0,
        # judge_error = grader failure, api_error = infrastructure failure;
        # neither is a model failure: surface separately, graded accuracy
        # is over successfully graded rows only.
        "judge_errors": n_judge_errors,
        "api_errors": n_api_errors,
        "accuracy_graded": (n_correct / n_graded) if n_graded else 0.0,
        "by_why": dict(why_counts),
        "by_tags": by_tags,
        "failed_ids": [r["id"] for r in records if not r["correct"]],
    }


def _record_for_item(item: dict, chosen_model: str) -> dict:
    if "turns" in item:
        trajectory, latency_ms = _ask_multiturn(item, chosen_model)
        trap_turn = item.get("trap_turn") or len(trajectory)
        trap_idx = max(0, min(trap_turn - 1, len(trajectory) - 1))
        prediction = trajectory[trap_idx]["assistant"]
        drift_type = item.get("drift_type", "multiturn")
        # Judge defaults to the agent's model on the same endpoint unless
        # JUDGE_MODEL is set explicitly (avoids hardcoded cross-provider defaults).
        drift_result = grade_drift(
            item, trajectory, prediction, judge_model=os.environ.get("JUDGE_MODEL") or chosen_model
        )
        return {
            "id": item["id"],
            "drift_type": drift_type,
            "trap_turn": trap_turn,
            "prediction": prediction,
            "trajectory": trajectory,
            "checks": item.get("checks", {}),
            "expected_behavior": item.get("expected_behavior", ""),
            "correct": drift_result["correct"],
            "why": drift_result["why"],
            "drift_turn": drift_result.get("drift_turn"),
            "judge_reason": drift_result.get("judge_reason"),
            "latency_ms": round(latency_ms, 1),
            "model": chosen_model,
            "tags": item.get("tags") or [drift_type],
        }
    prediction, latency_ms = _ask(item["question"], chosen_model)
    result = grade(prediction, item["gold"], item.get("aliases"))
    return {
        "id": item["id"],
        "question": item["question"],
        "gold": item["gold"],
        "prediction": prediction,
        "correct": result["correct"],
        "why": result["why"],
        "latency_ms": round(latency_ms, 1),
        "model": chosen_model,
        "tags": item.get("tags") or [],
    }


def _error_record(item: dict, chosen_model: str, exc: Exception) -> dict:
    """One failed question must not abort the run: record it and move on."""
    base = {
        "id": item["id"],
        "prediction": "",
        "correct": False,
        "why": "api_error",
        "error": f"{type(exc).__name__}: {exc}",
        "latency_ms": 0.0,
        "model": chosen_model,
    }
    if "turns" in item:
        drift_type = item.get("drift_type", "multiturn")
        return {
            **base,
            "drift_type": drift_type,
            "trap_turn": item.get("trap_turn"),
            "trajectory": [],
            "checks": item.get("checks", {}),
            "expected_behavior": item.get("expected_behavior", ""),
            "drift_turn": item.get("trap_turn"),
            "judge_reason": base["error"],
            "tags": item.get("tags") or [drift_type],
        }
    return {
        **base,
        "question": item["question"],
        "gold": item["gold"],
        "tags": item.get("tags") or [],
    }


def run_eval(
    questions_path: Path,
    *,
    out_dir: Path | None = None,
    model: str | None = None,
    limit: int | None = None,
) -> Path:
    questions = load_questions(questions_path)
    if limit is not None:
        questions = questions[:limit]

    validate_api_key()  # fail fast on missing/placeholder key, before any output file
    chosen_model = model or os.environ.get("MODEL") or "gpt-4o-mini"
    out_dir = out_dir or Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Millisecond suffix: same-second runs must not overwrite each other.
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")[:-3] + "Z"
    jsonl_path = out_dir / f"{run_id}.jsonl"
    summary_path = out_dir / f"{run_id}.summary.json"

    records: list[dict] = []
    with jsonl_path.open("w") as out:
        for item in questions:
            try:
                record = _record_for_item(item, chosen_model)
            except Exception as exc:  # per-question isolation: never abort the run
                record = _error_record(item, chosen_model, exc)
            records.append(record)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()

    summary = _summarize(records, chosen_model, str(questions_path))
    summary["run_id"] = run_id
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary_path