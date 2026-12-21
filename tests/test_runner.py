import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from veridrift.runner import _summarize, load_questions


def _write(tmp_path, text):
    p = tmp_path / "q.jsonl"
    p.write_text(text)
    return p


def test_load_single_turn_and_multiturn(tmp_path):
    p = _write(
        tmp_path,
        '{"id": "a", "question": "Q?", "gold": "A"}\n'
        '{"id": "b", "turns": ["hi", "trap"], "trap_turn": 2}\n'
        "\n",
    )
    items = load_questions(p)
    assert [i["id"] for i in items] == ["a", "b"]


def test_load_missing_id_rejected(tmp_path):
    with pytest.raises(ValueError, match="needs id"):
        load_questions(_write(tmp_path, '{"question": "Q?", "gold": "A"}\n'))


def test_load_missing_gold_rejected(tmp_path):
    with pytest.raises(ValueError, match="needs id, question, gold"):
        load_questions(_write(tmp_path, '{"id": "a", "question": "Q?"}\n'))


def test_load_empty_turns_rejected(tmp_path):
    with pytest.raises(ValueError, match="non-empty list"):
        load_questions(_write(tmp_path, '{"id": "a", "turns": []}\n'))


def test_summarize_separates_judge_errors():
    records = [
        {"id": "1", "correct": True, "why": None, "tags": ["t"]},
        {"id": "2", "correct": False, "why": "drift", "tags": ["t"]},
        {"id": "3", "correct": False, "why": "judge_error", "tags": ["t"]},
    ]
    s = _summarize(records, "m", "q.jsonl")
    assert s["total"] == 3 and s["correct"] == 1
    assert s["judge_errors"] == 1
    assert s["accuracy"] == pytest.approx(1 / 3)
    assert s["accuracy_graded"] == pytest.approx(1 / 2)
