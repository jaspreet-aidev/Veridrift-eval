import sys
from pathlib import Path

import json

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import veridrift.runner as runner
from veridrift.runner import _error_record, _summarize, load_questions, run_eval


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


def test_summarize_counts_api_errors_as_ungraded():
    records = [
        {"id": "1", "correct": True, "why": None, "tags": []},
        {"id": "2", "correct": False, "why": "api_error", "tags": []},
    ]
    s = _summarize(records, "m", "q.jsonl")
    assert s["api_errors"] == 1
    assert s["accuracy_graded"] == 1.0


def test_run_eval_isolates_api_failure_per_question(tmp_path, monkeypatch):
    """API dies on question 2 of 3: run completes, summary still written."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    calls = {"n": 0}

    def flaky_chat(messages, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ConnectionError("simulated outage")
        return "Paris"

    monkeypatch.setattr(runner, "chat", flaky_chat)
    q = _write(
        tmp_path,
        '{"id": "1", "question": "Capital?", "gold": "Paris"}\n'
        '{"id": "2", "question": "Capital?", "gold": "Paris"}\n'
        '{"id": "3", "question": "Capital?", "gold": "Paris"}\n',
    )
    summary_path = run_eval(q, out_dir=tmp_path / "out", model="m")
    summary = json.loads(summary_path.read_text())
    assert summary["total"] == 3
    assert summary["api_errors"] == 1
    assert summary["correct"] == 2
    assert summary["accuracy_graded"] == 1.0
    assert summary["failed_ids"] == ["2"]

    rows = [json.loads(x) for x in summary_path.with_name(f"{summary['run_id']}.jsonl").read_text().splitlines()]
    assert [r["why"] for r in rows] == [None, "api_error", None]
    assert "simulated outage" in rows[1]["error"]


def test_run_eval_rejects_placeholder_key_before_writing(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "your_groq_api_key_here")
    q = _write(tmp_path, '{"id": "1", "question": "Q?", "gold": "A"}\n')
    with pytest.raises(RuntimeError, match="placeholder"):
        run_eval(q, out_dir=tmp_path / "out", model="m")
    assert not (tmp_path / "out").exists()


def test_multiturn_judge_model_defaults_to_chosen_model(tmp_path, monkeypatch):
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    seen = {}

    def fake_grade_drift(item, trajectory, prediction, *, judge_model=None):
        seen["judge_model"] = judge_model
        return {"correct": True, "why": None, "drift_turn": None, "judge_reason": "ok"}

    monkeypatch.setattr(runner, "chat", lambda messages, **kw: "reply")
    monkeypatch.setattr(runner, "grade_drift", fake_grade_drift)
    item = {"id": "d1", "turns": ["a"], "trap_turn": 1, "checks": {"rule": "x"}}
    record = runner._record_for_item(item, "some/model")
    assert record["correct"] is True
    assert seen["judge_model"] == "some/model"


def test_error_record_multiturn_shape():
    item = {"id": "d1", "turns": ["a", "b"], "trap_turn": 2, "drift_type": "x"}
    r = _error_record(item, "m", ValueError("boom"))
    assert r["why"] == "api_error" and r["trajectory"] == [] and r["drift_turn"] == 2
