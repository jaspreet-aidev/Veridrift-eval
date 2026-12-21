import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import veridrift.cli as cli


def test_main_passes_args_and_prints_summary(tmp_path, monkeypatch, capsys):
    calls = {}

    def fake_run_eval(questions, *, out_dir, model, limit):
        calls.update(questions=questions, out_dir=out_dir, model=model, limit=limit)
        summary = {"run_id": "RUN1", "total": 0}
        p = tmp_path / "RUN1.summary.json"
        p.write_text(json.dumps(summary))
        return p

    monkeypatch.setattr(cli, "run_eval", fake_run_eval)
    monkeypatch.setattr(cli, "_load_env", lambda: None)
    q = tmp_path / "q.jsonl"
    cli.main(["--questions", str(q), "--limit", "2", "--model", "m1", "--out-dir", str(tmp_path)])
    assert calls == {"questions": q, "out_dir": tmp_path, "model": "m1", "limit": 2}
    out = capsys.readouterr().out
    assert '"run_id": "RUN1"' in out
    assert "RUN1.jsonl" in out


def test_main_config_error_exits_1_without_traceback(tmp_path, monkeypatch, capsys):
    def boom(*a, **kw):
        raise RuntimeError("OPENAI_API_KEY is missing or still the .env.example placeholder.")

    monkeypatch.setattr(cli, "run_eval", boom)
    monkeypatch.setattr(cli, "_load_env", lambda: None)
    try:
        cli.main(["--out-dir", str(tmp_path)])
        raised = None
    except SystemExit as e:
        raised = e
    assert raised is not None and raised.code == 1
    err = capsys.readouterr().err
    assert err.startswith("error: OPENAI_API_KEY is missing")
    assert "Traceback" not in err
