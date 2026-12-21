import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import veridrift.client as client


class FakeOpenAI:
    made = []

    def __init__(self, **kwargs):
        FakeOpenAI.made.append(kwargs)
        self.kwargs = kwargs


@pytest.fixture(autouse=True)
def fake_openai(monkeypatch):
    FakeOpenAI.made = []
    client._reset_client()
    monkeypatch.setattr(client, "OpenAI", FakeOpenAI)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    yield
    client._reset_client()


def test_client_is_reused_and_gets_timeout_and_retries(monkeypatch):
    monkeypatch.setenv("API_TIMEOUT", "30")
    monkeypatch.setenv("API_MAX_RETRIES", "3")
    a = client._client()
    b = client._client()
    assert a is b
    assert len(FakeOpenAI.made) == 1
    assert FakeOpenAI.made[0]["timeout"] == 30.0
    assert FakeOpenAI.made[0]["max_retries"] == 3
    assert FakeOpenAI.made[0]["api_key"] == "test-key"


def test_client_rebuilt_when_key_changes(monkeypatch):
    client._client()
    monkeypatch.setenv("OPENAI_API_KEY", "other-key")
    client._client()
    assert len(FakeOpenAI.made) == 2


def test_placeholder_key_rejected(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "your_groq_api_key_here")
    with pytest.raises(RuntimeError, match="placeholder"):
        client.validate_api_key()


def test_missing_key_rejected(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="placeholder"):
        client.validate_api_key()
