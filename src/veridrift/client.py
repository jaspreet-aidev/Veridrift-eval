import os
from typing import Any

from openai import OpenAI

DEFAULT_SYSTEM = "Answer with the fact only. No extra words."


def validate_api_key() -> str:
    api_key = os.environ.get("OPENAI_API_KEY") or ""
    if not api_key or api_key == "your_groq_api_key_here":
        raise RuntimeError(
            "OPENAI_API_KEY is missing or still the .env.example placeholder. "
            "Put your real Groq/OpenAI key in .env (see .env.example), then re-run."
        )
    return api_key


_CLIENT: OpenAI | None = None
_CLIENT_KEY: tuple[str, str | None] | None = None


def _reset_client() -> None:
    global _CLIENT, _CLIENT_KEY
    _CLIENT = None
    _CLIENT_KEY = None


def _client() -> OpenAI:
    global _CLIENT, _CLIENT_KEY
    api_key = validate_api_key()
    base_url = os.environ.get("OPENAI_BASE_URL") or None
    cache_key = (api_key, base_url)
    if _CLIENT is None or _CLIENT_KEY != cache_key:
        _CLIENT_KEY = cache_key
        _CLIENT = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=float(os.environ.get("API_TIMEOUT") or 60),
            max_retries=int(os.environ.get("API_MAX_RETRIES") or 2),
        )
    return _CLIENT


def chat(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    **kwargs: Any,
) -> str:
    """Send chat completions to an OpenAI-compatible API. Returns assistant text."""
    chosen = model or os.environ.get("MODEL") or "gpt-4o-mini"
    response = _client().chat.completions.create(
        model=chosen,
        messages=messages,
        **kwargs,
    )
    content = response.choices[0].message.content
    return content or ""


def default_system_prompt() -> str:
    return os.environ.get("SYSTEM_PROMPT") or DEFAULT_SYSTEM
