import os
from typing import Any

from openai import OpenAI

DEFAULT_SYSTEM = "Answer with the fact only. No extra words."


def _client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY") or ""
    if not api_key or api_key == "your_groq_api_key_here":
        raise RuntimeError(
            "OPENAI_API_KEY is missing or still the .env.example placeholder. "
            "Put your real Groq/OpenAI key in .env (see .env.example), then re-run."
        )
    return OpenAI(
        api_key=api_key,
        base_url=os.environ.get("OPENAI_BASE_URL") or None,
    )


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
