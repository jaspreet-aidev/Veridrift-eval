import os
from typing import Any

from dotenv import load_dotenv

from openai import OpenAI

load_dotenv(override=True)

DEFAULT_SYSTEM = "Answer with the fact only. No extra words."


def _client() -> OpenAI:
    return OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY"),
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
