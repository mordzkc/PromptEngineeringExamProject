"""
Model configuration for LMS Assist.

Default provider: Ollama local models via OpenAI-compatible API
  (set LMS_PROVIDER=gemini and GEMINI_MODEL=gemini-4-hydrogen to switch back).

Usage in notebooks:
    from llm_config import get_client, MODEL, PROVIDER, chat
"""

from __future__ import annotations

import os
import time
from getpass import getpass

# ---------------------------------------------------------------------------
# Choose provider: "ollama" | "gemini" | "openai"
# ---------------------------------------------------------------------------
PROVIDER = os.environ.get("LMS_PROVIDER", "ollama").lower()

# Primary Gemini model (used when LMS_PROVIDER=gemini)
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")

# Ollama model (must be pulled locally: ollama pull llama3.2)
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
OLLAMA_BASE = os.environ.get("OLLAMA_BASE", "http://localhost:11434/v1")

# OpenAI fallback (only if you explicitly switch)
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

if PROVIDER == "gemini":
    MODEL = GEMINI_MODEL
elif PROVIDER == "ollama":
    MODEL = OLLAMA_MODEL
else:
    MODEL = OPENAI_MODEL

_CLIENT = None


def get_client():
    """
    Return a cached OpenAI-compatible client with a reasonable timeout.

    - ollama: local OpenAI-compatible server (no API key required)
    - gemini: Google AI Studio OpenAI-compatible endpoint
    - openai: standard OpenAI API
    """
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT

    from openai import OpenAI

    if PROVIDER == "ollama":
        _CLIENT = OpenAI(base_url=OLLAMA_BASE, api_key="ollama", timeout=120.0)
        return _CLIENT

    if PROVIDER == "gemini":
        key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not key:
            key = getpass("Enter GOOGLE_API_KEY (Gemini): ")
            os.environ["GOOGLE_API_KEY"] = key
        _CLIENT = OpenAI(
            api_key=key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            timeout=120.0,
        )
        return _CLIENT

    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        key = getpass("Enter OPENAI_API_KEY: ")
        os.environ["OPENAI_API_KEY"] = key
    _CLIENT = OpenAI(api_key=key, timeout=120.0)
    return _CLIENT


def chat(
    messages,
    temperature=0.2,
    max_tokens=1024,
    max_retries: int = 3,
    base_delay: float = 1.0,
) -> str:
    """Simple chat completion helper used by triage / eval notebooks."""
    from openai import APIConnectionError, APIStatusError, InternalServerError, RateLimitError

    client = get_client()

    for attempt in range(max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return (resp.choices[0].message.content or "").strip()
        except (InternalServerError, RateLimitError, APIConnectionError):
            if attempt == max_retries:
                raise
            time.sleep(base_delay * (2**attempt))
        except APIStatusError as exc:
            if exc.status_code not in (429, 500, 502, 503, 504) or attempt == max_retries:
                raise
            time.sleep(base_delay * (2**attempt))

    return ""