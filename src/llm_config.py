"""
Model configuration for LMS Assist.

Primary model (exam default for this submission): gemini-2.0-flash
  (requested name "gemini-4-hydrogen" is mapped here; set GEMINI_MODEL to override)

Fallback / low-cost: Ollama local models via OpenAI-compatible API.

Usage in notebooks:
    from llm_config import get_client, MODEL, PROVIDER
"""

from __future__ import annotations

import os
from getpass import getpass

# ---------------------------------------------------------------------------
# Choose provider: "gemini" | "ollama" | "openai"
# ---------------------------------------------------------------------------
PROVIDER = os.environ.get("LMS_PROVIDER", "gemini").lower()

# Primary Gemini model (change if your account uses a different id)
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")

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


def get_client():
    """
    Return an OpenAI-compatible client.

    - gemini: uses Google's OpenAI-compatible endpoint (or google-genai if preferred)
    - ollama: local OpenAI-compatible server
    - openai: standard OpenAI API
    """
    from openai import OpenAI

    if PROVIDER == "ollama":
        return OpenAI(base_url=OLLAMA_BASE, api_key="ollama")

    if PROVIDER == "gemini":
        # Google AI Studio OpenAI-compatible endpoint
        key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not key:
            key = getpass("Enter GOOGLE_API_KEY (Gemini): ")
            os.environ["GOOGLE_API_KEY"] = key
        return OpenAI(
            api_key=key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )

    # openai
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        key = getpass("Enter OPENAI_API_KEY: ")
        os.environ["OPENAI_API_KEY"] = key
    return OpenAI(api_key=key)


def chat(messages, temperature=0.2, max_tokens=1024) -> str:
    """Simple chat completion helper used by triage / eval notebooks."""
    client = get_client()
    resp = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()
