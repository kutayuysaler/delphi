"""Optional LLM narrative layer (Anthropic).

This is the "agent" surface: it rewrites the *already-computed* grounded facts
into a short, readable narrative. The system prompt forbids introducing any
number that isn't in the facts, so the prose stays as honest as the report it
summarizes. Everything here is optional — the deterministic report in
:mod:`delphi.report` is the source of truth and runs with no credentials.

Default model is ``claude-opus-4-8``; override with ``DELPHI_LLM_MODEL`` (e.g.
``claude-haiku-4-5`` for a cheaper, faster narrative).
"""
from __future__ import annotations

import json
import os

DEFAULT_MODEL = os.environ.get("DELPHI_LLM_MODEL", "claude-opus-4-8")

SYSTEM = (
    "You are a forecasting analyst. You will be given a JSON object of facts "
    "that were computed from real data and a walk-forward backtest. Write a "
    "concise narrative (3-5 sentences) interpreting the forecast for a "
    "non-technical reader.\n"
    "Hard rules:\n"
    "- Use ONLY numbers present in the facts. Never invent or estimate a figure.\n"
    "- Always mention the backtest result (MASE / skill vs naive) so the reader "
    "knows how much to trust it, and state the prediction interval, not just the "
    "point forecast.\n"
    "- Be plain and direct. No hype, no investment advice."
)


def narrate(facts: dict, model: str | None = None, max_tokens: int = 1200) -> str:
    """Return an LLM-written narrative grounded in ``facts``.

    Raises a clear error if the ``anthropic`` package or an API key is missing,
    so callers can fall back to the deterministic report.
    """
    try:
        import anthropic
    except ImportError as exc:
        raise RuntimeError("pip install 'delphi[llm]' to use --llm") from exc
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        raise RuntimeError("set ANTHROPIC_API_KEY to use --llm")

    client = anthropic.Anthropic()
    resp = client.messages.create(
        model=model or DEFAULT_MODEL,
        max_tokens=max_tokens,
        system=SYSTEM,
        messages=[{"role": "user", "content": json.dumps(facts, indent=2)}],
    )
    return "".join(block.text for block in resp.content if block.type == "text").strip()
