"""Small wrapper around the Anthropic Python SDK.

All model calls in StudyMate go through `ClaudeLLM.complete()`, so the agent,
the Streamlit app and the evaluation script share one code path. Tests swap in
a fake object with the same `complete()` method.
"""
from __future__ import annotations

import json
import re
import time

import anthropic

from . import config

# Models that support the server-side refusal fallback (beta).
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-fable-5-2", "claude-fable-5-1",
                    "claude-sonnet-5-5"}


class LLMError(RuntimeError):
    pass


class ClaudeLLM:
    def __init__(self, model: str | None = None, effort: str | None = None,
                 max_tokens: int = 8000):
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model or config.CLAUDE_MODEL
        self.effort = effort or config.EFFORT
        self.max_tokens = max_tokens
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def complete(self, system: str, user: str, effort: str | None = None) -> str:
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": effort or self.effort},
        )
        try:
            if self.model in _FALLBACK_MODELS:
                resp = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
            else:
                resp = self.client.messages.create(**kwargs)
        except TypeError as e:  # raised by the SDK when no credentials are configured
            if "authentication" in str(e).lower():
                raise LLMError("No API key found. Set ANTHROPIC_API_KEY in .env (see README).") from e
            raise
        except anthropic.AuthenticationError as e:
            raise LLMError("Invalid or missing ANTHROPIC_API_KEY. See README, step 3.") from e
        except anthropic.RateLimitError as e:
            raise LLMError("Rate limited by the API. Wait a minute and try again.") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Could not reach the Anthropic API (network problem).") from e

        self.usage["calls"] += 1
        self.usage["input_tokens"] += resp.usage.input_tokens
        self.usage["output_tokens"] += resp.usage.output_tokens
        if resp.stop_reason == "refusal":
            raise LLMError("The model declined this request.")
        return "".join(b.text for b in resp.content if b.type == "text").strip()


def parse_json(text: str) -> dict | None:
    """Extract the first JSON object from a model reply. Returns None if impossible."""
    if not text:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(cleaned)):
            if cleaned[i] == "{":
                depth += 1
            elif cleaned[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(cleaned[start:i + 1])
                        return obj if isinstance(obj, dict) else None
                    except json.JSONDecodeError:
                        break
        start = cleaned.find("{", start + 1)
    return None


def complete_json(llm, system: str, user: str, retries: int = 1, **kw) -> tuple[dict | None, str]:
    """Call the model and parse JSON; on a parse failure, ask once more to fix the format."""
    raw = llm.complete(system, user, **kw)
    data = parse_json(raw)
    attempt = 0
    while data is None and attempt < retries:
        attempt += 1
        time.sleep(0.2)
        raw = llm.complete(system, user + "\n\nYour previous reply was not valid JSON. "
                           "Reply again with ONLY the JSON object, no other text.", **kw)
        data = parse_json(raw)
    return data, raw
