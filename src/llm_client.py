"""Unified LLM client supporting Gemini, OpenAI, and OpenAI-compatible endpoints.

Tracks token usage and latency per call so MeMo and RAG inference costs can be
compared directly alongside accuracy.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

load_dotenv()


@dataclass
class UsageStats:
    """Accumulated token and latency statistics for an LLM client."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_latency_s: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def add(self, prompt_toks: int, completion_toks: int, latency_s: float) -> None:
        self.calls += 1
        self.prompt_tokens += prompt_toks
        self.completion_tokens += completion_toks
        self.total_latency_s += latency_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "total_latency_s": round(self.total_latency_s, 3),
        }


class LLMClient:
    """Provider-agnostic chat completion wrapper with retry and JSON parsing."""

    def __init__(
        self,
        model: str,
        provider: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.model = model
        self.provider = (provider or os.getenv("LLM_PROVIDER", "gemini")).lower()
        self.stats = UsageStats()

        if self.provider == "gemini":
            from google import genai
            from google.genai import types

            key = api_key or os.getenv("GEMINI_API_KEY")
            if not key:
                raise ValueError("GEMINI_API_KEY is not set.")
            self._client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(timeout=60_000),
            )
        elif self.provider in ("openai", "openai_compatible"):
            from openai import OpenAI

            key = api_key or os.getenv("OPENAI_API_KEY", "EMPTY")
            url = base_url or os.getenv("OPENAI_BASE_URL") or None
            self._client = OpenAI(api_key=key, base_url=url, timeout=60.0)
        else:
            raise ValueError(f"Unsupported LLM_PROVIDER: {self.provider}")

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        retries: int = 6,
    ) -> str:
        """Generate a text response with rate-limit-aware exponential backoff."""
        min_interval = float(os.getenv("LLM_MIN_INTERVAL_S", "4.2" if self.provider == "gemini" else "0.0"))
        last_err: Exception | None = None
        for attempt in range(retries):
            if min_interval > 0:
                time.sleep(min_interval)
            t0 = time.perf_counter()
            try:
                if self.provider == "gemini":
                    from google.genai import types

                    config = types.GenerateContentConfig(
                        temperature=temperature,
                        max_output_tokens=max_tokens,
                        system_instruction=system_prompt,
                    )
                    resp = self._client.models.generate_content(
                        model=self.model,
                        contents=prompt,
                        config=config,
                    )
                    text = resp.text or ""
                    usage = getattr(resp, "usage_metadata", None)
                    p_toks = getattr(usage, "prompt_token_count", 0) or 0
                    c_toks = getattr(usage, "candidates_token_count", 0) or 0
                else:
                    messages = []
                    if system_prompt:
                        messages.append({"role": "system", "content": system_prompt})
                    messages.append({"role": "user", "content": prompt})
                    resp = self._client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    text = resp.choices[0].message.content or ""
                    usage = resp.usage
                    p_toks = getattr(usage, "prompt_tokens", 0) or 0
                    c_toks = getattr(usage, "completion_tokens", 0) or 0

                self.stats.add(p_toks, c_toks, time.perf_counter() - t0)
                return text.strip()
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                msg = str(exc)
                if "GenerateRequestsPerDay" in msg or "requests per day" in msg.lower():
                    raise RuntimeError(f"Daily API quota exhausted: {msg}") from exc
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    delay_match = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
                    wait_s = float(delay_match.group(1)) + 2.0 if delay_match else 62.0
                else:
                    wait_s = 1.5 * (2**attempt)
                time.sleep(wait_s)

        raise RuntimeError(f"LLM call failed after {retries} retries: {last_err}")

    def generate_json(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> Any:
        """Generate and parse a JSON object or array from the model response."""
        raw = self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return extract_json(raw)


def extract_json(raw: str) -> Any:
    """Extract JSON from raw LLM output, stripping markdown code fences if present."""
    cleaned = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback: locate first '[' or '{' and matching closing bracket
        for open_ch, close_ch in [("[", "]"), ("{", "}")]:
            start = cleaned.find(open_ch)
            end = cleaned.rfind(close_ch)
            if start != -1 and end != -1 and end > start:
                return json.loads(cleaned[start : end + 1])
        raise
