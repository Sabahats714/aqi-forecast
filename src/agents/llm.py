"""LLM access with retries, latency measurement and full logging (call log + failure log).

Every attempt is logged. If all attempts fail the caller gets None and must use its template fallback.
"""
from __future__ import annotations

import json
import re
import time

import requests

from src import config as C
from src.logging_utils import log_llm_call


def logged_llm_call(agent: str, prompt: str, system: str = "You are a concise assistant.",
                    max_tokens: int = 800, temperature: float = 0.3, retries: int = 3,
                    timeout: int = 30) -> str | None:
    if not C.GROQ_API_KEY:
        log_llm_call(agent, prompt, "", 0.0, "no_api_key", 0, "GROQ_API_KEY not set")
        return None
    body = {"model": C.GROQ_MODEL, "temperature": temperature, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    if "gpt-oss" in C.GROQ_MODEL:  # reasoning models: keep thinking short and leave token room for the answer
        body["reasoning_effort"] = "low"
        body["max_tokens"] = max_tokens + 1000
    headers = {"Authorization": f"Bearer {C.GROQ_API_KEY}", "Content-Type": "application/json"}
    for attempt in range(1, retries + 1):
        t0 = time.perf_counter()
        try:
            r = requests.post(C.GROQ_URL, headers=headers, json=body, timeout=timeout)
            latency = time.perf_counter() - t0
            if r.status_code != 200:
                log_llm_call(agent, prompt, r.text, latency, f"http_{r.status_code}", attempt, r.text[:300])
                wait = float(r.headers.get("retry-after", 2 ** attempt)) if r.status_code == 429 else 2 ** attempt
                time.sleep(min(wait, 20))
                continue
            text = r.json()["choices"][0]["message"]["content"].strip()
            if not text:
                log_llm_call(agent, prompt, "", latency, "empty_response", attempt, "empty content")
                continue
            log_llm_call(agent, prompt, text, latency, "success", attempt)
            return text
        except Exception as e:  # timeout, connection error, malformed json
            log_llm_call(agent, prompt, "", time.perf_counter() - t0, "exception", attempt,
                         f"{type(e).__name__}: {e}")
            time.sleep(2 ** attempt)
    return None


def parse_json_block(text: str | None):
    """Extract a JSON object from an LLM reply (handles ```json fences / extra prose)."""
    if not text:
        return None
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None