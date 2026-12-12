"""Chat model client: Ollama (local or ollama.com) or any OpenAI-compatible endpoint."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

import httpx

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, provider: str, base_url: str, model: str, api_key: str = "",
                 temperature: float = 0.1, timeout_s: float = 600.0, num_ctx: int = 16384,
                 reasoning_effort: str = ""):
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = httpx.Timeout(timeout_s, connect=15)
        self.num_ctx = num_ctx
        self.reasoning_effort = reasoning_effort  # e.g. "low" for reasoning models behind an OpenAI API

    @property
    def label(self) -> str:
        return f"{self.model} ({self.provider})"

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _payload(self, messages: list[dict], stream: bool, json_mode: bool, max_tokens: int | None) -> tuple[str, dict]:
        if self.provider == "ollama":
            body = {
                "model": self.model,
                "messages": messages,
                "stream": stream,
                "think": False,
                "keep_alive": "30m",
                "options": {"temperature": self.temperature, "num_ctx": self.num_ctx},
            }
            if max_tokens:
                body["options"]["num_predict"] = max_tokens
            if json_mode:
                body["format"] = "json"
            return f"{self.base_url}/api/chat", body
        body = {"model": self.model, "messages": messages, "stream": stream, "temperature": self.temperature}
        if max_tokens:
            body["max_tokens"] = max_tokens
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        return f"{self.base_url}/chat/completions", body

    async def stream(self, messages: list[dict], max_tokens: int | None = None) -> AsyncIterator[str]:
        url, body = self._payload(messages, True, False, max_tokens)
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream("POST", url, json=body, headers=self._headers()) as r:
                if r.status_code >= 400:
                    text = (await r.aread()).decode(errors="replace")[:300]
                    raise LLMError(f"{self.label} returned {r.status_code}: {text}")
                async for line in r.aiter_lines():
                    line = line.strip()
                    if not line:
                        continue
                    if self.provider == "ollama":
                        d = json.loads(line)
                        if d.get("error"):
                            raise LLMError(d["error"])
                        piece = d.get("message", {}).get("content", "")
                    else:
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        d = json.loads(data)
                        choices = d.get("choices") or [{}]
                        piece = (choices[0].get("delta") or {}).get("content") or ""
                    if piece:
                        yield piece

    async def complete(self, messages: list[dict], json_mode: bool = False, max_tokens: int | None = None) -> str:
        url, body = self._payload(messages, False, json_mode, max_tokens)
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            r = await client.post(url, json=body, headers=self._headers())
            if r.status_code == 400 and json_mode and self.provider != "ollama":
                # some OpenAI-compatible endpoints reject response_format; the prompt asks for JSON anyway
                body.pop("response_format", None)
                r = await client.post(url, json=body, headers=self._headers())
        if r.status_code >= 400:
            raise LLMError(f"{self.label} returned {r.status_code}: {r.text[:300]}")
        d = r.json()
        if self.provider == "ollama":
            return d.get("message", {}).get("content", "")
        return d["choices"][0]["message"]["content"] or ""


class FallbackLLM:
    """Try several models in order; move on when one is rate-limited, down or unreachable.

    Free API tiers have daily caps, so a second free provider keeps a public link working.
    A switch only happens before the first token of an answer has been sent.
    """

    def __init__(self, chain: list[LLM]):
        self.chain = chain
        self.last_used: LLM = chain[0]

    @property
    def label(self) -> str:
        return self.last_used.label

    @property
    def model(self) -> str:
        return self.last_used.model

    async def stream(self, messages: list[dict], max_tokens: int | None = None) -> AsyncIterator[str]:
        errors = []
        for llm in self.chain:
            started = False
            try:
                async for piece in llm.stream(messages, max_tokens):
                    started = True
                    self.last_used = llm
                    yield piece
                if started:
                    return
            except (LLMError, httpx.HTTPError) as e:
                if started:
                    raise
                log.warning("%s failed (%s); trying next model", llm.label, e)
                errors.append(f"{llm.label}: {e}")
        raise LLMError("no answer model available: " + " | ".join(errors))

    async def complete(self, messages: list[dict], json_mode: bool = False, max_tokens: int | None = None) -> str:
        errors = []
        for llm in self.chain:
            try:
                out = await llm.complete(messages, json_mode, max_tokens)
                self.last_used = llm
                return out
            except (LLMError, httpx.HTTPError) as e:
                log.warning("%s failed (%s); trying next model", llm.label, e)
                errors.append(f"{llm.label}: {e}")
        raise LLMError("no model available: " + " | ".join(errors))


def pick_model(base_url: str, api_key: str) -> str:
    """For LLM_MODEL=auto: choose the newest stable Gemini Flash model the key can use.

    Model names change often (previews, retirements), so the app asks the API which
    models exist instead of hard-coding one.
    """
    import re

    r = httpx.get(f"{base_url.rstrip('/')}/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=20)
    r.raise_for_status()
    ids = [m["id"].removeprefix("models/") for m in r.json().get("data", [])]
    skip = ("lite", "image", "tts", "audio", "live", "embedding", "vision", "learnlm", "robotics")
    flash = [i for i in ids if "gemini" in i and "flash" in i and not any(s in i for s in skip)]

    def key(i: str):
        v = re.search(r"gemini-(\d+(?:\.\d+)?)", i)
        stable = not any(t in i for t in ("preview", "exp"))
        return (stable, float(v.group(1)) if v else 0.0, -len(i))

    if not flash:
        raise LLMError(f"no Gemini Flash model available to this key; models: {ids[:20]}")
    choice = max(flash, key=key)
    log.info("LLM_MODEL=auto -> %s", choice)
    return choice


def from_settings(s) -> tuple[FallbackLLM, FallbackLLM]:
    """Build (answer model, router model) chains from settings."""
    has_fallback = bool(s.fallback_provider and s.fallback_model and s.fallback_api_key)
    model = s.llm_model
    answer: list[LLM] = []
    router: list[LLM] = []
    try:
        if model in ("", "auto") and s.llm_provider == "openai":
            model = pick_model(s.llm_base_url, s.llm_api_key)
        answer.append(LLM(s.llm_provider, s.llm_base_url, model, s.llm_api_key, s.llm_temperature,
                          s.llm_timeout_s, reasoning_effort=s.llm_reasoning_effort))
        router.append(LLM(s.llm_provider, s.llm_base_url, s.router_model or model, s.llm_api_key, 0.0,
                          s.llm_timeout_s, reasoning_effort=s.llm_reasoning_effort))
    except Exception as e:  # noqa: BLE001
        if not has_fallback:
            raise
        log.warning("primary model unavailable (%s); using the fallback only", e)
    if has_fallback:
        answer.append(LLM(s.fallback_provider, s.fallback_base_url, s.fallback_model, s.fallback_api_key,
                          s.llm_temperature, s.llm_timeout_s, reasoning_effort=s.fallback_reasoning_effort))
        router.append(LLM(s.fallback_provider, s.fallback_base_url, s.fallback_router_model or s.fallback_model,
                          s.fallback_api_key, 0.0, s.llm_timeout_s, reasoning_effort=s.fallback_reasoning_effort))
    return FallbackLLM(answer), FallbackLLM(router)


def parse_json(text: str) -> dict:
    """Parse a JSON object from model output, tolerating code fences or extra text."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("no JSON object in model output")
    return json.loads(text[start : end + 1])
