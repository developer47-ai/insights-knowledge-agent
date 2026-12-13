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
                 reasoning_effort: str = "", vendor: str = ""):
        self.provider = provider
        self.vendor = vendor or provider  # who serves it (groq, gemini, ollama), for labels
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = httpx.Timeout(timeout_s, connect=15)
        self.num_ctx = num_ctx
        self.reasoning_effort = reasoning_effort  # e.g. "low" for reasoning models behind an OpenAI API

    @property
    def label(self) -> str:
        return f"{self.model} ({self.vendor})"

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


def pick_models(base_url: str, api_key: str) -> list[str]:
    """For gemini:auto: the newest stable Gemini Flash model, then the newest Flash-Lite.

    Model names change often (previews, retirements), so the app asks the API which
    models exist instead of hard-coding one. The Lite model is a backup: on the free
    tier, the newest full models are often overloaded right after release.
    """
    best = pick_model(base_url, api_key)
    lite = pick_model(base_url, api_key, lite=True)
    return list(dict.fromkeys(m for m in (best, lite) if m))


def pick_model(base_url: str, api_key: str, lite: bool = False) -> str:
    """Newest stable Gemini Flash (or Flash-Lite) model the key can use."""
    import re

    r = httpx.get(f"{base_url.rstrip('/')}/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=20)
    r.raise_for_status()
    ids = [m["id"].removeprefix("models/") for m in r.json().get("data", [])]
    skip = ("image", "tts", "audio", "live", "embedding", "vision", "learnlm", "robotics", "omni")
    flash = [i for i in ids if "gemini" in i and "flash" in i and not any(s in i for s in skip)
             and (("lite" in i) == lite) and "latest" not in i]

    def key(i: str):
        v = re.search(r"gemini-(\d+(?:\.\d+)?)", i)
        stable = not any(t in i for t in ("preview", "exp"))
        return (stable, float(v.group(1)) if v else 0.0, -len(i))

    if not flash:
        if lite:
            return ""
        raise LLMError(f"no Gemini Flash model available to this key; models: {ids[:20]}")
    choice = max(flash, key=key)
    log.info("gemini:auto -> %s", choice)
    return choice


HOSTED = {  # provider -> (OpenAI-compatible base URL, settings attribute holding its key)
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini_api_key"),
    "groq": ("https://api.groq.com/openai/v1", "groq_api_key"),
    "openai": ("", "openai_api_key"),  # base URL from OPENAI_BASE_URL
}


def build_chain(spec: str, s, temperature: float) -> list[LLM]:
    """Turn "groq:openai/gpt-oss-120b,gemini:auto,ollama:qwen3.5:9b" into models.

    Providers without a key are skipped (with a log line), so the same list works
    locally and on a server that only has some of the keys.
    """
    chain: list[LLM] = []
    for item in (x.strip() for x in spec.split(",")):
        if not item:
            continue
        provider, _, model = item.partition(":")  # split on the first colon only
        if provider == "ollama":
            chain.append(LLM("ollama", s.ollama_base_url, model, "", temperature, s.llm_timeout_s))
            continue
        if provider not in HOSTED:
            raise ValueError(f"unknown provider {provider!r} in {item!r}")
        base, key_attr = HOSTED[provider]
        base = base or s.openai_base_url
        key = getattr(s, key_attr)
        if not key:
            log.warning("skipping %s: %s is not set", item, key_attr.upper())
            continue
        names = [model]
        if provider == "gemini" and model == "auto":
            try:
                names = pick_models(base, key)
            except Exception as e:  # noqa: BLE001
                log.warning("gemini:auto failed (%s); skipping", e)
                continue
        for name in names:
            chain.append(LLM("openai", base, name, key, temperature, s.api_timeout_s,
                             reasoning_effort=s.llm_reasoning_effort, vendor=provider))
    return chain


def default_chains(s) -> tuple[str, str]:
    """ANSWER_MODELS / ROUTER_MODELS = auto: hosted models for the keys that are set
    (in the order measured best on the free tiers), with local Ollama last."""
    answer, router = [], []
    if s.groq_api_key:
        answer.append("groq:openai/gpt-oss-120b")
        router.append("groq:openai/gpt-oss-20b")
    if s.gemini_api_key:
        answer.append("gemini:gemini-3.5-flash-lite")
        router.append("gemini:gemini-3.5-flash-lite")
    if s.groq_api_key:
        answer.append("groq:qwen/qwen3.8-27b")
    answer.append("ollama:qwen3.5:9b")
    router.append("ollama:qwen3.5:9b")
    return ",".join(answer), ",".join(router)


def from_settings(s) -> tuple[FallbackLLM, FallbackLLM]:
    """Build the (answer, router) model chains from ANSWER_MODELS / ROUTER_MODELS."""
    auto_answer, auto_router = default_chains(s)
    answer_spec = auto_answer if s.answer_models.strip() in ("", "auto") else s.answer_models
    router_spec = auto_router if s.router_models.strip() in ("", "auto") else s.router_models
    answer = build_chain(answer_spec, s, s.llm_temperature)
    router = build_chain(router_spec, s, 0.0)
    if not answer:
        raise LLMError(f"no usable answer model in ANSWER_MODELS={answer_spec!r} (missing API keys?)")
    return FallbackLLM(answer), FallbackLLM(router or answer)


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
