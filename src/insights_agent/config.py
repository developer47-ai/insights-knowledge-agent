"""Runtime settings, read from environment variables (or a .env file)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_prefix="", extra="ignore")

    # Where things live
    sources_file: Path = ROOT / "sources.yaml"
    data_dir: Path = ROOT / "data"  # downloads, caches and the built index (not in git)

    # Models, as ordered lists of "provider:model"; the next one is tried when one is
    # rate-limited, overloaded, slow or unreachable. Providers: ollama (local), groq,
    # gemini (Google AI Studio; "gemini:auto" picks the newest Flash models), openai
    # (any OpenAI-compatible endpoint at OPENAI_BASE_URL).
    # "auto": Groq / Gemini models for the keys that are set, then local Ollama
    answer_models: str = "auto"
    router_models: str = "auto"
    # (older setups named these LLM_API_KEY / FALLBACK_API_KEY; both are accepted)
    gemini_api_key: str = Field("", validation_alias=AliasChoices("GEMINI_API_KEY", "LLM_API_KEY"))
    groq_api_key: str = Field("", validation_alias=AliasChoices("GROQ_API_KEY", "FALLBACK_API_KEY"))
    openai_api_key: str = ""
    openai_base_url: str = ""
    ollama_base_url: str = "http://localhost:11434"
    llm_temperature: float = 0.1
    llm_timeout_s: float = 600.0  # local Ollama on CPU can be slow
    api_timeout_s: float = 25.0  # hosted APIs: give up and try the next model after this
    llm_reasoning_effort: str = "low"  # for reasoning models behind hosted APIs

    # Vision model that reads charts during ingestion (Ollama)
    vision_base_url: str = "http://localhost:11434"
    vision_model: str = "qwen3-vl:8b-instruct"
    # "auto": call the vision model when it is reachable, else use cached readings only
    # "cache": only use cached readings; "off": skip chart reading
    vision_mode: str = "auto"
    vision_dpi: int = 110

    # Retrieval models (run in-process with onnxruntime)
    embed_repo: str = "nomic-ai/nomic-embed-text-v1.5"
    embed_file: str = "onnx/model_int8.onnx"
    rerank_repo: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_file: str = "onnx/model_int8.onnx"

    # Retrieval behaviour
    # The cross-encoder reranker is the most CPU-hungry step; on a 0.1-CPU free server it
    # is turned off and the (strong, hosted) answer model gets more candidates instead.
    rerank: bool | None = None  # None: on when the machine has at least one full CPU
    top_children: int = 40  # candidates sent to the reranker (or ranked by fusion alone)
    top_parents: int = 6  # pages/slides/questions given to the answer model
    context_char_budget: int = 14000
    # Below these, the best passage is treated as "not about this question":
    min_relevance: float = -4.0  # reranker logit (rerank on)
    # embedding cosine (rerank off). Only used together with the router saying "out of
    # scope": off-topic test questions score ~0.68, real ones ~0.79-0.82.
    min_similarity: float = 0.70

    # Serving
    host: str = "0.0.0.0"
    port: int = 7860
    # Build the index at startup when it is missing (fetching every file from its source)
    build_on_start: bool = True
    # Optional URL of a vision-cache archive to download before building on start
    vision_cache_url: str = ""

    @property
    def use_reranker(self) -> bool:
        if self.rerank is not None:
            return self.rerank
        from .embeddings import _cpu_budget

        return _cpu_budget() >= 1.0

    @property
    def downloads_dir(self) -> Path:
        return self.data_dir / "downloads"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"


@lru_cache
def get_settings() -> Settings:
    return Settings()
