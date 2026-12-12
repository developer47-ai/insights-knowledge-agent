# Insights knowledge agent – one image that fetches the source files, builds the index
# at startup (reusing cached chart readings and embeddings), and serves the chat app.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    HF_HUB_DISABLE_TELEMETRY=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends fonts-dejavu-core ca-certificates \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

# Run as a non-root user (also what Hugging Face Spaces expects)
RUN useradd -m -u 1000 app
WORKDIR /app
RUN chown app:app /app
USER app

COPY --chown=app:app pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY --chown=app:app src ./src
COPY --chown=app:app sources.yaml ./
COPY --chown=app:app eval ./eval
RUN uv sync --frozen --no-dev

# Bake the two small retrieval models (embeddings 137 MB, reranker 23 MB) into the image
RUN uv run --no-sync python -c "from insights_agent.config import get_settings as g; \
from insights_agent.embeddings import Embedder, Reranker; s = g(); m = s.data_dir / 'models'; \
Embedder(s.embed_repo, s.embed_file, m); Reranker(s.rerank_repo, s.rerank_file, m)"

# Build the index while the image is built: download every file from its source,
# extract it, reuse the chart readings in derived/vision (no vision model on the server),
# embed and index. The running app then starts in seconds.
COPY --chown=app:app derived ./derived
ARG CACHE_BUST=1
RUN uv run --no-sync python -m insights_agent.ingest --vision cache

ENV BUILD_ON_START=true
EXPOSE 7860
CMD ["uv", "run", "--no-sync", "python", "-m", "insights_agent.api"]
