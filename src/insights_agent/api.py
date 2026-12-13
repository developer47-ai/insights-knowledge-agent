"""Web app: chat API (streamed), source catalog, evidence viewer, and the static UI."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import Agent
from .config import ROOT, get_settings
from .embeddings import Embedder, Reranker
from .index import Index
from .llm import from_settings
from .retrieve import Retriever

log = logging.getLogger("insights_agent.api")
WEB = Path(__file__).parent / "web"
EVAL_RESULTS = ROOT / "eval" / "results" / "latest.json"

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # load (or build) the index in the background so the page can show progress
    threading.Thread(target=_load, daemon=True).start()
    yield


app = FastAPI(title="Insights knowledge agent", docs_url="/api/docs", redoc_url=None, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB), name="static")


class State:
    status = "starting"  # starting | building | ready | error
    message = ""
    agent: Agent | None = None
    index: Index | None = None


state = State()


def _load() -> None:
    s = settings
    try:
        if not Index.exists(s.index_dir):
            if not s.build_on_start:
                raise RuntimeError("no index found; run `insights-ingest` first")
            state.status = "building"
            from . import ingest

            def progress(msg: str) -> None:
                state.message = msg
                log.info(msg)

            ingest.run(s, vision_mode="cache", progress=progress)
        state.message = "Loading the index"
        index = Index(s.index_dir)
        models = s.data_dir / "models"
        reranker = Reranker(s.rerank_repo, s.rerank_file, models) if s.use_reranker else None
        retriever = Retriever(index, Embedder(s.embed_repo, s.embed_file, models), reranker)
        llm, router = from_settings(s)
        state.index = index
        state.agent = Agent(s, index, retriever, llm, router)
        state.status, state.message = "ready", ""
        log.info("ready: %d units, model %s", len(index.units), llm.label)
    except Exception as e:  # noqa: BLE001
        log.exception("startup failed")
        state.status, state.message = "error", str(e)


# --- simple per-client rate limit, to protect a free model quota on a public link ---
_hits: dict[str, deque] = defaultdict(deque)
RATE_LIMIT, RATE_WINDOW = 12, 60.0


def _allow(client: str) -> bool:
    now = time.time()
    q = _hits[client]
    while q and now - q[0] > RATE_WINDOW:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        return False
    q.append(now)
    return True


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=4000)


class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[Turn] = Field(default_factory=list, max_length=12)


@app.get("/")
def home() -> FileResponse:
    return FileResponse(WEB / "index.html")


@app.get("/checks")
def checks_page() -> FileResponse:
    return FileResponse(WEB / "checks.html")


@app.get("/api/status")
def status() -> dict:
    out = {"status": state.status, "message": state.message}
    if state.index is not None:
        out["build"] = state.index.build_info
        out["model"] = state.agent.llm.label if state.agent else ""
    return out


@app.get("/api/sources")
def sources() -> list[dict]:
    if state.index is None:
        raise HTTPException(503, "index not ready")
    keep = ("id", "title", "short_name", "publisher", "year", "format", "kind", "url", "landing_url", "record",
            "file", "doi", "license", "fetched_at", "sha256", "size", "etag", "last_modified", "units",
            "charts_native", "tables", "charts_vision", "about")
    return [{k: c.get(k) for k in keep} for c in state.index.catalog]


@app.get("/api/unit/{unit_id:path}")
def unit(unit_id: str) -> dict:
    if state.index is None:
        raise HTTPException(503, "index not ready")
    u = state.index.units.get(unit_id)
    if u is None:
        raise HTTPException(404, "unknown unit")
    src = state.index.sources[u.source_id]
    return {**u.to_dict(), "source": src["short_name"], "source_title": src["title"], "publisher": src["publisher"],
            "landing_url": src.get("landing_url") or src.get("url")}


@app.get("/api/thumb/{unit_id:path}")
def thumb(unit_id: str) -> FileResponse:
    if state.index is None:
        raise HTTPException(503, "index not ready")
    u = state.index.units.get(unit_id)
    if u is None or not u.has_thumb:
        raise HTTPException(404, "no preview")
    path = settings.index_dir / "thumbs" / f"{u.source_id}_page_{u.loc_num}.jpg"
    if not path.exists():
        raise HTTPException(404, "no preview")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/checks")
def checks() -> JSONResponse:
    if not EVAL_RESULTS.exists():
        raise HTTPException(404, "no evaluation results yet")
    return JSONResponse(json.loads(EVAL_RESULTS.read_text(encoding="utf-8")))


@app.post("/api/chat")
async def chat(body: ChatIn, request: Request) -> StreamingResponse:
    client = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0]
    if not _allow(client):
        raise HTTPException(429, "Too many questions in a minute; please wait a moment.")
    if state.status != "ready" or state.agent is None:
        raise HTTPException(503, state.message or "The app is still starting; try again in a minute.")
    agent = state.agent

    async def events():
        try:
            async for ev in agent.answer(body.question.strip(), [t.model_dump() for t in body.history]):
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            log.exception("chat failed")
            msg = "The answer model is not reachable right now." if "connect" in str(e).lower() else str(e)[:300]
            yield f"data: {json.dumps({'type': 'error', 'text': msg})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    main()
