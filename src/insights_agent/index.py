"""Turn extracted units into a searchable index, and load it back.

Search runs over small passages (a few paragraphs, or one chart), but answers are
written from whole units (the full slide / page / question), so the answer model sees
the surrounding context and the citation points to a place a person can open.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .embeddings import Embedder
from .models import Passage, SourceInfo, Unit

log = logging.getLogger(__name__)

TARGET_CHARS = 900
MAX_TABLE_ROWS = 30


def _header(src: SourceInfo, u: Unit) -> str:
    bits = [src.short_name, u.label]
    if u.section:
        bits.append(u.section)
    if u.title and u.title not in u.section:
        bits.append(u.title)
    return " | ".join(bits)


def _split_text(text: str) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n(?=[•\-–]\s)", text) if p.strip()]
    if len(paras) <= 1:
        paras = [ln for ln in text.split("\n") if ln.strip()]
    out, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) > TARGET_CHARS:
            out.append(cur)
            cur = ""
        cur = f"{cur}\n{p}" if cur else p
    if cur:
        out.append(cur)
    # merge a short tail into the previous piece
    if len(out) > 1 and len(out[-1]) < 200:
        tail = out.pop()
        out[-1] += "\n" + tail
    return out


def _split_table(md: str) -> list[str]:
    lines = md.strip().splitlines()
    head = [ln for ln in lines[:2] if ln.startswith("|")]
    body = lines[len(head):]
    rest = [ln for ln in body if not ln.startswith("|")]
    rows = [ln for ln in body if ln.startswith("|")]
    if len(rows) <= MAX_TABLE_ROWS:
        return [md]
    parts = []
    for i in range(0, len(rows), MAX_TABLE_ROWS):
        parts.append("\n".join(head + rows[i : i + MAX_TABLE_ROWS] + (rest if i + MAX_TABLE_ROWS >= len(rows) else [])))
    return parts


def make_passages(src: SourceInfo, units: list[Unit]) -> list[Passage]:
    out: list[Passage] = []
    for u in units:
        head = _header(src, u)
        for i, piece in enumerate(_split_text(u.text) if u.text.strip() else []):
            out.append(Passage(id=f"{u.id}#t{i}", unit_id=u.id, source_id=src.id, text=f"{head}\n{piece}"))
        for ci, c in enumerate(u.charts):
            for pi, part in enumerate(_split_table(c.markdown)):
                out.append(
                    Passage(
                        id=f"{u.id}#c{ci}.{pi}",
                        unit_id=u.id,
                        source_id=src.id,
                        text=f"{head}\nChart: {c.title}\n{part}",
                        kind="chart",
                    )
                )
        if not u.text.strip() and not u.charts and u.title:
            out.append(Passage(id=f"{u.id}#t0", unit_id=u.id, source_id=src.id, text=head))
    return out


def topics_for(units: list[Unit], limit: int = 60) -> list[str]:
    """Section names and titles, used to describe a file to the router."""
    seen, out = set(), []
    for u in units:
        for t in (u.section, u.title):
            t = " ".join((t or "").split())[:90]
            if t and len(t) > 3 and t.lower() not in seen:
                seen.add(t.lower())
                out.append(t)
    return out[:limit]


def save_index(
    index_dir: Path,
    sources: list[SourceInfo],
    units: list[Unit],
    passages: list[Passage],
    vectors: np.ndarray,
    build_info: dict,
) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    tmp = index_dir / "tmp"
    tmp.mkdir(exist_ok=True)
    with (tmp / "units.jsonl").open("w", encoding="utf-8") as f:
        for u in units:
            f.write(json.dumps(u.to_dict(), ensure_ascii=False) + "\n")
    with (tmp / "passages.jsonl").open("w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")
    np.save(tmp / "vectors.npy", vectors.astype(np.float16))
    catalog = []
    for s in sources:
        su = [u for u in units if u.source_id == s.id]
        catalog.append(
            {
                **s.to_dict(),
                "units": len(su),
                "charts_native": sum(1 for u in su for c in u.charts if c.provenance == "native"),
                "tables": sum(1 for u in su for c in u.charts if c.provenance == "table"),
                "charts_vision": sum(1 for u in su for c in u.charts if c.provenance == "vision"),
                "topics": topics_for(su),
            }
        )
    (tmp / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=1), encoding="utf-8")
    info = {**build_info, "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "units": len(units), "passages": len(passages)}
    (tmp / "build_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    for f in tmp.iterdir():
        f.replace(index_dir / f.name)
    tmp.rmdir()


def build_vectors(embedder: Embedder, passages: list[Passage], cache_dir: Path) -> np.ndarray:
    """Embed passages, reusing vectors for text that was embedded before."""
    import hashlib

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"embeddings-{hashlib.md5(embedder.name.encode()).hexdigest()[:8]}.npz"
    cache: dict[str, np.ndarray] = {}
    if cache_file.exists():
        z = np.load(cache_file)
        cache = dict(zip(z["keys"].tolist(), z["vecs"]))
    keys = [hashlib.sha1(p.text.encode()).hexdigest() for p in passages]
    todo = [i for i, k in enumerate(keys) if k not in cache]
    if todo:
        log.info("embedding %d new passages (%d cached)", len(todo), len(passages) - len(todo))
        vecs = embedder.embed_documents([passages[i].text for i in todo])
        for i, v in zip(todo, vecs):
            cache[keys[i]] = v
        np.savez(cache_file, keys=np.array(list(cache)), vecs=np.stack(list(cache.values())))
    return np.stack([cache[k] for k in keys]).astype(np.float32)


class Index:
    def __init__(self, index_dir: Path):
        self.dir = index_dir
        self.units = {}
        with (index_dir / "units.jsonl").open(encoding="utf-8") as f:
            for line in f:
                u = Unit.from_dict(json.loads(line))
                self.units[u.id] = u
        self.passages: list[Passage] = []
        with (index_dir / "passages.jsonl").open(encoding="utf-8") as f:
            for line in f:
                self.passages.append(Passage(**json.loads(line)))
        self.vectors = np.load(index_dir / "vectors.npy").astype(np.float32)
        self.catalog = json.loads((index_dir / "catalog.json").read_text(encoding="utf-8"))
        self.sources = {c["id"]: c for c in self.catalog}
        self.build_info = json.loads((index_dir / "build_info.json").read_text(encoding="utf-8"))

    @staticmethod
    def exists(index_dir: Path) -> bool:
        return all((index_dir / f).exists() for f in ("units.jsonl", "passages.jsonl", "vectors.npy", "catalog.json"))
