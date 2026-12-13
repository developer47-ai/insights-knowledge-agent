"""Hybrid retrieval: keyword (BM25) + meaning (embeddings), fused, then reranked.

Keyword search catches exact terms that questions about survey data hinge on
(country names, "TikTok", "Q16", percentages); embeddings catch paraphrases
("where do young people get news" ~ "main source of news by age"). A cross-encoder
reranker then reads each candidate together with the question and scores relevance.
Passage scores roll up to their unit (slide / page / question), which is what the
answer model reads and what citations point to.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

from .embeddings import Embedder, Reranker
from .index import Index
from .models import Passage, Unit

STOP = set(
    "a an and are as at be by did do does for from had has have how i if in into is it its of on or "
    "that the their them there these they this to was were what when where which who why will with "
    "would you your about than then so such can could should most more much many any some".split()
)
TOKEN = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*%?")


def tokenize(text: str) -> list[str]:
    toks = TOKEN.findall(text.lower().replace("’", "'"))
    return [t for t in toks if t not in STOP and len(t) > 1 or t.isdigit()]


@dataclass
class UnitHit:
    unit: Unit
    score: float  # best passage score, including the router's boost
    raw: float = float("-inf")  # best passage score without the boost
    passages: list[tuple[Passage, float]] = field(default_factory=list)


@dataclass
class SearchResult:
    hits: list[UnitHit]
    source_scores: dict[str, float]  # relevance mass per source (for routing/debug)
    top_score: float


class Retriever:
    def __init__(self, index: Index, embedder: Embedder, reranker: Reranker | None):
        self.index = index
        self.embedder = embedder
        self.reranker = reranker  # None: rank by fusion only (small servers)
        self.bm25 = BM25Okapi([tokenize(p.text) for p in index.passages])
        self.source_of = np.array([p.source_id for p in index.passages])

    def search(
        self,
        query: str,
        sources: list[str] | None = None,
        boost: dict[str, float] | None = None,
        k_candidates: int = 40,
        k_units: int = 6,
        per_source_min: int = 0,
    ) -> SearchResult:
        n = len(self.index.passages)
        mask = np.ones(n, dtype=bool) if not sources else np.isin(self.source_of, sources)
        if not mask.any():
            mask[:] = True

        dense = self.index.vectors @ self.embedder.embed_query(query)
        sparse = self.bm25.get_scores(tokenize(query))
        dense[~mask] = -np.inf
        sparse[~mask] = -np.inf

        # Reciprocal rank fusion of the two rankings
        rrf = np.zeros(n)
        for scores in (dense, sparse):
            order = np.argsort(-scores)[:k_candidates * 2]
            for rank, i in enumerate(order):
                if np.isfinite(scores[i]):
                    rrf[i] += 1.0 / (60 + rank)
        cand = [i for i in np.argsort(-rrf)[:k_candidates] if rrf[i] > 0]
        if not cand:
            return SearchResult([], {}, float("-inf"))

        boost = boost or {}
        if self.reranker is not None:
            rr = self.reranker.score(query, [self.index.passages[i].text for i in cand])
            top = float(max(rr))
        else:
            # fusion score, scaled so a routed file's boost has a similar effect
            rr = np.array([rrf[i] * 100 for i in cand])
            top = float(max(dense[i] for i in cand))  # best cosine similarity, for the relevance gate
        by_unit: dict[str, UnitHit] = {}
        source_mass: dict[str, float] = {}
        for i, s in zip(cand, rr):
            p = self.index.passages[i]
            s = float(s)
            source_mass[p.source_id] = source_mass.get(p.source_id, 0.0) + float(np.exp(min(s, 10)))
            routed = boost.get(p.source_id, 0.0)
            adj = s + routed if self.reranker is not None else s * (1 + 0.25 * routed)
            h = by_unit.get(p.unit_id)
            if h is None:
                h = by_unit[p.unit_id] = UnitHit(self.index.units[p.unit_id], adj)
            h.score = max(h.score, adj)
            h.raw = max(h.raw, s)
            h.passages.append((p, s))
        ranked = sorted(by_unit.values(), key=lambda h: -h.score)
        for h in ranked:
            h.passages.sort(key=lambda t: -t[1])

        picked = ranked[:k_units]
        # The router's boost must not be able to hide the best matches from other files:
        # keep the last two places for the best units by unboosted score.
        if boost and k_units > 2:
            picked = ranked[: k_units - 2]
            for h in sorted(by_unit.values(), key=lambda h: -h.raw):
                if len(picked) >= k_units:
                    break
                if h not in picked:
                    picked.append(h)
        # make sure each requested source is represented (comparison questions)
        if per_source_min and sources and len(sources) > 1:
            for sid in sources:
                have = sum(1 for h in picked if h.unit.source_id == sid)
                extra = [h for h in ranked if h.unit.source_id == sid and h not in picked][: max(0, per_source_min - have)]
                picked += extra
            picked.sort(key=lambda h: -h.score)

        return SearchResult(picked, source_mass, top)
