"""The knowledge agent: route -> retrieve -> answer with citations -> check the answer.

1. Route: a small LLM call reads the question and a catalog of the files (what each
   holds, its sections and chart titles) and picks the file(s) likely to answer it,
   rewriting follow-up questions so they stand alone.
2. Retrieve: hybrid search over all files, with the routed files boosted (not
   filtered, so a routing mistake does not hide the answer).
3. Answer: the model sees only the retrieved slides/pages/questions, numbered, and
   must cite them; if they do not hold the answer it must say so.
4. Check: every number in the answer is looked up in the sources it cites. Numbers that
   cannot be found are flagged to the user.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

from .config import Settings
from .extract.vision import numbers_in
from .index import Index
from .llm import LLM, parse_json
from .models import Unit
from .retrieve import Retriever, UnitHit

log = logging.getLogger(__name__)

NOT_FOUND = "NOT_FOUND"
ROUTE_BOOST = 2.0

ROUTER_PROMPT = """You decide which files can answer a colleague's question. The assistant may ONLY use these files:

{catalog}

{history}Question: {question}

Reply with a JSON object:
{{"standalone_question": "the question rewritten to stand alone (resolve 'it', 'and in the UK?' etc. from the conversation)",
  "sources": ["ids of the files most likely to hold the answer, most likely first; list several only if the question needs them (e.g. a comparison). Pick a file about one country (e.g. Georgia) only when the question is about that country."],
  "search_query": "keywords for searching the files, including the terms a research report would use (e.g. 'sample size' for 'how many people were surveyed', 'weekly reach' for 'how many use')",
  "in_scope": true or false (false only if the question has nothing to do with what these files cover)}}"""

ANSWER_SYSTEM = """You are the insights team's knowledge assistant. Colleagues (often in marketing) ask about news and media research.

Answer ONLY from the numbered sources in the user message. Rules:
- Every sentence with a fact or number ends with its citation(s) in plain square brackets, exactly like [1] or [2][3]. Use no other citation style (no 【】, no line references).
- Copy numbers exactly as written in the sources, with their unit, and say what they refer to (year, country, age group, base) when the source says so.
- Different figures for the same measure usually come from different countries, groups or samples (e.g. one slide global, another for the USA). Say which country or group each figure is for, using the source's title and text; if the question names no country, lead with the global or overall figure.
- Name the publication a finding comes from, using the name in that source's header line (each source header starts with the publication's name). Never attribute a finding to a different publication.
- Sources marked "approximate" were read from a chart image by an AI model: say the figure is approximate.
- Never use outside knowledge, even if you know the answer. Do not guess or extrapolate, and do not add general commentary or context ("this reflects a broader shift...") that the sources don't state.
- If the sources do not contain the answer, reply with exactly "NOT_FOUND:" followed by one sentence saying what the files do cover that is closest. Do not answer from memory.
- If the sources answer only part of the question, answer that part and say plainly which part the files do not cover.
- Be concise: a direct answer first, then up to 5 short bullets or a small table if it helps. No preamble."""


FILES_LINE = (
    "the Reuters Institute's **Digital News Report 2026** (slides) and **Journalism and Technology "
    "Trends and Predictions 2026**, and CRRC-Georgia's **Georgia Media Consumption Survey 2024** "
    "(report and questionnaire)"
)
SMALL_TALK_REPLIES = {
    "greeting": (
        "Hi! I'm the insights team's knowledge assistant. I answer questions using four research files: "
        f"{FILES_LINE}. Every figure comes with its source, and I'll tell you when the files don't cover "
        "something.\n\nWhat would you like to know? For example: *How many people use AI chatbots for news each week?*"
    ),
    "help": (
        f"I answer questions using four research files: {FILES_LINE}.\n\n"
        "- **News use and trust worldwide:** sources of news, social and video platforms, AI chatbots, "
        "creators, trust, news avoidance, paying for news (Digital News Report 2026)\n"
        "- **What news leaders expect for 2026:** search traffic, AI in newsrooms, revenue, platforms "
        "(Trends and Predictions 2026)\n"
        "- **Media use in Georgia:** TV and online sources, trust, political influence, the survey's exact "
        "questions (Georgia Media Consumption Survey 2024)\n\n"
        "Ask in your own words. Each answer links to the slide, page or question it came from."
    ),
    "thanks": "You're welcome! Ask me anything else about the research files.",
    "bye": "Goodbye! Come back any time you need a figure from the research.",
}
_SMALL_TALK = [
    ("greeting", r"(hi+|hello+|hey+|hiya|yo|howdy|greetings|namaste|hola|good (morning|afternoon|evening|day))"
                 r"( there| team| bot)?( how are you( doing)?)?"),
    ("greeting", r"how are you( doing| today)?"),
    ("help", r"(help|what can you do|what do you do|who are you|what are you|how does this work|"
             r"what (files|documents|data|sources) (do you have|can you use|do you use)|what do you know( about)?)"),
    ("thanks", r"(thanks?( you)?( so much| a lot)?|thx|ty|cheers|great|perfect|ok(ay)?|cool|nice|awesome)"
               r"( thanks?( you)?)?"),
    ("bye", r"(bye|goodbye|see you|see ya|that'?s all)"),
]


def small_talk(message: str) -> str | None:
    """'greeting' / 'help' / 'thanks' / 'bye' if the whole message is small talk, else None.

    Only short messages that are entirely small talk qualify: "hi" is small talk,
    "hi, how many people use TikTok for news?" is a question.
    """
    text = re.sub(r"[^\w\s']", " ", message.lower()).strip()
    text = re.sub(r"\s+", " ", text)
    if not text or len(text.split()) > 8:
        return None
    for kind, pattern in _SMALL_TALK:
        if re.fullmatch(pattern, text):
            return kind
    return None


@dataclass
class Route:
    question: str
    sources: list[str]
    search_query: str
    in_scope: bool
    method: str  # "llm" or "fallback"


def _catalog_text(index: Index) -> str:
    lines = []
    for c in index.catalog:
        topics = "; ".join(c.get("topics", [])[:25])
        lines.append(
            f"[{c['id']}] {c['title']} — {c['publisher']}, {c['year']} ({c['format'].upper()}).\n"
            f"  What it holds: {c['about']}\n  Sections and titles include: {topics}"
        )
    return "\n\n".join(lines)


def _history_text(history: list[dict]) -> str:
    if not history:
        return ""
    turns = []
    for h in history[-6:]:
        role = "Colleague" if h.get("role") == "user" else "Assistant"
        turns.append(f"{role}: {' '.join(str(h.get('content', '')).split())[:400]}")
    return "Conversation so far:\n" + "\n".join(turns) + "\n\n"


def _passage_order(pid: str) -> tuple:
    """'x:page:6#t3' -> (0, 3); 'x:page:6#c1.0' -> (1, 1, 0): text first, then charts."""
    tail = pid.rsplit("#", 1)[-1]
    nums = tuple(int(n) for n in re.findall(r"\d+", tail))
    return (0 if tail.startswith("t") else 1, *nums)


def unit_context(u: Unit, src: dict, max_chars: int, matched=None) -> str:
    """A unit as the answer model sees it: a header naming the source, then its content.

    If the whole unit doesn't fit, the passages that matched the question come first
    (in page order), so a long page is never cut before the sentence that answers.
    """
    head = f"{src['short_name']} — {src['publisher']} — {u.label}"
    if u.section:
        head += f" — section: {u.section}"
    body = u.full_text()
    if len(body) > max_chars:
        if matched:
            pieces, used = [], 0
            ranked = [p for p, _s in matched]
            for p in ranked:  # best-scoring first, until the budget is spent
                piece = p.text.split("\n", 1)[-1]
                if used + len(piece) > max_chars and pieces:
                    break
                pieces.append((p.id, piece))
                used += len(piece)
            pieces.sort(key=lambda t: _passage_order(t[0]))  # back into document order
            body = "\n[...]\n".join(piece for _id, piece in pieces) + "\n[...]"
        else:
            body = body[:max_chars].rsplit("\n", 1)[0] + "\n[...]"
    return f"{head}\n{body}"


_CITE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
# Some models (e.g. gpt-oss) cite like 【5】 or 【1†L62-L66】 despite instructions
_ALT_CITE = re.compile(r"【\s*(\d+)[^】]*】")


def normalize_citations(text: str) -> str:
    return _ALT_CITE.sub(lambda m: f"[{m.group(1)}]", text)


def cited_numbers(answer: str) -> set[int]:
    out = set()
    for m in _CITE.finditer(answer):
        out.update(int(x) for x in re.split(r"[,;]\s*", m.group(1)))
    return out


def check_answer(answer: str, units: list[Unit], names: tuple[str, ...] = ()) -> dict:
    """Look up every number in the answer in the sources it cites.

    A sentence's numbers are checked against the sources cited in that sentence (or,
    if it has no citation, against all sources given to the model). Numbers in the
    publications' names ("... Report 2026") count as known. Statements without any
    citation are counted too, since their content can't be traced to a source.
    """
    texts = {i + 1: u.full_text() + " " + u.title for i, u in enumerate(units)}
    known = numbers_in(" ".join(names))
    nums_by_src = {i: numbers_in(t) | known for i, t in texts.items()}
    all_nums = set().union(*nums_by_src.values()) if nums_by_src else set()
    # "... each week. [1]" -> "... each week [1]." so a citation stays with its sentence
    norm = re.sub(r"([.!?])\s*((?:\[\d+(?:\s*[,;]\s*\d+)*\]\s*)+)", lambda m: f" {m.group(2).strip()}{m.group(1)} ", answer)
    sentences = re.split(r"(?<=[.!?])\s+|\n+", norm)
    total, supported, unsupported, uncited = 0, 0, [], 0
    uncited_statements = []
    for s in sentences:
        cites = {int(x) for m in _CITE.finditer(s) for x in re.split(r"[,;]\s*", m.group(1))}
        plain = _CITE.sub(" ", s)
        words = re.findall(r"[A-Za-z]{2,}", plain)
        # a statement: a real sentence (not a heading, label or lead-in ending in ":")
        if not cites and len(words) >= 6 and not plain.strip().endswith(":"):
            uncited_statements.append(" ".join(plain.split())[:200])
        nums = numbers_in(plain)
        if not nums:
            continue
        if not cites:
            uncited += 1
        pool = set().union(*(nums_by_src.get(c, set()) for c in cites)) if cites else all_nums
        for n in nums:
            total += 1
            if n in pool:
                supported += 1
            else:
                unsupported.append({"number": n, "sentence": plain.strip()[:200]})
    bad_refs = sorted(c for c in cited_numbers(answer) if c not in texts)
    return {
        "numbers": total,
        "supported": supported,
        "unsupported": unsupported,
        "uncited_sentences_with_numbers": uncited,
        "uncited_statements": uncited_statements,
        "invalid_citations": bad_refs,
    }


class Agent:
    def __init__(self, settings: Settings, index: Index, retriever: Retriever, llm: LLM, router_llm: LLM | None = None):
        self.s = settings
        self.index = index
        self.retriever = retriever
        self.llm = llm
        self.router_llm = router_llm or llm
        self.catalog_text = _catalog_text(index)

    async def route(self, question: str, history: list[dict]) -> Route:
        prompt = ROUTER_PROMPT.format(catalog=self.catalog_text, history=_history_text(history), question=question)
        try:
            raw = await self.router_llm.complete([{"role": "user", "content": prompt}], json_mode=True, max_tokens=1200)
            d = parse_json(raw)
            srcs = [s for s in d.get("sources", []) if s in self.index.sources]
            return Route(
                question=str(d.get("standalone_question") or question).strip() or question,
                sources=srcs,
                search_query=str(d.get("search_query") or "").strip(),
                in_scope=bool(d.get("in_scope", True)),
                method="llm",
            )
        except Exception as e:  # noqa: BLE001
            log.warning("router failed (%s); searching all files", e)
            return Route(question, [], "", True, "fallback")

    def retrieve(self, route: Route, question: str):
        boost = {s: ROUTE_BOOST for s in route.sources}
        q = question if not route.search_query else f"{question} {route.search_query}"
        return self.retriever.search(
            q,
            boost=boost,
            k_candidates=self.s.top_children,
            k_units=self.s.top_parents,
            sources=None,
            per_source_min=0,
        )

    def build_context(self, hits: list[UnitHit]) -> tuple[str, list[Unit]]:
        budget = self.s.context_char_budget
        per = max(1500, budget // max(1, len(hits)))
        blocks, units = [], []
        for i, h in enumerate(hits, start=1):
            src = self.index.sources[h.unit.source_id]
            blocks.append(f"[{i}] {unit_context(h.unit, src, per, h.passages)}")
            units.append(h.unit)
        return "\n\n".join(blocks), units

    def evidence(self, hits: list[UnitHit]) -> list[dict]:
        out = []
        for i, h in enumerate(hits, start=1):
            u = h.unit
            src = self.index.sources[u.source_id]
            best = h.passages[0][0].text.split("\n", 1)[-1] if h.passages else u.text[:400]
            out.append(
                {
                    "n": i,
                    "unit_id": u.id,
                    "source_id": u.source_id,
                    "source": src["short_name"],
                    "source_title": src["title"],
                    "publisher": src["publisher"],
                    "year": src["year"],
                    "label": u.label,
                    "section": u.section,
                    "title": u.title,
                    "excerpt": best[:700],
                    "open_url": u.open_url or src.get("landing_url") or src.get("url"),
                    "landing_url": src.get("landing_url") or src.get("url"),
                    "has_thumb": u.has_thumb,
                    "chart_provenance": sorted({c.provenance for c in u.charts}),
                    "score": round(h.score, 2),
                }
            )
        return out

    async def answer(self, question: str, history: list[dict] | None = None) -> AsyncIterator[dict]:
        history = history or []
        t0 = time.time()
        kind = small_talk(question)
        if kind:  # a fixed, fact-free reply: nothing to look up, nothing to cite
            yield {"type": "token", "text": SMALL_TALK_REPLIES[kind]}
            yield {"type": "done", "answerable": True, "kind": "small_talk", "check": None, "cited": [],
                   "timing": {"total_s": round(time.time() - t0, 2)}, "top_score": 0.0, "model": ""}
            return
        yield {"type": "status", "text": "Working out which files can answer this"}
        route = await self.route(question, history)
        # The router's rewrite is only needed to resolve follow-ups ("and in the UK?");
        # a first question is searched and answered exactly as the colleague asked it.
        asked = route.question if history else question
        t_route = time.time()
        yield {
            "type": "route",
            "sources": [{"id": s, "name": self.index.sources[s]["short_name"]} for s in route.sources],
            "question": asked,
            "method": route.method,
            "in_scope": route.in_scope,
        }
        yield {"type": "status", "text": "Searching the files"}
        res = self.retrieve(route, asked)
        t_search = time.time()
        hits = res.hits
        threshold = self.s.min_relevance if self.retriever.reranker is not None else self.s.min_similarity
        low = (not hits) or res.top_score < threshold
        if not hits or (low and not route.in_scope):
            yield {"type": "sources", "items": self.evidence(hits[:3])}
            yield {
                "type": "not_found",
                "text": "I could not find this in the files. They cover news use and trust (Digital News Report 2026), "
                "news leaders' expectations for 2026 (Trends and Predictions), and media use in Georgia (survey report "
                "and questionnaire).",
            }
            yield {"type": "done", "answerable": False, "check": None,
                   "timing": {"route_s": round(t_route - t0, 2), "search_s": round(t_search - t_route, 2), "total_s": round(time.time() - t0, 2)},
                   "top_score": res.top_score, "model": self.llm.label}
            return

        context, units = self.build_context(hits)
        yield {"type": "sources", "items": self.evidence(hits)}
        yield {"type": "status", "text": "Writing the answer"}
        messages = [
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": f"SOURCES\n\n{context}\n\nQUESTION: {asked}"},
        ]
        # Hold back the first characters until we know whether the model is refusing
        # (it may write the marker in bold, e.g. "**NOT_FOUND:**").
        def head(s: str) -> str:
            return s.lstrip(" \n\t*_`#>")

        full, buffer, decided, not_found = "", "", False, False
        # generous limit: reasoning models spend part of it thinking before they answer
        async for piece in self.llm.stream(messages, max_tokens=2500):
            full += piece
            if not decided:
                buffer += piece
                h = head(buffer)
                if len(h) >= len(NOT_FOUND) or not NOT_FOUND.startswith(h[: len(NOT_FOUND)]):
                    decided = True
                    not_found = h.startswith(NOT_FOUND)
                    if not not_found:
                        yield {"type": "token", "text": buffer}
                continue
            if not not_found:
                yield {"type": "token", "text": piece}
        if not decided:
            not_found = head(full).startswith(NOT_FOUND)
            if not not_found and full:
                yield {"type": "token", "text": full}
        t_answer = time.time()
        timing = {
            "route_s": round(t_route - t0, 2),
            "search_s": round(t_search - t_route, 2),
            "answer_s": round(t_answer - t_search, 2),
            "total_s": round(t_answer - t0, 2),
        }
        if not_found:
            reason = head(full)[len(NOT_FOUND):].lstrip(" :*_").strip()
            yield {"type": "not_found", "text": "I could not find this in the files. " + reason}
            yield {"type": "done", "answerable": False, "check": None, "timing": timing,
                   "top_score": res.top_score, "model": self.llm.label}
            return
        full = normalize_citations(full)
        names = tuple(f"{c['title']} {c['short_name']}" for c in self.index.catalog)
        check = check_answer(full, units, names)
        yield {
            "type": "done",
            "answerable": True,
            "cited": sorted(cited_numbers(full)),
            "check": check,
            "timing": timing,
            "top_score": res.top_score,
            "model": self.llm.label,
            "answer": full,
        }
