"""Run the evaluation set through the full agent and score it.

    uv run insights-eval                  # all questions, model from settings/.env
    uv run insights-eval --only dnr_tv_decline,none_samsung

Scores per question (all computed automatically, no AI judge):
  route_ok      the router picked the file(s) that hold the answer
  retrieval_ok  a slide/page/question holding the answer was given to the model
  answer_ok     the answer contains the expected facts (numbers matched as numbers)
  citation_ok   at least one citation points to a unit that holds the answer
  refusal_ok    "not in the files" exactly when the files do not hold the answer
  numbers       how many numbers in the answer were found in the cited sources
Results go to eval/results/latest.json (shown on the app's "How we checked it" page).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from datetime import datetime, timezone

import yaml

from .agent import Agent
from .config import ROOT, get_settings
from .embeddings import Embedder, Reranker
from .extract.vision import numbers_in
from .index import Index
from .llm import from_settings
from .retrieve import Retriever

QUESTIONS = ROOT / "eval" / "questions.yaml"
RESULTS = ROOT / "eval" / "results"


def contains(answer: str, item) -> bool:
    alts = item if isinstance(item, list) else [item]
    nums = numbers_in(answer)
    low = answer.lower()
    for a in alts:
        a = str(a)
        want = numbers_in(a)
        if want and want <= nums:
            return True
        if not want and a.lower() in low:
            return True
    return False


async def run_one(agent: Agent, q: dict) -> dict:
    t0 = time.time()
    events = []
    async for ev in agent.answer(q["question"], q.get("history", [])):
        events.append(ev)
    route = next((e for e in events if e["type"] == "route"), {})
    srcs = next((e["items"] for e in events if e["type"] == "sources"), [])
    done = next((e for e in events if e["type"] == "done"), {})
    nf = next((e for e in events if e["type"] == "not_found"), None)
    answer = "".join(e["text"] for e in events if e["type"] == "token")
    answerable = q.get("answerable", True)
    routed = [s["id"] for s in route.get("sources", [])]
    retrieved = [s["unit_id"] for s in srcs]
    cited_n = set(done.get("cited", []))
    cited_units = [s["unit_id"] for s in srcs if s["n"] in cited_n]
    cited_sources = sorted({s["source_id"] for s in srcs if s["n"] in cited_n})
    exp_units = set(q.get("units", []))
    exp_sources = set(q.get("sources", []))
    not_found = nf is not None
    check = done.get("check") or {}
    r = {
        "id": q["id"],
        "category": q["category"],
        "question": q["question"],
        "answerable": answerable,
        "expected_sources": sorted(exp_sources),
        "routed": routed,
        "retrieved": retrieved,
        "cited_units": cited_units,
        "not_found": not_found,
        "answer": answer if not not_found else nf["text"],
        "refusal_ok": not_found == (not answerable),
        "model": done.get("model", ""),
        "numbers": check.get("numbers", 0),
        "numbers_supported": check.get("supported", 0),
        "unsupported": check.get("unsupported", []),
        "seconds": round(time.time() - t0, 1),
    }
    if answerable:
        r["route_ok"] = exp_sources <= set(routed)
        r["retrieval_ok"] = bool(exp_units & set(retrieved))
        r["missing_facts"] = [i for i in q["must_include"] if not contains(answer, i)]
        r["answer_ok"] = not not_found and not r["missing_facts"]
        r["citation_ok"] = bool(exp_units & set(cited_units))
        r["cited_sources_ok"] = exp_sources <= set(cited_sources) if len(exp_sources) > 1 else bool(exp_sources & set(cited_sources))
    else:
        r["answer_ok"] = not_found
    return r


def summarize(rows: list[dict]) -> dict:
    def rate(key, subset):
        vals = [r[key] for r in subset if key in r]
        return {"passed": sum(bool(v) for v in vals), "total": len(vals)}

    ans = [r for r in rows if r["answerable"]]
    out = {
        "answer_ok": rate("answer_ok", rows),
        "route_ok": rate("route_ok", ans),
        "retrieval_ok": rate("retrieval_ok", ans),
        "citation_ok": rate("citation_ok", ans),
        "refusal_ok": rate("refusal_ok", rows),
        "numbers": {"supported": sum(r["numbers_supported"] for r in rows), "total": sum(r["numbers"] for r in rows)},
        "median_seconds": sorted(r["seconds"] for r in rows)[len(rows) // 2] if rows else 0,
    }
    cats = {}
    for r in rows:
        c = cats.setdefault(r["category"], {"total": 0, "answer_ok": 0})
        c["total"] += 1
        c["answer_ok"] += int(r["answer_ok"])
    out["by_category"] = cats
    return out


def to_markdown(report: dict) -> str:
    s = report["summary"]
    lines = [
        f"# Evaluation – {report['ran_at']}",
        "",
        f"Model: {report['config']['model']} · retrieval: {report['config']['embedder']} + reranker {report['config']['reranker']}"
        f" · {report['config'].get('top_units')} units per answer",
        "",
        "| Check | Result |",
        "| --- | --- |",
    ]
    for k, label in [("answer_ok", "Correct answer"), ("route_ok", "Right file picked"), ("retrieval_ok", "Answer passage retrieved"),
                     ("citation_ok", "Cites a passage holding the answer"), ("refusal_ok", "Honest about what's not in the files")]:
        lines.append(f"| {label} | {s[k]['passed']}/{s[k]['total']} |")
    lines.append(f"| Numbers found in cited sources | {s['numbers']['supported']}/{s['numbers']['total']} |")
    lines += ["", "| Question | Category | Result | Notes |", "| --- | --- | --- | --- |"]
    for r in report["results"]:
        notes = []
        if r.get("missing_facts"):
            notes.append(f"missing {r['missing_facts']}")
        if r["answerable"] and not r.get("route_ok"):
            notes.append(f"routed {r['routed']}")
        if r["answerable"] and not r.get("retrieval_ok"):
            notes.append("answer passage not retrieved")
        if r["unsupported"]:
            notes.append(f"unverified numbers {[u['number'] for u in r['unsupported']]}")
        lines.append(f"| {r['question']} | {r['category']} | {'✅' if r['answer_ok'] else '❌'} | {'; '.join(notes)} |")
    return "\n".join(lines) + "\n"


async def main_async(only: list[str] | None, label: str, pace: float = 0.0) -> dict:
    s = get_settings()
    index = Index(s.index_dir)
    models = s.data_dir / "models"
    reranker = Reranker(s.rerank_repo, s.rerank_file, models) if s.use_reranker else None
    retriever = Retriever(index, Embedder(s.embed_repo, s.embed_file, models), reranker)
    llm, router = from_settings(s)
    agent = Agent(s, index, retriever, llm, router)
    questions = yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))["questions"]
    if only:
        questions = [q for q in questions if q["id"] in only]
    rows = []
    for i, q in enumerate(questions, 1):
        if pace and i > 1:
            await asyncio.sleep(pace)  # free tiers cap tokens per minute; real users don't fire 37 questions at once
        try:
            r = await run_one(agent, q)
        except Exception as e:  # noqa: BLE001 - a failed question is a result, not a crash
            answerable = q.get("answerable", True)
            r = {"id": q["id"], "category": q["category"], "question": q["question"], "answerable": answerable,
                 "expected_sources": q.get("sources", []), "routed": [], "retrieved": [], "cited_units": [],
                 "not_found": False, "answer": f"ERROR: {e}"[:500], "refusal_ok": False, "answer_ok": False,
                 "numbers": 0, "numbers_supported": 0, "unsupported": [], "seconds": 0.0, "error": True}
            if answerable:
                r.update(route_ok=False, retrieval_ok=False, citation_ok=False, missing_facts=q["must_include"])
        rows.append(r)
        print(f"[{i}/{len(questions)}] {'PASS' if r['answer_ok'] else 'FAIL'} {q['id']} ({r['seconds']}s)"
              + (f" missing={r.get('missing_facts')}" if r.get("missing_facts") else ""), flush=True)
    report = {
        "ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label": label,
        "config": {"model": " → ".join(m.label for m in llm.chain), "router": " → ".join(m.label for m in router.chain),
                   "embedder": retriever.embedder.name,
                   "reranker": retriever.reranker.name if retriever.reranker else "off (fusion only)",
                   "top_units": s.top_parents, "index_built_at": index.build_info.get("built_at"),
                   "vision": index.build_info.get("vision"), "vision_model": index.build_info.get("vision_model")},
        "summary": summarize(rows),
        "results": rows,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    for name in ("latest", stamp):
        (RESULTS / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (RESULTS / "latest.md").write_text(to_markdown(report), encoding="utf-8")
    return report


def retrieval_only(ks=(3, 6, 8, 10)) -> None:
    """Search quality without any LLM: is a unit holding the answer in the top k?"""
    s = get_settings()
    index = Index(s.index_dir)
    models = s.data_dir / "models"
    emb = Embedder(s.embed_repo, s.embed_file, models)
    questions = [q for q in yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))["questions"] if q.get("answerable", True)]
    for label, rr in (("reranker on", Reranker(s.rerank_repo, s.rerank_file, models)), ("reranker off", None)):
        ret = Retriever(index, emb, rr)
        hits = {k: 0 for k in ks}
        top1_source = 0
        t0 = time.time()
        for q in questions:
            res = ret.search(q["question"], k_candidates=s.top_children, k_units=max(ks))
            ids = [h.unit.id for h in res.hits]
            for k in ks:
                hits[k] += bool(set(q["units"]) & set(ids[:k]))
            top1_source += bool(res.hits and res.hits[0].unit.source_id in q["sources"])
        n = len(questions)
        print(f"{label:13s} " + "  ".join(f"hit@{k} {hits[k]}/{n}" for k in ks)
              + f"  top-1 file {top1_source}/{n}  ({(time.time() - t0) / n:.2f}s/query)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="comma-separated question ids")
    ap.add_argument("--label", default="", help="free text stored with the results")
    ap.add_argument("--retrieval-only", action="store_true", help="score search alone (no LLM), reranker on vs off")
    ap.add_argument("--pace", type=float, default=0.0, help="seconds to wait between questions")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if args.retrieval_only:
        retrieval_only()
        return
    report = asyncio.run(main_async(args.only.split(",") if args.only else None, args.label, args.pace))
    s = report["summary"]
    print(json.dumps({k: v for k, v in s.items() if k != "by_category"}, indent=1))


if __name__ == "__main__":
    main()
