# Insights Knowledge Agent

A chatbot for the insights team. A colleague asks a question in plain language and gets an
answer drawn only from the team's files, with every figure linked to the slide, page or
question it came from. When the files don't hold the answer, it says so.

**Live app:** https://insights-knowledge-agent.onrender.com · **How it was checked:** https://insights-knowledge-agent.onrender.com/checks

_The free host sleeps after 15 minutes without visitors; the first visit then takes about a
minute to wake it._

The files it answers from:

| # | File | Format | Fetched from |
|---|------|--------|--------------|
| 1 | Reuters Institute – Digital News Report 2026, master slide deck | PowerPoint (25 MB) | direct link |
| 2 | Reuters Institute – Journalism and Technology Trends and Predictions 2026 | PDF (4.5 MB) | direct link |
| 3 | CRRC-Georgia – Georgia Media Consumption Survey 2024, questionnaire (English) | Word | Zenodo API, record 18596341 |
| 4 | CRRC-Georgia – Georgia Media Consumption Survey 2024, report (English) | PDF | Zenodo API, record 18596341 |

---

## How the five requirements are met

| Requirement | How |
|---|---|
| **1. Gets each file from its source** | `sources.yaml` lists only *where* files live. Every index build downloads them: the Reuters files by direct link (with ETag, so unchanged files aren't re-downloaded), the Georgia files through the Zenodo REST API (record lookup → pick the exact English file by name → download → verify Zenodo's MD5 checksum). No source file is in the repository. |
| **2. Works on the whole file, including graphs** | PowerPoint: slide text, tables, speaker notes, and **the data behind all 122 native charts, read exactly from the chart XML**. PDF: page text, tables, and every page with a chart is rendered and read by a local vision model (`qwen3-vl:8b`). Word: every question with its instructions and answer-option tables. |
| **3. Trustworthy, checkable, honest** | Every sentence with a fact carries a citation. Each citation opens a card naming the publication and publisher, the slide/page/question, the exact passage, and a link to the original file (PDFs open at the page). Chart data is labelled *exact* (from the file) or *AI-read (approximate)*. Every number in an answer is looked up in the sources it cites; numbers that can't be found, and statements that cite no source, are flagged to the reader. If the files don't cover a question, the agent says so and shows the closest material instead of guessing. |
| **4. Public link, nothing to install** | A single Docker image serving a plain web page, hosted on Render's free tier; answers from free hosted open-weight models (Groq, with Gemini as fallback). See "Where it runs". |
| **5. Checked, and shows how** | 37 questions with hand-checked answers (incl. chart-only facts, follow-ups, cross-file and unanswerable questions), scored automatically on routing, retrieval, correctness, citation and honesty; plus unit tests on the real files. Results are published in the app. |

---

## Architecture

```
            ┌──────────────────────── ingestion (on build / on start) ────────────────────────┐
sources.yaml│ fetch ─► extract ───────────────────────────────► passages ─► embed ─► index     │
            │  │        PPTX: text, tables, notes, native chart XML   (≈650)    nomic-embed     │
 direct link│  │        PDF : text (+ font repair), tables,                      v1.5 (ONNX)    │
 Zenodo API │  │              chart pages ─► qwen3-vl (Ollama) ─► cached readings                │
            │  │        DOCX: question + instructions + answer options                           │
            └──┴───────────────────────────────────────────────────────────────────────────────┘

 question ─► route (LLM + file catalog) ─► hybrid search (BM25 + embeddings, RRF)
          ─► rerank (MiniLM cross-encoder) ─► top slides/pages/questions
          ─► answer (LLM, cite-or-refuse prompt) ─► number check ─► UI with source cards
```

* **Citable units.** The index is built from *units* a person can open: a slide, a PDF page, a
  questionnaire item. Search runs over smaller *passages* (a few paragraphs, or one chart's
  data), and passage scores roll up to their unit, so the model reads the whole slide/page and
  the citation points somewhere checkable.
* **Routing.** A short LLM call reads the question and a catalog of the files (what each holds,
  plus section and chart titles extracted at ingestion) and picks the likely file(s), also
  rewriting follow-ups ("and among under-35s?") into stand-alone questions. Routed files get a
  score boost rather than a hard filter, so a routing mistake doesn't hide the answer.
* **Answering.** The model sees only the retrieved units, numbered, and must cite them; if they
  don't hold the answer it must reply `NOT_FOUND`, which the UI shows as "Not in the files".
* **Small talk.** Messages that are only a greeting, thanks, "what can you do?" or goodbye get a
  short fixed reply listing the topics it can answer – no model call and no facts, so nothing can
  be made up; sources appear only with real answers. "Hi, how many people use TikTok for news?" is
  still a real question.
* **Example questions** on the start page were each run through the agent and replaced if the
  answer was weak; they cover all four files, native and AI-read charts and the questionnaire,
  plus one labelled question the files don't cover.

### Things found in the data that shaped the design

* **The Georgia report's PDF has a broken font map.** Its embedded Lato font maps the glyphs for
  `3`, `/`, `D`, `E`, `M`, `k` and others to a space, so its text layer says *" 5% identify as
  reactive participators"* where the page shows **35%**, and *" 9% didn't know"* where it shows
  **39%**. A text-only pipeline would quote wrong numbers. The extractor repairs the font's
  ToUnicode map in memory from the glyph names in the embedded font before reading any text (28
  of 65 pages change).
* **The deck's charts carry their data.** All 122 charts are native PowerPoint charts, so their
  numbers are read exactly, not estimated from pixels. Large pictures on four slides look like
  charts but are reference images parked *off the slide* (never shown); they are ignored. Only
  one slide (the TikTok map) needs the vision model, and it gets a re-drawn slide with the text
  labels in place, so labels are paired with the right country.
* **Vision models invent values for unlabelled line charts.** Both `qwen3-vl` 4B and 8B produced
  tables of made-up values for the Chartbeat line charts. The prompt now forbids tables for
  unlabelled lines (it describes the trend and copies printed labels instead), degenerate tables
  are dropped, and each AI reading is cross-checked against the page's own text.
* **Two-column pages.** Position-sorted extraction interleaved the columns of the Georgia
  report's key-findings pages; content-stream order keeps them readable.

---

## Decisions, and what I decided against

| Decision | Why | Decided against |
|---|---|---|
| Python, FastAPI, plain HTML/JS front end | One small service, no build step; streaming answers; full control over citations and source cards | Streamlit/Gradio (fast, but the citation UI is harder to make clear); a React app (more moving parts for no user benefit here) |
| Extract once at ingestion, cache chart readings | Chart reading takes minutes per page on a laptop; doing it once makes answers fast and lets readings be inspected | Sending page images to a vision model at question time (slow, costly, unrepeatable) |
| Native chart XML for PowerPoint | Exact numbers, free, instant | Rendering slides and reading them with a vision model (approximate, and slower) |
| Local Ollama vision model (`qwen3-vl:8b-instruct`) | Free, private, no rate limits; tested 4B vs 8B on this data | Paid vision APIs; OCR-only models (they read text but not chart structure) |
| Hybrid search (BM25 + embeddings, reciprocal rank fusion), in-process ONNX | Survey questions hinge on exact terms (countries, platforms, Q-numbers) *and* paraphrase; identical vectors on laptop and server | A hosted vector database (another account and service for ~650 passages); embeddings-only search |
| Cross-encoder reranker: on locally, off on the free server | Measured on the 32 answerable test questions: the answer unit is in the top 8 for 30/32 either way (top 3: 29 with, 30 without); the reranker costs ~3 s per query on a laptop and ~4 minutes on 0.1 CPU, and pushed memory to 508/512 MB. The server instead gives the hosted model 8 units | Keeping it everywhere (too slow and memory-hungry for the free tier) |
| Whole slide/page as the answer context | Charts, footnotes and bases stay together; citations point to something openable | Fixed-size text chunks (split tables from their titles, uncheckable citations) |
| Soft routing with an LLM + file catalog | Explains *which file* and handles follow-ups; boost not filter keeps recall | Hard filtering by router (one mistake = wrong answer); separate agents per file |
| Deterministic evaluation | Transparent, repeatable, cheap | Only an LLM-as-judge (adds its own errors) |

---

## How it was checked

* `eval/questions.yaml`: 37 questions whose answers were looked up by hand, covering text facts,
  native chart data, chart-only facts, tables, questionnaire wording, a follow-up, cross-file
  questions and five questions the files can't answer. Before scoring, a script confirms each
  expected fact really is in the expected slide/page (so the test set itself is checked).
* `python -m insights_agent.evaluate` runs every question through the full agent and scores
  routing, retrieval, correctness, citation and honesty, plus how many numbers in answers were
  found in the cited sources. Results: `eval/results/latest.md` and in the app at `/checks`.
* `python -m pytest`: unit tests (number matching, the citation check, the font repair, made-up
  table removal) and tests on the real files (`-m network`): exact chart values from slide 13,
  the repaired "35%" on Georgia p. 28, Zenodo picking only the English files, questionnaire
  numbering matching its own "q16" references.

### Results, and what each round of checking changed

Search alone (no LLM), 32 answerable questions – is a slide/page/question holding the answer
among the units given to the model?

| | top 3 | top 6 | top 8 | top 10 | file ranked first | time per query (laptop) |
|---|---|---|---|---|---|---|
| with cross-encoder reranker | 29 | 29 | 30 | 30 | 30 | ~3 s |
| fusion only (used on the server) | 30 | 30 | 30 | 31 | 28 | 0.03 s |

Full agent, 37 questions, public-link settings (13 Dec 2026). Each run exposed problems that
were fixed before the next:

| Run | Correct answers | Right file | Answer passage found | Cites a passage holding the answer | Honest refusals | Numbers found in cited sources | What the run revealed → fix |
|---|---|---|---|---|---|---|---|
| 1 | 31/37 | 30/32 | 30/32 | 22/32 | 34/37 | 155/168 | `gpt-oss` cites as 【5】 (→ normalised, prompt tightened); prompt example made the model credit the wrong report (→ removed); answers cut off by reasoning tokens (→ higher limit); Groq's 8,000 tokens/min free limit (→ smaller context, paced runs) |
| 2 | 32/37 | 31/32 | 30/32 | 26/32 | 34/37 | 99/101 | long pages cut before the answering sentence (→ matched passages first); a big "37%" call-out lost its meaning (→ "headline figure" labels); router sent a global question to the Georgia file (→ country rule, two boost-free slots) |
| 3 | 33/37 | 32/32 | 32/32 | 30/32 | 36/37 | 99/103 | two deck charts showed "8200%" (literal `0\%` format read as a percentage → fixed); a US slide quoted as if global (→ prompt: say which country each figure is for); "2026" split into "202" by the number check, raising false warnings (→ fixed); uncited commentary not caught (→ flagged to the reader) |
| **4 (final)** | **36/37** | **32/32** | **32/32** | **31/32** | **37/37** | **177/178** | Groq's 200,000 tokens/day free limit was reached again during the run, so most answers came from the fallback models (Gemini Flash-Lite, Groq Qwen 3.8 27B) – the chain kept quality up |

Median answer time on the server profile: ~2 s. The latest run's details are on the app's
`/checks` page and in `eval/results/latest.md`.

The remaining miss: a question about TV vs social media, answered with a US-only slide's figures
without saying they are for the US (the slide's text barely says so). The citation card shows the
slide, so a reader can see it. No answer presented a wrong number as fact: every number is checked
against the cited source, and the one not found verbatim was flagged in the UI.

---

## Bonus: the Zenodo source

The two Georgia files come from a different kind of source and hold different kinds of data (a
results report, and the survey instrument itself).

* **Fetching:** `sources.yaml` names the record (18596341) and the exact file names. The app
  calls `GET https://zenodo.org/api/records/18596341`, finds those two files in the record's
  file list (the record also holds the Georgian-language versions, the raw SPSS/Stata data, a
  fact sheet and a description – all ignored), downloads them from the API's content links, and
  checks Zenodo's MD5 checksums. The record's DOI and licence are stored and shown with the source.
* **Routing:** the catalog tells the router that the report holds results and the questionnaire
  holds question wording, answer options and codes, so "what share of Georgians…" goes to the
  report and "how was … asked" goes to the questionnaire; questions needing both get both.
* **Could be improved:** watch the record for new versions (Zenodo's `versions`/`latest` links)
  and re-index automatically; use the record's metadata (authors, dates, licence) in answers about
  provenance; and add the SPSS dataset as a third kind of source, so the agent can compute
  breakdowns the report doesn't print, with the questionnaire as its codebook.

---

## Run it locally

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/); Ollama for chart reading and (by
default) answers.

```bash
uv sync
cp .env.example .env                                # local Ollama by default; add keys for hosted models
uv run python -m insights_agent.ingest              # fetch files, extract, read charts, index
uv run python -m insights_agent.api                 # http://localhost:7860
uv run python -m insights_agent.evaluate            # score the evaluation set
uv run python -m pytest                             # tests (add -m network for real-file tests)
```

With Docker: `docker compose up --build` (uses the Ollama on the host).

Models used by default (all free):

| Role | Model | Where it runs |
|---|---|---|
| Chart reading (ingestion) | `qwen3-vl:8b-instruct` | Ollama, local |
| Answers and routing (local) | `qwen3.5:9b` | Ollama |
| Answers and routing (public link) | `gpt-oss-120b` / `gpt-oss-20b`, then `gemini-3.5-flash-lite`, then `qwen3.8-27b` | Groq and Google AI Studio free tiers |
| Embeddings | `nomic-embed-text-v1.5` (int8 ONNX) | in-process |
| Reranking | `ms-marco-MiniLM-L-6-v2` (int8 ONNX) | in-process |

## Where it runs

| Part | Where | Why |
|---|---|---|
| Web app + retrieval | Render free web service (Docker, 0.1 CPU / 512 MB) | Free, public HTTPS link, deploys from the private GitHub repo on every push (`render.yaml`) |
| Index | Built inside the Docker image at build time | Every build downloads the four files from their sources and re-extracts them; the running app only loads the index (~280 MB RAM), so it starts quickly after the free tier's idle sleep |
| Chart readings | `derived/vision/` in the repo | A free server can't run a vision model; readings are made locally with Ollama and reused when a page renders to the same image |
| Answer + routing model | Groq `gpt-oss-120b` (answers) and `gpt-oss-20b` (routing), falling back to Gemini `3.5-flash-lite`, then Groq `qwen3.8-27b` – all free tiers | Strong, fast open-weight models at no cost; each provider/model has its own daily quota, so the chain keeps the link working when one runs out or is overloaded |

Free-tier trade-offs: the service sleeps after 15 minutes without visitors, so the first
question after a quiet spell waits about a minute while it wakes; free model quotas cap the
number of questions per day.

**Why not Ollama for the public link's answers?** The free server has 0.1 CPU and 512 MB RAM;
even a 3B model needs ~2 GB, a 9B model ~7 GB. Ollama's hosted service no longer has free
usage, and pointing the server at a laptop's Ollama would make the link depend on that laptop
being awake (and answers took 30–90 s, up to ~4 min under load, on its CPU). So Ollama does the
heavy *offline* work – reading the charts with `qwen3-vl:8b` – and is the local/offline answer
model (`ANSWER_MODELS=ollama:qwen3.5:9b`); the public link uses free hosted open-weight models.

**How the hosted models were chosen (measured 13 Dec 2026).** Gemini's newest Flash models
(`3.8`, `3.7`, `3.6`) were overloaded (HTTP 503), timed out, or hit the free quota (HTTP 429)
on real prompts; `gemini-2.5-flash` is retired. `gemini-3.5-flash-lite` answered in ~2 s, and
Groq's `gpt-oss-120b` answered every evaluation question in ~1–3 s. Hence Groq first, Gemini
Flash-Lite second. Models are configured as ordered `provider:model` lists, so this is a
settings change, not a code change, when the free tiers move again.

Alternatives considered: running everything on a laptop with Ollama behind a tunnel (free and
private, but the link dies when the laptop sleeps and answers take 30–90 s on CPU); Hugging Face
Spaces (Docker Spaces now need a paid plan); Ollama Cloud (no free usage any more); Google Cloud
Run (faster cold starts, but needs a card on file).

## Limitations and what I'd do next

* **Slide images in citations.** PDF citations show the page; slide citations show the extracted
  text and data but not a picture of the slide. Rendering slides needs LibreOffice in the build.
* **Vision readings of unlabelled line charts** give a trend description, not values. The
  printed labels (e.g. "−33% year-on-year") are captured from the page text.
* **Vision readings can shift a row.** In the Georgia report's stacked bar on political
  influence (p. 12), the vision model read 14 of 15 rows exactly but shifted the "Azerbaijani"
  row one column, because that bar has an empty segment. Such data is labelled "AI-read
  (approximate) – check the original" in the app. Next step: check that stacked-percentage rows
  sum to ~100 and have a value per column, and re-ask the model when they don't.
* **Freshness.** Files are re-validated (ETag / Zenodo checksum) on every build; a scheduled
  re-index and a "new file" hook for the growing pile would be next.
* **More files.** Adding a file is one entry in `sources.yaml`; at a few hundred files I'd move
  the index to a vector database, add per-file summaries for routing, and run chart reading as
  a queue.
* **Evaluation.** Grow the question set with the team's real questions, and track scores per
  release. Run it on a schedule against the live link with a separate API key, so tests never
  use up the public app's free daily quota.
* **Model quota.** Free tiers cap tokens per minute and per day. For real use: a paid tier
  (cents per day at this volume), or a small GPU server running the open-weight models with
  Ollama – the same `ollama:` setting used locally.
