# derived/

Outputs computed *from* the source files that a small server can't recompute. **No source
file is stored here** – every build downloads the four files from their sources again.

* `vision/` – chart readings made by the local vision model (`qwen3-vl:8b-instruct` via
  Ollama) during ingestion. Each file is named by a hash of the page image it was read
  from (plus model and prompt version) and holds the model's raw output. A build reuses a
  reading only when the freshly downloaded page renders to exactly the same image; if a
  source file changes, its changed pages are simply not read until the ingestion is re-run
  on a machine with the vision model:

  ```bash
  python -m insights_agent.ingest --vision auto --save-derived
  ```
