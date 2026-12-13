"""Read charts from images with a local vision model (Ollama), with a cache.

Native chart data and tables are read straight from the files. Charts that only exist
as pixels (pictures in the deck, rendered PDF pages) are sent here. Each reading is
cached by image hash + model + prompt version, so a file is only read once and the
hosted app can reuse readings without a GPU.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from ..models import ChartData

log = logging.getLogger(__name__)

PROMPT_VERSION = "v4"

PROMPT = """You extract data from charts so it can be searched and quoted later.
The source's own text is below; use it to spell labels and numbers exactly.

SOURCE TEXT:
{context}

For EACH chart, graph, map or data table in the image, output:
### Chart: <title or question as printed>
Type: <bar / stacked bar / line / pie / map / table / ...>
Unit: <% / count / index / ...>
| <category> | <series 1> | <series 2> | ... |
(one row per category; only values that are printed on the chart or in the source text)
Trend: <only for line/area charts or maps WITHOUT printed values. For these write NO
table at all. Do not guess numbers. Describe the axis range, the direction of each
series, and copy any printed labels such as "-33% year-on-year">
Notes: <base or N, footnotes, source line>

Rules: never invent a number that is not printed; leave a cell empty if a segment has
no label; skip logos, photos and decorative icons.
If the image holds no chart, graph, map or data table, output exactly: NO_CHART
Output only this, no commentary."""

# a whole number: "2,052", "2026", "37.5", "-14" (never part of a longer digit run)
_NUM = re.compile(r"(?<![\w.])[-+−–]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d)")


def numbers_in(text: str) -> set[str]:
    """Normalised numbers in a text, e.g. '−14%' -> '14', '2,052' -> '2052'."""
    out = set()
    for m in _NUM.finditer(text):
        n = m.group(0).lstrip("-+−–").replace(",", "")
        if n.endswith(".0"):
            n = n[:-2]
        out.add(n)
    return out


@dataclass
class VisionReader:
    base_url: str
    model: str
    cache_dir: Path
    mode: str = "auto"  # auto | cache | off
    timeout_s: float = 1800

    def __post_init__(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._available: bool | None = None
        self.stats = {"cached": 0, "called": 0, "skipped": 0, "seconds": 0.0}
        self.used: set[str] = set()  # cache files used in this run (exported to derived/)

    def _key(self, image: bytes) -> str:
        h = hashlib.sha256(image)
        h.update(f"|{self.model}|{PROMPT_VERSION}".encode())
        return h.hexdigest()[:32]

    def available(self) -> bool:
        if self.mode != "auto":
            return False
        if self._available is None:
            try:
                r = httpx.get(f"{self.base_url}/api/tags", timeout=5)
                names = {m["name"] for m in r.json().get("models", [])}
                self._available = self.model in names
                if not self._available:
                    log.warning("vision model %s not found on %s", self.model, self.base_url)
            except Exception as e:  # noqa: BLE001
                log.warning("vision model not reachable at %s (%s); using cache only", self.base_url, e)
                self._available = False
        return self._available

    def read(self, image: bytes, context: str, key_material: bytes | None = None) -> tuple[str | None, str]:
        """Return (markdown or None if unavailable, status). 'NO_CHART' means nothing found.

        key_material: what identifies the image for the cache, if not its bytes (e.g. a
        slide re-drawn locally renders slightly differently on Windows and Linux).
        """
        if self.mode == "off":
            self.stats["skipped"] += 1
            return None, "off"
        key = self._key(key_material if key_material is not None else image)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            self.stats["cached"] += 1
            self.used.add(path.name)
            return json.loads(path.read_text(encoding="utf-8"))["output"], "cached"
        if not self.available():
            self.stats["skipped"] += 1
            return None, "unavailable"

        t0 = time.time()
        r = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": PROMPT.format(context=context[:3500]),
                        "images": [base64.b64encode(image).decode()],
                    }
                ],
                "stream": False,
                "think": False,
                "keep_alive": "30m",
                "options": {"temperature": 0, "num_ctx": 12288, "num_predict": 2048},
            },
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        out = r.json()["message"]["content"].strip()
        dt = time.time() - t0
        self.stats["called"] += 1
        self.stats["seconds"] += dt
        path.write_text(
            json.dumps(
                {"model": self.model, "prompt_version": PROMPT_VERSION, "seconds": round(dt, 1), "output": out},
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        self.used.add(path.name)
        log.info("vision read in %.0fs", dt)
        return out, "called"


def parse_readings(output: str, context: str, model: str) -> list[ChartData]:
    """Split the model's output into charts and cross-check their numbers."""
    if not output or output.strip().upper().startswith("NO_CHART"):
        return []
    blocks = re.split(r"(?m)^###\s*(?:Chart|Table)\s*:\s*", output)
    ctx_nums = numbers_in(context)
    charts = []
    for b in blocks:
        b = b.strip()
        if not b or b.upper().startswith("NO_CHART"):
            continue
        title, _, body = b.partition("\n")
        kind = ""
        m = re.search(r"(?mi)^Type:\s*(.+)$", body)
        if m:
            kind = m.group(1).strip()
        table_lines = [ln for ln in body.splitlines() if ln.strip().startswith("|")]
        # Drop made-up rows: a series with the same value at every one of 4+ points is a
        # model filling in an unlabelled line chart, not a reading.
        guessed = set()
        for ln in table_lines:
            vals = [c.strip() for c in ln.strip().strip("|").split("|")[1:] if c.strip()]
            if len(vals) >= 4 and len(set(vals)) == 1 and not set(vals[0]) <= set("-: "):
                guessed.add(ln)
        data_rows = [ln for ln in table_lines[2:] if ln not in guessed]
        all_vals = [c.strip() for ln in data_rows for c in ln.strip().strip("|").split("|")[1:] if c.strip()]
        if len(all_vals) >= 4 and len(set(all_vals)) == 1:  # whole table one value, e.g. all 0
            guessed.update(data_rows)
            data_rows = []
        if guessed and not data_rows:
            body = "\n".join(ln for ln in body.splitlines() if not ln.strip().startswith("|"))
        elif guessed:
            body = "\n".join(ln for ln in body.splitlines() if ln not in guessed)
        table_lines = [ln for ln in body.splitlines() if ln.strip().startswith("|")]
        body = re.sub(r"(?mi)^Trend:\s*NO\s*$\n?", "", body)
        if not body.strip():
            continue
        nums = numbers_in("\n".join(table_lines))
        charts.append(
            ChartData(
                title=title.strip(),
                markdown=body.strip(),
                provenance="vision",
                kind=kind,
                numbers_total=len(nums),
                numbers_in_text=len(nums & ctx_nums),
                model=model,
            )
        )
    return charts
