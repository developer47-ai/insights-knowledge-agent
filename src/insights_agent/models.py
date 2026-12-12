"""Data shapes shared by ingestion, retrieval and the API."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

# How a chart's numbers were obtained. This is shown to users next to the data.
#   native  - read from the data stored inside the file (exact)
#   table   - a table in the file (exact)
#   vision  - read from the chart's picture by a vision model (check the original)
Provenance = Literal["native", "table", "vision"]


@dataclass
class SourceInfo:
    id: str
    kind: str  # direct | zenodo
    format: str  # pptx | pdf | docx
    title: str
    short_name: str
    publisher: str
    year: int
    about: str
    url: str = ""  # direct download link actually used
    landing_url: str = ""  # human page for the source (e.g. the Zenodo record)
    record: int | None = None
    file: str = ""
    author: str = ""
    # filled in by the fetcher
    sha256: str = ""
    size: int = 0
    fetched_at: str = ""
    etag: str = ""
    last_modified: str = ""
    doi: str = ""
    license: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ChartData:
    title: str
    markdown: str  # the data as a markdown table / description
    provenance: Provenance
    kind: str = ""  # bar, line, table, ...
    # for vision readings: how many numbers the model reported, and how many of those
    # also appear in the page's own text (a cheap cross-check)
    numbers_total: int = 0
    numbers_in_text: int = 0
    model: str = ""


@dataclass
class Unit:
    """A citable unit of a file: one slide, one PDF page, or one questionnaire item."""

    id: str  # e.g. "dnr2026:slide:13"
    source_id: str
    loc_kind: Literal["slide", "page", "question"]
    loc_num: int  # slide number / physical PDF page / item number (1-based)
    label: str  # human location, e.g. "Slide 13", "p. 11", "Question 12"
    title: str
    section: str
    text: str  # plain text of the unit (no charts)
    charts: list[ChartData] = field(default_factory=list)
    open_url: str = ""  # link that opens the original at this location if possible
    has_thumb: bool = False

    def full_text(self) -> str:
        """Text plus chart data, as given to the answer model."""
        parts = [self.text.strip()]
        for c in self.charts:
            tag = {
                "native": "chart data stored in the file (exact)",
                "table": "table in the file (exact)",
                "vision": "chart read from the image by an AI vision model (approximate - check original)",
            }[c.provenance]
            parts.append(f"[{tag}] {c.title}\n{c.markdown.strip()}")
        return "\n\n".join(p for p in parts if p)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Unit":
        d = dict(d)
        d["charts"] = [ChartData(**c) for c in d.get("charts", [])]
        return Unit(**d)


@dataclass
class Passage:
    """A searchable piece of a unit (a paragraph group or one chart)."""

    id: str
    unit_id: str
    source_id: str
    text: str  # what is embedded / keyword-indexed (with title context)
    kind: Literal["text", "chart"] = "text"
