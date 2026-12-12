"""Tests on the real files, fetched from their sources (marked `network`).

Run with: uv run pytest -m network
"""

from pathlib import Path

import httpx
import pytest

from insights_agent.config import get_settings
from insights_agent.extract.docx_extract import extract_docx
from insights_agent.extract.pdf_extract import extract_pdf
from insights_agent.extract.pptx_extract import extract_pptx
from insights_agent.sources import fetch_all, load_sources, resolve_zenodo

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def fetched():
    s = get_settings()
    sources = load_sources(s.sources_file)
    paths = fetch_all(sources, s.downloads_dir)
    return {src.id: (src, Path(paths[src.id])) for src in sources}


def test_zenodo_picks_only_the_english_files():
    s = get_settings()
    zen = [x for x in load_sources(s.sources_file) if x.kind == "zenodo"]
    with httpx.Client(follow_redirects=True, timeout=60) as c:
        picked = {resolve_zenodo(c, x)["url"] for x in zen}
    assert len(picked) == 2
    assert all("(ENG)" in u or "%28ENG%29" in u for u in picked)
    assert not any("GEO" in u or ".sav" in u or ".dta" in u for u in picked)


def test_every_file_is_downloaded_from_its_source(fetched):
    for src, path in fetched.values():
        assert path.exists() and path.stat().st_size > 10_000
        assert src.sha256 and src.fetched_at


def test_native_chart_values_are_exact(fetched):
    src, path = fetched["dnr2026"]
    slide13 = extract_pptx(path, src, None)[12]
    table = slide13.charts[0].markdown
    assert slide13.charts[0].provenance == "native"
    assert "| 2026 | 52% | 16% | 54% |" in table  # TV, print, social & video in 2026


def test_broken_pdf_font_is_repaired(fetched):
    src, path = fetched["georgia_report"]
    page28 = next(u for u in extract_pdf(path, src, None) if u.loc_num == 28)
    assert "35% identify" in page28.text  # the PDF's own text layer says " 5%"


def test_questionnaire_numbering_matches_its_own_references(fetched):
    src, path = fetched["georgia_questionnaire"]
    units = {u.label: u for u in extract_docx(path, src)}
    # the questionnaire says "Filter following two questions (q17 – q18) according to q16"
    assert "used in the last week" in units["Q16"].title
    assert "q17" in units["Q16"].text.lower()
    assert "Completely free" in units["Q3"].charts[0].markdown
