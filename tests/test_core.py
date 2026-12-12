"""Fast tests for the logic that decides what users see (no network, no models)."""

from insights_agent.agent import check_answer, cited_numbers
from insights_agent.extract.pdf_extract import _parse_tounicode, _write_tounicode
from insights_agent.extract.vision import numbers_in, parse_readings
from insights_agent.models import ChartData, Unit


def unit(text: str, charts=None) -> Unit:
    return Unit(id="s:page:1", source_id="s", loc_kind="page", loc_num=1, label="p. 1",
                title="", section="", text=text, charts=charts or [])


def test_numbers_are_normalised():
    assert numbers_in("−14% and 2,052 people, 37.0 and +3pp") == {"14", "2052", "37", "3"}


def test_citation_after_full_stop_belongs_to_its_sentence():
    check = check_answer("Ten percent use AI chatbots, 10% in all. [1]", [unit("AI chatbots: 10% (+3pp)")])
    assert check["numbers"] == 1 and check["supported"] == 1
    assert check["uncited_sentences_with_numbers"] == 0


def test_number_missing_from_cited_source_is_flagged():
    units = [unit("Trust is 37%"), unit("Avoidance is 42%")]
    check = check_answer("Trust is 42% [1].", units)  # 42 exists, but not in source 1
    assert check["supported"] == 0
    assert check["unsupported"][0]["number"] == "42"


def test_numbers_in_chart_tables_count_as_support():
    u = unit("Where do people get news?", [ChartData(title="", markdown="| TV | 52% |", provenance="native")])
    assert check_answer("TV reached 52% [1].", [u])["supported"] == 1


def test_invalid_citation_numbers_are_reported():
    assert check_answer("Something [3].", [unit("x")])["invalid_citations"] == [3]
    assert cited_numbers("a [1][2] b [3, 4]") == {1, 2, 3, 4}


def test_made_up_vision_tables_are_dropped_but_trend_is_kept():
    out = """### Chart: Referrals
Type: line
| Month | Google | Facebook |
| --- | --- | --- |
| Jul | 0 | 0 |
| Oct | 0 | 0 |
Trend: Google declines (-33% year-on-year)."""
    charts = parse_readings(out, "Google -33% year-on-year", "m")
    assert len(charts) == 1
    assert "| Jul |" not in charts[0].markdown and "Trend" in charts[0].markdown


def test_flat_guessed_series_are_dropped_but_real_rows_kept():
    out = """### Chart: All countries
Type: line
| Jul | Oct | Jan | Apr | Jul |
|---|---|---|---|---|
| Google Discover | 4B | 4B | 4B | 4B | 4B |
| Google Search | 3B | 3B | 3B | 3B | 3B |
Trend: NO
### Chart: Barriers
Type: bar
| Item | Share |
| --- | --- |
| Lack of resources | 62% |
| None of these | 6% |"""
    line, bar = parse_readings(out, "", "m")
    assert "4B" not in line.markdown and "Trend: NO" not in line.markdown
    assert "62%" in bar.markdown and "6%" in bar.markdown


def test_vision_numbers_are_cross_checked_with_page_text():
    out = "### Chart: X\nType: bar\n| a | b |\n| --- | --- |\n| Facebook | 15 |\n| None | 68 |"
    c = parse_readings(out, "Facebook 15 ... none", "m")[0]
    assert (c.numbers_total, c.numbers_in_text) == (2, 1)
    assert parse_readings("NO_CHART", "", "m") == []


def test_fallback_moves_to_the_next_model_when_one_is_rate_limited():
    import asyncio

    from insights_agent.llm import FallbackLLM, LLMError

    class Fake:
        def __init__(self, label, fail):
            self.label, self.model, self.fail = label, label, fail

        async def stream(self, messages, max_tokens=None):
            if self.fail:
                raise LLMError("429 rate limited")
            for t in ("Ten ", "percent [1]."):
                yield t

        async def complete(self, messages, json_mode=False, max_tokens=None):
            if self.fail:
                raise LLMError("429")
            return "{}"

    chain = FallbackLLM([Fake("primary", True), Fake("backup", False)])

    async def run():
        return "".join([t async for t in chain.stream([])]), await chain.complete([])

    text, js = asyncio.run(run())
    assert text == "Ten percent [1]." and js == "{}" and chain.label == "backup"


def test_tounicode_ranges_with_arrays_are_parsed_and_rewritten():
    cmap = """beginbfrange
<0013> <0015> <0030>
<0016> <0016> [<0020>]
endbfrange
1 beginbfchar
<0003> <0020>
endbfchar"""
    m = _parse_tounicode(cmap)
    assert m[0x13] == "0" and m[0x15] == "2" and m[0x16] == " " and m[3] == " "
    m[0x16] = "3"
    assert _parse_tounicode(_write_tounicode(m))[0x16] == "3"
