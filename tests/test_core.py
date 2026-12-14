"""Fast tests for the logic that decides what users see (no network, no models)."""

from insights_agent.agent import check_answer, cited_numbers
from insights_agent.extract.pdf_extract import _parse_tounicode, _write_tounicode
from insights_agent.extract.vision import numbers_in, parse_readings
from insights_agent.models import ChartData, Unit


def unit(text: str, charts=None) -> Unit:
    return Unit(id="s:page:1", source_id="s", loc_kind="page", loc_num=1, label="p. 1",
                title="", section="", text=text, charts=charts or [])


def test_small_talk_gets_a_friendly_reply_but_questions_do_not():
    from insights_agent.agent import small_talk

    for msg, kind in [("hi", "greeting"), ("Hello!", "greeting"), ("hey there", "greeting"),
                      ("Good morning", "greeting"), ("how are you?", "greeting"), ("What can you do?", "help"),
                      ("help", "help"), ("thanks!", "thanks"), ("Thank you so much", "thanks"), ("bye", "bye")]:
        assert small_talk(msg) == kind, msg
    for msg in ["hi, how many people use TikTok for news?", "Hello, what share of Georgians trust TV?",
                "How many people use AI chatbots for news each week?", "trust", "What is the UK sample size?"]:
        assert small_talk(msg) is None, msg


def test_numbers_are_normalised():
    assert numbers_in("−14% and 2,052 people, 37.0 and +3pp") == {"14", "2052", "37", "3"}
    assert numbers_in("Digital News Report 2026, 97520 respondents") == {"2026", "97520"}  # whole runs


def test_publication_names_count_as_known_and_uncited_statements_are_listed():
    units = [unit("Kenya* 58%")]
    check = check_answer(
        "The Digital News Report 2026 finds 58% in Kenya use TikTok for news [1]. "
        "This reflects a broader shift towards platforms in the global south.",
        units, names=("Digital News Report 2026",))
    assert check["unsupported"] == []
    assert len(check["uncited_statements"]) == 1 and "broader shift" in check["uncited_statements"][0]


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


def test_chart_number_formats_scale_only_real_percent_formats():
    from insights_agent.extract.pptx_extract import _fmt_number

    assert _fmt_number(0.52, "0%") == "52%"
    assert _fmt_number(0.525, "0.0%") == "52.5%"
    assert _fmt_number(82, "0\\%") == "82%"  # escaped: literal sign, no scaling
    assert _fmt_number(82, '0"%"') == "82%"
    assert _fmt_number(97520, "#,##0") == "97,520"
    assert _fmt_number(-3, "General") == "-3"


def test_long_units_keep_the_matching_passage_instead_of_the_first_lines():
    from insights_agent.agent import unit_context
    from insights_agent.models import Passage

    filler = "\n".join(f"Background paragraph {i} " + "x" * 300 for i in range(12))
    u = unit("p")
    u.text = filler + "\nThree-quarters (75%) expect agentic tools to have a large impact."
    answer = Passage(id="s:page:1#t4", unit_id=u.id, source_id="s",
                     text="hdr\nThree-quarters (75%) expect agentic tools to have a large impact.")
    other = Passage(id="s:page:1#t0", unit_id=u.id, source_id="s", text="hdr\nBackground paragraph 0")
    src = {"short_name": "Trends 2026", "publisher": "RISJ"}
    plain = unit_context(u, src, 1500)
    smart = unit_context(u, src, 1500, [(answer, 5.0), (other, 1.0)])
    assert "75%" not in plain and "75%" in smart
    assert smart.index("Background paragraph 0") < smart.index("75%")  # document order kept


def test_other_citation_styles_are_normalised():
    from insights_agent.agent import normalize_citations

    text = normalize_citations("Lack of resources, 62%【1†L62-L66】【1†chart】 and TV 52 % 【5】.")
    assert text == "Lack of resources, 62%[1][1] and TV 52 % [5]."
    assert cited_numbers(text) == {1, 5}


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


def test_model_lists_parse_providers_and_skip_missing_keys():
    from types import SimpleNamespace

    from insights_agent.llm import build_chain

    s = SimpleNamespace(groq_api_key="k", gemini_api_key="", openai_api_key="", openai_base_url="",
                        ollama_base_url="http://localhost:11434", llm_timeout_s=600, api_timeout_s=25,
                        llm_reasoning_effort="low")
    chain = build_chain("groq:openai/gpt-oss-120b, gemini:gemini-3.5-flash-lite, ollama:qwen3.5:9b", s, 0.1)
    assert [m.label for m in chain] == ["openai/gpt-oss-120b (groq)", "qwen3.5:9b (ollama)"]  # no gemini key
    assert chain[0].base_url == "https://api.groq.com/openai/v1" and chain[1].provider == "ollama"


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
