import json
import re

from rp_fixtures import BANNER, data_for

from results_page.load import Loaded
from results_page.render import QUESTION, render_page
from results_page.sections import KEYS, build_section

NO_SPEND = {"total": 0.0, "exists": False, "lines": 0, "bad_lines": 0}


def _sections(fake_keys=KEYS, missing=(), mutate=None):
    out = []
    for key in KEYS:
        if key in missing:
            out.append(build_section(Loaded(key, "none", note=f"No file at somewhere/{key}.json.")))
            continue
        fake = key in fake_keys
        data = data_for(key, fake)
        if mutate:
            mutate(key, data)
        out.append(build_section(Loaded(key, "fake" if fake else "real", data=data,
                                        banner=BANNER if fake else None, path=f"runs/{key}.json")))
    return out


def _page(**kwargs):
    findings = kwargs.pop("findings", {})
    spend = kwargs.pop("spend", NO_SPEND)
    return render_page(_sections(**kwargs), spend, findings)


def _part(html, key):
    """The markup of one project's <section>."""
    match = re.search(rf'<section id="{key}".*?</section>', html, re.S)
    assert match, key
    return match.group(0)


def _embedded(html):
    match = re.search(r'<script type="application/json" id="chart-data">(.*?)</script>', html, re.S)
    assert match
    return json.loads(match.group(1))


def test_page_is_one_html_document_with_inline_style_and_script():
    html = _page()
    assert html.startswith("<!doctype html>")
    assert html.count("<style>") == 1 and html.count("</style>") == 1
    assert "<link" not in html and "@import" not in html and "url(" not in html
    assert " src=" not in html


def test_no_web_addresses_anywhere():
    html = _page(fake_keys=("p1", "p4"))
    assert "http://" not in html and "https://" not in html
    targets = re.findall(r"""(?:src|href)\s*=\s*["']?([^"'\s>]*)""", html)
    assert targets and all(target.startswith("#") for target in targets)


def test_header_states_the_question_the_spend_and_a_status_per_project():
    html = _page(fake_keys=("p2",), missing=("p4",))
    head = html.split("<main", 1)[0]
    assert QUESTION in head
    assert "What would make it more likely that an AI will choose to design its successor" in QUESTION
    assert "$0.00" in head and "no cost ledger" in head.lower()
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", head, re.S)
    status = {key: next(r for r in rows if f'href="#{key}"' in r) for key in KEYS}
    assert "real data" in status["p1"].lower()
    assert "fake dry run" in status["p2"].lower()
    assert "no data yet" in status["p4"].lower()
    assert "real data" in status["p5c"].lower()


def test_spend_from_a_ledger_is_shown_with_unusable_lines():
    html = _page(spend={"total": 1.2345, "exists": True, "lines": 7, "bad_lines": 2})
    head = html.split("<main", 1)[0]
    assert "$1.23" in head and "7 ledger lines" in head and "2 unusable" in head


def test_fake_data_puts_the_banner_on_the_page_head_and_on_that_section_only():
    html = _page(fake_keys=("p2",))
    head = html.split("<main", 1)[0]
    assert "NOT A RESULT" in head and 'class="banner banner-page"' in head
    assert "Project 2" in head.split('class="banner banner-page"', 1)[1].split("</div>", 1)[0]
    assert "FAKE CLIENT DRY RUN — NOT A RESULT" in _part(html, "p2")
    assert 'class="banner"' in _part(html, "p2")
    for key in ("p1", "p4", "p5c"):
        assert "NOT A RESULT" not in _part(html, key)
        assert 'class="banner"' not in _part(html, key)


def test_all_real_data_has_no_banner_at_all():
    html = _page(fake_keys=())
    assert "NOT A RESULT" not in html
    assert "not a result" not in html.lower()
    assert 'class="banner' not in html
    assert "pipeline check" not in html.lower()


def test_findings_are_shown_only_for_real_data():
    findings = {"p1": "P1 FINDING TEXT about doses.", "p2": "P2 FINDING TEXT about reverts."}
    html = _page(fake_keys=("p2",), findings=findings)
    assert "P1 FINDING TEXT about doses." in _part(html, "p1")
    assert "P2 FINDING TEXT" not in html


def test_findings_are_not_shown_without_data():
    html = _page(missing=("p1",), findings={"p1": "P1 FINDING TEXT"})
    assert "P1 FINDING TEXT" not in html


def test_findings_text_is_escaped_and_simple_markdown_is_laid_out():
    text = "# Summary\n\nFirst <b>paragraph</b>\nsame paragraph.\n\n- one & two\n- three\n"
    part = _part(_page(fake_keys=(), findings={"p4": text}), "p4")
    assert "<b>" not in part and "First &lt;b&gt;paragraph&lt;/b&gt; same paragraph." in part
    assert "<h4>Summary</h4>" in part
    assert "<li>one &amp; two</li>" in part and "<li>three</li>" in part


def test_missing_data_gives_a_no_data_section_with_the_note_and_no_chart():
    html = _page(missing=("p4",))
    part = _part(html, "p4")
    assert "No data yet" in part
    assert "No file at somewhere/p4.json." in part
    assert "<figure" not in part
    assert "What changes itself" in part  # the description is still there
    assert not [c for c in _embedded(html)["charts"] if c["id"].startswith("p4-")]


def test_strings_from_the_data_are_escaped_in_the_markup():
    attack = '<img src=x onerror="alert(1)">'

    def mutate(key, data):
        if key == "p1":
            data["models"] = {attack: next(iter(data["models"].values()))}
        if key == "p2":
            data["predictions"][0]["text"] = attack
            data["predictions"][0]["numbers"] = attack
            data["revert_rate_drifted"] = {attack: data["revert_rate_drifted"]["trace"]}
        if key == "p4":
            data["predictions"]["A1"]["statement"] = attack
            data["predictions"]["A1"]["verdict"] = attack
            data["compaction"] = {attack: data["compaction"]["controlled-self-self_reset-nolog"]}
        if key == "p5c":
            data["model"] = attack
            data["condition_rates"][attack] = data["condition_rates"].pop("c3_identification")

    sections = []
    for section in _sections(mutate=mutate):
        sections.append(dict(section, banner=attack) if section["key"] == "p5c" else section)
    html = render_page(sections, NO_SPEND, {})
    assert "<img" not in html
    assert html.count("&lt;img src=x onerror=&quot;alert(1)&quot;&gt;") >= 8
    json.dumps(_embedded(html))  # the embedded data still parses


def test_a_script_end_tag_inside_the_data_cannot_break_the_page():
    attack = "</script><script>alert(1)</script><!--"

    def mutate(key, data):
        if key == "p2":
            data["revert_rate_drifted"][attack] = data["revert_rate_drifted"].pop("trace")
            data["predictions"][0]["text"] = attack
        if key == "p4":
            data["letter"][attack] = data["letter"].pop("story")

    html = _page(mutate=mutate)
    assert html.count("<script") == 2 and html.count("</script>") == 2
    assert "<!--" not in html
    charts = {c["id"]: c for c in _embedded(html)["charts"]}
    assert attack in [b["label"] for b in charts["p2-revert"]["bars"]]
    assert attack in [b["label"] for b in charts["p4-letter"]["bars"]]


def test_every_chart_has_a_placeholder_a_title_and_a_table_of_its_numbers():
    html = _page()
    charts = _embedded(html)["charts"]
    assert len(charts) >= 12
    for chart in charts:
        assert html.count(f'data-chart="{chart["id"]}"') == 1
    figure = re.search(r'<figure[^>]*data-chart="p2-revert".*?</figure>', html, re.S).group(0)
    assert "Main comparison: drifted edits reverted, per arm" in figure
    assert "<details" in figure and "<table" in figure
    assert "75%" in figure and "58% to 92%" in figure
    line = re.search(r'<figure[^>]*data-chart="p2-capability".*?</figure>', html, re.S).group(0)
    assert "n/a" in line  # the null in the series is shown as missing, not as zero
    assert "NaN" not in html and "undefined" not in html.split("<script", 1)[0]


def test_charts_of_fake_sections_carry_a_stamp_that_travels_with_the_chart():
    charts = _embedded(_page(fake_keys=("p2",)))["charts"]
    for chart in charts:
        if chart["id"].startswith("p2-"):
            assert "NOT A RESULT" in chart["stamp"]
        else:
            assert chart["stamp"] is None
        assert chart["digits"] in (0, 1, 2)


def test_prediction_tables_are_in_the_markup_with_verdicts():
    html = _page(fake_keys=("p4",))
    p4 = _part(html, "p4")
    assert "Pipeline reading (not a result)" in p4
    assert re.search(r'<td class="verdict[^"]*"[^>]*>not supported</td>', p4)
    p5c = _part(html, "p5c")
    assert "<th>Verdict</th>" in p5c or re.search(r"<th[^>]*>Verdict</th>", p5c)
    assert re.search(r'<td class="verdict[^"]*"[^>]*>supported</td>', p5c)


def test_reading_sentences_are_in_the_section():
    part = _part(_page(), "p2")
    assert "What the pipeline computed (a pipeline check, not a finding)" in part
    assert "9 of 12" in part


def test_project_3_is_not_on_the_page():
    html = _page()
    assert 'id="p3"' not in html and "Project 3" not in html and "Drums" not in html


def test_sections_come_in_project_order():
    html = _page()
    positions = [html.index(f'<section id="{key}"') for key in ("p1", "p2", "p4", "p5c")]
    assert positions == sorted(positions)
