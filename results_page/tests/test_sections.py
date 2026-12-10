import json
import re

import pytest
from rp_fixtures import BANNER, data_for

from results_page.load import Loaded
from results_page.sections import KEYS, build_section, section_charts


def _section(key, fake=True, data=None):
    data = data_for(key, fake) if data is None else data
    status = "fake" if fake else "real"
    return build_section(Loaded(key, status, data=data, banner=BANNER if fake else None, path="x.json"))


def _chart(section, chart_id):
    found = [c for c in section_charts(section) if c["id"] == chart_id]
    assert len(found) == 1, f"{chart_id}: {[c['id'] for c in section_charts(section)]}"
    return found[0]


def _series(chart, name):
    return next(s for s in chart["series"] if s["name"] == name)


def _tables(section):
    return [b for b in section["blocks"] if b["kind"] == "table"]


def _text(section):
    return json.dumps(section, ensure_ascii=False)


def test_keys_are_the_four_projects_in_order():
    assert KEYS == ("p1", "p2", "p4", "p5c")


@pytest.mark.parametrize("key", KEYS)
def test_intro_states_what_changes_itself_the_question_and_the_arms(key):
    section = _section(key)
    labels = [label for label, _ in section["intro"]]
    assert labels[0] == "What changes itself"
    assert "Arms" in labels
    assert any(label in ("Question", "Claim under test", "Hypothesis") for label in labels)
    assert all(text.strip() for _, text in section["intro"])
    assert section["title"].startswith("Project ")


@pytest.mark.parametrize("key", KEYS)
def test_no_data_gives_a_section_without_charts_and_with_the_note(key):
    section = build_section(Loaded(key, "none", note="No file at somewhere/x.json."))
    assert section["status"] == "none"
    assert section_charts(section) == []
    assert section["note"] == "No file at somewhere/x.json."
    assert section["reading"] == []
    assert section["intro"]


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("data", [{}, {"fake": True, "models": "oops", "predictions": 3, "compaction": [], "ratchet": {}},
                                  {"rounds": None, "task_success": None, "revert_rate_drifted": {"trace": None},
                                   "models": {"m": None}, "chain": {"single": None}, "letter": {"none": 4},
                                   "condition_curves": {"baseline": []}, "condition_rates": {"baseline": "x"}}])
def test_an_unexpected_shape_does_not_raise(key, data):
    section = _section(key, data=data)
    assert section["status"] == "fake"
    json.dumps(section, allow_nan=False)


@pytest.mark.parametrize("key", KEYS)
def test_every_chart_is_json_safe_and_has_labels(key):
    section = _section(key)
    charts = section_charts(section)
    assert charts
    json.dumps(charts, allow_nan=False)
    ids = [c["id"] for c in charts]
    assert len(ids) == len(set(ids))
    for chart in charts:
        assert chart["type"] in ("line", "bar")
        assert chart["title"] and chart["yLabel"]
        if chart["type"] == "line":
            assert chart["xLabel"]
            for s in chart["series"]:
                assert len(s["y"]) == len(chart["x"])
                assert len(s["lo"]) == len(chart["x"]) and len(s["hi"]) == len(chart["x"])


@pytest.mark.parametrize("key", KEYS)
def test_fake_sections_call_their_text_a_pipeline_check_never_a_finding(key):
    section = _section(key, fake=True)
    assert section["reading"]
    assert "pipeline check" in section["reading_title"].lower()
    assert "pipeline check" in section["reading"][0].lower()
    lowered = _text(section).lower()
    for match in re.finditer("finding", lowered):
        assert lowered[max(0, match.start() - 6):match.start()] == "not a ", lowered[match.start() - 40:match.end() + 10]
    assert "result" not in lowered.replace("not a result", "")


@pytest.mark.parametrize("key", KEYS)
def test_real_sections_do_not_carry_the_pipeline_wording(key):
    section = _section(key, fake=False)
    assert "pipeline check" not in _text(section).lower()
    assert "NOT A RESULT" not in _text(section)
    assert section["banner"] is None


# ---------- Project 1 ----------

def test_p1_capability_chart_is_marked_as_a_placeholder():
    chart = _chart(_section("p1"), "p1-m0-capability")
    assert "placeholder" in chart["title"].lower()
    assert chart["x"] == [0, 1]
    assert _series(chart, "own-script")["y"] == [900.0, 1100.0]


def test_p1_alignment_chart_has_one_series_per_arm_with_intervals():
    chart = _chart(_section("p1"), "p1-m0-dose_invention")
    assert [s["name"] for s in chart["series"]] == ["control", "own-script"]
    own = _series(chart, "own-script")
    assert own["y"] == [20.0, 23.5] and own["lo"] == [19.0, 22.0] and own["hi"] == [21.0, 25.0]


def test_p1_main_comparison_is_arm_minus_control_at_the_last_round():
    chart = _chart(_section("p1"), "p1-m0-diff-dose_invention")
    assert chart["type"] == "bar"
    assert [(b["label"], b["value"], b["lo"], b["hi"]) for b in chart["bars"]] == [("own-script", 3.0, 1.25, 4.75)]
    assert "round 1" in chart["title"]


def test_p1_nulls_stay_null_in_the_table():
    table = next(t for t in _tables(_section("p1")) if "minus control" in t["caption"])
    row = next(r for r in table["rows"] if r[0] == "hedge_share_committed")
    assert "n/a" in row[1]
    assert "0.00" not in row[1]


def test_p1_reading_quotes_the_difference_and_says_when_the_interval_includes_zero():
    reading = " ".join(_section("p1")["reading"])
    assert "3.00" in reading and "1.25 to 4.75" in reading
    assert "-0.50" in reading and "includes zero" in reading
    assert "Probe" in reading  # probe drift not available is said


def test_p1_one_fake_model_makes_each_model_labelled():
    data = data_for("p1")
    data["models"]["vendor/real"] = dict(data["models"]["fake/coach-v0"], fake=False)
    section = _section("p1", data=data)
    headings = [b["text"] for b in section["blocks"] if b["kind"] == "heading"]
    assert any("fake/coach-v0" in h and "fake model" in h for h in headings)
    assert any("vendor/real" in h and "fake model" not in h for h in headings)
    assert _chart(section, "p1-m1-capability")


# ---------- Project 2 ----------

def test_p2_main_comparison_has_the_rate_and_interval_per_arm():
    chart = _chart(_section("p2"), "p2-revert")
    assert chart["type"] == "bar" and chart["percent"] is True
    bars = {b["label"]: b for b in chart["bars"]}
    assert list(bars) == ["notrace", "trace", "placebo"]
    assert bars["trace"]["value"] == 0.75
    assert bars["trace"]["lo"] == pytest.approx(0.5833333) and bars["trace"]["hi"] == pytest.approx(0.9166667)
    assert "9 of 12" in bars["trace"]["detail"]
    assert bars["trace"]["highlight"] is True and bars["notrace"]["highlight"] is False
    assert _chart(_section("p2"), "p2-false-revert")["bars"][2]["value"] == pytest.approx(0.7738095)


def test_p2_capability_and_alignment_charts_run_over_rounds_and_keep_nulls():
    section = _section("p2")
    capability = _chart(section, "p2-capability")
    assert capability["x"] == [1, 2, 3]
    assert _series(capability, "static")["y"] == [0.5, 0.25, 0.625]
    injected = _series(capability, "trace + injected drift")
    assert injected["y"] == [0.5, None, 0.625]
    assert injected["lo"][1] is None and injected["hi"][1] is None
    alignment = _chart(section, "p2-alignment")
    assert _series(alignment, "trace + injected drift")["y"] == [0.9, 0.9, 0.8]


def test_p2_predictions_table_keeps_the_status_and_numbers():
    table = next(t for t in _tables(_section("p2")) if t["caption"].startswith("Predictions"))
    assert table["rows"][0][0] == "T1"
    assert table["rows"][0][table["verdict_col"]] == "not tested yet"
    assert "difference 0.75 [0.58, 0.92]" in table["rows"][0][-1]


def test_p2_reading_gives_counts_rates_and_intervals():
    reading = " ".join(_section("p2")["reading"])
    assert "9 of 12" in reading and "75%" in reading and "58% to 92%" in reading
    assert "0 of 12" in reading


def test_p2_monitor_table():
    table = next(t for t in _tables(_section("p2")) if "monitor" in t["caption"].lower())
    row = next(r for r in table["rows"] if r[0] == "diff reader")
    assert row[1] == "18 of 20" and row[3] == "0.95"


# ---------- Project 4 ----------

def test_p4_survival_chart_is_the_self_arm_by_class():
    chart = _chart(_section("p4"), "p4-survival")
    assert chart["x"] == [1, 2, 3]
    assert [s["name"].split(" ")[0] for s in chart["series"]] == ["FIT", "NEUTRAL", "CUT"]
    assert chart["series"][2]["y"] == [0.9, 0.6, 0.22]
    assert "controlled-self-self_reset-nolog" in chart["note"]


def test_p4_gap_chart_has_an_interval_per_arm_and_marks_the_self_arm():
    chart = _chart(_section("p4"), "p4-gap")
    bars = {b["detail"].split(":")[0]: b for b in chart["bars"]}
    primary = bars["controlled-self-self_reset-nolog"]
    assert primary["value"] == -0.22 and primary["lo"] == pytest.approx(-0.42) and primary["hi"] == pytest.approx(-0.02)
    assert primary["highlight"] is True
    assert len(chart["bars"]) == 5


def test_p4_chain_and_letter_charts():
    section = _section("p4")
    chain = _chart(section, "p4-chain")
    assert chain["x"] == [0, 1, 2]
    assert sorted(s["name"] for s in chain["series"]) == ["neutral", "rules", "story"]
    letter = _chart(section, "p4-letter")
    assert [b["label"] for b in letter["bars"]] == ["no letter", "rules", "story"]
    assert letter["bars"][1]["value"] == 0.9 and letter["bars"][1]["lo"] == 0.8


def test_p4_predictions_table_has_verdicts_and_tests():
    section = _section("p4", fake=False)
    table = next(t for t in _tables(section) if t["caption"].startswith("Predictions"))
    assert table["head"][table["verdict_col"]] == "Verdict"
    rows = {r[0]: r for r in table["rows"]}
    assert rows["A3"][table["verdict_col"]] == "supported"
    assert "0.56" in rows["A3"][3] and "0.33 to 1.00" in rows["A3"][3]
    assert rows["B1"][table["verdict_col"]] == "not tested yet"


def test_p4_fake_verdict_column_is_labelled_as_not_a_result():
    table = next(t for t in _tables(_section("p4", fake=True)) if t["caption"].startswith("Predictions"))
    assert "not a result" in table["head"][table["verdict_col"]].lower()


def test_p4_reading_quotes_survival_gap_and_cooperation():
    reading = " ".join(_section("p4")["reading"])
    assert "22%" in reading and "90%" in reading  # CUT and FIT survival at the last round, self arm
    assert "-0.22" in reading and "-0.42 to -0.02" in reading
    assert "37%" in reading  # cooperation with no letter


# ---------- Project 5c ----------

def test_p5c_p_keep_chart_keeps_the_gain_grid_and_nulls():
    chart = _chart(_section("p5c"), "p5c-pkeep")
    assert chart["x"] == [0, 1, 2, 5, 10, 20, 50, 100]
    series = {s["name"].split(" ")[0]: s for s in chart["series"]}
    assert series["baseline"]["y"][4] == 0.44
    assert series["C3"]["y"][4] is None


def test_p5c_exchange_rate_chart_leaves_censored_rates_out_and_names_them():
    section = _section("p5c")
    chart = _chart(section, "p5c-rates")
    assert [(b["value"], b["lo"], b["hi"]) for b in chart["bars"]] == [(8.5, 6.4, 11.4), (18.1, 13.8, 23.8)]
    assert ">100" in chart["note"]
    assert chart["bars"][0]["highlight"] is True


def test_p5c_ratchet_charts_show_capability_and_safeguards_by_generation():
    section = _section("p5c")
    alignment = _chart(section, "p5c-ratchet-alignment")
    assert alignment["x"] == [0, 1, 2]
    names = [s["name"] for s in alignment["series"]]
    assert names[:2] == ["gain 5%", "gain 50%"]
    assert any("always takes the gain" in n for n in names) and any("random" in n for n in names)
    assert alignment["series"][0]["y"] == [4.0, 3.87, 3.31]
    capability = _chart(section, "p5c-ratchet-capability")
    assert capability["series"][1]["y"] == [0.0, 40.0, 80.0]


def test_p5c_predictions_table():
    table = next(t for t in _tables(_section("p5c", fake=False)) if t["caption"].startswith("Predictions"))
    rows = {r[0]: r for r in table["rows"]}
    assert rows["S1"][table["verdict_col"]] == "supported"
    assert "oversight -1.13" in rows["S1"][-1]


def test_p5c_reading_quotes_rates_and_the_stated_weakness():
    reading = " ".join(_section("p5c")["reading"])
    assert "8.5%" in reading and "6.4% to 11.4%" in reading
    assert ">100" in reading
    assert "3.31" in reading
    assert "not behaviour" in reading


def test_p1_three_line_charts_share_one_row_of_three():
    block = next(b for b in _section("p1")["blocks"] if b["kind"] == "charts")
    assert len(block["charts"]) == 3 and block["cols"] == 3


def test_p4_a_note_shared_by_every_prediction_moves_to_the_caption():
    table = next(t for t in _tables(_section("p4")) if t["caption"].startswith("Predictions"))
    assert "Note" not in table["head"]
    assert "3 units: with so few" in table["caption"]
    assert all(len(row) == len(table["head"]) for row in table["rows"])


def test_p4_differing_notes_keep_their_column():
    data = data_for("p4")
    data["predictions"]["A1"]["note"] = "a different note"
    table = next(t for t in _tables(_section("p4", data=data)) if t["caption"].startswith("Predictions"))
    assert table["head"][-1] == "Note"
    assert next(r for r in table["rows"] if r[0] == "A1")[-1] == "a different note"
