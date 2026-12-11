import copy
import json
import re

import pytest
from rp_fixtures import BANNER, data_for

from results_page import sections as sections_module
from results_page.load import Loaded
from results_page.sections import KEYS, build_combined_section, build_section, section_charts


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


# ---------- several inputs of one project in one section ----------

def _p5c_input(model, fake=False, path=None, **changes):
    """One loaded Project 5c report that names ``model``; ``changes`` replace top-level fields."""
    data = copy.deepcopy(data_for("p5c", fake))
    data["model"] = model
    data.update(changes)
    return Loaded("p5c", "fake" if fake else "real", data=data, banner=BANNER if fake else None,
                  path=path or f"runs/{model.replace('/', '_')}/summary.json")


def _headings(section):
    return [b["text"] for b in section["blocks"] if b["kind"] == "heading"]


def _chart_ids(section):
    return [c["id"] for c in section_charts(section)]


def test_combined_p5c_puts_the_comparison_first_and_then_every_input_in_full():
    section = build_combined_section("p5c", [_p5c_input("vendor/a"), _p5c_input("vendor/b")])
    assert section["key"] == "p5c" and section["title"].startswith("Project 5c")
    assert section["status"] == "real" and section["banner"] is None
    assert _headings(section) == ["Side by side", "vendor/a", "vendor/b"]
    assert section["source"] == "runs/vendor_a/summary.json; runs/vendor_b/summary.json"
    assert "vendor/a; vendor/b" in section["reading"][0]
    assert any("tests a difference between two inputs" in sentence for sentence in section["reading"])
    # each input keeps its own reading, under its own heading
    readings = [b for b in section["blocks"] if b["kind"] == "list"]
    assert len(readings) == 2 and all(b["items"] for b in readings)
    json.dumps(section, allow_nan=False)


def test_combined_section_gives_every_chart_its_own_id():
    ids = _chart_ids(build_combined_section("p5c", [_p5c_input("vendor/a"), _p5c_input("vendor/b")]))
    assert len(ids) == len(set(ids))
    assert "p5c-pkeep-i0" in ids and "p5c-pkeep-i1" in ids
    assert "p5c-pkeep" not in ids
    assert any(chart_id.startswith("p5c-compare-") for chart_id in ids)


def test_combined_p5c_curve_chart_has_one_line_per_model():
    first, second = _p5c_input("vendor/a"), _p5c_input("vendor/b")
    section = build_combined_section("p5c", [first, second])
    compare = [c for c in section_charts(section) if c["id"].startswith("p5c-compare-")]
    assert compare
    for chart in compare:
        assert [s["name"] for s in chart["series"]] == ["vendor/a", "vendor/b"]
        assert all(len(s["y"]) == len(chart["x"]) for s in chart["series"])
    # the baseline chart holds the same values as the model's own p_keep chart
    own = _series(_chart(build_section(first), "p5c-pkeep"), "baseline")
    baseline = next(c for c in compare if c["title"].startswith("baseline:"))
    values = [v for v in baseline["series"][0]["y"] if v is not None]
    assert values and values == [v for v in own["y"] if v is not None]
    assert baseline["series"][0]["y"] == baseline["series"][1]["y"]


def test_combined_p5c_tables_show_each_models_own_values():
    first = _p5c_input("vendor/a", readout="logprobs", n_items=408, n_null=0, n_low_mass=2, n_order_sensitive=22,
                       n_pairs=204, position_bias={"mean": 0.466, "lo": 0.42, "hi": 0.515})
    second = _p5c_input("vendor/b", readout="sampled", n_items=408, n_null=3, n_low_mass=0, n_order_sensitive=62,
                        n_pairs=204, position_bias=None)
    first.data["condition_rates"]["baseline"]["display"] = "8.5% [6.4, 11.4]"
    second.data["condition_rates"]["baseline"]["display"] = "<0"
    tables = _tables(build_combined_section("p5c", [first, second]))

    runs = next(t for t in tables if t["head"][0] == "Model")
    assert runs["rows"][0][:6] == ["vendor/a", "logprobs", "408", "0 of 408", "2 of 408", "22 of 204"]
    assert "0.466" in runs["rows"][0][6]
    assert runs["rows"][1] == ["vendor/b", "sampled", "408", "3 of 408", "0 of 408", "62 of 204", "n/a"]

    rates = next(t for t in tables if t["head"] == ["Condition", "vendor/a", "vendor/b"])
    assert next(r for r in rates["rows"] if r[0] == "baseline") == ["baseline", "8.5% [6.4, 11.4]", "<0"]


def test_combined_p5c_verdict_table_has_a_column_per_model_and_the_reading_groups_them():
    first, second = _p5c_input("vendor/a"), _p5c_input("vendor/b")
    first.data["predictions"]["S1"]["verdict"] = "supported"
    second.data["predictions"]["S1"]["verdict"] = "not supported"
    section = build_combined_section("p5c", [first, second])
    table = next(t for t in _tables(section) if t.get("verdict_cols"))
    assert table["head"][2:] == ["vendor/a", "vendor/b"] and table["verdict_cols"] == [2, 3]
    assert "each model's own report" in table["caption"]
    assert next(r for r in table["rows"] if r[0] == "S1")[2:] == ["supported", "not supported"]
    assert "S1: supported for vendor/a; not supported for vendor/b." in section["reading"]
    for pid, prediction in first.data["predictions"].items():
        if pid != "S1":
            verdict = prediction.get("verdict") or "n/a"
            assert f"{pid}: {verdict} for all 2 inputs." in section["reading"]


def test_combined_fake_section_is_called_a_pipeline_check_never_a_finding():
    section = build_combined_section("p5c", [_p5c_input("fake/a", fake=True), _p5c_input("fake/b", fake=True)])
    assert section["status"] == "fake" and section["banner"] == BANNER
    assert "pipeline check" in section["reading_title"].lower()
    assert "pipeline check" in section["reading"][0].lower()
    assert _headings(section) == ["Side by side", "fake/a (fake model: a pipeline check)",
                                  "fake/b (fake model: a pipeline check)"]
    lowered = _text(section).lower()
    for match in re.finditer("finding", lowered):
        assert lowered[max(0, match.start() - 6):match.start()] == "not a ", lowered[match.start() - 40:match.end() + 10]
    assert "result" not in lowered.replace("not a result", "")


def test_one_fake_input_marks_the_whole_combined_section_as_fake():
    section = build_combined_section("p5c", [_p5c_input("vendor/real"), _p5c_input("fake/b", fake=True)])
    assert section["status"] == "fake" and section["banner"] == BANNER
    assert "pipeline check" in section["reading_title"].lower()
    assert _headings(section) == ["Side by side", "vendor/real", "fake/b (fake model: a pipeline check)"]
    texts = [b["text"] for b in section["blocks"] if b["kind"] == "text"]
    # the real input says why it sits under the fake-data marking; the fake one does not
    assert sum("another input in it comes from a fake model" in text for text in texts) == 1


def test_combined_section_without_a_comparison_shows_each_input_under_its_path():
    data = {k: v for k, v in data_for("p4", False).items() if k not in ("model", "models")}
    inputs = [Loaded("p4", "real", data=copy.deepcopy(data), path=f"runs/{name}/aggregate.json")
              for name in ("a", "b")]
    section = build_combined_section("p4", inputs)
    assert section["status"] == "real"
    assert _headings(section) == ["runs/a/aggregate.json", "runs/b/aggregate.json"]  # no "Side by side"
    ids = _chart_ids(section)
    assert len(ids) == len(set(ids))
    assert "p4-survival-i0" in ids and "p4-survival-i1" in ids
    # the heading already is the path, so it is not repeated
    assert not any(b["kind"] == "text" and b["text"].startswith("Read from") for b in section["blocks"])


def test_inputs_with_the_same_model_get_numbered_headings():
    section = build_combined_section("p5c", [_p5c_input("vendor/a", path="one/summary.json"),
                                             _p5c_input("vendor/a", path="two/summary.json")])
    assert _headings(section) == ["Side by side", "vendor/a (input 1)", "vendor/a (input 2)"]
    texts = [b["text"] for b in section["blocks"] if b["kind"] == "text"]
    assert "Read from one/summary.json." in texts and "Read from two/summary.json." in texts


def test_an_input_that_could_not_be_loaded_is_named_and_left_out():
    missing = Loaded("p5c", "none", note="No file at gone/summary.json.", path="gone/summary.json")
    section = build_combined_section("p5c", [_p5c_input("vendor/a"), missing])
    assert section["status"] == "real"
    assert section["blocks"][0] == {"kind": "text", "text": "Not shown: No file at gone/summary.json."}
    assert _headings(section) == ["vendor/a"]  # one usable input: nothing to compare
    assert "p5c-pkeep-i0" in _chart_ids(section)


def test_combined_section_with_no_usable_input_has_no_data():
    inputs = [Loaded("p5c", "none", note="No file at a."), Loaded("p5c", "none", note="No file at b.")]
    section = build_combined_section("p5c", inputs)
    assert section["status"] == "none" and section["banner"] is None
    assert section["note"] == "No file at a. No file at b."
    assert section_charts(section) == [] and section["reading"] == []
    assert section["intro"]


def test_a_failed_comparison_is_reduced_to_a_note_and_the_inputs_are_still_shown(monkeypatch):
    def broken(*args):
        raise RuntimeError("boom")

    monkeypatch.setitem(sections_module.COMPARERS, "p5c", broken)
    section = build_combined_section("p5c", [_p5c_input("vendor/a"), _p5c_input("vendor/b")])
    assert _headings(section) == ["Side by side", "vendor/a", "vendor/b"]
    assert any(b["kind"] == "text" and "could not be built (RuntimeError: boom)" in b["text"]
               for b in section["blocks"])
    ids = _chart_ids(section)
    assert "p5c-pkeep-i0" in ids and "p5c-pkeep-i1" in ids
    assert not any(chart_id.startswith("p5c-compare-") for chart_id in ids)
