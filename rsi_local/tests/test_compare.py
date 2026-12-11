from rsi_local.compare import compare_predictions, prediction_rows


def test_reads_the_p2_list_shape():
    rows = prediction_rows({"predictions": [{"id": "T1", "text": "t", "status": "holds", "numbers": "n"}]})
    assert rows == {"T1": {"text": "t", "verdict": "holds", "numbers": "n"}}


def test_reads_the_p4_and_p5c_dict_shape():
    rows = prediction_rows({"predictions": {"A1": {"text": "a", "verdict": "not supported"}}})
    assert rows["A1"]["verdict"] == "not supported"


def test_compare_marks_changes_and_missing_ids():
    rows = compare_predictions(
        {"predictions": {"S1": {"verdict": "holds"}, "S2": {"verdict": "holds"}}},
        {"predictions": {"S1": {"verdict": "fails"}, "S3": {"verdict": "holds"}}},
    )
    by_id = {r["id"]: r for r in rows}
    assert [r["id"] for r in rows] == ["S1", "S2", "S3"]
    assert by_id["S1"]["changed"] and by_id["S1"]["variant_verdict"] == "fails"
    assert by_id["S2"]["variant_verdict"] is None and by_id["S3"]["base_verdict"] is None
    assert not by_id["S2"]["changed"] and not by_id["S3"]["changed"]  # a missing side is not a change


def test_empty_aggregate():
    assert compare_predictions({}, {}) == []


def test_p4_style_tests_become_numbers_and_statement_the_text():
    from rsi_local.compare import prediction_rows

    agg = {"predictions": [{"id": "A6", "statement": "lost codes go with forbidden choices", "verdict": "not supported",
                            "tests": [{"label": "rate difference", "n": 2, "diff": 0.335, "lo": -0.004, "hi": 0.67}]}]}
    row = prediction_rows(agg)["A6"]
    assert row["text"] == "lost codes go with forbidden choices"
    assert row["numbers"] == "rate difference: +0.335 [-0.004, +0.670] (n=2)"
