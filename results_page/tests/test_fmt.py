import json
import math

from results_page.fmt import clean, esc, interval, num, pct, script_json


def test_clean_turns_nan_and_infinity_into_none_at_any_depth():
    data = {"a": [1.0, float("nan"), {"b": float("inf"), "c": (-float("inf"), 2)}], "d": None, "e": "x", "f": True}
    assert clean(data) == {"a": [1.0, None, {"b": None, "c": [None, 2]}], "d": None, "e": "x", "f": True}


def test_script_json_cannot_close_the_script_element():
    data = {"note": "</script><script>alert(1)</script>", "amp": "a & b", "line": "x\u2028y"}
    text = script_json(data)
    assert "</script" not in text.lower()
    assert "<" not in text and ">" not in text and "&" not in text
    assert "\u2028" not in text
    assert json.loads(text) == data


def test_script_json_writes_nan_as_null():
    text = script_json({"y": [0.5, float("nan"), None]})
    assert json.loads(text) == {"y": [0.5, None, None]}
    assert "NaN" not in text


def test_esc_escapes_markup_and_quotes():
    assert esc('<img src=x onerror="a">&') == "&lt;img src=x onerror=&quot;a&quot;&gt;&amp;"
    assert esc(None) == ""
    assert esc(3) == "3"


def test_num_and_pct_handle_missing_values():
    assert num(None) == "n/a"
    assert num(float("nan")) == "n/a"
    assert num("text") == "n/a"
    assert num(True) == "n/a"
    assert num(0.756, 2) == "0.76"
    assert num(-0.0001, 2) == "0.00"  # no "-0.00"
    assert num(3) == "3.00"
    assert pct(0.75) == "75%"
    assert pct(0.583333) == "58%"
    assert pct(None) == "n/a"
    assert pct(math.inf) == "n/a"


def test_interval_text():
    assert interval(0.58, 0.92) == "0.58 to 0.92"
    assert interval(0.58, 0.92, percent=True) == "58% to 92%"
    assert interval(None, 0.92) == "n/a"
    assert interval(-0.5, 0.0) == "-0.50 to 0.00"
