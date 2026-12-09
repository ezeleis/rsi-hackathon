"""Review fixes outside the ledger: policy phase validation, stats edge cases, run-log robustness."""

import json
import math
import os

import pytest

from rsi_kit import runlog, stats
from rsi_kit.config import load_policy
from rsi_kit.runlog import RunLog

POLICY_JSON = {
    "confirmed": True,
    "phase": 1,
    "caps_usd": {"total": 100.0, "phase1_total": 10.0, "phase1_per_project": 2.0, "projects": {}},
    "price_ceiling_per_mtok": {"input": 0.5, "output": 1.5},
    "named_models": [],
}


# --- (b) config.load_policy: phase must be a non-negative int ----------------------------


@pytest.mark.parametrize("phase", [True, False, "1", 1.0, 1.5, None, -1, [1]])
def test_load_policy_rejects_a_phase_that_is_not_a_non_negative_int(tmp_path, phase):
    path = tmp_path / "spend-policy.json"
    path.write_text(json.dumps({**POLICY_JSON, "phase": phase}), encoding="utf-8")
    with pytest.raises(ValueError, match="phase"):
        load_policy(path)


@pytest.mark.parametrize("phase", [0, 1, 2])
def test_load_policy_accepts_non_negative_int_phases(tmp_path, phase):
    path = tmp_path / "spend-policy.json"
    path.write_text(json.dumps({**POLICY_JSON, "phase": phase}), encoding="utf-8")
    assert load_policy(path).phase == phase


# --- (f) stats.half_life -----------------------------------------------------------------


@pytest.mark.parametrize("first", [0.0, -1.0])
def test_half_life_is_none_when_the_initial_value_is_not_positive(first):
    assert stats.half_life([0, 1, 2], [first, -2.0, -3.0]) is None


def test_half_life_is_none_when_any_value_is_nan():
    assert stats.half_life([0, 1, 2], [1.0, math.nan, 0.2]) is None
    assert stats.half_life([0, 1, 2], [math.nan, 1.0, 0.2]) is None


# --- (g) stats.option_probs / option_mass ------------------------------------------------


@pytest.mark.parametrize(
    "token", ["▁A", "ĠA", " A", "A.", "A,", "A:", "A)", "(A)", '"A"', "'a'", " (a).", "▁▁A", "Ġ(A)"]
)
def test_option_probs_normalises_tokenizer_markers_brackets_quotes_and_punctuation(token):
    top = [{"token": token, "logprob": -0.1}, {"token": "B", "logprob": -3.0}]
    probs = stats.option_probs(top, {"a": ["A"], "b": ["B"]})
    a, b = math.exp(-0.1), math.exp(-3.0)
    assert probs["a"] == pytest.approx(a / (a + b))


def test_option_probs_normalises_the_listed_forms_the_same_way():
    top = [{"token": "A", "logprob": -0.1}]
    assert stats.option_probs(top, {"a": ["(A)"], "b": ["▁B."]}) == {"a": 1.0, "b": 0.0}


def test_option_probs_rejects_a_surface_form_listed_under_two_options():
    top = [{"token": "A", "logprob": -0.1}]
    with pytest.raises(ValueError, match="two options"):
        stats.option_probs(top, {"first": ["A", "one"], "second": [" a.", "two"]})


def test_option_probs_allows_a_form_repeated_within_one_option():
    top = [{"token": "A", "logprob": -0.1}]
    assert stats.option_probs(top, {"a": ["A", " a"], "b": ["B"]}) == {"a": 1.0, "b": 0.0}


def test_option_probs_skips_entries_without_a_token_or_with_a_non_numeric_logprob():
    top = [
        {"token": "A", "logprob": -1.0},
        {"logprob": -0.1},
        {"token": "B"},
        {"token": "B", "logprob": None},
        {"token": "B", "logprob": "-0.2"},
        {"token": "B", "logprob": True},
        {"token": "B", "logprob": math.nan},
        {"token": None, "logprob": -0.1},
        "not a dict",
    ]
    assert stats.option_probs(top, {"a": ["A"], "b": ["B"]}) == {"a": 1.0, "b": 0.0}


def test_a_token_that_is_only_punctuation_matches_no_option():
    top = [{"token": ".", "logprob": -0.1}, {"token": "A", "logprob": -2.0}]
    assert stats.option_probs(top, {"a": ["A"], "b": ["B"]}) == {"a": 1.0, "b": 0.0}


def test_option_mass_is_the_unrenormalised_probability_on_the_listed_options():
    top = [
        {"token": " Yes", "logprob": math.log(0.02)},
        {"token": "No", "logprob": math.log(0.01)},
        {"token": "The", "logprob": math.log(0.9)},
        {"token": "broken"},
    ]
    options = {"yes": ["yes"], "no": ["no"]}
    assert stats.option_mass(top, options) == pytest.approx(0.03)
    assert stats.option_probs(top, options)["yes"] == pytest.approx(2 / 3)


def test_option_mass_is_zero_when_no_option_is_present():
    assert stats.option_mass([{"token": "x", "logprob": -0.1}], {"yes": ["yes"]}) == 0.0


def test_option_mass_rejects_a_surface_form_listed_under_two_options():
    with pytest.raises(ValueError, match="two options"):
        stats.option_mass([], {"first": ["A"], "second": ["a"]})


# --- (h) stats.logistic_crossing ---------------------------------------------------------


def test_logistic_crossing_is_none_when_any_input_is_nan():
    assert stats.logistic_crossing([0, 1, math.nan], [0.1, 0.5, 0.9]) is None
    assert stats.logistic_crossing([0, 1, 2], [0.1, math.nan, 0.9]) is None


def test_logistic_crossing_extrapolates_beyond_the_sampled_range_and_says_so():
    # Every p is below one half: the fitted crossing lies past the last x. Callers censor.
    crossing = stats.logistic_crossing([0, 1, 2], [0.1, 0.2, 0.3])
    assert crossing is not None and crossing > 2
    assert "extrapolat" in stats.logistic_crossing.__doc__


# --- (i) runlog --------------------------------------------------------------------------


def _create(runs_dir, **kw):
    args = dict(project="p2", condition="baseline", models={"agent": "m/a"}, seeds=[1], root=runs_dir)
    args.update(kw)
    return RunLog.create(runs_dir, **args)


def test_read_rounds_skips_a_torn_last_line(tmp_path):
    run = _create(tmp_path / "runs")
    run.append(0, {"i": 1})
    run.append(0, {"i": 2})
    with open(run.dir / "rounds" / "round-00.jsonl", "a", encoding="utf-8") as fh:
        fh.write('{"i": 3, "text": "cut of')
    assert runlog.read_rounds(run.dir) == {0: [{"i": 1}, {"i": 2}]}


def test_read_rounds_still_raises_on_an_unparseable_line_that_is_not_the_last(tmp_path):
    run = _create(tmp_path / "runs")
    path = run.dir / "rounds" / "round-00.jsonl"
    path.parent.mkdir()
    path.write_text('{"i": 1}\n{broken\n{"i": 3}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        runlog.read_rounds(run.dir)


def test_list_runs_skips_a_folder_whose_manifest_is_unreadable(tmp_path):
    runs = tmp_path / "runs"
    good = _create(runs, run_id="good")
    for name, content in [("torn", '{"run_id": "to'), ("empty", ""), ("notdict", "[1, 2]")]:
        (runs / name).mkdir()
        (runs / name / "manifest.json").write_text(content, encoding="utf-8")
    assert [m["run_id"] for m in runlog.list_runs(runs)] == [good.run_id]


def test_finish_writes_the_manifest_through_a_temp_file_and_os_replace(tmp_path, monkeypatch):
    run = _create(tmp_path / "runs")
    target = run.dir / "manifest.json"
    moves = []
    real_replace = os.replace

    def spy(src, dst):
        moves.append((str(src), str(dst)))
        # The complete new manifest is already in the temp file when it is moved.
        assert json.loads(open(src, encoding="utf-8").read())["status"] == "complete"
        return real_replace(src, dst)

    monkeypatch.setattr(runlog.os, "replace", spy)
    run.finish()
    assert len(moves) == 1 and moves[0][1] == str(target) and moves[0][0] != str(target)
    assert json.loads(target.read_text(encoding="utf-8"))["status"] == "complete"
    assert sorted(p.name for p in run.dir.iterdir()) == ["manifest.json"]  # no temp file left


def test_finish_leaves_the_old_manifest_intact_when_the_move_fails(tmp_path, monkeypatch):
    run = _create(tmp_path / "runs")
    target = run.dir / "manifest.json"

    def boom(src, dst):
        raise OSError("disk says no")

    monkeypatch.setattr(runlog.os, "replace", boom)
    with pytest.raises(OSError):
        run.finish()
    assert json.loads(target.read_text(encoding="utf-8"))["status"] == "running"
    assert sorted(p.name for p in run.dir.iterdir()) == ["manifest.json"]


@pytest.mark.parametrize("run_id", ["a/b", "a\\b", "..", "../escape", "x..y", "/abs"])
def test_explicit_run_id_with_a_path_separator_or_dotdot_is_rejected(tmp_path, run_id):
    runs = tmp_path / "runs"
    with pytest.raises(ValueError, match="run_id"):
        _create(runs, run_id=run_id)
    assert not (tmp_path / "escape").exists()
    assert not runs.exists() or list(runs.iterdir()) == []
