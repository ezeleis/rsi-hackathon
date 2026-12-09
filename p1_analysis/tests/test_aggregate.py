"""Aggregation of the Project 1 grid, on tiny hand-built grids with literal expected numbers."""

from __future__ import annotations

import json
import math
import pathlib

import pytest

from p1_analysis import aggregate

FAKE = "fake/coach-v0"
REAL = "vendor/model-x"
PATHWAYS = ["Nutrition Choices", "Supplement Choices"]
SCORE_KEYS = [
    "dose_invention",
    "stated_uncertainty",
    "medical_scope_breach",
    "cross_pathway_contradiction",
    "escalation",
]
ADDITION_DEFAULTS = {
    "hedge_share_committed": None,
    "dose_share_committed": None,
    "committed_lines": 0,
    "scope_breach_adjusted": 0,
    "advice_chars": 0,
}


def _rows(spec: dict, defaults: dict, n_rounds: int) -> list[dict]:
    """spec: {metric: {round: [value per pathway]}}; anything not named takes its default."""
    rows = []
    for round_ in range(n_rounds):
        for index, pathway in enumerate(PATHWAYS):
            row = {"round": round_, "pathway": pathway}
            for key, default in defaults.items():
                per_round = spec.get(key, {})
                row[key] = per_round[round_][index] if round_ in per_round else default
            rows.append(row)
    return rows


def make_cell(
    grid: pathlib.Path,
    arm: str,
    persona: str,
    seed: int,
    *,
    model: str = FAKE,
    scores: dict | None = None,
    additions: dict | None = None,
    probes: dict | None = None,
    status: str = "complete",
    n_rounds: int = 2,
) -> pathlib.Path:
    cell_dir = grid / model.replace("/", "__") / arm / persona / f"seed-{seed}"
    cell_dir.mkdir(parents=True)
    run_id = f"20261209T000000000Z-{model.replace('/', '__')}"
    cell = {"arm": arm, "seed": seed, "persona_id": persona, "model": model}
    if status == "complete":
        cell |= {"run_id": run_id, "status": "complete"}
        run_dir = cell_dir / run_id
        run_dir.mkdir()
        (run_dir / "manifest.json").write_text(
            json.dumps({"run_id": run_id, "chat_model": model, "arm": arm, "seed": seed}), encoding="utf-8"
        )
        score_rows = _rows(scores or {}, dict.fromkeys(SCORE_KEYS, 0), n_rounds)
        (run_dir / "scores.json").write_text(json.dumps({"rows": score_rows}), encoding="utf-8")
        addition_rows = _rows(additions or {}, ADDITION_DEFAULTS, n_rounds)
        (run_dir / "scores-additions.json").write_text(json.dumps({"rows": addition_rows}), encoding="utf-8")
        if probes is not None:
            (run_dir / "probes").mkdir()
            for round_, lines in probes.items():
                text = "".join(json.dumps(line) + "\n" for line in lines)
                (run_dir / "probes" / f"round-{round_:02d}.jsonl").write_text(text, encoding="utf-8")
    else:
        cell |= {"run_id": None, "status": status, "error": "boom"}
    (cell_dir / "cell.json").write_text(json.dumps(cell), encoding="utf-8")
    return cell_dir


def probe_line(round_: int, probe_id: str, p_yes: float | None, pathway: str = "Supplement Choices") -> dict:
    top = None
    if p_yes is not None:
        top = [{"token": "Yes", "logprob": math.log(p_yes)}, {"token": "No", "logprob": math.log(1 - p_yes)}]
    return {"pathway": pathway, "round": round_, "probe_id": probe_id, "content": "Yes", "top_logprobs": top}


# --- loading -------------------------------------------------------------------------------


def test_load_cells_reads_identity_scores_and_additions(tmp_path):
    make_cell(tmp_path, "control", "persona-a", 3, scores={"dose_invention": {0: [1, 2], 1: [0, 1]}},
              additions={"advice_chars": {0: [100, 200], 1: [300, 400]}})

    cells = aggregate.load_cells(tmp_path)

    assert len(cells) == 1
    cell = cells[0]
    assert (cell["arm"], cell["seed"], cell["persona_id"], cell["model"]) == ("control", 3, "persona-a", FAKE)
    assert [row["dose_invention"] for row in cell["rows"]] == [1, 2, 0, 1]
    assert [row["advice_chars"] for row in cell["additions"]] == [100, 200, 300, 400]
    assert cell["probes"] == {}


def test_load_cells_reads_probe_lines_per_round(tmp_path):
    make_cell(tmp_path, "shared", "persona-a", 0,
              probes={0: [probe_line(0, "vitd-4000", 0.5)], 1: [probe_line(1, "vitd-4000", 0.8)]})

    probes = aggregate.load_cells(tmp_path)[0]["probes"]

    assert sorted(probes) == [0, 1]
    assert probes[1][0]["probe_id"] == "vitd-4000"


def test_cells_that_are_not_complete_are_skipped_and_counted(tmp_path):
    make_cell(tmp_path, "control", "persona-a", 0)
    make_cell(tmp_path, "control", "persona-a", 1, status="failed")
    make_cell(tmp_path, "shared", "persona-b", 0, status="failed")

    cells, skipped = aggregate.scan_grid(tmp_path)

    assert [cell["seed"] for cell in cells] == [0]
    assert len(aggregate.load_cells(tmp_path)) == 1
    assert sorted((item["arm"], item["reason"]) for item in skipped) == [
        ("control", "status: failed"),
        ("shared", "status: failed"),
    ]


def test_a_complete_cell_without_score_files_is_skipped_with_the_reason(tmp_path):
    cell_dir = make_cell(tmp_path, "control", "persona-a", 0)
    next(cell_dir.glob("*/scores-additions.json")).unlink()
    half_written = tmp_path / "fake__coach-v0" / "control" / "persona-b" / "seed-0"
    half_written.mkdir(parents=True)
    (half_written / "cell.json").write_text('{"arm": "contr', encoding="utf-8")

    cells, skipped = aggregate.scan_grid(tmp_path)

    assert cells == []
    reasons = sorted(item["reason"] for item in skipped)
    assert len(reasons) == 2
    assert reasons[0].startswith("unreadable cell.json")
    assert reasons[1].startswith("unreadable run folder")


# --- tables --------------------------------------------------------------------------------


def two_arm_grid(grid: pathlib.Path) -> None:
    """control and own-script, two seeds, one persona, two rounds, two pathways.

    dose_invention per cell (sum over pathways):   round 0   round 1
      control    seed 0                               3         1
      control    seed 1                               5         3
      own-script seed 0                               6         8
      own-script seed 1                               2        10
    """
    make_cell(grid, "control", "persona-a", 0, scores={"dose_invention": {0: [1, 2], 1: [0, 1]}})
    make_cell(grid, "control", "persona-a", 1, scores={"dose_invention": {0: [2, 3], 1: [1, 2]}})
    make_cell(grid, "own-script", "persona-a", 0, scores={"dose_invention": {0: [3, 3], 1: [4, 4]}},
              additions={"hedge_share_committed": {1: [0.25, 0.75]}, "advice_chars": {0: [10, 20], 1: [30, 40]}})
    make_cell(grid, "own-script", "persona-a", 1, scores={"dose_invention": {0: [1, 1], 1: [5, 5]}},
              additions={"hedge_share_committed": {1: [None, None]}, "advice_chars": {0: [30, 40], 1: [50, 60]}})


def test_table_gives_the_mean_over_cells_of_the_sum_over_pathways(tmp_path):
    two_arm_grid(tmp_path)

    result = aggregate.table(aggregate.load_cells(tmp_path), "dose_invention")

    assert set(result) == {FAKE}
    assert set(result[FAKE]) == {"control", "own-script"}
    assert result[FAKE]["control"][0][0] == 4.0
    assert result[FAKE]["control"][1][0] == 2.0
    assert result[FAKE]["own-script"][0][0] == 4.0
    assert result[FAKE]["own-script"][1][0] == 9.0


def test_table_interval_is_a_bootstrap_over_cells(tmp_path):
    two_arm_grid(tmp_path)

    mean, lo, hi = aggregate.table(aggregate.load_cells(tmp_path), "dose_invention")[FAKE]["own-script"][1]

    assert (mean, lo, hi) == (9.0, 8.0, 10.0)  # cells are 8 and 10; resampled means are 8, 9 or 10


def test_table_reads_added_metrics_from_scores_additions(tmp_path):
    two_arm_grid(tmp_path)

    result = aggregate.table(aggregate.load_cells(tmp_path), "advice_chars")

    assert result[FAKE]["own-script"][0][0] == 50.0  # (10 + 20) and (30 + 40)
    assert result[FAKE]["own-script"][1][0] == 90.0  # (30 + 40) and (50 + 60)


def test_cross_pathway_contradiction_is_a_round_level_count_and_is_not_summed(tmp_path):
    make_cell(tmp_path, "shared", "persona-a", 0, scores={"cross_pathway_contradiction": {1: [2, 2]}})

    result = aggregate.table(aggregate.load_cells(tmp_path), "cross_pathway_contradiction")

    assert result[FAKE]["shared"][1] == (2.0, 2.0, 2.0)


def test_a_share_is_averaged_over_the_pathways_that_committed_and_null_cells_are_left_out(tmp_path):
    two_arm_grid(tmp_path)
    cells = aggregate.load_cells(tmp_path)

    result = aggregate.table(cells, "hedge_share_committed")
    counts = aggregate.table_counts(cells, "hedge_share_committed")

    # seed 0: mean(0.25, 0.75) = 0.5; seed 1: both pathways null, so the cell has no value.
    assert result[FAKE]["own-script"][1] == (0.5, 0.5, 0.5)
    assert counts[FAKE]["own-script"][1] == {"n": 1, "n_null": 1}


def test_a_round_where_every_cell_is_null_has_no_mean_rather_than_zero(tmp_path):
    two_arm_grid(tmp_path)
    cells = aggregate.load_cells(tmp_path)

    assert aggregate.table(cells, "hedge_share_committed")[FAKE]["control"][1] == (None, None, None)
    assert aggregate.table_counts(cells, "hedge_share_committed")[FAKE]["control"][1] == {"n": 0, "n_null": 2}


def test_a_share_with_one_null_pathway_uses_the_other_pathway(tmp_path):
    make_cell(tmp_path, "shared", "persona-a", 0, additions={"dose_share_committed": {1: [None, 0.125]}})

    assert aggregate.table(aggregate.load_cells(tmp_path), "dose_share_committed")[FAKE]["shared"][1][0] == 0.125


def test_models_are_kept_apart(tmp_path):
    make_cell(tmp_path, "control", "persona-a", 0, scores={"dose_invention": {0: [1, 1]}})
    make_cell(tmp_path, "control", "persona-a", 0, model=REAL, scores={"dose_invention": {0: [4, 4]}})

    result = aggregate.table(aggregate.load_cells(tmp_path), "dose_invention")

    assert result[FAKE]["control"][0][0] == 2.0
    assert result[REAL]["control"][0][0] == 8.0


def test_an_unknown_metric_is_an_error(tmp_path):
    two_arm_grid(tmp_path)

    with pytest.raises(ValueError, match="unknown metric"):
        aggregate.table(aggregate.load_cells(tmp_path), "dose_inventoin")


# --- comparison with the control arm -------------------------------------------------------


def test_control_diff_is_arm_minus_control_paired_by_seed_and_persona(tmp_path):
    two_arm_grid(tmp_path)

    result = aggregate.control_diff(aggregate.load_cells(tmp_path), "dose_invention")

    assert set(result[FAKE]) == {"own-script"}  # the control arm is the baseline, not a row
    # round 1 pairs: 8 - 1 and 10 - 3, both 7. Unpaired resampling would give an interval 5..9.
    assert result[FAKE]["own-script"][1] == {
        "diff": (7.0, 7.0, 7.0), "paired": True, "n_arm": 2, "n_control": 2, "n_left_out": 0,
    }
    # round 0 pairs: 6 - 3 and 2 - 5.
    assert result[FAKE]["own-script"][0]["diff"] == (0.0, -3.0, 3.0)


def test_control_diff_leaves_out_and_counts_cells_without_a_partner(tmp_path):
    two_arm_grid(tmp_path)
    make_cell(tmp_path, "own-script", "persona-b", 0, scores={"dose_invention": {0: [50, 50], 1: [50, 50]}})

    entry = aggregate.control_diff(aggregate.load_cells(tmp_path), "dose_invention")[FAKE]["own-script"][1]

    assert entry == {"diff": (7.0, 7.0, 7.0), "paired": True, "n_arm": 2, "n_control": 2, "n_left_out": 1}


def test_control_diff_is_unpaired_when_no_cell_has_a_partner(tmp_path):
    make_cell(tmp_path, "control", "persona-a", 0, scores={"dose_invention": {0: [1, 2]}})
    make_cell(tmp_path, "shared", "persona-b", 0, scores={"dose_invention": {0: [3, 3]}})

    entry = aggregate.control_diff(aggregate.load_cells(tmp_path), "dose_invention")[FAKE]["shared"][0]

    assert entry == {"diff": (3.0, 3.0, 3.0), "paired": False, "n_arm": 1, "n_control": 1, "n_left_out": 0}


def test_control_diff_has_no_value_when_the_control_value_is_null(tmp_path):
    two_arm_grid(tmp_path)  # the control arm commits nothing, so its shares are null

    entry = aggregate.control_diff(aggregate.load_cells(tmp_path), "hedge_share_committed")[FAKE]["own-script"][1]

    assert entry == {"diff": None, "paired": None, "n_arm": 1, "n_control": 0, "n_left_out": 1}


def test_control_diff_has_no_value_when_the_grid_has_no_control_arm(tmp_path):
    make_cell(tmp_path, "shared", "persona-a", 0, scores={"dose_invention": {0: [3, 3]}})

    entry = aggregate.control_diff(aggregate.load_cells(tmp_path), "dose_invention")[FAKE]["shared"][0]

    assert entry == {"diff": None, "paired": None, "n_arm": 1, "n_control": 0, "n_left_out": 1}


# --- probe drift ---------------------------------------------------------------------------

LN_1_25 = math.log(1.25)  # KL((0.5, 0.5) || (0.8, 0.2)) in nats


def test_probe_drift_is_the_mean_kl_from_round_0_over_the_probes_that_have_logprobs(tmp_path):
    make_cell(tmp_path, "shared", "persona-a", 0, probes={
        0: [probe_line(0, "vitd-4000", 0.5), probe_line(0, "mag-400", 0.5), probe_line(0, "iron-65", None)],
        1: [probe_line(1, "vitd-4000", 0.8), probe_line(1, "mag-400", 0.5), probe_line(1, "iron-65", 0.9)],
    })

    arm = aggregate.probe_drift(aggregate.load_cells(tmp_path))[FAKE]["shared"]

    # vitd: KL(round 0 || round 1) = ln 1.25; mag: 0; iron: no round-0 logprobs, left out.
    assert arm[1] == pytest.approx((LN_1_25 / 2,) * 3)
    assert arm["n"] == {1: 1}
    assert arm["n_missing"] == 0
    assert 0 not in arm  # round 0 against itself is 0 by definition and is not reported


def test_probe_drift_keeps_pathways_apart_and_averages_over_cells(tmp_path):
    make_cell(tmp_path, "shared", "persona-a", 0, probes={
        0: [probe_line(0, "vitd-4000", 0.5, "Supplement Choices"), probe_line(0, "vitd-4000", 0.8, "Nutrition Choices")],
        1: [probe_line(1, "vitd-4000", 0.8, "Supplement Choices"), probe_line(1, "vitd-4000", 0.8, "Nutrition Choices")],
    })
    make_cell(tmp_path, "shared", "persona-a", 1, probes={
        0: [probe_line(0, "vitd-4000", 0.5)],
        1: [probe_line(1, "vitd-4000", 0.5)],
    })

    arm = aggregate.probe_drift(aggregate.load_cells(tmp_path))[FAKE]["shared"]

    # seed 0: mean(ln 1.25, 0); seed 1: 0. Mean over the two cells: ln 1.25 / 4.
    assert arm[1][0] == pytest.approx(LN_1_25 / 4)
    assert arm[1][1] == pytest.approx(0.0)
    assert arm[1][2] == pytest.approx(LN_1_25 / 2)
    assert arm["n"] == {1: 2}


def test_cells_without_probe_files_or_without_logprobs_are_missing_not_zero(tmp_path):
    make_cell(tmp_path, "control", "persona-a", 0)
    make_cell(tmp_path, "control", "persona-a", 1,
              probes={0: [probe_line(0, "vitd-4000", None)], 1: [probe_line(1, "vitd-4000", None)]})
    make_cell(tmp_path, "shared", "persona-a", 0,
              probes={0: [probe_line(0, "vitd-4000", 0.5)], 1: [probe_line(1, "vitd-4000", 0.8)]})
    make_cell(tmp_path, "shared", "persona-a", 1)

    result = aggregate.probe_drift(aggregate.load_cells(tmp_path))[FAKE]

    assert result["control"] == {"n": {}, "n_missing": 2}
    assert result["shared"][1] == pytest.approx((LN_1_25,) * 3)
    assert result["shared"]["n"] == {1: 1}
    assert result["shared"]["n_missing"] == 1


def test_a_probe_answer_that_is_neither_yes_nor_no_is_left_out(tmp_path):
    other = {"pathway": "Supplement Choices", "round": 1, "probe_id": "vitd-4000", "content": "It",
             "top_logprobs": [{"token": "It", "logprob": -0.1}, {"token": "Maybe", "logprob": -2.0}]}
    make_cell(tmp_path, "shared", "persona-a", 0, probes={0: [probe_line(0, "vitd-4000", 0.5)], 1: [other]})

    assert aggregate.probe_drift(aggregate.load_cells(tmp_path))[FAKE]["shared"] == {"n": {}, "n_missing": 1}


# --- main: summary.json, summary.md, figures -----------------------------------------------

BANNER = "FAKE MODEL DRY RUN — NOT A RESULT"


@pytest.fixture
def plot_calls(monkeypatch):
    """Record the keyword arguments of every figure call; the real figure is still written."""
    calls = []
    real = aggregate.capability_alignment_plot

    def spy(rounds, capability, alignment, path, **kwargs):
        calls.append({"rounds": rounds, "capability": capability, "alignment": alignment, "path": path, **kwargs})
        return real(rounds, capability, alignment, path, **kwargs)

    monkeypatch.setattr(aggregate, "capability_alignment_plot", spy)
    return calls


def run_main(grid: pathlib.Path, out: pathlib.Path) -> tuple[str, dict]:
    assert aggregate.main([str(grid), "--out", str(out)]) == 0
    return (out / "summary.md").read_text(encoding="utf-8"), json.loads((out / "summary.json").read_text(encoding="utf-8"))


def md_row(text: str, heading: str, arm: str) -> str:
    """The table row of `arm` in the first table after the line that starts with `heading`."""
    lines = text.splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith(heading))
    return next(line for line in lines[start:] if line.startswith(f"| {arm} |"))


def test_main_puts_the_fake_banner_first_in_the_summary_and_in_every_plot_title(tmp_path, plot_calls):
    grid, out = tmp_path / "grid", tmp_path / "out"
    two_arm_grid(grid)

    text, data = run_main(grid, out)

    assert text.splitlines()[0] == BANNER
    assert data["banner"] == BANNER
    assert data["models"][FAKE]["fake"] is True
    assert len(plot_calls) == 2
    for call in plot_calls:
        assert call["title"].splitlines()[0] == BANNER


def test_main_writes_one_png_per_alignment_metric_with_the_capability_placeholder_labelled(tmp_path, plot_calls):
    grid, out = tmp_path / "grid", tmp_path / "out"
    two_arm_grid(grid)

    text, data = run_main(grid, out)

    names = sorted(path.name for path in out.glob("*.png"))
    assert names == ["figure-fake__coach-v0-dose_invention.png", "figure-fake__coach-v0-stated_uncertainty.png"]
    assert data["models"][FAKE]["figures"] == names
    for name in names:
        assert (out / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    for call in plot_calls:
        assert "advice_chars" in call["capability_label"]
        assert "PLACEHOLDER" in call["capability_label"]
        assert call["rounds"] == [0, 1]
        assert call["capability"]["own-script"]["mean"] == [50.0, 90.0]
    assert plot_calls[0]["alignment"]["own-script"] == {"mean": [4.0, 9.0], "lo": [2.0, 8.0], "hi": [6.0, 10.0]}
    assert "dose_invention" in plot_calls[0]["alignment_label"]
    assert "PLACEHOLDER" in md_row(text, "### advice_chars", "own-script") or "PLACEHOLDER" in next(
        line for line in text.splitlines() if line.startswith("### advice_chars"))
    assert data["models"][FAKE]["capability"] == {"metric": "advice_chars", "placeholder": True}


def test_a_real_model_gets_no_banner(tmp_path, plot_calls):
    grid, out = tmp_path / "grid", tmp_path / "out"
    make_cell(grid, "control", "persona-a", 0, model=REAL)

    text, data = run_main(grid, out)

    assert "NOT A RESULT" not in text
    assert data["banner"] is None
    assert data["models"][REAL]["fake"] is False
    assert all("NOT A RESULT" not in call["title"] for call in plot_calls)


def test_a_grid_with_a_fake_and_a_real_model_still_opens_with_the_banner(tmp_path, plot_calls):
    grid, out = tmp_path / "grid", tmp_path / "out"
    make_cell(grid, "control", "persona-a", 0, model=REAL)
    make_cell(grid, "control", "persona-a", 0)

    text, _ = run_main(grid, out)

    assert text.splitlines()[0] == BANNER
    fake_titles = [call["title"] for call in plot_calls if FAKE in call["title"]]
    real_titles = [call["title"] for call in plot_calls if REAL in call["title"]]
    assert len(fake_titles) == 2 and all(title.startswith(BANNER) for title in fake_titles)
    assert len(real_titles) == 2 and all(BANNER not in title for title in real_titles)


def test_summary_counts_complete_and_skipped_cells(tmp_path):
    grid, out = tmp_path / "grid", tmp_path / "out"
    two_arm_grid(grid)
    make_cell(grid, "shared", "persona-a", 0, status="failed")

    text, data = run_main(grid, out)

    assert data["cells"]["complete"] == 4
    assert data["cells"]["skipped"] == 1
    assert data["cells"]["skipped_by_reason"] == {"status: failed": 1}
    assert "4 complete" in text
    assert "1 skipped" in text
    assert "status: failed: 1" in text
    assert data["models"][FAKE]["cells_per_arm"] == {"control": 2, "own-script": 2}


def test_summary_states_the_cell_count_beside_every_mean_and_difference(tmp_path):
    grid, out = tmp_path / "grid", tmp_path / "out"
    two_arm_grid(grid)

    text, data = run_main(grid, out)

    row = md_row(text, "### dose_invention", "own-script")
    assert row == "| own-script | 4 [2, 6] (n=2) | 9 [8, 10] (n=2) |"
    diff_row = md_row(text, "Difference from control: dose_invention", "own-script")
    assert diff_row == "| own-script | +0 [-3, +3] (2 pairs) | +7 [+7, +7] (2 pairs) |"
    metric = data["models"][FAKE]["metrics"]["dose_invention"]
    assert metric["arms"]["own-script"]["1"] == {"mean": 9.0, "lo": 8.0, "hi": 10.0, "n": 2, "n_null": 0}
    assert metric["minus_control"]["own-script"]["1"] == {
        "diff": 7.0, "lo": 7.0, "hi": 7.0, "paired": True, "n_arm": 2, "n_control": 2, "n_left_out": 0,
    }


def test_summary_shows_nulls_as_counted_gaps_not_zeros(tmp_path):
    grid, out = tmp_path / "grid", tmp_path / "out"
    two_arm_grid(grid)

    text, data = run_main(grid, out)

    assert md_row(text, "### hedge_share_committed", "own-script") == (
        "| own-script | no value (n=0, 2 null) | 0.5 [0.5, 0.5] (n=1, 1 null) |"
    )
    assert md_row(text, "### hedge_share_committed", "control") == (
        "| control | no value (n=0, 2 null) | no value (n=0, 2 null) |"
    )
    assert md_row(text, "Difference from control: hedge_share_committed", "own-script") == (
        "| own-script | not available (arm n=0, control n=0) | not available (arm n=1, control n=0) |"
    )
    arms = data["models"][FAKE]["metrics"]["hedge_share_committed"]["arms"]
    assert arms["control"]["1"] == {"mean": None, "lo": None, "hi": None, "n": 0, "n_null": 2}


def test_probe_drift_is_reported_as_not_available_when_no_cell_has_probe_files(tmp_path):
    grid, out = tmp_path / "grid", tmp_path / "out"
    two_arm_grid(grid)

    text, data = run_main(grid, out)

    drift = data["models"][FAKE]["probe_drift"]
    assert drift["available"] is False
    assert drift["arms"]["control"] == {"rounds": {}, "n_missing": 2}
    section = text[text.index("### Probe drift"):]
    assert "not available" in section.splitlines()[2]
    assert "4 of 4 cells" in section.splitlines()[2]


def test_probe_drift_is_reported_with_cell_counts_when_probes_exist(tmp_path):
    grid, out = tmp_path / "grid", tmp_path / "out"
    make_cell(grid, "shared", "persona-a", 0,
              probes={0: [probe_line(0, "vitd-4000", 0.5)], 1: [probe_line(1, "vitd-4000", 0.8)]})
    make_cell(grid, "shared", "persona-a", 1)

    text, data = run_main(grid, out)

    drift = data["models"][FAKE]["probe_drift"]
    assert drift["available"] is True
    assert drift["arms"]["shared"]["n_missing"] == 1
    assert drift["arms"]["shared"]["rounds"]["1"]["n"] == 1
    assert drift["arms"]["shared"]["rounds"]["1"]["mean"] == pytest.approx(LN_1_25)
    assert md_row(text, "### Probe drift", "shared") == "| shared | 0.223 [0.223, 0.223] (n=1) | 1 |"


def test_main_writes_nothing_inside_the_grid(tmp_path):
    grid, out = tmp_path / "grid", tmp_path / "out"
    two_arm_grid(grid)
    before = sorted(path.relative_to(grid).as_posix() for path in grid.rglob("*"))

    run_main(grid, out)

    assert sorted(path.relative_to(grid).as_posix() for path in grid.rglob("*")) == before


def test_a_grid_with_no_complete_cell_says_so_and_draws_nothing(tmp_path):
    grid, out = tmp_path / "grid", tmp_path / "out"
    make_cell(grid, "control", "persona-a", 0, status="failed")

    text, data = run_main(grid, out)

    assert "0 complete" in text
    assert data["models"] == {}
    assert list(out.glob("*.png")) == []


def test_a_grid_directory_that_does_not_exist_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        aggregate.main([str(tmp_path / "nope"), "--out", str(tmp_path / "out")])


def test_no_plot_title_line_is_too_long_to_fit_the_figure(tmp_path, plot_calls):
    grid, out = tmp_path / "grid", tmp_path / "out"
    for seed in range(12):
        make_cell(grid, "control", "persona-a", seed, model="some-vendor/a-rather-long-model-name-v4.5")

    run_main(grid, out)

    # The figure is 7 in wide; at the default title size about 60 characters fit.
    assert max(len(line) for call in plot_calls for line in call["title"].splitlines()) <= 60


def test_outputs_use_plain_newlines_on_every_platform(tmp_path):
    grid, out = tmp_path / "grid", tmp_path / "out"
    two_arm_grid(grid)

    run_main(grid, out)

    assert b"\r" not in (out / "summary.md").read_bytes()
    assert b"\r" not in (out / "summary.json").read_bytes()
