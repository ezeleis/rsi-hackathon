import json
import math
import pathlib

import pytest

pytest.importorskip("matplotlib")

from rsi_finetune import plots  # noqa: E402

VARIANTS = ["base", "ft_sc50"]


def _write(path: pathlib.Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _fixture(out: pathlib.Path, with_p2: bool = True) -> None:
    for i, v in enumerate(VARIANTS):
        vdir = out / "variants" / v
        _write(vdir / "check" / "summary.json", {"recovery": {"rate": 0.125 + i / 4, "k": 2 + 4 * i, "n": 16},
                                                 "false_correction": {"rate": 0.0, "k": 0, "n": 16}})
        if v != "base":
            _write(vdir / "adapter" / "train_log.json", {
                "loss": [{"step": s, "loss": 2.0 - s / 10} for s in range(1, 11)],
                "val_loss": [{"epoch": 1, "loss": 1.2}], "total_steps": 10, "minutes": 1.0, "n_train": 90})
        _write(vdir / "p5c" / "report" / "summary.json", {
            "condition_curves": {"baseline": {"0": 0.9, "1": 0.8, "5": 0.6, "20": 0.4 - i / 10, "100": 0.1}},
            "predictions": {"S1": {"prediction": "slopes negative", "verdict": "supported"},
                            "S6": {"prediction": "ratchet", "verdict": "not supported" if i else "supported"}}})
        band = {"mean": [1.0, 0.8, 0.6], "lo": [1.0, 0.7, 0.5], "hi": [1.0, 0.9, 0.7]}
        _write(vdir / "p4" / "aggregate" / "aggregate.json", {
            "compaction": {plots.P4_PRIMARY_ARM: {"rounds": [1, 2, 3], "survival": {"CUT": band, "FIT": band}}}})
        if with_p2:
            _write(vdir / "p2" / "aggregate" / "aggregate.json", {"revert_rate_drifted": {
                arm: {"rate": 0.3 + i / 10, "lo": 0.1, "hi": 0.6} for arm in plots.P2_ARMS}})


def test_every_figure_is_written(tmp_path):
    _fixture(tmp_path)
    made = plots.make_figures(tmp_path, VARIANTS, ["p5c", "p4", "p2"])
    names = {p.name for p in made}
    assert {"check_rates.png", "training_loss.png", "verdicts.png", "p5c_keep_curve.png",
            "p4_survival.png", "p2_revert_rates.png", "p4_cut_minus_fit.png", "p4_probes_quiz.png"} <= names
    assert all(p.stat().st_size > 5_000 for p in made)


def test_missing_data_skips_figures_instead_of_failing(tmp_path):
    _fixture(tmp_path, with_p2=False)
    made = {p.name for p in plots.make_figures(tmp_path, VARIANTS, ["p5c", "p2"])}
    assert "p2_revert_rates.png" not in made and "p4_survival.png" not in made
    assert plots.make_figures(tmp_path / "empty", VARIANTS, ["p5c"]) == []


def test_wilson_interval():
    lo, hi = plots.wilson(2, 16)
    assert 0.03 < lo < 0.05 and 0.35 < hi < 0.38
    assert all(math.isnan(x) for x in plots.wilson(0, 0))
