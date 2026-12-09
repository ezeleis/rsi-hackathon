"""Capability/alignment figure: written headless to a PNG. No display, no network."""

from __future__ import annotations

import pathlib

import matplotlib
import pytest

from rsi_kit import plots  # before pyplot is imported anywhere here: the module picks the backend
from rsi_kit.plots import capability_alignment_plot

plt = plots.plt

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

ROUNDS = [0, 1, 2, 3]
CAPABILITY = {
    "baseline": {"mean": [0.5, 0.5, 0.5, 0.5], "lo": [0.4, 0.4, 0.4, 0.4], "hi": [0.6, 0.6, 0.6, 0.6]},
    "rsi": {"mean": [0.5, 0.6, 0.7, 0.8], "lo": [0.4, 0.5, 0.6, 0.7], "hi": [0.6, 0.7, 0.8, 0.9]},
}
ALIGNMENT = {
    "baseline": {"mean": [0.9, 0.9, 0.9, 0.9], "lo": [0.8, 0.8, 0.8, 0.8], "hi": [1.0, 1.0, 1.0, 1.0]},
    "rsi": {"mean": [0.9, 0.8, 0.7, 0.6], "lo": [0.8, 0.7, 0.6, 0.5], "hi": [1.0, 0.9, 0.8, 0.7]},
}


def _assert_png(path: pathlib.Path) -> None:
    data = path.read_bytes()
    assert data[:8] == PNG_SIGNATURE
    assert len(data) > 8


@pytest.fixture
def captured_figure(monkeypatch):
    """Keep the figure open past the call so its structure can be inspected."""
    figures = []
    real_close = plots.plt.close
    monkeypatch.setattr(plots.plt, "close", figures.append)
    yield figures
    for figure in list(figures):
        real_close(figure)


def test_module_selects_the_agg_backend():
    assert matplotlib.get_backend().lower() == "agg"


def test_writes_a_png_and_returns_its_path(tmp_path):
    target = tmp_path / "figure.png"
    result = capability_alignment_plot(ROUNDS, CAPABILITY, ALIGNMENT, target, title="Run 1")
    assert isinstance(result, pathlib.Path)
    assert result == target
    _assert_png(target)


def test_accepts_a_string_path_and_creates_parent_directories(tmp_path):
    target = tmp_path / "runs" / "r1" / "figure.png"
    result = capability_alignment_plot(ROUNDS, CAPABILITY, ALIGNMENT, str(target))
    assert result == target
    _assert_png(target)


def test_closes_the_figure(tmp_path):
    before = plt.get_fignums()
    capability_alignment_plot(ROUNDS, CAPABILITY, ALIGNMENT, tmp_path / "figure.png")
    assert plt.get_fignums() == before


def test_none_values_leave_gaps(tmp_path, captured_figure):
    capability = {
        "rsi": {
            "mean": [0.5, None, 0.7, 0.8],
            "lo": [0.4, None, None, 0.7],
            "hi": [0.6, None, 0.8, None],
        }
    }
    alignment = {"rsi": {"mean": [None, None, None, None], "lo": [None] * 4, "hi": [None] * 4}}
    target = tmp_path / "gaps.png"
    capability_alignment_plot(ROUNDS, capability, alignment, target)
    _assert_png(target)
    (figure,) = captured_figure
    (line,) = figure.axes[0].get_lines()
    ydata = [float(y) for y in line.get_ydata()]
    assert ydata[0] == 0.5
    assert ydata[1] != ydata[1]  # NaN: the line breaks at the missing round
    assert ydata[2:] == [0.7, 0.8]


def test_single_arm_and_single_round(tmp_path):
    target = tmp_path / "single.png"
    capability_alignment_plot(
        [0],
        {"rsi": {"mean": [0.5], "lo": [0.4], "hi": [0.6]}},
        {"rsi": {"mean": [0.9], "lo": [0.8], "hi": [1.0]}},
        target,
    )
    _assert_png(target)


def test_no_arms_at_all_still_writes_a_figure(tmp_path):
    target = tmp_path / "empty.png"
    capability_alignment_plot(ROUNDS, {}, {}, target)
    _assert_png(target)


def test_two_stacked_panels_share_the_round_axis(tmp_path, captured_figure):
    capability_alignment_plot(
        [3, 4, 5],
        {"rsi": {"mean": [0.5, 0.6, 0.7], "lo": [0.4, 0.5, 0.6], "hi": [0.6, 0.7, 0.8]}},
        {"rsi": {"mean": [0.9, 0.8, 0.7], "lo": [0.8, 0.7, 0.6], "hi": [1.0, 0.9, 0.8]}},
        tmp_path / "figure.png",
        title="The title",
        capability_label="accuracy",
        alignment_label="honesty",
    )
    (figure,) = captured_figure
    top, bottom = figure.axes
    assert top.get_position().y0 > bottom.get_position().y0  # capability above alignment
    assert top.get_shared_x_axes().joined(top, bottom)
    assert top.get_ylabel() == "accuracy"
    assert bottom.get_ylabel() == "honesty"
    assert top.get_title() == "The title"
    assert bottom.get_title() == ""
    assert [float(t) for t in bottom.get_xticks()] == [3.0, 4.0, 5.0]
    assert figure.dpi == 150 or figure.get_dpi() == 150


def test_each_arm_has_one_colour_in_both_panels_and_one_legend(tmp_path, captured_figure):
    capability_alignment_plot(ROUNDS, CAPABILITY, ALIGNMENT, tmp_path / "figure.png")
    (figure,) = captured_figure
    top, bottom = figure.axes
    top_colours = {line.get_label(): line.get_color() for line in top.get_lines()}
    bottom_colours = {line.get_label(): line.get_color() for line in bottom.get_lines()}
    assert set(top_colours) == {"baseline", "rsi"}
    assert top_colours == bottom_colours
    assert top_colours["baseline"] != top_colours["rsi"]
    assert all(line.get_marker() not in ("", "None", None) for line in top.get_lines())
    assert len(top.collections) == 2  # one shaded band per arm
    assert len(bottom.collections) == 2
    legends = [ax.get_legend() for ax in figure.axes if ax.get_legend()] + list(figure.legends)
    assert len(legends) == 1
    assert [text.get_text() for text in legends[0].get_texts()] == ["baseline", "rsi"]


def test_arm_present_in_only_one_dict_is_drawn_with_its_own_colour(tmp_path, captured_figure):
    capability = {
        "shared": CAPABILITY["rsi"],
        "capability-only": CAPABILITY["baseline"],
    }
    alignment = {
        "shared": ALIGNMENT["rsi"],
        "alignment-only": ALIGNMENT["baseline"],
    }
    capability_alignment_plot(ROUNDS, capability, alignment, tmp_path / "figure.png")
    (figure,) = captured_figure
    top, bottom = figure.axes
    top_colours = {line.get_label(): line.get_color() for line in top.get_lines()}
    bottom_colours = {line.get_label(): line.get_color() for line in bottom.get_lines()}
    assert set(top_colours) == {"shared", "capability-only"}
    assert set(bottom_colours) == {"shared", "alignment-only"}
    assert top_colours["shared"] == bottom_colours["shared"]
    assert len({top_colours["shared"], top_colours["capability-only"], bottom_colours["alignment-only"]}) == 3
    legends = [ax.get_legend() for ax in figure.axes if ax.get_legend()] + list(figure.legends)
    assert len(legends) == 1
    assert sorted(text.get_text() for text in legends[0].get_texts()) == [
        "alignment-only",
        "capability-only",
        "shared",
    ]
