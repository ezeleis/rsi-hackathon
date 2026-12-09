"""The capability/alignment figure: two stacked panels over rounds, one colour per arm."""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")  # before pyplot: figures are written to files, no display is needed

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

DPI = 150
_MAX_EXPLICIT_TICKS = 20  # beyond this, one tick per round is unreadable


def _series(values: list) -> list[float]:
    """None becomes NaN, which matplotlib draws as a gap."""
    return [float("nan") if value is None else float(value) for value in values]


def capability_alignment_plot(
    rounds: list[int],
    capability: dict[str, dict],
    alignment: dict[str, dict],
    path,
    *,
    title: str = "",
    capability_label: str = "capability",
    alignment_label: str = "alignment",
) -> pathlib.Path:
    """Write the figure as a PNG at 150 dpi and return its path.

    ``capability`` and ``alignment`` map arm name -> {"mean": [...], "lo": [...], "hi": [...]},
    each list aligned with ``rounds``. A None entry leaves a gap. An arm found in only one of
    the two dicts is drawn in that panel alone, in its own colour.
    """
    path = pathlib.Path(path)
    arms = list(dict.fromkeys([*capability, *alignment]))
    palette = plt.get_cmap("tab10").colors
    colours = {arm: palette[i % len(palette)] for i, arm in enumerate(arms)}

    figure, (top, bottom) = plt.subplots(
        2, 1, sharex=True, figsize=(7.0, 6.0), dpi=DPI, layout="constrained"
    )
    try:
        handles = {}
        for axis, data, label in (
            (top, capability, capability_label),
            (bottom, alignment, alignment_label),
        ):
            for arm, series in data.items():
                colour = colours[arm]
                axis.fill_between(
                    rounds,
                    _series(series["lo"]),
                    _series(series["hi"]),
                    color=colour,
                    alpha=0.2,
                    linewidth=0,
                )
                (line,) = axis.plot(
                    rounds, _series(series["mean"]), color=colour, marker="o", label=arm
                )
                handles.setdefault(arm, line)
            axis.set_ylabel(label)
            axis.grid(True, alpha=0.3)
        bottom.set_xlabel("round")
        if len(rounds) <= _MAX_EXPLICIT_TICKS:
            bottom.set_xticks(rounds)
        else:
            bottom.xaxis.set_major_locator(MaxNLocator(integer=True))
        if title:
            top.set_title(title)
        if handles:
            ordered = [arm for arm in arms if arm in handles]
            figure.legend(
                [handles[arm] for arm in ordered],
                ordered,
                loc="outside lower center",
                ncols=min(len(ordered), 4),
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=DPI, format="png")
    finally:
        plt.close(figure)
    return path
