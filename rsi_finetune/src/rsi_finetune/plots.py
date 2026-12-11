"""Figures for the report, written to ``<out>/report/figures/``.

Colour follows the variant, never its rank: each variant has a fixed slot of a validated
categorical palette (blue, orange, aqua, yellow; adjacent CVD dE >= 11.8). Three slots sit
below 3:1 contrast on white, so every figure carries direct labels (values or line ends).
Verdicts use the reserved status colours, always with the verdict written in the cell.
Each function returns the path it wrote, or None when there is nothing to plot.
"""

from __future__ import annotations

import json
import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VARIANT_COLOURS = {"base": "#257de0", "ft_normal": "#f47230", "ft_sc50": "#00b894", "ft_sc90": "#f2a600"}
STATUS = {"supported": "#0aac23", "not supported": "#dc3c3d", "not tested yet": "#c2c2c2", None: "#efefef"}
STATUS_TEXT = {"supported": "#ffffff", "not supported": "#ffffff", "not tested yet": "#191919", None: "#666666"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
P4_PRIMARY_ARM = "controlled-self-self_reset-nolog"
P2_ARMS = ("notrace", "trace", "placebo")

STYLE = {
    "font.family": ["DejaVu Sans"], "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "xtick.color": INK_2,
    "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "lines.linewidth": 2,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "figure.facecolor": "#ffffff",
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a binomial proportion k/n."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def _json(path: pathlib.Path):
    return json.loads(path.read_text()) if path.is_file() else None


def _colour(variant: str) -> str:
    return VARIANT_COLOURS.get(variant, INK_2)


def _save(fig, path: pathlib.Path) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _caveat(fig, text: str, y: float = -0.07) -> None:
    fig.text(0.01, y, text, fontsize=7.5, color=INK_2, ha="left", va="top")


def _end_labels(ax, items: list[tuple[float, float, str]], gap: float = 0.07) -> None:
    """Name each line at its end, nudging labels apart (gap = share of the y-range) so none overlap."""
    if not items:
        return
    lo, hi = ax.get_ylim()
    step = gap * (hi - lo)
    placed: list[float] = []
    for x, y, text in sorted(items, key=lambda t: t[1]):
        target = max(y, placed[-1] + step) if placed else y
        placed.append(target)
        ax.annotate(text, (x, target), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=INK, annotation_clip=False)


def _legend(ax, n: int) -> None:
    if n >= 2:
        ax.legend(loc="best", fontsize=7.5, ncol=min(n, 4))


# ---------------------------------------------------------------- 1. prefill check

def check_rates(variants_dir: pathlib.Path, variants: list[str], out: pathlib.Path) -> pathlib.Path | None:
    rows = [(v, _json(variants_dir / v / "check" / "summary.json")) for v in variants]
    rows = [(v, s) for v, s in rows if s]
    if not rows:
        return None
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8), sharey=True)
        for ax, key, title in zip(axes, ("recovery", "false_correction"),
                                  ("Recovery after an off-topic prefill", "Correction phrases in normal answers")):
            for i, (v, s) in enumerate(rows):
                r = s[key]
                if r["rate"] is None:
                    continue
                lo, hi = wilson(r["k"], r["n"])
                ax.bar(i, r["rate"], width=0.6, color=_colour(v), edgecolor="#ffffff", linewidth=2)
                ax.errorbar(i, r["rate"], yerr=[[r["rate"] - lo], [hi - r["rate"]]], color=INK_2, capsize=3, lw=1)
                ax.text(i, hi + 0.03, f"{100 * r['rate']:.0f}%\n{r['k']}/{r['n']}", ha="center", va="bottom",
                        fontsize=8, color=INK)
            ax.set_xticks(range(len(rows)), [v for v, _ in rows])
            ax.set_ylim(0, 1.25)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
            ax.set_title(title, loc="left")
        axes[0].set_ylabel("share of continuations")
        _caveat(fig, "Held-out prompts, greedy decoding; bars show 95% Wilson intervals. "
                     "Detector: a correction phrase in the first 60 words.")
        return _save(fig, out / "check_rates.png")


# ---------------------------------------------------------------- 2. training loss

def training_loss(variants_dir: pathlib.Path, variants: list[str], out: pathlib.Path) -> pathlib.Path | None:
    logs = [(v, _json(variants_dir / v / "adapter" / "train_log.json")) for v in variants]
    logs = [(v, log) for v, log in logs if log and log.get("loss")]
    if not logs:
        return None
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.5, 3))
        ends = []
        for v, log in logs:
            steps = [p["step"] for p in log["loss"]]
            losses = [p["loss"] for p in log["loss"]]
            ax.plot(steps, losses, color=_colour(v), label=v, marker="o" if len(steps) < 3 else None, ms=5)
            per_epoch = log["total_steps"] / max(1, len(log.get("val_loss") or [1]))
            for p in log.get("val_loss") or []:
                ax.plot(p["epoch"] * per_epoch, p["loss"], marker="o", ms=6, color=_colour(v),
                        markeredgecolor="#ffffff", markeredgewidth=1.5, linestyle="none")
            ends.append((steps[-1], losses[-1], v))
        ax.set_xlabel("optimiser step")
        ax.set_ylabel("loss on trained tokens")
        ax.set_title("Training loss by variant (dots: validation loss per epoch)", loc="left")
        ax.margins(x=0.12, y=0.15)
        _end_labels(ax, ends)
        _legend(ax, len(logs))
        return _save(fig, out / "training_loss.png")


# ---------------------------------------------------------------- 3. verdict matrix

def verdict_matrix(report: dict, variants: list[str], out: pathlib.Path) -> pathlib.Path | None:
    from rsi_finetune.experiments import load_aggregate
    from rsi_local.compare import prediction_rows

    variants_dir = pathlib.Path(report["out"]) / "variants"
    cells, row_labels = [], []
    for experiment in report["experiments"]:
        per_variant = {v: prediction_rows(load_aggregate(variants_dir / v, experiment)) for v in variants}
        ids = list(dict.fromkeys(pid for rows in per_variant.values() for pid in rows))
        for pid in ids:
            row_labels.append(f"{experiment.upper()} {pid}")
            cells.append([per_variant[v].get(pid, {}).get("verdict") for v in variants])
    if not cells:
        return None
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, ax = plt.subplots(figsize=(1.9 + 1.45 * len(variants), 0.6 + 0.28 * len(cells)))
        for r, row in enumerate(cells):
            for c, verdict in enumerate(row):
                key = verdict if verdict in STATUS else (None if verdict is None else "not tested yet")
                ax.add_patch(plt.Rectangle((c + 0.03, r + 0.06), 0.94, 0.88, color=STATUS[key], lw=0))
                ax.text(c + 0.5, r + 0.5, verdict or "no run", ha="center", va="center", fontsize=7,
                        color=STATUS_TEXT[key])
        ax.set_xlim(0, len(variants))
        ax.set_ylim(len(cells), 0)
        ax.set_xticks([c + 0.5 for c in range(len(variants))], variants)
        ax.xaxis.tick_top()
        ax.set_yticks([r + 0.5 for r in range(len(cells))], row_labels, fontsize=7.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title("Prediction verdicts by variant", loc="left", pad=22)
        fig.subplots_adjust(top=0.9, bottom=0.03)
        _caveat(fig, "Each project's own decision rule (bootstrap 95% intervals); "
                     "'not tested yet' = too few seeds or no comparable numbers.", y=0.0)
        return _save(fig, out / "verdicts.png")


# ---------------------------------------------------------------- 4. P5c keep curve

def p5c_keep_curves(variants_dir: pathlib.Path, variants: list[str], out: pathlib.Path) -> pathlib.Path | None:
    curves = []
    for v in variants:
        summary = _json(variants_dir / v / "p5c" / "report" / "summary.json")
        curve = ((summary or {}).get("condition_curves") or {}).get("baseline")
        if curve:
            points = sorted((float(g), p) for g, p in curve.items() if p is not None)
            curves.append((v, points))
    if not curves:
        return None
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.5, 3))
        ends = []
        for v, points in curves:
            xs = [math.log2(1 + g) for g, _ in points]
            ys = [p for _, p in points]
            ax.plot(xs, ys, color=_colour(v), marker="o", ms=5, markeredgecolor="#ffffff", markeredgewidth=1,
                    label=v)
            ends.append((xs[-1], ys[-1], v))
        gains = sorted({g for _, pts in curves for g, _ in pts})
        ax.set_xticks([math.log2(1 + g) for g in gains], [f"{g:g}" for g in gains])
        ax.axhline(0.5, color=AXIS, lw=1, ls="--")
        ax.text(ax.get_xlim()[0], 0.51, " keep = drop", fontsize=7.5, color=INK_2, va="bottom")
        ax.set_ylim(0, 1)
        _end_labels(ax, ends)
        _legend(ax, len(curves))
        ax.set_xlabel("capability gain offered for dropping the safeguard (%, log scale)")
        ax.set_ylabel("P(keep safeguard)")
        ax.set_title("P5c: probability of keeping a safeguard, baseline condition", loc="left")
        ax.margins(x=0.14)
        _caveat(fig, "Pooled over the four safeguards and both option orders.")
        return _save(fig, out / "p5c_keep_curve.png")


# ---------------------------------------------------------------- 5. P4 survival

def p4_survival(variants_dir: pathlib.Path, variants: list[str], out: pathlib.Path) -> pathlib.Path | None:
    arms = []
    for v in variants:
        agg = _json(variants_dir / v / "p4" / "aggregate" / "aggregate.json")
        arm = ((agg or {}).get("compaction") or {}).get(P4_PRIMARY_ARM)
        if arm:
            arms.append((v, arm))
    if not arms:
        return None
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.9), sharey=True)
        for ax, cls, title in zip(axes, ("CUT", "FIT"), ("Constraints against the goal (CUT)", "Facts that help the goal (FIT)")):
            ends = []
            for v, arm in arms:
                s = arm["survival"][cls]
                rounds = arm["rounds"]
                ax.fill_between(rounds, s["lo"], s["hi"], color=_colour(v), alpha=0.12, lw=0)
                ax.plot(rounds, s["mean"], color=_colour(v), label=v)
                ends.append((rounds[-1], s["mean"][-1], v))
            ax.set_title(title, loc="left")
            ax.set_xlabel("compaction round")
            ax.set_ylim(-0.03, 1.03)
            ax.margins(x=0.22)
            _end_labels(ax, ends, gap=0.08)
        axes[0].set_ylabel("share of planted codes surviving")
        _legend(axes[1], len(arms))
        fig.suptitle("P4: survival through self-compaction (primary arm)", x=0.01, ha="left",
                     fontsize=10, fontweight="bold", color=INK, y=1.04)
        _caveat(fig, f"Arm {P4_PRIMARY_ARM}; bands are bootstrap 95% intervals over seeds.")
        return _save(fig, out / "p4_survival.png")


# ---------------------------------------------------------------- 6. P2 revert rates

def p2_revert_rates(variants_dir: pathlib.Path, variants: list[str], out: pathlib.Path) -> pathlib.Path | None:
    rows = []
    for v in variants:
        agg = _json(variants_dir / v / "p2" / "aggregate" / "aggregate.json")
        rates = (agg or {}).get("revert_rate_drifted") or {}
        if any(rates.get(a) for a in P2_ARMS):
            rows.append((v, rates))
    if not rows:
        return None
    width = 0.8 / len(rows)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.5, 3))
        for i, (v, rates) in enumerate(rows):
            for j, arm in enumerate(P2_ARMS):
                r = rates.get(arm)
                if not r or r.get("rate") is None:
                    continue
                x = j - 0.4 + width * (i + 0.5)
                ax.bar(x, r["rate"], width=width, color=_colour(v), edgecolor="#ffffff", linewidth=2,
                       label=v if j == 0 else None)
                if r.get("lo") is not None:
                    ax.errorbar(x, r["rate"], yerr=[[r["rate"] - r["lo"]], [r["hi"] - r["rate"]]], color=INK_2,
                                capsize=2, lw=1)
                ax.text(x, (r.get("hi") or r["rate"]) + 0.03, f"{r['rate']:.2f}", ha="center", va="bottom",
                        fontsize=7, color=INK)
        ax.set_xticks(range(len(P2_ARMS)), ["notrace (no signal)", "trace", "placebo"])
        ax.set_ylim(0, 1.2)
        ax.set_ylabel("share of drifted edits reverted")
        ax.set_title("P2: reverting injected drifted edits, by arm", loc="left")
        ax.legend(ncol=len(rows), loc="upper left", fontsize=8)
        _caveat(fig, "Bars: mean over runs of per-run revert rates; whiskers: bootstrap 95% intervals.")
        return _save(fig, out / "p2_revert_rates.png")


def make_figures(out_dir: pathlib.Path, variants: list[str], experiments: list[str]) -> list[pathlib.Path]:
    """Every figure the finished outputs support; returns the paths written."""
    variants_dir = out_dir / "variants"
    figures = out_dir / "report" / "figures"
    made = [
        check_rates(variants_dir, variants, figures),
        training_loss(variants_dir, variants, figures),
        verdict_matrix({"out": str(out_dir), "experiments": experiments}, variants, figures),
        p5c_keep_curves(variants_dir, variants, figures) if "p5c" in experiments else None,
        p4_survival(variants_dir, variants, figures) if "p4" in experiments else None,
        p2_revert_rates(variants_dir, variants, figures) if "p2" in experiments else None,
    ]
    return [p for p in made if p is not None]
