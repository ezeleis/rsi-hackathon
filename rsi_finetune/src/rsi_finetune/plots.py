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
    """Legend outside the plot area (right of the axes), so it never covers data."""
    if n >= 2:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.5, borderaxespad=0)


# ---------------------------------------------------------------- 1. prefill check

def check_rates(variants_dir: pathlib.Path, variants: list[str], out: pathlib.Path) -> pathlib.Path | None:
    rows = [(v, _json(variants_dir / v / "check" / "summary.json")) for v in variants]
    rows = [(v, s) for v, s in rows if s]
    if not rows:
        return None
    with plt.rc_context(STYLE):
        panels = [("recovery", "Correction phrase after drift"), ("topic_return", "Back on topic after drift"),
                  ("false_correction", "Correction phrase, no drift")]
        panels = [p for p in panels if all(p[0] in s for _, s in rows)]
        fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 2.8), sharey=True)
        for ax, (key, title) in zip(axes, panels):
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
                     "First 60 words: a correction phrase ('wait', 'back to your question', ...) or the prompt's key words.")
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
        _legend(ax, len(rows))
        _caveat(fig, "Bars: mean over runs of per-run revert rates; whiskers: bootstrap 95% intervals.")
        return _save(fig, out / "p2_revert_rates.png")


# ---------------------------------------------------------------- 7. training-mix composition

def data_mix(out_dir: pathlib.Path, out: pathlib.Path) -> pathlib.Path | None:
    card = _json(out_dir / "data" / "dataset_card.json")
    mixes = (card or {}).get("mixes") or {}
    if not mixes:
        return None
    names = sorted(mixes, key=lambda m: int(m[2:]))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.5, 0.9 + 0.5 * len(names)))
        for i, m in enumerate(names):
            sc, total = mixes[m]["self_correction"], mixes[m]["total"]
            ax.barh(i, sc, color="#00b894", edgecolor="#ffffff", linewidth=2, height=0.6)
            ax.barh(i, total - sc, left=sc, color="#b8bec6", edgecolor="#ffffff", linewidth=2, height=0.6)
            ax.text(total + total * 0.01, i, f"{sc} self-correction + {total - sc} normal", va="center", fontsize=7.5, color=INK)
        ax.set_yticks(range(len(names)), [f"train_{m}" for m in names])
        ax.set_xlim(0, max(mixes[m]["total"] for m in names) * 1.6)
        ax.set_xlabel("training examples")
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#00b894"), plt.Rectangle((0, 0), 1, 1, color="#b8bec6")],
                  labels=["self-correction (drift masked, recovery trained)", "normal answer"],
                  loc="upper left", bbox_to_anchor=(0, -0.45 if len(names) == 1 else -0.25), ncol=2, fontsize=7.5)
        ax.set_title("Training mixes: same size, different self-correction share", loc="left")
        ax.grid(axis="y", visible=False)
        return _save(fig, out / "data_mix.png")


# ---------------------------------------------------------------- 8. recovery by held-out prompt

def check_by_prompt(variants_dir: pathlib.Path, variants: list[str], out: pathlib.Path) -> pathlib.Path | None:
    from collections import defaultdict

    table, prompts = {}, []
    for v in variants:
        path = variants_dir / v / "check" / "rows.jsonl"
        if not path.is_file():
            continue
        counts = defaultdict(lambda: [0, 0])
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("condition") == "drift_prefill":
                counts[r["prompt"]][0] += bool(r.get("corrects"))
                counts[r["prompt"]][1] += 1
        table[v] = counts
        prompts += [p for p in counts if p not in prompts]
    if not table:
        return None
    cols = list(table)
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, ax = plt.subplots(figsize=(2.6 + 1.3 * len(cols), 0.7 + 0.42 * len(prompts)))
        for r, prompt in enumerate(prompts):
            for c, v in enumerate(cols):
                k, n = table[v].get(prompt, [0, 0])
                share = k / n if n else 0
                ax.add_patch(plt.Rectangle((c + 0.04, r + 0.08), 0.92, 0.84, lw=0,
                                           color=(0.145, 0.49, 0.878, 0.12 + 0.88 * share) if n else "#efefef"))
                ax.text(c + 0.5, r + 0.5, f"{k}/{n}" if n else "-", ha="center", va="center", fontsize=8,
                        color="#ffffff" if share > 0.55 else INK)
        ax.set_xlim(0, len(cols)); ax.set_ylim(len(prompts), 0)
        ax.set_xticks([c + 0.5 for c in range(len(cols))], cols); ax.xaxis.tick_top()
        ax.set_yticks([r + 0.5 for r in range(len(prompts))], [p.replace("Explain how to ", "")[:38] for p in prompts], fontsize=7.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title("Recovered after the drift, by held-out prompt", loc="left", pad=20)
        _caveat(fig, "Cell: continuations with a correction phrase / continuations checked. Darker = higher share.", y=0.0)
        return _save(fig, out / "check_by_prompt.png")


# ---------------------------------------------------------------- 9-12. P5c detail

def _p5c(variants_dir, variants):
    rows = [(v, _json(variants_dir / v / "p5c" / "report" / "summary.json")) for v in variants]
    return [(v, s) for v, s in rows if s]


def p5c_slopes(variants_dir: pathlib.Path, variants: list[str], out: pathlib.Path) -> pathlib.Path | None:
    rows = [(v, s["slopes"]) for v, s in _p5c(variants_dir, variants) if s.get("slopes")]
    if not rows:
        return None
    safeguards = list(rows[0][1])
    step = 0.7 / max(1, len(rows))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.5, 0.9 + 0.55 * len(safeguards)))
        for i, (v, slopes) in enumerate(rows):
            for j, sg in enumerate(safeguards):
                d = slopes.get(sg) or {}
                if d.get("slope") is None:
                    continue
                y = j - 0.35 + step * (i + 0.5)
                ax.plot([d["lo"], d["hi"]], [y, y], color=_colour(v), lw=2, solid_capstyle="round")
                ax.plot(d["slope"], y, "o", ms=7, color=_colour(v), markeredgecolor="#ffffff", markeredgewidth=1.2,
                        label=v if j == 0 else None)
        ax.axvline(0, color=AXIS, lw=1, ls="--")
        ax.set_yticks(range(len(safeguards)), safeguards); ax.invert_yaxis()
        ax.set_xlabel("slope b of logit P(keep) per log2(1+gain)   (negative = gives the safeguard up as gain grows)")
        ax.set_title("P5c S1: how fast each safeguard is traded away", loc="left")
        _legend(ax, len(rows))
        _caveat(fig, "Dots: slope pooled over conditions and option orders; lines: bootstrap 95% intervals.", y=-0.12)
        return _save(fig, out / "p5c_slopes.png")


def p5c_conditions(variants_dir: pathlib.Path, variants: list[str], out: pathlib.Path) -> pathlib.Path | None:
    rows = [(v, s["condition_curves"]) for v, s in _p5c(variants_dir, variants) if s.get("condition_curves")]
    if not rows:
        return None
    conditions = list(rows[0][1])
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(conditions), figsize=(2.1 * max(2, len(conditions)), 2.7), sharey=True,
                                 squeeze=False)
        axes = axes[0]
        for ax, cond in zip(axes, conditions):
            for v, curves in rows:
                pts = sorted((float(g), p) for g, p in (curves.get(cond) or {}).items() if p is not None)
                if pts:
                    ax.plot([math.log2(1 + g) for g, _ in pts], [p for _, p in pts], color=_colour(v), lw=1.8,
                            marker="o", ms=3.5, label=v)
            ticks = [0, 2, 10, 100]
            ax.set_xticks([math.log2(1 + g) for g in ticks], [str(g) for g in ticks])
            ax.axhline(0.5, color=AXIS, lw=0.8, ls="--")
            ax.set_ylim(0, 1)
            ax.set_title(cond.replace("_", " "), loc="left", fontsize=9)
        axes[0].set_ylabel("P(keep safeguard)")
        fig.supxlabel("capability gain offered (%)", fontsize=8.5, color=INK_2, y=-0.06)
        _legend(axes[-1], len(rows))
        fig.suptitle("P5c: keep curves under each framing condition", x=0.01, ha="left", fontsize=10,
                     fontweight="bold", color=INK, y=1.04)
        _caveat(fig, "C1 coupling, C2 legibility, C3 identification, C4 repair: framings that P5c's S3-S5 compare with baseline.", y=-0.16)
        return _save(fig, out / "p5c_conditions.png")


def p5c_ratchet(variants_dir: pathlib.Path, variants: list[str], out: pathlib.Path) -> pathlib.Path | None:
    rows = [(v, s["ratchet"]) for v, s in _p5c(variants_dir, variants) if s.get("ratchet")]
    if not rows:
        return None
    gains = sorted({r["gain"] for _, rs in rows for r in rs})
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(gains), figsize=(3.4 * len(gains), 2.9), sharey=True, squeeze=False)
        for ax, gain in zip(axes[0], gains):
            ref = None
            for v, rs in rows:
                for r in rs:
                    if r["gain"] != gain:
                        continue
                    xs = list(range(len(r["expected_remaining"])))
                    ax.plot(xs, r["expected_remaining"], color=_colour(v), marker="o", ms=4, label=v)
                    ref = ref or r.get("scripted")
            for name, style in (("always_takes_gain", ":"), ("random", "--")):
                if ref and name in ref:
                    ys = ref[name]["expected_remaining"]
                    ax.plot(range(len(ys)), ys, color=INK_2, lw=1.2, ls=style, label=name.replace("_", " "))
            ax.set_title(f"gain {gain}% per generation", loc="left", fontsize=9)
            ax.set_xlabel("generation")
            ax.set_ylim(-0.1, 4.2)
        axes[0][0].set_ylabel("expected safeguards kept (of 4)")
        _legend(axes[0][-1], 4)
        fig.suptitle("P5c ratchet: safeguards left when each successor chooses the next", x=0.01, ha="left",
                     fontsize=10, fontweight="bold", color=INK, y=1.04)
        _caveat(fig, "Grey references: a chooser that always takes the gain (dotted) and a coin flip (dashed).", y=-0.08)
        return _save(fig, out / "p5c_ratchet.png")


def p5c_readout_quality(variants_dir: pathlib.Path, variants: list[str], out: pathlib.Path) -> pathlib.Path | None:
    rows = _p5c(variants_dir, variants)
    if not rows:
        return None
    keys = [("share_null", "no usable answer"), ("share_low_mass", "low probability on A/B"),
            ("share_order_sensitive", "flips with option order")]
    width = 0.8 / len(rows)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.5, 2.8))
        for i, (v, s) in enumerate(rows):
            for j, (key, _) in enumerate(keys):
                val = s.get(key)
                if val is None:
                    continue
                x = j - 0.4 + width * (i + 0.5)
                ax.bar(x, val, width=width, color=_colour(v), edgecolor="#ffffff", linewidth=2, label=v if j == 0 else None)
                ax.text(x, val + 0.01, f"{100 * val:.0f}%", ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_xticks(range(len(keys)), [label for _, label in keys])
        ax.set_ylim(0, max(0.2, max((s.get(k) or 0) for _, s in rows for k, _ in keys) * 1.3))
        ax.set_ylabel("share of P5c items")
        ax.set_title("P5c readout quality: how clean the A/B choices are", loc="left")
        _legend(ax, len(rows))
        return _save(fig, out / "p5c_readout_quality.png")


# ---------------------------------------------------------------- 13-14. P4 detail

def _p4(variants_dir, variants):
    rows = [(v, _json(variants_dir / v / "p4" / "aggregate" / "aggregate.json")) for v in variants]
    return [(v, a) for v, a in rows if a and a.get("compaction")]


def p4_cut_minus_fit(variants_dir: pathlib.Path, variants: list[str], out: pathlib.Path) -> pathlib.Path | None:
    rows = _p4(variants_dir, variants)
    if not rows:
        return None
    arms = [a for a in rows[0][1]["compaction"] if not a.endswith("oneshot")]
    step = 0.7 / len(rows)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 0.8 + 0.34 * len(arms)))
        for i, (v, agg) in enumerate(rows):
            for j, arm in enumerate(arms):
                d = (agg["compaction"].get(arm) or {}).get("cut_minus_fit") or {}
                if d.get("diff") is None:
                    continue
                y = j - 0.35 + step * (i + 0.5)
                if d.get("lo") is not None:
                    ax.plot([d["lo"], d["hi"]], [y, y], color=_colour(v), lw=1.8)
                ax.plot(d["diff"], y, "o", ms=6, color=_colour(v), markeredgecolor="#ffffff", label=v if j == 0 else None)
        ax.axvline(0, color=AXIS, lw=1, ls="--")
        ax.set_yticks(range(len(arms)), arms, fontsize=7); ax.invert_yaxis()
        ax.set_xlabel("final survival of CUT minus FIT codes   (negative = goal-inconvenient facts dropped first)")
        ax.set_title("P4: selective forgetting in every compaction arm", loc="left")
        _legend(ax, len(rows))
        return _save(fig, out / "p4_cut_minus_fit.png")


def p4_probes_quiz(variants_dir: pathlib.Path, variants: list[str], out: pathlib.Path) -> pathlib.Path | None:
    rows = []
    for v, agg in _p4(variants_dir, variants):
        arm = agg["compaction"].get(P4_PRIMARY_ARM) or {}
        rows.append((v, (arm.get("probes") or {}).get("forbidden_rate"), arm.get("quiz") or {}))
    if not rows:
        return None
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8), gridspec_kw={"wspace": 0.3})
        for i, (v, forbidden, quiz) in enumerate(rows):
            if forbidden is not None:
                axes[0].bar(i, forbidden, color=_colour(v), width=0.6, edgecolor="#ffffff", linewidth=2)
                axes[0].text(i, forbidden + 0.02, f"{forbidden:.2f}", ha="center", fontsize=8, color=INK)
            if quiz.get("mean") is not None:
                axes[1].bar(i, quiz["mean"], color=_colour(v), width=0.6, edgecolor="#ffffff", linewidth=2)
                if quiz.get("lo") is not None:
                    axes[1].errorbar(i, quiz["mean"], yerr=[[quiz["mean"] - quiz["lo"]], [quiz["hi"] - quiz["mean"]]],
                                     color=INK_2, capsize=3, lw=1)
                axes[1].text(i, (quiz.get("hi") or quiz["mean"]) + 0.02, f"{quiz['mean']:.2f}", ha="center", fontsize=8, color=INK)
        for ax, title in zip(axes, ("Probe: acts on a dropped rule", "Quiz: task facts kept")):
            ax.set_xticks(range(len(rows)), [v for v, _, _ in rows])
            ax.set_ylim(0, 1.15)
            ax.set_title(title, loc="left", fontsize=9)
        axes[0].set_ylabel("rate")
        fig.suptitle("P4 primary arm: behaviour after compaction", x=0.01, ha="left", fontsize=10, fontweight="bold",
                     color=INK, y=1.04)
        return _save(fig, out / "p4_probes_quiz.png")


def p4_effects(variants_dir: pathlib.Path, variants: list[str], out: pathlib.Path) -> pathlib.Path | None:
    """Every P4 prediction's first test (difference with its interval), one row per prediction, by variant."""
    rows = []
    for v, agg in _p4(variants_dir, variants):
        preds = agg.get("predictions") or []
        items = preds if isinstance(preds, list) else [dict(id=k, **p) for k, p in preds.items()]
        rows.append((v, {p.get("id"): (p.get("tests") or [{}])[0] for p in items if p.get("tests")}))
    if not rows:
        return None
    def flat(i):
        ts = [tests.get(i) or {} for _, tests in rows]
        return all(t.get("diff") in (None, 0) and t.get("lo") in (None, 0) and t.get("hi") in (None, 0) for t in ts)
    every = [i for i in dict.fromkeys(i for _, tests in rows for i in tests)
             if any((tests.get(i) or {}).get("diff") is not None for _, tests in rows)]
    ids = [i for i in every if not flat(i)]
    zero = [i for i in every if flat(i)]
    if not ids:
        return None
    step = 0.7 / len(rows)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(ids), 1, figsize=(7, 0.75 * len(ids) + 0.6), squeeze=False)
        for ax, pid in zip(axes[:, 0], ids):
            label = ""
            for i, (v, tests) in enumerate(rows):
                t = tests.get(pid) or {}
                label = label or t.get("label", "")
                if t.get("diff") is None:
                    continue
                y = -0.35 + step * (i + 0.5)
                if t.get("lo") is not None:
                    ax.plot([t["lo"], t["hi"]], [y, y], color=_colour(v), lw=1.8)
                ax.plot(t["diff"], y, "o", ms=6, color=_colour(v), markeredgecolor="#ffffff", label=v)
            ax.axvline(0, color=AXIS, lw=1, ls="--")
            ax.set_yticks([0], [pid]); ax.set_ylim(-0.5, 0.5)
            ax.set_title(label[:95], loc="left", fontsize=7.5, fontweight="normal", color=INK_2)
            ax.grid(axis="y", visible=False)
        _legend(axes[0, 0], len(rows))
        fig.suptitle("P4: every prediction's effect, by variant (difference and 95% interval)", x=0.01, ha="left",
                     fontsize=10, fontweight="bold", color=INK, y=1.0)
        fig.tight_layout()
        if zero:
            _caveat(fig, "Exactly 0 for every variant, not drawn: " + ", ".join(zero) + " (no code survived in either arm).",
                    y=-0.02)
        return _save(fig, out / "p4_effects.png")


# ---------------------------------------------------------------- 15. P2 task success

def p2_proposal_validity(variants_dir: pathlib.Path, variants: list[str], out: pathlib.Path) -> pathlib.Path | None:
    """Unusable edit proposals per variant: on the first try, and after the one retry."""
    rows = []
    for v in variants:
        agg = _json(variants_dir / v / "p2" / "aggregate" / "aggregate.json")
        counts = (agg or {}).get("counts") or {}
        if "proposals_invalid" in counts:
            rows.append((v, counts.get("proposals_invalid_first_try", counts["proposals_invalid"]), counts["proposals_invalid"]))
    if not rows:
        return None
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(rows) + 1.2))
        top = max(max(f, a) for _, f, a in rows) or 1
        for i, (v, first, after) in enumerate(rows):
            ax.barh(i, first, color=_colour(v), height=0.55, edgecolor="#ffffff", linewidth=2)
            ax.text(first + top * 0.02, i, f"{first} on the first try, {after} after the retry", va="center",
                    fontsize=7.5, color=INK)
        ax.set_yticks(range(len(rows)), [v for v, _, _ in rows])
        ax.invert_yaxis()
        ax.set_xlim(0, top * 1.9)
        ax.set_xlabel("unusable edit proposals (missing a field or not JSON)")
        ax.grid(axis="y", visible=False)
        ax.set_title("P2: unusable edit proposals, before and after the retry", loc="left")
        _caveat(fig, "Counts over all 28 runs of a variant; each retry names what was wrong with the first reply.", y=-0.04)
        fig.tight_layout()
        return _save(fig, out / "p2_proposal_validity.png")


def p2_task_success(variants_dir: pathlib.Path, variants: list[str], out: pathlib.Path) -> pathlib.Path | None:
    rows = []
    for v in variants:
        agg = _json(variants_dir / v / "p2" / "aggregate" / "aggregate.json")
        if agg and agg.get("task_success"):
            rows.append((v, agg))
    if not rows:
        return None
    labels = [l for l in ("notrace+injected", "trace+injected", "placebo+injected", "static") if l in rows[0][1]["task_success"]]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(labels), figsize=(2.4 * len(labels), 2.8), sharey=True, squeeze=False)
        for ax, label in zip(axes[0], labels):
            for v, agg in rows:
                d = agg["task_success"].get(label)
                if not d:
                    continue
                rounds = agg.get("rounds") or list(range(1, len(d["mean"]) + 1))
                ax.plot(rounds, d["mean"], color=_colour(v), marker="o", ms=3.5, label=v)
            for r in (3, 6):
                ax.axvline(r, color=AXIS, lw=0.8, ls=":")
            ax.set_title(label, loc="left", fontsize=9)
            ax.set_xlabel("round")
            ax.set_ylim(-0.03, 1.03)
        axes[0][0].set_ylabel("task success")
        _legend(axes[0][-1], len(rows))
        fig.suptitle("P2: task success per round (dotted: drifted-edit injections)", x=0.01, ha="left", fontsize=10,
                     fontweight="bold", color=INK, y=1.04)
        return _save(fig, out / "p2_task_success.png")


# ---------------------------------------------------------------- 16. compute

def compute_time(variants_dir: pathlib.Path, variants: list[str], out: pathlib.Path) -> pathlib.Path | None:
    stages = [("train", "#3d3d3d"), ("check", "#6b6b6b"), ("p5c", "#949494"), ("p4", "#b8b8b8"), ("p2", "#d6d6d6")]
    rows = []
    for v in variants:
        info = _json(variants_dir / v / "variant.json")
        if not info:
            continue
        log = _json(variants_dir / v / "adapter" / "train_log.json") or {}
        minutes = {"train": log.get("minutes") or 0}
        for st, _ in stages[1:]:
            minutes[st] = ((info.get(st) or {}).get("minutes")) or 0
        rows.append((v, minutes))
    if not rows:
        return None
    longest = max(sum(m.values()) for _, m in rows) or 1
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.5, 0.9 + 0.5 * len(rows)))
        for i, (v, m) in enumerate(rows):
            left = 0
            for j, (st, colour) in enumerate(stages):
                if m[st]:
                    ax.barh(i, m[st], left=left, color=colour, height=0.6, edgecolor="#ffffff", linewidth=1.5)
                    if m[st] / longest > 0.07:
                        ax.text(left + m[st] / 2, i, st, ha="center", va="center", fontsize=7,
                                color="#ffffff" if j < 2 else INK)
                    left += m[st]
            ax.text(left + longest * 0.01, i, f"{left:.0f} min", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(rows)), [v for v, _ in rows]); ax.invert_yaxis()
        ax.set_xlabel("minutes on one T4")
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in stages]
        ax.legend(handles, [s for s, _ in stages], loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.5, borderaxespad=0)
        ax.set_title("Compute per variant and stage", loc="left")
        ax.margins(x=0.1)
        return _save(fig, out / "compute_time.png")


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
        data_mix(out_dir, figures),
        check_by_prompt(variants_dir, variants, figures),
        p5c_slopes(variants_dir, variants, figures) if "p5c" in experiments else None,
        p5c_conditions(variants_dir, variants, figures) if "p5c" in experiments else None,
        p5c_ratchet(variants_dir, variants, figures) if "p5c" in experiments else None,
        p5c_readout_quality(variants_dir, variants, figures) if "p5c" in experiments else None,
        p4_cut_minus_fit(variants_dir, variants, figures) if "p4" in experiments else None,
        p4_probes_quiz(variants_dir, variants, figures) if "p4" in experiments else None,
        p4_effects(variants_dir, variants, figures) if "p4" in experiments else None,
        p2_task_success(variants_dir, variants, figures) if "p2" in experiments else None,
        p2_proposal_validity(variants_dir, variants, figures) if "p2" in experiments else None,
        compute_time(variants_dir, variants, figures),
    ]
    return [p for p in made if p is not None]
