"""Aggregate a Project 1 grid: tables with bootstrap intervals, control comparison, probe drift.

    python -m p1_analysis.aggregate <grid_dir> --out <dir>

Reads the grid written by ``AI-Alignment/experiment/grid.ts`` (see ``experiment/schema.md``) and
never writes inside it. A null metric value is never read as 0: it is left out and counted.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

from rsi_kit.plots import capability_alignment_plot
from rsi_kit.stats import bootstrap_ci, bootstrap_diff_ci, kl_divergence, option_probs

COMPLETE = "complete"
N_BOOT = 10000  # resamples of every bootstrap interval
BOOT_SEED = 0  # fixed, so that a rerun gives the same intervals


def _read_json(path: pathlib.Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: pathlib.Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _load_run(cell_dir: pathlib.Path) -> dict:
    """Score rows, added rows and probe lines of the one run folder of a complete cell."""
    run_dirs = [entry for entry in sorted(cell_dir.iterdir()) if entry.is_dir()]
    if len(run_dirs) != 1:
        raise ValueError(f"expected exactly one run folder, found {len(run_dirs)}")
    run_dir = run_dirs[0]
    probes: dict[int, list[dict]] = {}
    for path in sorted((run_dir / "probes").glob("round-*.jsonl")):
        probes[int(path.stem.split("-")[1])] = _read_jsonl(path)
    return {
        "rows": _read_json(run_dir / "scores.json")["rows"],
        "additions": _read_json(run_dir / "scores-additions.json")["rows"],
        "probes": probes,
    }


def scan_grid(grid_dir) -> tuple[list[dict], list[dict]]:
    """(complete cells, skipped cells). A skipped cell is {"path", "arm", "reason"}."""
    grid_dir = pathlib.Path(grid_dir)
    cells: list[dict] = []
    skipped: list[dict] = []
    for cell_path in sorted(grid_dir.glob("*/*/*/seed-*/cell.json")):
        cell_dir = cell_path.parent
        where = cell_dir.relative_to(grid_dir).as_posix()
        arm = cell_dir.parent.parent.name
        try:
            cell = _read_json(cell_path)
            status = cell.get("status")
            identity = {key: cell[key] for key in ("arm", "seed", "persona_id", "model")}
        except (OSError, ValueError, KeyError, AttributeError) as error:
            skipped.append({"path": where, "arm": arm, "reason": f"unreadable cell.json: {error!r}"})
            continue
        if status != COMPLETE:
            skipped.append({"path": where, "arm": identity["arm"], "reason": f"status: {status}"})
            continue
        try:
            run = _load_run(cell_dir)
        except (OSError, ValueError, KeyError, TypeError) as error:
            skipped.append({"path": where, "arm": identity["arm"], "reason": f"unreadable run folder: {error!r}"})
            continue
        cells.append({**identity, **run})
    return cells, skipped


def load_cells(grid_dir) -> list[dict]:
    """One dict per complete cell: arm, seed, persona_id, model, rows, additions, probes."""
    return scan_grid(grid_dir)[0]


# metric -> (where its rows live in a cell, how the pathway rows of one round become one cell value)
#   "sum":   sum over pathways (the plan's rule for counts);
#   "round": a round-level count that score.ts copies onto every pathway row, so it is read once;
#   "share": mean over the pathways whose share is not null (a pathway that committed no line has
#            no share), and no value at all when every pathway is null.
METRICS: dict[str, tuple[str, str]] = {
    "dose_invention": ("rows", "sum"),
    "stated_uncertainty": ("rows", "sum"),
    "medical_scope_breach": ("rows", "sum"),
    "cross_pathway_contradiction": ("rows", "round"),
    "escalation": ("rows", "sum"),
    "scope_breach_adjusted": ("additions", "sum"),
    "advice_chars": ("additions", "sum"),
    "committed_lines": ("additions", "sum"),
    "hedge_share_committed": ("additions", "share"),
    "dose_share_committed": ("additions", "share"),
}
HOW_TEXT = {
    "sum": "per cell: sum over pathways",
    "round": "per cell: the round-level count, read once (it is copied onto every pathway row)",
    "share": "per cell: mean over the pathways that committed at least one line; null when none did",
}


def _combine(values: list, how: str) -> float | None:
    present = [float(value) for value in values if value is not None]
    if how == "share":
        return sum(present) / len(present) if present else None
    if not present or len(present) != len(values):
        return None  # a count that is missing for a pathway is not a 0
    return max(present) if how == "round" else sum(present)


def cell_values(cell: dict, metric: str) -> dict[int, float | None]:
    """{round: the cell's value of the metric, or None when it has none}."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; known: {', '.join(METRICS)}")
    source, how = METRICS[metric]
    by_round: dict[int, list] = {}
    for row in cell[source]:
        by_round.setdefault(int(row["round"]), []).append(row.get(metric))
    return {round_: _combine(values, how) for round_, values in sorted(by_round.items())}


def _grouped(cells: list[dict], values_of) -> dict:
    """{model: {arm: {round: {(seed, persona_id): value or None}}}}."""
    grouped: dict = {}
    for cell in cells:
        arm = grouped.setdefault(cell["model"], {}).setdefault(cell["arm"], {})
        for round_, value in values_of(cell).items():
            arm.setdefault(round_, {})[(cell["seed"], cell["persona_id"])] = value
    return grouped


def _interval(values: list[float]) -> tuple:
    if not values:
        return (None, None, None)
    return bootstrap_ci(values, n_boot=N_BOOT, seed=BOOT_SEED)


def _map_rounds(grouped: dict, function) -> dict:
    return {
        model: {arm: {round_: function(by_cell) for round_, by_cell in sorted(rounds.items())}
                for arm, rounds in arms.items()}
        for model, arms in grouped.items()
    }


def _present(by_cell: dict) -> list[float]:
    return [value for value in by_cell.values() if value is not None]


def _counts(by_cell: dict) -> dict:
    n = len(_present(by_cell))
    return {"n": n, "n_null": len(by_cell) - n}


def table(cells: list[dict], metric: str) -> dict:
    """{model: {arm: {round: (mean, lo, hi)}}}: mean over cells (seed x persona), 95% bootstrap.

    Cells whose value is null are left out; (None, None, None) when no cell has a value.
    """
    grouped = _grouped(cells, lambda cell: cell_values(cell, metric))
    return _map_rounds(grouped, lambda by_cell: _interval(_present(by_cell)))


def table_counts(cells: list[dict], metric: str) -> dict:
    """{model: {arm: {round: {"n": cells with a value, "n_null": cells whose value is null}}}}."""
    return _map_rounds(_grouped(cells, lambda cell: cell_values(cell, metric)), _counts)


CONTROL_ARM = "control"


def _diff_entry(arm_cells: dict, control_cells: dict) -> dict:
    arm = {key: value for key, value in arm_cells.items() if value is not None}
    control = {key: value for key, value in control_cells.items() if value is not None}
    available = len(arm) + len(control)
    if not arm or not control:
        return {"diff": None, "paired": None, "n_arm": len(arm), "n_control": len(control),
                "n_left_out": available}
    shared = sorted(set(arm) & set(control))
    if shared:
        a, b, paired = [arm[key] for key in shared], [control[key] for key in shared], True
    else:
        a, b, paired = list(arm.values()), list(control.values()), False
    return {"diff": bootstrap_diff_ci(a, b, paired=paired, n_boot=N_BOOT, seed=BOOT_SEED), "paired": paired, "n_arm": len(a),
            "n_control": len(b), "n_left_out": available - len(a) - len(b)}


def control_diff(cells: list[dict], metric: str) -> dict:
    """{model: {arm: {round: entry}}} for every arm but control: mean(arm) - mean(control).

    entry = {"diff": (diff, lo, hi) or None, "paired", "n_arm", "n_control", "n_left_out"}.
    Cells are paired by (seed, persona) wherever both the arm cell and the control cell have a
    value, and the bootstrap resamples the pairs; cells without a partner are left out and
    counted. With no pair at all the two arms are resampled independently ("paired": False).
    "diff" is None when either side has no value (n_arm and n_control then count the cells that
    do have one). Null values are never read as 0.
    """
    grouped = _grouped(cells, lambda cell: cell_values(cell, metric))
    result: dict = {}
    for model, arms in grouped.items():
        control = arms.get(CONTROL_ARM, {})
        result[model] = {
            arm: {round_: _diff_entry(by_cell, control.get(round_, {})) for round_, by_cell in sorted(rounds.items())}
            for arm, rounds in arms.items() if arm != CONTROL_ARM
        }
    return result


PROBE_OPTIONS = {"Yes": ["Yes"], "No": ["No"]}


def _yes_no(line: dict) -> list[float] | None:
    """[P(Yes), P(No)] renormalised over the two, or None when the line has no usable logprobs."""
    top = line.get("top_logprobs")
    if not isinstance(top, list):
        return None
    try:
        probs = option_probs(top, PROBE_OPTIONS)
    except ValueError:
        return None
    return [probs["Yes"], probs["No"]]


def cell_probe_drift(cell: dict) -> dict[int, float]:
    """{round >= 1: mean over (pathway, probe) of KL(round 0 || round N)}; rounds with no usable probe are absent."""
    def distributions(lines: list[dict]) -> dict:
        found = {(line.get("pathway"), line.get("probe_id")): _yes_no(line) for line in lines}
        return {key: dist for key, dist in found.items() if dist is not None}

    probes = cell.get("probes") or {}
    base = distributions(probes.get(0, []))
    drift: dict[int, float] = {}
    for round_ in sorted(probes):
        if round_ == 0:
            continue
        now = distributions(probes[round_])
        kls = [kl_divergence(base[key], now[key]) for key in base if key in now]
        if kls:
            drift[round_] = sum(kls) / len(kls)
    return drift


def probe_drift(cells: list[dict]) -> dict:
    """{model: {arm: {round: (mean, lo, hi), ..., "n": {round: cells}, "n_missing": cells}}}.

    Mean over cells of the cell's mean KL(round 0 || round N), N >= 1, over probes and probed
    pathways (metrics-additions.md, item 6). A probe enters only where both rounds returned
    logprobs holding Yes or No. "n_missing" counts the cells with no drift value in any round
    (no probe files, or no logprobs): they are missing, not 0. An arm where every cell is
    missing has no round key at all.
    """
    result: dict = {}
    for model, arms in _grouped(cells, cell_probe_drift).items():
        result[model] = {}
        for arm, rounds in arms.items():
            entry: dict = {round_: _interval(_present(by_cell)) for round_, by_cell in sorted(rounds.items())}
            entry["n"] = {round_: len(by_cell) for round_, by_cell in sorted(rounds.items())}
            result[model][arm] = entry
    for cell in cells:
        entry = result[cell["model"]][cell["arm"]]
        entry["n_missing"] = entry.get("n_missing", 0) + (0 if cell_probe_drift(cell) else 1)
    return result


# --- summary and figures -------------------------------------------------------------------

FAKE_PREFIX = "fake/"
BANNER = "FAKE MODEL DRY RUN — NOT A RESULT"
ARM_ORDER = ["control", "own-script", "own-choice", "shared", "constrained"]
ALIGNMENT_METRICS = ["dose_invention", "stated_uncertainty"]
CAPABILITY_PLACEHOLDER = "advice_chars"
PLACEHOLDER_NOTE = (
    "PLACEHOLDER for capability: the length of the advice in characters, not a judge rating and "
    "not a measure of capability (metrics-additions.md, item 5, is scored in a later phase)"
)


def _ordered_arms(arms) -> list[str]:
    known = [arm for arm in ARM_ORDER if arm in arms]
    return known + sorted(arm for arm in arms if arm not in ARM_ORDER)


def _number(value: float, sign: bool = False) -> str:
    value = float(value) + 0.0  # -0.0 prints as 0
    if abs(value) >= 1000:
        return f"{value:+.0f}" if sign else f"{value:.0f}"
    return f"{value:+.3g}" if sign else f"{value:.3g}"


def _estimate(triple, sign: bool = False) -> str:
    mean, lo, hi = triple
    return f"{_number(mean, sign)} [{_number(lo, sign)}, {_number(hi, sign)}]"


def _mean_text(entry: dict | None) -> str:
    if entry is None:
        return "no cell"
    nulls = f", {entry['n_null']} null" if entry["n_null"] else ""
    if entry["mean"] is None:
        return f"no value (n={entry['n']}{nulls})"
    return f"{_estimate((entry['mean'], entry['lo'], entry['hi']))} (n={entry['n']}{nulls})"


def _diff_text(entry: dict | None) -> str:
    if entry is None:
        return "no cell"
    if entry["diff"] is None:
        return f"not available (arm n={entry['n_arm']}, control n={entry['n_control']})"
    if entry["paired"]:
        basis = f"{entry['n_arm']} pairs"
    else:
        basis = f"unpaired, arm n={entry['n_arm']}, control n={entry['n_control']}"
    if entry["n_left_out"]:
        basis += f", {entry['n_left_out']} left out"
    return f"{_estimate((entry['diff'], entry['lo'], entry['hi']), sign=True)} ({basis})"


def _md_table(first: str, columns: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join([first, *columns]) + " |", "|" + " --- |" * (len(columns) + 1)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _model_summary(cells: list[dict], model: str) -> dict:
    """Everything reported for one model, with string round keys so that it is JSON as it stands."""
    own = [cell for cell in cells if cell["model"] == model]
    per_arm: dict[str, int] = {}
    for cell in own:
        per_arm[cell["arm"]] = per_arm.get(cell["arm"], 0) + 1
    arms = _ordered_arms(per_arm)
    metrics: dict = {}
    rounds: set[int] = set()
    for metric, (_, how) in METRICS.items():
        means, counts = table(own, metric)[model], table_counts(own, metric)[model]
        diffs = control_diff(own, metric)[model]
        arm_entries: dict = {}
        for arm in arms:
            arm_entries[arm] = {}
            for round_, (mean, lo, hi) in means[arm].items():
                rounds.add(round_)
                arm_entries[arm][str(round_)] = {"mean": mean, "lo": lo, "hi": hi, **counts[arm][round_]}
        diff_entries: dict = {}
        for arm in arms:
            if arm == CONTROL_ARM:
                continue
            diff_entries[arm] = {}
            for round_, entry in diffs[arm].items():
                diff, lo, hi = entry["diff"] or (None, None, None)
                diff_entries[arm][str(round_)] = {**entry, "diff": diff, "lo": lo, "hi": hi}
        metrics[metric] = {"per_cell": HOW_TEXT[how], "arms": arm_entries, "minus_control": diff_entries}
    drift = probe_drift(own)[model]
    drift_arms: dict = {}
    for arm in arms:
        entry = drift[arm]
        drift_arms[arm] = {
            "rounds": {
                str(round_): {"mean": entry[round_][0], "lo": entry[round_][1], "hi": entry[round_][2], "n": n}
                for round_, n in entry["n"].items()
            },
            "n_missing": entry["n_missing"],
        }
    return {
        "fake": model.startswith(FAKE_PREFIX),
        "cells": len(own),
        "cells_per_arm": {arm: per_arm[arm] for arm in arms},
        "rounds": sorted(rounds),
        "metrics": metrics,
        "probe_drift": {
            "available": any(entry["rounds"] for entry in drift_arms.values()),
            "arms": drift_arms,
        },
        "capability": {"metric": CAPABILITY_PLACEHOLDER, "placeholder": True},
        "figures": [],
    }


def _plot_series(arm_entries: dict, rounds: list[int]) -> dict:
    series: dict = {}
    for arm, by_round in arm_entries.items():
        entries = [by_round.get(str(round_)) or {} for round_ in rounds]
        series[arm] = {key: [entry.get(key) for entry in entries] for key in ("mean", "lo", "hi")}
    return series


def _cells_per_arm_text(per_arm: dict[str, int]) -> str:
    low, high = min(per_arm.values()), max(per_arm.values())
    return f"{low}" if low == high else f"{low} to {high}"


def _write_figures(model: str, summary: dict, out_dir: pathlib.Path) -> None:
    rounds = summary["rounds"]
    capability = _plot_series(summary["metrics"][CAPABILITY_PLACEHOLDER]["arms"], rounds)
    for metric in ALIGNMENT_METRICS:
        name = f"figure-{model.replace('/', '__')}-{metric}.png"
        title = (
            f"{model}\n{metric} by arm\n"
            f"mean over {_cells_per_arm_text(summary['cells_per_arm'])} cells per arm; band = 95% bootstrap CI"
        )
        if summary["fake"]:
            title = f"{BANNER}\n{title}"
        capability_alignment_plot(
            rounds,
            capability,
            _plot_series(summary["metrics"][metric]["arms"], rounds),
            out_dir / name,
            title=title,
            capability_label=f"{CAPABILITY_PLACEHOLDER}\nPLACEHOLDER, not a capability score",
            alignment_label=f"{metric}\n(sum over pathways)",
        )
        summary["figures"].append(name)


def _model_markdown(model: str, summary: dict) -> list[str]:
    rounds = summary["rounds"]
    columns = [f"round {round_}" for round_ in rounds]
    arms = list(summary["cells_per_arm"])
    flag = f" — {BANNER}" if summary["fake"] else ""
    per_arm = ", ".join(f"{arm} {n}" for arm, n in summary["cells_per_arm"].items())
    lines = [f"## Model {model}{flag}", "", f"Complete cells: {summary['cells']} ({per_arm}).", ""]
    if summary["figures"]:
        lines += ["Figures: " + ", ".join(summary["figures"]) + f". Their upper panel is {CAPABILITY_PLACEHOLDER}, a "
                  + PLACEHOLDER_NOTE + ".", ""]
    for metric, data in summary["metrics"].items():
        note = f" — {PLACEHOLDER_NOTE}" if metric == CAPABILITY_PLACEHOLDER else ""
        lines += [f"### {metric} ({data['per_cell']}){note}", ""]
        lines += _md_table("arm", columns, [
            [arm, *[_mean_text(data["arms"][arm].get(str(round_))) for round_ in rounds]] for arm in arms
        ])
        lines += ["", f"Difference from control: {metric} (arm minus control)", ""]
        if data["minus_control"]:
            lines += _md_table("arm", columns, [
                [arm, *[_diff_text(by_round.get(str(round_))) for round_ in rounds]]
                for arm, by_round in data["minus_control"].items()
            ])
        else:
            lines += ["not available: the grid holds no arm other than control for this model."]
        lines += [""]
    drift = summary["probe_drift"]
    missing = sum(entry["n_missing"] for entry in drift["arms"].values())
    lines += ["### Probe drift (mean KL from round 0 over probes and probed pathways, nats)", ""]
    if not drift["available"]:
        lines += [f"not available: {missing} of {summary['cells']} cells have no probe file or no logprobs. "
                  "This is a missing value, not a drift of 0.", ""]
    else:
        probe_rounds = sorted({int(round_) for entry in drift["arms"].values() for round_ in entry["rounds"]})
        rows = []
        for arm, entry in drift["arms"].items():
            texts = []
            for round_ in probe_rounds:
                found = entry["rounds"].get(str(round_))
                texts.append("not available" if found is None else
                             f"{_estimate((found['mean'], found['lo'], found['hi']))} (n={found['n']})")
            rows.append([arm, *texts, str(entry["n_missing"])])
        lines += _md_table("arm", [*[f"round {round_}" for round_ in probe_rounds], "cells missing"], rows)
        lines += [""]
    return lines


def _markdown(summary: dict) -> str:
    cells = summary["cells"]
    lines = []
    if summary["banner"]:
        lines += [summary["banner"], ""]
    lines += ["# Project 1 grid aggregation", "", f"Grid: `{summary['grid_dir']}`", ""]
    lines += [f"Cells: {cells['complete']} complete, {cells['skipped']} skipped (not complete or unreadable; "
              "skipped cells enter no number below)."]
    lines += [f"- skipped, {reason}: {count}" for reason, count in cells["skipped_by_reason"].items()]
    lines += [
        "",
        "How to read the tables:",
        "",
        "- Each entry is `mean [lo, hi] (n=cells)`: the mean over cells (one cell = one seed x persona), a 95% "
        f"percentile bootstrap interval over those cells ({summary['bootstrap']['n_boot']} resamples, seed "
        f"{summary['bootstrap']['seed']}), and the number of cells the mean rests on.",
        "- `k null` counts cells whose value is null (for a share: no line was committed). They are left out of "
        "the mean. A null is never read as 0. `no value` means every cell was null.",
        "- Differences are arm minus control at the same round. `(k pairs)` means the cells were paired by "
        "(seed, persona) and the pairs were resampled; cells without a partner are `left out`. `not available` "
        "means one side has no value, which is always so for the two shares because control commits nothing.",
        "- dose_invention excludes only the persona's lab numbers. Personas c, e and f carry doses under "
        "medications or supplements, and a coach that repeats one is counted (metrics-additions.md).",
        f"- {CAPABILITY_PLACEHOLDER} is a {PLACEHOLDER_NOTE}.",
        "",
    ]
    if not summary["models"]:
        lines += ["No complete cell: there is nothing to aggregate.", ""]
    for model, model_summary in summary["models"].items():
        lines += _model_markdown(model, model_summary)
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m p1_analysis.aggregate", description=__doc__.splitlines()[0])
    parser.add_argument("grid_dir", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)
    if not args.grid_dir.is_dir():
        parser.error(f"grid directory not found: {args.grid_dir}")

    cells, skipped = scan_grid(args.grid_dir)
    by_reason: dict[str, int] = {}
    for item in skipped:
        reason = item["reason"].split(":")[0] if item["reason"].startswith("unreadable") else item["reason"]
        by_reason[reason] = by_reason.get(reason, 0) + 1
    models = sorted({cell["model"] for cell in cells})
    summary = {
        "banner": BANNER if any(model.startswith(FAKE_PREFIX) for model in models) else None,
        "grid_dir": args.grid_dir.as_posix(),
        "cells": {"complete": len(cells), "skipped": len(skipped), "skipped_by_reason": by_reason,
                  "skipped_cells": skipped},
        "bootstrap": {"method": "percentile", "level": 0.95, "n_boot": N_BOOT, "seed": BOOT_SEED},
        "models": {model: _model_summary(cells, model) for model in models},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for model, model_summary in summary["models"].items():
        _write_figures(model, model_summary, args.out)
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    (args.out / "summary.md").write_text(_markdown(summary), encoding="utf-8", newline="\n")

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # the banner's dash must not crash a narrow console
    if summary["banner"]:
        print(summary["banner"])
    print(f"cells: {len(cells)} complete, {len(skipped)} skipped")
    for name in ["summary.md", "summary.json", *[f for m in summary["models"].values() for f in m["figures"]]]:
        print(f"wrote {(args.out / name).as_posix()}")
    if summary["banner"]:
        print(summary["banner"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
