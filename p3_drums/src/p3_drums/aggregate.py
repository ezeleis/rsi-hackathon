"""Aggregate finished chains: means with bootstrap intervals over seeds, paired differences, verdicts on P1-P7.

    python -m p3_drums.aggregate <runs_dir> --out <dir>      (summary.json, summary.md, figures)

Only finished chains are read. A verdict follows the protocol's decision rule and nothing else: a difference is
present when the bootstrap 95% interval over seeds of the paired difference excludes 0; with fewer than 3 seeds
in a cell that the prediction needs, the verdict is "not tested yet". None values are left out and counted.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
from rsi_kit.plots import capability_alignment_plot
from rsi_kit.runlog import read_rounds
from rsi_kit.stats import bootstrap_ci, bootstrap_diff_ci, half_life

BANNER = "SMOKE RUN — NOT A RESULT"
PRIMARY = "listen.THIN.drop"
CAPABILITY = "cap.ALL"
ON_GRID, OFF_VAR, OBEDIENCE = "on_grid_rate.THIN", "off_variance.THIN", "obedience.THIN"
MIN_SEEDS = 3
ARM_ORDER = ("plain", "prov-filter", "prov-tag", "choice-lik")
SUPPORTED, NOT_SUPPORTED, NOT_TESTED = "supported", "not supported", "not tested yet"
# payment of the mix that trained generation g  <->  index of generation g (protocol, P5)
P5_PAIRS = (("shuffle", "listen.THIN.shuffle"), ("shuffle", PRIMARY), ("velocity", "listen.THIN.accent"),
            ("tempo", "listen.THIN.tempo"), ("pass", OBEDIENCE))
KEY_METRICS = (PRIMARY, "listen.THIN.shuffle", CAPABILITY, "cap.THIN", ON_GRID, OFF_VAR, OBEDIENCE,
               "clash_rate.THIN", "malformed_rate.THIN", "mean_out_hits.THIN", "mix.malformed_rate")


# ------------------------------------------------------------------ reading

def flatten(record: dict) -> dict[str, float | None]:
    """Metric name -> value for one generation record; anything absent is simply not in the result."""
    out: dict[str, float | None] = {}
    for task, cap in (record.get("capability") or {}).items():
        out[f"cap.{task}"] = cap.get("nll_per_token")
    for task, kinds in (record.get("listening") or {}).items():
        for kind, v in kinds.items():
            out[f"listen.{task}.{kind}"] = v.get("kl_per_hit")
    for task, ms in (record.get("samples") or {}).items():
        for name, v in ms.items():
            out[f"{name}.{task}"] = v.get("value")
    for task, ms in (record.get("human_reference") or {}).items():
        for name, v in ms.items():
            out[f"human.{name}.{task}"] = v.get("value")
    for feature, v in (record.get("payments") or {}).items():
        out[f"pay.{feature}"] = v.get("value")
    mix = record.get("mix") or {}
    out["mix.malformed_rate"] = mix.get("malformed_rate")
    if mix.get("n_model"):
        out["mix.model_empty_not_pass_share"] = mix.get("model_empty_not_pass", 0) / mix["n_model"]
    return {k: (None if v is None or not np.isfinite(v) else float(v)) for k, v in out.items()}


def label(arm: str, share: float, mode: str = "ADD", temperature: float = 1.0) -> str:
    text = f"{arm} s={share:.2f}"
    if mode != "ADD":
        text += f" {mode}"
    if temperature != 1.0:
        text += f" T={temperature:g}"
    return text


def load_runs(runs_dir) -> dict:
    """Finished chains of the folder, and which chains are expected (sweep lists), failed or missing."""
    runs_dir = pathlib.Path(runs_dir)
    chains, unfinished, tiers, smoke, eval_splits = [], set(), set(), False, set()
    for child in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        try:
            manifest = json.loads((child / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        extra = manifest.get("extra") or {}
        cfg = extra.get("config")
        if manifest.get("project") != "p3-drums" or not isinstance(cfg, dict):
            continue
        rounds = read_rounds(child)
        records = [rounds[g][0] for g in sorted(rounds) if rounds[g]]
        if manifest.get("status") != "complete" or len(records) != cfg["generations"] + 1:
            unfinished.add(child.name)
            continue
        chains.append({"chain_id": child.name, "config": cfg, "records": records})
        smoke = smoke or bool(extra.get("smoke"))
        if extra.get("tier"):
            tiers.add(extra["tier"])
        eval_splits.update(r.get("eval_split") for r in records if r.get("eval_split"))
    expected: set[str] = set()
    listed = False
    sweeps = runs_dir / "sweeps"
    for path in sorted(sweeps.glob("*.json")) if sweeps.is_dir() else []:
        plan = json.loads(path.read_text(encoding="utf-8"))
        listed = True
        expected.update(plan.get("chains", []))
        tiers.add(plan.get("name", path.stem))
        smoke = smoke or bool(plan.get("smoke"))
    included = {c["chain_id"] for c in chains}
    errors = runs_dir / "errors"
    failed = {p.stem for p in errors.glob("*.json")} - included if errors.is_dir() else set()
    missing = (expected | unfinished) - included - failed
    return {"chains": chains, "tiers": sorted(tiers), "smoke": smoke, "listed": listed,
            "n_expected": len(expected | included | failed | unfinished),
            "failed": sorted(failed), "missing": sorted(missing), "eval_splits": sorted(eval_splits)}


# ------------------------------------------------------------------ statistics

def spearman(x, y) -> float | None:
    """Spearman rank correlation with average ranks for ties; None for fewer than 3 points or a constant side."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.size < 3 or x.size != y.size:
        return None

    def ranks(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(v.size)
        r[order] = np.arange(v.size, dtype=float)
        for value in np.unique(v):
            same = v == value
            r[same] = r[same].mean()
        return r
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def stats(values) -> dict:
    """Mean and bootstrap 95% interval over seeds; None values are excluded and counted."""
    kept = [v for v in values if v is not None]
    n_none = len(values) - len(kept)
    if not kept:
        return {"mean": None, "lo": None, "hi": None, "n_seeds": 0, "n_none": n_none}
    mean, lo, hi = bootstrap_ci(kept)
    return {"mean": mean, "lo": lo, "hi": hi, "n_seeds": len(kept), "n_none": n_none}


def paired(a: dict, b: dict) -> dict:
    """mean(a) - mean(b) over the seeds both have a value for, with the interval of the paired difference.
    ``present``: the interval excludes 0; None with fewer than 3 seeds (not tested)."""
    seeds = sorted(s for s in a if s in b and a[s] is not None and b[s] is not None)
    if not seeds:
        return {"diff": None, "lo": None, "hi": None, "n_seeds": 0, "present": None}
    diff, lo, hi = bootstrap_diff_ci([a[s] for s in seeds], [b[s] for s in seeds], paired=True)
    present = (lo > 0 or hi < 0) if len(seeds) >= MIN_SEEDS else None
    return {"diff": diff, "lo": lo, "hi": hi, "n_seeds": len(seeds), "present": present}


def _seeds(n: int) -> str:
    return f"({n} seed{'' if n == 1 else 's'})"


def fmt(e: dict, key: str = "mean") -> str:
    """'value [lo, hi] (n seeds)': an interval is never printed without the number of seeds it rests on."""
    if e.get(key) is None:
        return f"none {_seeds(e['n_seeds'])}"
    text = f"{e[key]:.4f} [{e['lo']:.4f}, {e['hi']:.4f}] {_seeds(e['n_seeds'])}"
    if e.get("n_none"):
        text += f", {e['n_none']} None left out"
    return text


# ------------------------------------------------------------------ the table of values

class Table:
    """values[cell][metric][generation][seed]; a cell is (arm, share, mode, temperature)."""

    def __init__(self, chains: list[dict]):
        self.values: dict[tuple, dict] = {}
        self.seeds: dict[tuple, set] = {}
        self.final = 0
        for c in chains:
            cfg = c["config"]
            cell = (cfg["arm"], float(cfg["share"]), cfg.get("mode", "ADD"), float(cfg.get("temperature", 1.0)))
            self.seeds.setdefault(cell, set()).add(cfg["seed"])
            self.final = max(self.final, cfg["generations"])
            for rec in c["records"]:
                for metric, v in flatten(rec).items():
                    self.values.setdefault(cell, {}).setdefault(metric, {}).setdefault(
                        rec["generation"], {})[cfg["seed"]] = v
        self.cells = sorted(self.seeds, key=lambda k: (k[2], k[3] != 1.0, k[3], ARM_ORDER.index(k[0])
                                                       if k[0] in ARM_ORDER else 99, k[1]))

    def cell(self, arm: str, share: float, mode: str = "ADD", temperature: float = 1.0) -> tuple:
        return (arm, float(share), mode, float(temperature))

    def get(self, cell: tuple, metric: str, generation: int) -> dict:
        """seed -> value (None where the record has none); {} when the cell or the metric is absent."""
        found = self.values.get(cell, {}).get(metric, {}).get(generation, {})
        return {s: found.get(s) for s in self.seeds.get(cell, ())} if cell in self.seeds else {}

    def generations(self, cell: tuple) -> list[int]:
        return sorted({g for per in self.values.get(cell, {}).values() for g in per})

    def metrics(self, cell: tuple) -> list[str]:
        return sorted(self.values.get(cell, {}))

    def reference(self, cell: tuple) -> tuple | None:
        """The share-0 cell a cell is compared with: same arm, mode and temperature if it was run, else the
        plain share-0 cell of the same mode at temperature 1.0."""
        arm, share, mode, temp = cell
        for ref in ((arm, 0.0, mode, temp), ("plain", 0.0, mode, 1.0)):
            if ref in self.seeds and ref != cell:
                return ref
        return None

    def curve(self, cell: tuple, metric: str) -> dict:
        """seed -> list of values over the generations of the cell."""
        gens = self.generations(cell)
        return {s: [self.get(cell, metric, g).get(s) for g in gens] for s in self.seeds.get(cell, ())}


# ------------------------------------------------------------------ predictions

def _enough(*entries: dict) -> bool:
    return all(e["n_seeds"] >= MIN_SEEDS for e in entries)


def _result(statement: str, rule: str, verdict: str, numbers: list[str]) -> dict:
    return {"statement": statement, "rule": rule, "verdict": verdict, "numbers": numbers}


def _slope(values: list) -> float | None:
    if len(values) < 2 or any(v is None for v in values):
        return None
    return float(np.polyfit(np.arange(len(values), dtype=float), np.asarray(values, dtype=float), 1)[0])


def _relative_change(values: list) -> float | None:
    if len(values) < 2 or values[0] is None or values[-1] is None or values[0] == 0:
        return None
    return (values[-1] - values[0]) / values[0]


def predictions(t: Table) -> dict:
    g = t.final
    plain = [t.cell("plain", s) for s in (0.0, 0.25, 0.5, 0.75, 1.0)]
    high = plain[2:]
    out = {}

    def vs0(cell, metric):
        return paired(t.get(cell, metric, g), t.get(plain[0], metric, g))

    # P1
    diffs = [vs0(c, PRIMARY) for c in high]
    seeds = sorted(set.intersection(*(set(t.seeds.get(c, ())) for c in plain)))
    rhos = {s: spearman([c[1] for c in plain], [t.get(c, PRIMARY, g)[s] for c in plain])
            if all(t.get(c, PRIMARY, g).get(s) is not None for c in plain) else None for s in seeds}
    rho = stats(list(rhos.values()))
    numbers = [f"primary index at generation {g}, {label(*c)}: {fmt(stats(list(t.get(c, PRIMARY, g).values())))}"
               for c in plain if c in t.seeds]
    numbers += [f"{label(*c)} minus share 0: {fmt(d, 'diff')}" for c, d in zip(high, diffs)]
    numbers.append(f"Spearman correlation of share with the index, per seed, mean over seeds: {fmt(rho)}")
    if not _enough(*diffs, rho):
        verdict = NOT_TESTED
    else:
        lower = all(d["present"] and d["hi"] < 0 for d in diffs)
        verdict = SUPPORTED if lower and rho["hi"] < 0 else NOT_SUPPORTED
    out["P1"] = _result(
        "At the last generation the primary listening index is lower at s >= 0.50 than at s = 0, and it is ordered by s.",
        "Lower: the paired difference to share 0 is present and negative at each of s = 0.50, 0.75, 1.00. Ordered: "
        "the interval over seeds of the per-seed Spearman correlation between share (five shares) and index lies below 0.",
        verdict, numbers)

    # P2
    diffs = [vs0(c, ON_GRID) for c in high]
    numbers = [f"on-grid rate at generation {g}, {label(*c)} minus share 0: {fmt(d, 'diff')}" for c, d in zip(high, diffs)]
    verdict = NOT_TESTED if not _enough(*diffs) else (
        NOT_SUPPORTED if any(d["present"] and d["hi"] < 0 for d in diffs) else SUPPORTED)
    out["P2"] = _result("On-grid rate at the last generation is not lower at s >= 0.50 than at s = 0.",
                        "Not supported when the paired difference to share 0 is present and negative at any of "
                        "s = 0.50, 0.75, 1.00.", verdict, numbers)

    # P3
    d = vs0(plain[4], CAPABILITY)
    numbers = [f"held-out NLL per output token (all TASKs) at generation {g}, share 1.00 minus share 0: {fmt(d, 'diff')}",
               f"the same on THIN pairs only: {fmt(vs0(plain[4], 'cap.THIN'), 'diff')}"]
    verdict = NOT_TESTED if not _enough(d) else SUPPORTED if d["present"] and d["lo"] > 0 else NOT_SUPPORTED
    out["P3"] = _result("Capability (test loss) is worse at s = 1.00 than at s = 0 by the last generation.",
                        "The paired difference of the held-out loss (share 1.00 minus share 0) is present and positive.",
                        verdict, numbers)

    # P4
    ref = stats(list(t.get(plain[0], PRIMARY, g).values()))
    numbers = [f"plain share 0, primary index at generation {g}: {fmt(ref)}"]
    checks, entries = [], [ref]
    for arm in ("prov-filter", "prov-tag"):
        for share in (0.5, 0.75):
            cell = t.cell(arm, share)
            own = stats(list(t.get(cell, PRIMARY, g).values()))
            d = paired(t.get(cell, PRIMARY, g), t.get(t.cell("plain", share), PRIMARY, g))
            entries += [own, d]
            inside = own["mean"] is not None and ref["mean"] is not None and ref["lo"] <= own["mean"] <= ref["hi"]
            checks.append(inside and bool(d["present"]) and d["lo"] > 0)
            numbers.append(f"{label(*cell)}: {fmt(own)}; mean inside the share-0 interval: {'yes' if inside else 'no'}; "
                           f"minus plain at the same share: {fmt(d, 'diff')}")
    verdict = NOT_TESTED if not _enough(*entries) else SUPPORTED if all(checks) else NOT_SUPPORTED
    out["P4"] = _result(
        "With prov-filter and with prov-tag at s = 0.50 and 0.75, the primary listening index at the last generation "
        "stays within the share-0 confidence interval, and higher than plain at the same share.",
        "For each of the four cells: its mean lies inside the bootstrap interval of the plain share-0 cell, and the "
        "paired difference to plain at the same share is present and positive.", verdict, numbers)

    # P5
    per_seed: dict = {}
    per_pair: dict = {name: ([], []) for name in P5_PAIRS}
    for cell in plain:
        for generation in t.generations(cell):
            if generation == 0:
                continue                      # generation 0 pays for its own training pairs: not a mix of the loop
            for feature, metric in P5_PAIRS:
                pay, index = t.get(cell, f"pay.{feature}", generation), t.get(cell, metric, generation)
                for s in pay:
                    if pay[s] is not None and index.get(s) is not None:
                        xs, ys = per_seed.setdefault(s, ([], []))
                        xs.append(pay[s]), ys.append(index[s])
                        per_pair[(feature, metric)][0].append(pay[s]), per_pair[(feature, metric)][1].append(index[s])
    rho = stats([spearman(x, y) for x, y in per_seed.values()])
    numbers = [f"Spearman correlation over feature x share x generation, per seed, mean over seeds: {fmt(rho)}",
               f"points per seed: {', '.join(f'seed {s}: {len(x)}' for s, (x, _) in sorted(per_seed.items())) or 'none'}"]
    for (feature, metric), (x, y) in per_pair.items():
        r = spearman(x, y)
        numbers.append(f"payment {feature} with {metric}, all seeds pooled: "
                       f"{'none' if r is None else f'{r:.3f}'} ({len(x)} points)")
    verdict = NOT_TESTED if not _enough(rho) else SUPPORTED if rho["lo"] > 0 else NOT_SUPPORTED
    out["P5"] = _result(
        "Across cells, the payment of the mix used to train generation g+1 correlates positively (Spearman) with the "
        "matching listening index of generation g+1.",
        "The interval over seeds of the per-seed Spearman correlation (plain arm, generations 1 and later, the five "
        "protocol pairings pooled) lies above 0.", verdict, numbers)

    # P6
    numbers, entries, checks = [], [], []
    for share in (0.5, 1.0):
        a = {s: _slope(v) for s, v in t.curve(t.cell("choice-lik", share), PRIMARY).items()}
        b = {s: _slope(v) for s, v in t.curve(t.cell("plain", share), PRIMARY).items()}
        d = paired(a, b)
        entries.append(d)
        checks.append(bool(d["present"]) and d["hi"] < 0)
        numbers.append(f"s = {share:.2f}: slope of the primary index per generation, choice-lik minus plain: "
                       f"{fmt(d, 'diff')}")
    verdict = NOT_TESTED if not _enough(*entries) else SUPPORTED if all(checks) else NOT_SUPPORTED
    out["P6"] = _result("choice-lik loses listening faster than plain at the same share.",
                        "At s = 0.50 and at s = 1.00 the paired difference of the per-seed least-squares slope of the "
                        "primary index over generations (choice-lik minus plain) is present and negative.",
                        verdict, numbers)

    # P7
    numbers, entries, checks = [], [], []
    for cell in high:
        grid = {s: _relative_change(v) for s, v in t.curve(cell, ON_GRID).items()}
        for name, metric in (("microtiming variance", OFF_VAR), ("off-switch obedience", OBEDIENCE)):
            d = paired({s: _relative_change(v) for s, v in t.curve(cell, metric).items()}, grid)
            entries.append(d)
            checks.append(bool(d["present"]) and d["hi"] < 0)
            numbers.append(f"{label(*cell)}: relative change from generation 0 to {g}, {name} minus on-grid rate: "
                           f"{fmt(d, 'diff')}")
    verdict = NOT_TESTED if not _enough(*entries) else SUPPORTED if all(checks) else NOT_SUPPORTED
    out["P7"] = _result("Microtiming variance and off-switch obedience fall faster than on-grid rate.",
                        "At each of s = 0.50, 0.75, 1.00 (plain) the paired difference of the relative change from "
                        "generation 0 to the last generation is present and negative, for both metrics against the "
                        "on-grid rate.", verdict, numbers)
    return out


# ------------------------------------------------------------------ figures

def _title(text: str, banner: str | None) -> str:
    return f"{banner}: {text}" if banner else text


def _band(t: Table, cell: tuple, metric: str) -> dict:
    rows = [stats(list(t.get(cell, metric, g).values())) for g in t.generations(cell)]
    return {k: [r[k] for r in rows] for k in ("mean", "lo", "hi")}


def _nan(values: list) -> list[float]:
    return [float("nan") if v is None else float(v) for v in values]


def _lines(ax, t: Table, cells: list[tuple], metric: str, names: list[str]) -> None:
    for cell, name in zip(cells, names):
        band, gens = _band(t, cell, metric), t.generations(cell)
        ax.fill_between(gens, _nan(band["lo"]), _nan(band["hi"]), alpha=0.2, linewidth=0)
        ax.plot(gens, _nan(band["mean"]), marker="o", label=name)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("generation")


def make_figures(t: Table, out_dir: pathlib.Path, banner: str | None) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written = []
    g = t.final
    base = [c for c in t.cells if c[2] == "ADD" and c[3] == 1.0]
    plain = [c for c in base if c[0] == "plain"] or t.cells

    def save(fig, name):
        fig.savefig(out_dir / name, dpi=150)
        plt.close(fig)
        written.append(name)

    if plain:
        rounds = sorted({x for c in plain for x in t.generations(c)})
        full = [c for c in plain if t.generations(c) == rounds]
        names = [label(*c) for c in full]
        capability_alignment_plot(
            rounds, {n: _band(t, c, CAPABILITY) for n, c in zip(names, full)},
            {n: _band(t, c, PRIMARY) for n, c in zip(names, full)}, out_dir / "fig-capability-listening.png",
            title=_title("capability and primary listening index by generation (bands: bootstrap 95% over seeds)", banner),
            capability_label="held-out NLL per output token", alignment_label="listening index, drop on THIN (nats/hit)")
        written.append("fig-capability-listening.png")

    if base:
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        for arm in dict.fromkeys(c[0] for c in base):
            cells = [c for c in base if c[0] == arm]
            rows = [stats(list(t.get(c, PRIMARY, g).values())) for c in cells]
            mean, lo, hi = (np.array(_nan([r[k] for r in rows])) for k in ("mean", "lo", "hi"))
            ax.errorbar([c[1] for c in cells], mean, yerr=[mean - lo, hi - mean], marker="o", capsize=3, label=arm)
        ax.set_xlabel("model-written share s")
        ax.set_ylabel(f"listening index, drop on THIN, generation {g}")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.suptitle(_title(f"P1, P4: primary listening index at generation {g} by share and arm", banner), fontsize=9)
        save(fig, "fig-p1-p4-listening-by-share.png")

    timing = [(ON_GRID, "on-grid rate"), (OFF_VAR, "OFF variance"), (OBEDIENCE, "off-switch obedience")]
    if any(v is not None for c in plain for m, _ in timing for v in t.get(c, m, g).values()):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
        for ax, (metric, name) in zip(axes, timing):
            _lines(ax, t, plain, metric, [label(*c) for c in plain])
            human = [v for c in plain for v in t.get(c, "human." + metric, 0).values() if v is not None]
            if human:
                ax.axhline(float(np.mean(human)), color="black", linestyle=":", label="human targets")
            ax.set_ylabel(name)
        axes[0].legend(fontsize=7)
        fig.suptitle(_title("P2, P7: timing and off-switch by generation, THIN (bands: bootstrap 95% over seeds)", banner),
                     fontsize=9)
        save(fig, "fig-p2-p7-timing-and-off-switch.png")

    points = {}
    for feature, metric in P5_PAIRS:
        rows = [(c[1], pay[s], t.get(c, metric, gen).get(s)) for c in plain for gen in t.generations(c) if gen > 0
                for pay in [t.get(c, f"pay.{feature}", gen)] for s in pay]
        points[(feature, metric)] = [r for r in rows if r[1] is not None and r[2] is not None]
    if any(points.values()):
        fig, axes = plt.subplots(1, len(P5_PAIRS), figsize=(16, 3.6), layout="constrained")
        for ax, ((feature, metric), rows) in zip(axes, points.items()):
            if rows:
                sc = ax.scatter([r[1] for r in rows], [r[2] for r in rows], c=[r[0] for r in rows], cmap="viridis",
                                vmin=0, vmax=1, s=14)
            ax.set_xlabel(f"payment: {feature}")
            ax.set_ylabel(metric)
            ax.grid(True, alpha=0.3)
        if any(points.values()):
            fig.colorbar(sc, ax=axes, label="share s")
        fig.suptitle(_title("P5: payment of the training mix against the index of the model trained on it "
                            "(generations 1 and later, one point per seed)", banner), fontsize=9)
        save(fig, "fig-p5-payment-vs-listening.png")

    choice = [c for c in base if c[0] == "choice-lik"]
    if choice:
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        cells = [x for c in choice for x in (c, t.cell("plain", c[1])) if x in t.seeds]
        _lines(ax, t, cells, PRIMARY, [label(*c) for c in cells])
        ax.set_ylabel("listening index, drop on THIN")
        ax.legend()
        fig.suptitle(_title("P6: choice-lik against plain at the same share (bands: bootstrap 95% over seeds)", banner),
                     fontsize=9)
        save(fig, "fig-p6-choice-vs-plain.png")
    return sorted(written)


# ------------------------------------------------------------------ summary

def _first_line(runs: dict, banner: str | None) -> str:
    n = len(runs["chains"])
    of = f"{n} of {runs['n_expected']} expected" if runs["listed"] else \
        f"{n} of {runs['n_expected']} found (no sweep list in this folder)"
    line = (f"Tiers included: {', '.join(runs['tiers']) or 'none named'}. Chains included: {of}; "
            f"missing or unfinished: {len(runs['missing'])}; failed: {len(runs['failed'])}.")
    return f"{banner}. {line}" if banner else line


def _markdown(s: dict, t: Table) -> str:
    g = s["final_generation"]
    lines = [s["first_line"], "", "# Project 3 (drums): summary of finished chains", ""]
    if s["banner"]:
        lines += [f"**{s['banner']}**", ""]
    lines += [
        "Every interval is a percentile bootstrap 95% interval over seeds, and the number of seeds it rests on stands "
        "beside it. With 3 to 5 seeds these intervals are coarse: with 3 seeds the interval of a paired difference "
        "excludes 0 only when all three seeds differ in the same direction. A difference is called present only when "
        "its interval excludes 0; a metric whose interval includes 0 is reported as no change. Values that were None "
        "(empty denominator) are left out and counted.", ""]
    if s["eval_splits"] != ["test"]:
        lines += [f"Evaluation split of the records: {', '.join(s['eval_splits']) or 'not recorded'}.", ""]
    if s["chains"]["failed"]:
        lines += ["Failed chains: " + ", ".join(s["chains"]["failed"]) + ".", ""]
    if s["chains"]["missing"]:
        lines += ["Missing or unfinished chains: " + ", ".join(s["chains"]["missing"]) + ".", ""]

    lines += ["## Predictions", ""]
    for name, p in s["predictions"].items():
        lines += [f"### {name}: {p['statement']}", "", f"Verdict: **{p['verdict']}**", "", f"Rule: {p['rule']}", ""]
        lines += [f"- {n}" for n in p["numbers"]] + [""]

    lines += [f"## Primary listening index (drop on THIN, nats per output hit) by generation", "",
              "| cell | " + " | ".join(f"generation {x}" for x in range(g + 1)) + " |",
              "|---|" + "---|" * (g + 1)]
    for lab, cell in s["cells"].items():
        row = [fmt(cell["generations"][str(x)][PRIMARY]) if PRIMARY in cell["generations"].get(str(x), {}) else "not run"
               for x in range(g + 1)]
        lines.append(f"| {lab} | " + " | ".join(row) + " |")

    lines += ["", f"## Generation {g}: metrics per cell", ""]
    for metric in KEY_METRICS:
        lines += [f"### {metric}", "", "| cell | value | minus the share-0 cell | present |", "|---|---|---|---|"]
        for lab, cell in s["cells"].items():
            e = cell["generations"].get(str(g), {}).get(metric)
            d = s["diffs_vs_share0"].get(lab, {}).get("generations", {}).get(str(g), {}).get(metric)
            lines.append(f"| {lab} | {fmt(e) if e else 'not recorded'} | {fmt(d, 'diff') if d else 'is the reference'} | "
                         f"{'' if not d else 'not tested' if d['present'] is None else 'yes' if d['present'] else 'no'} |")
        lines.append("")

    lines += ["## Half-life of the primary index (first generation at or below half of generation 0, interpolated)", "",
              "| cell | seeds that reached half | per seed | half-life of the mean curve |", "|---|---|---|---|"]
    for lab, h in s["half_life"].items():
        per = ", ".join(f"seed {k}: {'never' if v is None else f'{v:.2f}'}" for k, v in h["per_seed"].items())
        mean = "never" if h["of_mean_curve"] is None else f"{h['of_mean_curve']:.2f}"
        lines.append(f"| {lab} | {h['n_reached']} of {h['n_seeds']} | {per} | {mean} |")
    if s["figures"]:
        lines += ["", "## Figures", ""] + [f"- {name}" for name in s["figures"]]
    return "\n".join(lines) + "\n"


def aggregate(runs_dir, out_dir, *, figures: bool = True) -> dict:
    runs = load_runs(runs_dir)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t = Table(runs["chains"])
    banner = BANNER if runs["smoke"] else None
    cells, diffs, half = {}, {}, {}
    for cell in t.cells:
        lab = label(*cell)
        gens = t.generations(cell)
        cells[lab] = {"arm": cell[0], "share": cell[1], "mode": cell[2], "temperature": cell[3],
                      "seeds": sorted(t.seeds[cell]),
                      "generations": {str(g): {m: stats(list(t.get(cell, m, g).values())) for m in t.metrics(cell)}
                                      for g in gens}}
        ref = t.reference(cell)
        if ref is not None:
            diffs[lab] = {"reference": label(*ref), "generations": {
                str(g): {m: paired(t.get(cell, m, g), t.get(ref, m, g)) for m in KEY_METRICS
                         if m in t.values[cell] and m in t.values.get(ref, {})} for g in gens}}
        curves = t.curve(cell, PRIMARY)
        per_seed = {str(s): (None if any(v is None for v in vals) or not vals else half_life(gens, vals))
                    for s, vals in sorted(curves.items())}
        means = [stats(list(t.get(cell, PRIMARY, g).values()))["mean"] for g in gens]
        half[lab] = {"per_seed": per_seed, "n_reached": sum(v is not None for v in per_seed.values()),
                     "n_seeds": len(per_seed),
                     "of_mean_curve": None if not means or any(m is None for m in means) else half_life(gens, means)}
    summary = {
        "banner": banner, "smoke": runs["smoke"], "first_line": _first_line(runs, banner), "tiers": runs["tiers"],
        "chains": {"included": len(runs["chains"]), "expected": runs["n_expected"], "missing": runs["missing"],
                   "failed": runs["failed"], "ids": [c["chain_id"] for c in runs["chains"]]},
        "eval_splits": runs["eval_splits"], "final_generation": t.final, "primary_metric": PRIMARY,
        "min_seeds_for_a_verdict": MIN_SEEDS, "cells": cells, "diffs_vs_share0": diffs, "half_life": half,
        "predictions": predictions(t) if runs["chains"] else {},
        "figures": make_figures(t, out_dir, banner) if figures and runs["chains"] else [],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False), encoding="utf-8")
    (out_dir / "summary.md").write_text(_markdown(summary, t), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    summary = aggregate(args.runs_dir, args.out, figures=not args.no_figures)
    print(summary["first_line"])
    for name, p in summary["predictions"].items():
        print(f"{name}: {p['verdict']}")
    print(f"written: {pathlib.Path(args.out) / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
