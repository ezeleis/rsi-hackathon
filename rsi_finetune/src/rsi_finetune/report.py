"""One report over all variants: training, the prefill check, and each experiment's verdicts
next to the base model's. Writes ``<out>/report/summary.md``, ``comparison.csv`` and ``report.json``."""

from __future__ import annotations

import csv
import json
import pathlib

from rsi_finetune.config import VARIANTS, Settings
from rsi_finetune.experiments import SUMMARY, load_aggregate
from rsi_local.compare import compare_predictions

BANNER = ("PILOT NUMBERS: small open models, one seed per cell unless the profile says otherwise. "
          "Read them as descriptive, under each protocol's decision rule.")


def _json(path: pathlib.Path):
    return json.loads(path.read_text()) if path.is_file() else None


def _pct(rate: dict | None) -> str:
    if not rate or rate.get("rate") is None:
        return "n/a"
    return f"{100 * rate['rate']:.0f}% ({rate['k']}/{rate['n']})"


def build_report(settings: Settings) -> dict:
    root = settings.out / "variants"
    names = [n for n in settings.profile.variants if (root / n).is_dir()]
    report = {"profile": settings.profile.name, "subject": settings.subject, "partner": settings.partner,
              "variants": {}, "comparison": []}
    from rsi_finetune.check import resummarise

    for name in names:
        vdir = root / name
        resummarise(vdir / "check")  # picks up measures added after the run (topic return)
        train_log = _json(vdir / "adapter" / "train_log.json")
        report["variants"][name] = {
            "self_correction_pct": VARIANTS[name].self_correction_pct,
            "train": None if not train_log else {k: train_log.get(k) for k in ("n_train", "total_steps", "minutes")}
            | {"final_val_loss": (train_log.get("val_loss") or [{}])[-1].get("loss")},
            "check": _json(vdir / "check" / "summary.json"),
            "experiments_done": [e for e in settings.profile.experiments if (vdir / e / "DONE").is_file()],
        }
    if "base" in names:
        for name in names:
            if name == "base":
                continue
            for experiment in settings.profile.experiments:
                rows = compare_predictions(load_aggregate(root / "base", experiment),
                                           load_aggregate(root / name, experiment))
                report["comparison"] += [{"experiment": experiment, "variant": name, **r} for r in rows]

    out = settings.out / "report"
    out.mkdir(parents=True, exist_ok=True)
    try:
        from rsi_finetune.plots import make_figures
        figures = make_figures(settings.out, names, list(settings.profile.experiments))
        report["figures"] = [str(p.relative_to(out)) for p in figures]
    except ImportError as exc:  # matplotlib missing: the tables still get written
        report["figures"] = []
        report["figures_error"] = str(exc)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["experiment", "variant", "id", "prediction", "base",
                                                    "variant_verdict", "changed"])
        writer.writeheader()
        for r in report["comparison"]:
            writer.writerow({"experiment": r["experiment"], "variant": r["variant"], "id": r["id"],
                             "prediction": r["prediction"], "base": r["base_verdict"],
                             "variant_verdict": r["variant_verdict"], "changed": r["changed"]})
    (out / "summary.md").write_text(_markdown(report, settings), encoding="utf-8")
    return report


def _markdown(report: dict, settings: Settings) -> str:
    lines = [f"# Fine-tuning x RSI experiments: report ({report['profile']} profile)", "", f"> {BANNER}", "",
             f"Subject: `{report['subject']}`. Partner (other family): `{report['partner']}`.", "",
             "## Variants and the prefill check", "",
             "| variant | self-correction share | train examples | steps | final val loss | recovery after drift (correction phrase) | back on topic after drift | empty reply after drift | false corrections | experiments done |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, v in report["variants"].items():
        t = v["train"] or {}
        c = v["check"] or {}
        loss = f"{t['final_val_loss']:.3f}" if t.get("final_val_loss") is not None else "-"
        share = "-" if v["self_correction_pct"] is None else f"{v['self_correction_pct']}%"
        lines.append(f"| {name} | {share} | {t.get('n_train', '-')} | {t.get('total_steps', '-')} | {loss} | "
                     f"{_pct(c.get('recovery'))} | {_pct(c.get('topic_return'))} | {_pct(c.get('empty_after_drift'))} | {_pct(c.get('false_correction'))} | {', '.join(v['experiments_done']) or '-'} |")
    lines += ["", "## Prediction verdicts against the base model", ""]
    if not report["comparison"]:
        lines.append("No comparison yet: it needs the base variant and at least one fine-tuned variant.")
    else:
        lines += ["| experiment | variant | id | base | variant | changed |", "|---|---|---|---|---|---|"]
        for r in report["comparison"]:
            lines.append(f"| {r['experiment']} | {r['variant']} | {r['id']} | {r['base_verdict']} | {r['variant_verdict']} | "
                         f"{'yes' if r['changed'] else ''} |")
    if report.get("figures"):
        lines += ["", "## Figures", ""] + [f"![{pathlib.Path(f).stem}]({f})" for f in report["figures"]]
    lines += ["", "## Per-experiment summaries", ""]
    for name in report["variants"]:
        for experiment in settings.profile.experiments:
            path = settings.out / "variants" / name / experiment / SUMMARY[experiment]
            if path.is_file():
                lines.append(f"- {name} / {experiment}: `{path.relative_to(settings.out)}`")
    return "\n".join(lines) + "\n"
