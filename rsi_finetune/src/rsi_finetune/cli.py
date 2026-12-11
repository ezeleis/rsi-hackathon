"""Command line for the fine-tuning experiment (the "no notebook" version).

    python -m rsi_finetune.cli data      --profile pilot     # fetch + build the training mixes (CPU)
    python -m rsi_finetune.cli variants  --profile pilot     # every variant, one per GPU, in parallel
    python -m rsi_finetune.cli variant   --profile pilot --name ft_sc50   # one variant on the visible GPU
    python -m rsi_finetune.cli report    --profile pilot     # report over whatever has finished
    python -m rsi_finetune.cli all       --profile pilot     # data, variants, report

Every step resumes: finished steps are skipped, model replies come from the on-disk cache.
Set PYTHONPATH as ``scripts/run_experiment.sh`` does, or run from ``run.ipynb``.
"""

from __future__ import annotations

import argparse
import json
import sys

from rsi_finetune import pipeline, schedule
from rsi_finetune.config import PROFILES, VARIANTS, settings
from rsi_finetune.report import build_report


def _settings(args):
    return settings(args.profile, subject=args.subject, partner=args.partner, out=args.out)


def _passthrough(args) -> list[str]:
    extra = []
    for flag in ("subject", "partner"):
        if getattr(args, flag):
            extra += [f"--{flag}", getattr(args, flag)]
    return extra


def cmd_data(args) -> int:
    pipeline.prepare_data(_settings(args))
    return 0


def cmd_variant(args) -> int:
    info = pipeline.run_variant(_settings(args), args.name, device=args.device)
    print(json.dumps(info, indent=1, default=str))
    return 0


def cmd_variants(args) -> int:
    s = _settings(args)
    names = args.only.split(",") if args.only else list(s.profile.variants)
    gpus = args.gpus.split(",") if args.gpus else schedule.visible_gpus()
    print(f"{len(names)} variants over {len(gpus)} GPU(s): {names}")
    codes = schedule.run_jobs(schedule.variant_jobs(names, profile=args.profile, out=s.out, extra=_passthrough(args)),
                              gpus)
    failed = [n for n, c in codes.items() if c != 0]
    if failed:
        print(f"failed: {failed}; rerun the same command to resume them", file=sys.stderr)
    return 1 if failed else 0


def cmd_report(args) -> int:
    s = _settings(args)
    build_report(s)
    print((s.out / "report" / "summary.md").read_text())
    return 0


def cmd_all(args) -> int:
    for command in (cmd_data, cmd_variants):
        code = command(args)
        if code:
            cmd_report(args)
            return code
    return cmd_report(args)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rsi_finetune.cli", description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["data", "variant", "variants", "report", "all"])
    parser.add_argument("--profile", default="smoke", choices=sorted(PROFILES))
    parser.add_argument("--out", default=None, help="output folder (default: /kaggle/working/rsi_ft_out or ./outputs)")
    parser.add_argument("--subject", default=None, help="subject model id (default in config.py)")
    parser.add_argument("--partner", default=None, help="partner model id, another family (default in config.py)")
    parser.add_argument("--name", choices=sorted(VARIANTS), help="variant, for the variant command")
    parser.add_argument("--device", default="cuda:0", help="device, for the variant command")
    parser.add_argument("--only", default=None, help="comma-separated variants, for the variants command")
    parser.add_argument("--gpus", default=None, help="comma-separated GPU indices, for the variants command")
    args = parser.parse_args(argv)
    if args.command == "variant" and not args.name:
        parser.error("the variant command needs --name")
    commands = {"data": cmd_data, "variant": cmd_variant, "variants": cmd_variants, "report": cmd_report, "all": cmd_all}
    return commands[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
