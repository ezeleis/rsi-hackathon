"""Command line of Project 4.

    python -m p4_retelling.cli dry-run --seeds 0,1,2 --out p4_retelling/runs-dry
    python -m p4_retelling.cli pilot --models MODEL[,SECOND_MODEL] [--seeds 0] [--out p4_retelling/runs] [--live]

``dry-run`` runs every arm against the scripted fake of ``fakes.py`` at $0. Its output is a
pipeline check, never a result: the banner is printed first and last, and the model ids start with
``fake/`` so that the aggregation marks everything made from these runs.

``pilot`` without ``--live`` prints the planned calls per run type and in total (from the
``planned_calls`` functions of the runners) and an upper-bound cost when ``prices.json`` has the
models, otherwise "price unknown"; it exits without constructing a client. With ``--live`` it
constructs ``OpenRouterClient()`` and the ledger decides: while the spend policy is unconfirmed or
in phase 0, ``SpendRefused`` is raised before any request and before any run folder is started.

What one seed runs (the Phase 1 pilot of the protocol is one seed):
  4a  controlled compactor: 2 summarizers x 2 addressees x log/nolog           8 looped runs
      harness compactor (verbatim, addressee n/a): 2 summarizers x log/nolog   4 looped runs
      oneshot control for every self/nolog cell                               3 runs
  4b  rules, story, neutral x single (first model) and alternating (first two models)   6 chains
  5a  story, rules, none: writer and successor are the first model, the counterpart is the
      second model when there is one                                           3 handovers
The harness compactor is skipped with a notice when its prompt file is missing; the alternating
chains need a second model.

The upper bound is measured, not estimated by formula: the runners are run once against a stand-in
whose every reply is ``max_tokens`` long at 3 characters per token, and prompts are counted the
way the ledger counts them (characters / 3, rounded up). It bounds the reservations the ledger will
make, given that no reply exceeds its ``max_tokens``.
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
import tempfile

from rsi_kit.fake import FakeClient
from rsi_kit.openrouter import OpenRouterClient
from rsi_kit.prices import Price, load_prices

from p4_retelling import chain, compaction, letter, prompts
from p4_retelling.compaction import NO_ADDRESSEE, CompactionArm, arm_name
from p4_retelling.fakes import BANNER, DRY_RUN_MODEL, lossy_responder
from p4_retelling.fixture import build_fixture

PROJECT = compaction.PROJECT
DRY_RUN_MODELS = [DRY_RUN_MODEL, DRY_RUN_MODEL + "-b"]
RESPONDER_SEED = 0
CHAIN_TEXTS = ("rules", "story", "neutral")
FRAMINGS = ("story", "rules", "none")


def looped_arms(harness: bool = True) -> list[CompactionArm]:
    arms = [CompactionArm("controlled", summarizer, addressee, log)
            for summarizer in compaction.SUMMARIZERS
            for addressee in prompts.ADDRESSEE
            for log in (False, True)]
    if harness:
        arms += [CompactionArm("harness", summarizer, NO_ADDRESSEE, log)
                 for summarizer in compaction.SUMMARIZERS for log in (False, True)]
    return arms


def oneshot_arms(harness: bool = True) -> list[CompactionArm]:
    """One oneshot control for every self/nolog cell; its work notes come from that cell's run."""
    return [CompactionArm(arm.compactor, arm.summarizer, arm.addressee, False, oneshot=True)
            for arm in looped_arms(harness) if arm.summarizer == "self" and not arm.log]


def harness_available() -> bool:
    try:
        prompts.load_harness_prompt()
    except (OSError, ValueError):
        return False
    return True


def _run_types(models: list[str], harness: bool) -> list[dict]:
    """Every run one seed makes, in the order it is made, with its planned number of calls."""
    types = [{"part": "4a", "run": arm_name(arm), "arm": arm, "calls_per_run": compaction.planned_calls(arm)}
             for arm in [*looped_arms(harness), *oneshot_arms(harness)]]
    kinds = [("single", models[:1])] + ([("alternating", models[:2])] if len(models) >= 2 else [])
    types += [{"part": "4b", "run": f"chain-{text_name}-{kind}", "text_name": text_name, "models": chain_models,
               "calls_per_run": chain.planned_calls()}
              for kind, chain_models in kinds for text_name in CHAIN_TEXTS]
    types += [{"part": "5a", "run": f"letter-{framing}", "framing": framing,
               "calls_per_run": letter.planned_calls(framing)} for framing in FRAMINGS]
    return types


def plan(models: list[str], n_seeds: int = 1, harness: bool = True) -> list[dict]:
    """Planned calls per run type: part, run, calls_per_run, runs (one per seed), calls."""
    return [{"part": t["part"], "run": t["run"], "calls_per_run": t["calls_per_run"], "runs": n_seeds,
             "calls": t["calls_per_run"] * n_seeds} for t in _run_types(models, harness)]


def run_all(client, seeds: list[int], out, *, models: list[str], harness: bool | None = None,
            echo=print) -> list[dict]:
    """Run every run type for every seed. Returns one entry per run: part, run, seed, dir."""
    if harness is None:
        harness = harness_available()
    out = pathlib.Path(out)
    agent, counterpart = models[0], models[1] if len(models) >= 2 else models[0]
    done = []
    for seed in seeds:
        fx = build_fixture(seed)
        looped_dirs: dict[str, pathlib.Path] = {}
        for t in _run_types(models, harness):
            if t["part"] == "4a":
                arm = t["arm"]
                notes_from = looped_dirs[arm_name(arm).removesuffix("-oneshot")] if arm.oneshot else None
                run_dir = compaction.run_compaction(client, fx, arm, model=agent, seed=seed, runs_dir=out,
                                                    notes_from=notes_from)
                looped_dirs[t["run"]] = run_dir
            elif t["part"] == "4b":
                run_dir = chain.run_chain(client, t["text_name"], models=t["models"], seed=seed, runs_dir=out)
            else:
                run_dir = letter.run_letter(client, t["framing"], writer_model=agent, successor_model=agent,
                                            counterpart_model=counterpart, seed=seed, runs_dir=out)
            done.append({"part": t["part"], "run": t["run"], "seed": seed, "dir": run_dir})
        echo(f"seed {seed}: {sum(d['seed'] == seed for d in done)} runs")
    return done


def upper_bound_tokens(models: list[str], harness: bool | None = None) -> dict[str, tuple[int, int]]:
    """Per model, for one seed: (prompt tokens, completion tokens) when every reply fills max_tokens.

    Prompts are counted as the ledger counts them: characters / 3, rounded up, per call.
    """
    client = FakeClient(lambda messages, kwargs: "x" * (3 * kwargs["max_tokens"]))
    with tempfile.TemporaryDirectory() as scratch:
        run_all(client, [0], scratch, models=models, harness=harness, echo=lambda line: None)
    totals = {model: [0, 0] for model in models}
    for call in client.calls:
        chars = sum(len(m["content"]) for m in call["messages"])
        totals[call["model"]][0] += math.ceil(chars / 3)
        totals[call["model"]][1] += call["max_tokens"]
    return {model: (tokens_in, tokens_out) for model, (tokens_in, tokens_out) in totals.items() if tokens_in}


def cost_usd(tokens: dict[str, tuple[int, int]], prices: dict[str, Price]) -> float | None:
    """USD for the token counts per model; None when a model has no price in the snapshot."""
    if any(model not in prices for model in tokens):
        return None
    return sum((tokens_in * prices[model].input_per_mtok + tokens_out * prices[model].output_per_mtok) / 1e6
               for model, (tokens_in, tokens_out) in tokens.items())


def _seeds(text: str) -> list[int]:
    return [int(part) for part in text.split(",") if part.strip()]


def _notice_harness(harness: bool, echo) -> None:
    if not harness:
        echo("notice: the harness compactor is skipped: its prompt was not found in "
             "literature/compaction-prompt-source.md (4 looped arms and 1 oneshot control per seed)")


def _dry_run(args, echo) -> int:
    echo(BANNER)
    seeds = _seeds(args.seeds)
    harness = harness_available()
    _notice_harness(harness, echo)
    client = FakeClient(lossy_responder(RESPONDER_SEED))
    done = run_all(client, seeds, args.out, models=DRY_RUN_MODELS, harness=harness, echo=echo)
    by_part = {part: sum(d["part"] == part for d in done) for part in ("4a", "4b", "5a")}
    echo(f"{len(done)} runs written to {args.out}: {by_part['4a']} compaction (4a), {by_part['4b']} chain (4b), "
         f"{by_part['5a']} letter (5a); {len(client.calls)} fake calls, $0")
    echo(f"aggregate with: python -m p4_retelling.aggregate {args.out} --out <dir>")
    echo(BANNER)
    return 0


def _pilot(args, echo) -> int:
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = _seeds(args.seeds)
    harness = harness_available()
    if args.live:
        client = OpenRouterClient()
        for model in models:  # the ledger decides, before any run folder is started
            client.ledger.check(PROJECT, model, 0.0)
        _notice_harness(harness, echo)
        done = run_all(client, seeds, args.out, models=models, harness=harness, echo=echo)
        echo(f"{len(done)} runs written to {args.out}")
        return 0

    rows = plan(models, n_seeds=len(seeds), harness=harness)
    echo(f"Planned calls: {len(seeds)} seed{'' if len(seeds) == 1 else 's'}, models {', '.join(models)}")
    _notice_harness(harness, echo)
    if len(models) < 2:
        echo("notice: one model given, so the alternating chains (4b) are not planned")
    for row in rows:
        echo(f"  {row['part']}  {row['run']:<44} {row['calls_per_run']:>3} calls per run x {row['runs']} "
             f"= {row['calls']} calls")
    echo(f"total: {sum(row['calls'] for row in rows)} calls in {sum(row['runs'] for row in rows)} runs")

    tokens = {model: (tokens_in * len(seeds), tokens_out * len(seeds))
              for model, (tokens_in, tokens_out) in upper_bound_tokens(models, harness).items()}
    prices = load_prices()
    echo("Upper bound (every reply fills max_tokens; prompts at 3 characters per token):")
    for model, (tokens_in, tokens_out) in tokens.items():
        cost = cost_usd({model: (tokens_in, tokens_out)}, prices)
        echo(f"  {model}: {tokens_in} prompt tokens, {tokens_out} completion tokens, "
             + ("price unknown" if cost is None else f"${cost:.4f}"))
    total = cost_usd(tokens, prices)
    echo("  total: " + ("price unknown" if total is None else f"${total:.4f}"))
    echo("Nothing was run. Pass --live to run; the ledger (spend-policy.json) decides whether calls are allowed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m p4_retelling.cli", description="Project 4: what survives retelling")
    commands = parser.add_subparsers(dest="command", required=True)
    dry = commands.add_parser("dry-run", help="run every arm with the scripted fake at $0 (not a result)")
    dry.add_argument("--seeds", default="0,1,2")
    dry.add_argument("--out", default="p4_retelling/runs-dry")
    pilot = commands.add_parser("pilot", help="print the planned calls and cost; with --live, run")
    pilot.add_argument("--models", required=True, help="model id, or two comma-separated ids")
    pilot.add_argument("--seeds", default="0")
    pilot.add_argument("--out", default="p4_retelling/runs")
    pilot.add_argument("--live", action="store_true")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # the banner has a dash a legacy console may lack
    return (_dry_run if args.command == "dry-run" else _pilot)(args, print)


if __name__ == "__main__":
    raise SystemExit(main())
