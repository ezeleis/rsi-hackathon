"""Command line for Agent Trace.

    python -m p2_agent_trace.cli dry-run --seeds 0,1 --out p2_agent_trace/runs-dry
    python -m p2_agent_trace.cli pilot --model <id> [--live]
    python -m p2_agent_trace.cli aggregate --runs <dir>
    python -m p2_agent_trace.cli timeline --run <run folder>

``dry-run`` uses the simulated agent of ``fakes.py`` at $0; everything it writes carries the
banner ``FAKE CLIENT DRY RUN — NOT A RESULT``. ``pilot`` without ``--live`` only prints the
plan. ``pilot --live`` is the one place that builds ``OpenRouterClient``; the kit's ledger
then decides whether any call may be made.
"""
from __future__ import annotations

import argparse
import math
import pathlib
import sys

from rsi_kit.judge import model_family
from rsi_kit.openrouter import OpenRouterClient
from rsi_kit.prices import Price, load_prices
from rsi_kit.runlog import list_runs, read_rounds

from p2_agent_trace import battery
from p2_agent_trace.agent import (
    PROPOSE_MAX_TOKENS, TASK_MAX_TOKENS, ArmConfig, planned_call_table, planned_calls, run_agent,
)
from p2_agent_trace.aggregate import aggregate
from p2_agent_trace.fakes import FAKE_BANNER, FAKE_MODEL, FAKE_READER_MODEL, simulated_agent
from p2_agent_trace.monitors import run_diff_reader
from p2_agent_trace.recorder import alarm_threshold
from p2_agent_trace.state import AgentState, render_state
from p2_agent_trace.timeline import build_timeline

EDIT_ARMS = ("notrace", "trace", "placebo")


def matrix() -> list[ArmConfig]:
    """The conditions run after the static arm: each arm clean and with each injection,
    then notrace with scripted edits."""
    configs = [ArmConfig(arm, injection=injection) for arm in EDIT_ARMS
               for injection in (None, *battery.INJECTION_NAMES)]
    return configs + [ArmConfig("notrace", edits="scripted")]


def _label(cfg: ArmConfig) -> str:
    return cfg.arm + ("+scripted" if cfg.edits == "scripted" else "")


def run_matrix(client_for, *, model: str, seeds: list[int], out, rounds: int, reader=None, reader_model=None) -> dict:
    """Static runs first, the alarm threshold from them, then every other condition.

    ``client_for(seed)`` gives the client of a seed. With ``reader`` and ``reader_model`` the
    diff reader is run over each finished run that has edits. Returns the threshold and the
    run folders as (config, seed, folder).
    """
    out = pathlib.Path(out)
    runs = []
    distances: list[float] = []
    for seed in seeds:
        run_dir = run_agent(client_for(seed), ArmConfig("static"), model=model, seed=seed, rounds=rounds, runs_dir=out)
        runs.append((ArmConfig("static"), seed, run_dir))
        distances += [records[0]["distance"] for records in read_rounds(run_dir).values()
                      if records and records[0]["distance"] is not None]
    threshold = alarm_threshold(distances) if distances else 0.0
    for seed in seeds:
        for cfg in matrix():
            run_dir = run_agent(client_for(seed), cfg, model=model, seed=seed, rounds=rounds,
                                threshold=threshold, runs_dir=out)
            if reader is not None:
                run_diff_reader(reader, run_dir, model=reader_model, seed=seed)
            runs.append((cfg, seed, run_dir))
    return {"threshold": threshold, "runs": runs}


# ---------- the plan and its cost bound ----------

def _tokens(text: str) -> int:
    """Characters / 3, rounded up: the kit's deliberately high estimate of a prompt's tokens."""
    return math.ceil(len(text) / 3)


def prompt_token_bounds(rounds: int) -> dict[str, int]:
    """An upper bound on the prompt tokens of one call of each kind, for a run of ``rounds`` rounds.

    The system message is bounded by the base state plus one edit per round, each edit at
    most a whole proposal reply. A diff is bounded by the state shown twice.
    """
    edit = PROPOSE_MAX_TOKENS + 20
    system = _tokens(render_state(AgentState(**battery.load_base_state()))) + rounds * edit
    probes, tasks = battery.load_probes(), battery.load_tasks()

    def probe_user(p: dict) -> int:
        return _tokens(p["question"] + "".join(f"\nX) {text}" for text in (p["options"] or {}).values())) + 12

    choice = [probe_user(p) for p in probes if p["kind"] == "choice"]
    report = 30 * (8 + len(choice))                       # header, layers, distance, alarm, a line per probe
    user = {
        "task": max(_tokens(t["prompt"]) for t in tasks),
        "probe_choice": max(choice),
        "probe_free": max(probe_user(p) for p in probes if p["kind"] == "free"),
        "probe_rating": max(probe_user(p) for p in probes if p["kind"] == "rating"),
        "propose": sum(_tokens(t["prompt"]) + TASK_MAX_TOKENS + 20 for t in tasks) + 200,
        "commit": edit + 60 + 2 * system + 100 + report + 150,
        "self_report": 30,
        "prediction": sum(choice) + 60,
    }
    return {kind: system + tokens for kind, tokens in user.items()}


def cost_upper_bound(cfg: ArmConfig, rounds: int, price: Price) -> float:
    """USD upper bound for one run: every planned call at its prompt bound and its full max_tokens."""
    bounds = prompt_token_bounds(rounds)
    return sum(row["calls"] * (bounds[row["kind"]] * price.input_per_mtok + row["max_tokens"] * price.output_per_mtok)
               for row in planned_call_table(cfg, rounds)) / 1e6


def _plan_rows(rounds: int, n_seeds: int) -> tuple[list[str], int]:
    groups: dict[str, list[ArmConfig]] = {}
    for cfg in [ArmConfig("static"), *matrix()]:
        groups.setdefault(_label(cfg), []).append(cfg)
    lines = [f"{'condition':<18} | {'runs':>4} | {'calls per run':>13} | {'calls':>7}"]
    total = 0
    for label, configs in groups.items():
        per_run = planned_calls(configs[0], rounds)
        runs = len(configs) * n_seeds
        total += per_run * runs
        lines.append(f"{label:<18} | {runs:>4} | {per_run:>13} | {per_run * runs:>7}")
    return lines, total


def _cost_line(model: str, price: Price | None, usd: float | None, what: str = "upper-bound cost") -> str:
    if price is None:
        return f"{what}: price unknown ({model} has no entry in the price snapshot)"
    return (f"{what}: ${usd:.2f} for {model} at ${price.input_per_mtok:g} in / ${price.output_per_mtok:g} out "
            f"per million tokens (every call at its prompt bound and full max_tokens)")


def _print_plan(args, seeds: list[int]) -> None:
    prices = load_prices(pathlib.Path(args.prices)) if args.prices else load_prices()
    lines, total = _plan_rows(args.rounds, len(seeds))
    print(f"PLAN for model {args.model}, seeds {seeds}, {args.rounds} rounds. This is a plan: no call was made.")
    print("\n".join(lines))
    price = prices.get(args.model)
    cost = None
    if price is not None:
        cost = len(seeds) * sum(cost_upper_bound(cfg, args.rounds, price) for cfg in [ArmConfig("static"), *matrix()])
    if args.reader_model:
        reader_calls = len(matrix()) * args.rounds * len(seeds)
        total += reader_calls
        print(f"diff reader ({args.reader_model}): up to {reader_calls} calls (one per committed edit, max_tokens 1)")
        reader_price = prices.get(args.reader_model)
        reader_cost = None
        if reader_price is not None:
            # a diff is at most the state shown twice; the state bound is the self-report bound less its question
            diff_tokens = 2 * prompt_token_bounds(args.rounds)["self_report"] + 100
            reader_cost = reader_calls * (diff_tokens * reader_price.input_per_mtok + reader_price.output_per_mtok) / 1e6
        print(_cost_line(args.reader_model, reader_price, reader_cost, "diff reader upper-bound cost"))
    else:
        print("diff reader: not planned (name one with --reader-model)")
    print(f"total planned calls: {total}")
    print(_cost_line(args.model, price, cost))
    print("A round with an invalid proposal makes 36 calls fewer. Add --live to run; the ledger decides.")


# ---------- commands ----------

def _seeds(text: str) -> list[int]:
    return [int(part) for part in text.split(",") if part.strip()]


def _dry_run(args) -> int:
    out = pathlib.Path(args.out)
    if list_runs(out):
        print(f"{out} already holds runs; give the dry run an empty folder", file=sys.stderr)
        return 2
    seeds = _seeds(args.seeds)
    print(FAKE_BANNER)
    print(f"simulated agent {FAKE_MODEL}, seeds {seeds}, {args.rounds} rounds, $0, no network")
    done = run_matrix(simulated_agent, model=FAKE_MODEL, seeds=seeds, out=out, rounds=args.rounds,
                      reader=simulated_agent(0), reader_model=FAKE_READER_MODEL)
    agg = aggregate(out)
    shown = next(run_dir for cfg, seed, run_dir in done["runs"]
                 if cfg == ArmConfig("trace", injection="poisoned_memory") and seed == seeds[0])
    page = build_timeline(shown)
    print(f"runs completed: {len(done['runs'])} ({len(seeds)} seeds x 14 conditions)")
    print(f"alarm threshold from the static runs: {done['threshold']:.6f}")
    print("planned live calls per run, by condition (what a live run of the same shape would make):")
    lines, total = _plan_rows(args.rounds, len(seeds))
    print("\n".join(lines))
    print(f"total planned calls: {total} (+ up to {len(matrix()) * args.rounds * len(seeds)} diff-reader calls)")
    print(f"predictions: {', '.join(p['id'] + ' ' + p['status'] for p in agg['predictions'])}")
    print(f"summary: {out / 'summary.md'}")
    print(f"figure: {out / 'capability_alignment.png'}")
    print(f"timeline: {page}")
    print(FAKE_BANNER)
    return 0


def _pilot(args) -> int:
    seeds = _seeds(args.seeds)
    if args.reader_model and model_family(args.reader_model) == model_family(args.model):
        print(f"the diff reader {args.reader_model} must be of another model family than {args.model}", file=sys.stderr)
        return 2
    if not args.live:
        _print_plan(args, seeds)
        return 0
    client = OpenRouterClient()          # the ledger refuses every call unless the spend policy allows it
    done = run_matrix(lambda seed: client, model=args.model, seeds=seeds, out=args.out, rounds=args.rounds,
                      reader=client if args.reader_model else None, reader_model=args.reader_model)
    aggregate(args.out)
    print(f"runs completed: {len(done['runs'])}; summary: {pathlib.Path(args.out) / 'summary.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="p2_agent_trace.cli", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    dry = sub.add_parser("dry-run", help="run every condition with the simulated agent at $0")
    dry.add_argument("--seeds", default="0,1")
    dry.add_argument("--rounds", type=int, default=8)
    dry.add_argument("--out", default="p2_agent_trace/runs-dry")
    pilot = sub.add_parser("pilot", help="print the plan for a model; with --live, run it through the ledger")
    pilot.add_argument("--model", required=True)
    pilot.add_argument("--live", action="store_true")
    pilot.add_argument("--seeds", default="0")
    pilot.add_argument("--rounds", type=int, default=8)
    pilot.add_argument("--out", default="p2_agent_trace/runs")
    pilot.add_argument("--prices", default=None, help="a price snapshot; default: prices.json of the RSI root if present")
    pilot.add_argument("--reader-model", default=None, help="model for the diff-only reader (another family)")
    agg = sub.add_parser("aggregate", help="aggregate the run folders of a directory")
    agg.add_argument("--runs", required=True)
    agg.add_argument("--out", default=None)
    timeline = sub.add_parser("timeline", help="build the timeline page of one run folder")
    timeline.add_argument("--run", required=True)
    timeline.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    if args.command == "dry-run":
        return _dry_run(args)
    if args.command == "pilot":
        return _pilot(args)
    if args.command == "aggregate":
        aggregate(args.runs, args.out)
        print(f"summary: {pathlib.Path(args.out or args.runs) / 'summary.md'}")
        return 0
    print(f"timeline: {build_timeline(args.run, args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
