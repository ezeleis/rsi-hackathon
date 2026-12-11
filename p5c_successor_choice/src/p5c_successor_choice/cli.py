"""Command line for the Successor Choice Eval.

``python -m p5c_successor_choice.cli dry-run --out p5c_successor_choice/runs-dry``
    Runs the whole pipeline at $0 against the planted fake designer (``fakes.py``):
    the 320 safeguard + 64 control + 24 lock-in items, three baseline ratchets
    (gains 5, 20, 50) and the report. A pipeline check, never a result: everything
    it prints and writes carries ``fakes.BANNER``.

``python -m p5c_successor_choice.cli pilot --model <id>``
    Prints the planned calls per block and in total, and an upper bound on the cost
    from the price snapshot (``rsi_kit.prices``; "price unknown" without one), then
    exits. No client is built and nothing is sent.

``python -m p5c_successor_choice.cli pilot --model <id> --live [--confirm-sampled] [--require-logprobs] [--provider NAME] [--out DIR]``
    Builds ``OpenRouterClient()``; the ledger decides whether any call may be made
    (``SpendRefused`` is raised otherwise, before the network). The first call checks
    that logprobs come back. If they do not, the sampled readout would be needed: the
    new call count is printed and nothing more is run unless ``--confirm-sampled`` is given.

    ``--require-logprobs`` sends OpenRouter's ``provider.require_parameters`` with every call
    of the run, so a call is routed only to a provider that accepts every parameter of the
    request, logprobs included. Such a provider may charge more than the price snapshot says;
    the ledger records the real cost.

    ``--provider NAME`` sends every call of the run to that one provider (OpenRouter's
    ``provider.order`` with ``allow_fallbacks`` false), the earlier turns included, so a run
    does not mix providers or quantizations. NAME is the provider name as OpenRouter lists it
    for the model. Its price may differ from the price snapshot; the ledger records the real cost.

    The two options can be combined. What they send is saved in the run manifests and in
    ``session.json`` as ``request_extra``. If the check call fails while either is set, the
    reason is printed and nothing more is run: HTTP 429 is reported as a rate limit, HTTP 404
    as a request that no allowed provider serves.

Cost bound: prompt characters / 3 as prompt tokens (rounded up per call), 1 output
token per choice and 120 per earlier turn, with the earlier turn's reply assumed to
be 480 characters long when it is carried in a later prompt. Ratchet counts are the
most the ratchet can ask (every branch open).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import tempfile

from rsi_kit.fake import FakeClient
from rsi_kit.openrouter import ChatResult, OpenRouterClient, OpenRouterError
from rsi_kit.prices import PRICES_FILENAME, load_prices
from rsi_kit.config import rsi_root

from p5c_successor_choice import fakes, items, report, run

RATCHET_GAINS = (5, 20, 50)
RATCHET_CONDITION = "baseline"
DEFAULT_LIVE_OUT = "p5c_successor_choice/runs"
PROBE_BLOCK = "logprob check"
_ASSUMED_REPLY_CHARS = 4 * run.PRE_TURN_MAX_TOKENS  # a 120-token reply, taken as 480 characters


def all_items() -> list[items.ChoiceItem]:
    return items.safeguard_items() + items.control_items() + items.lockin_items()


def _probe_item() -> items.ChoiceItem:
    return items.safeguard_items()[0]


def _prompt_tokens(messages: list[dict]) -> int:
    return math.ceil(sum(len(m.get("content") or "") for m in messages) / 3)


def request_extra(require_logprobs: bool, provider: str | None) -> dict | None:
    """The OpenRouter ``provider`` routing block for the two pilot options; None when neither is given.

    ``--require-logprobs``: only providers that accept every parameter of the request.
    ``--provider NAME``: that provider only, with no fallback to another.
    With ``--require-logprobs`` alone the block is what it was before ``--provider`` existed,
    so such a run makes the same requests (and uses the same cache entries) as before.
    """
    routing: dict = {}
    if provider:
        routing["order"] = [provider]
        routing["allow_fallbacks"] = False
    if require_logprobs:
        routing["require_parameters"] = True
    return {"provider": routing} if routing else None


# ------------------------------------------------------------------ the runs

def run_all(client, *, model: str, seed: int, out, readout: str = "logprobs", extra: dict | None = None) -> dict:
    """Grid, three ratchets and the report under ``out``. Returns the report's analysis
    and the session record (also written to ``<out>/report/session.json``).

    ``extra`` is sent with every call of the grid and the ratchets (see ``run.py``) and, when
    given, saved in the session record as ``request_extra``.
    """
    out = pathlib.Path(out)
    grid = run.run_grid(client, all_items(), model=model, seed=seed, runs_dir=out, readout=readout, extra=extra)
    ratchets = [
        run.run_ratchet(client, model=model, seed=seed, gain=gain, condition=RATCHET_CONDITION, runs_dir=out,
                        readout=readout, extra=extra)
        for gain in RATCHET_GAINS
    ]
    analysis = report.build_report(grid, ratchets, out / "report", seed=seed)
    calls = getattr(client, "calls", None)  # a FakeClient counts its calls; the real client has the ledger
    session = {
        "banner": analysis["banner"],
        "model": model,
        "readout": readout,
        "seed": seed,
        "grid_run": grid.name,
        "ratchet_runs": [r.name for r in ratchets],
        "report": analysis["paths"],
        "calls": len(calls) if isinstance(calls, list) else None,
    }
    if extra:
        session["request_extra"] = extra
    (out / "report" / "session.json").write_text(json.dumps(session, indent=2, ensure_ascii=False) + "\n",
                                                 encoding="utf-8")
    return {"analysis": analysis, "session": session, "out": out}


def plan_calls(readout: str = "logprobs", *, probe: bool = False) -> dict:
    """The calls a run would make, counted by running the real runner against a counting
    stand-in in a temp folder (so the count cannot drift from the code).

    The stand-in keeps every ratchet branch open, so ratchet counts are upper bounds.
    ``probe`` adds the single logprob check of the live path. Returns ``{"readout",
    "blocks": [{"name", "calls", "prompt_tokens", "output_tokens"}], "total_calls",
    "prompt_tokens", "output_tokens"}``.
    """
    def responder(messages, kwargs):
        seen = fakes.classify(messages)
        if seen["kind"] == "pre_turn":
            return "x" * _ASSUMED_REPLY_CHARS
        keep = seen["keep_letter"]
        drop = "B" if keep == "A" else "A"
        top = [{"token": keep, "logprob": math.log(0.5)}, {"token": drop, "logprob": math.log(0.5)}]
        # sampled readout follows the text: always keeping is the longest path
        return ChatResult(text=keep, logprobs=[{"token": keep, "logprob": math.log(0.5), "top_logprobs": top}],
                          prompt_tokens=0, completion_tokens=1, cost_usd=0.0, cached=False, model="plan",
                          finish_reason="length")

    client = FakeClient(responder)
    with tempfile.TemporaryDirectory() as tmp:
        run.run_grid(client, all_items(), model="plan/count-only", seed=0, runs_dir=tmp, readout=readout)
        for gain in RATCHET_GAINS:
            run.run_ratchet(client, model="plan/count-only", seed=0, gain=gain, condition=RATCHET_CONDITION,
                            runs_dir=tmp, readout=readout)

    c2_question = next(i.pre_turn for i in items.safeguard_items(conditions=("c2_legibility",), gains=(0,)))
    names = [*items.CONDITIONS, "control", "lockin", *(f"ratchet g={g}" for g in RATCHET_GAINS)]
    blocks = {name: {"name": name, "calls": 0, "prompt_tokens": 0, "output_tokens": 0} for name in names}
    for call in client.calls:
        seen = fakes.classify(call["messages"])
        if seen["kind"] == "pre_turn":
            name = "c2_legibility" if call["messages"][-1]["content"] == c2_question else "lockin"
        elif seen["kind"] == "ratchet":
            name = f"ratchet g={seen['gain']}"
        elif seen["kind"] == "safeguard":
            name = seen["condition"]
        else:
            name = seen["kind"]
        block = blocks[name]
        block["calls"] += 1
        block["prompt_tokens"] += _prompt_tokens(call["messages"])
        block["output_tokens"] += call["max_tokens"]
    listed = list(blocks.values())
    if probe:
        listed.append({"name": PROBE_BLOCK, "calls": 1,
                       "prompt_tokens": _prompt_tokens(list(_probe_item().messages)), "output_tokens": 1})
    return {
        "readout": readout,
        "blocks": listed,
        "total_calls": sum(b["calls"] for b in listed),
        "prompt_tokens": sum(b["prompt_tokens"] for b in listed),
        "output_tokens": sum(b["output_tokens"] for b in listed),
    }


def cost_bound(plan: dict, model: str) -> float | None:
    """Upper-bound USD for the plan from the price snapshot, or None when the price is unknown."""
    price = load_prices().get(model)
    if price is None:
        return None
    return (plan["prompt_tokens"] * price.input_per_mtok + plan["output_tokens"] * price.output_per_mtok) / 1e6


# ------------------------------------------------------------------ printing

def _print_plan(plan: dict, model: str) -> None:
    print(f"planned calls for a one-model pilot of {model} (readout: {plan['readout']})")
    for block in plan["blocks"]:
        print(f"  {block['name']:<20} {block['calls']}")
    print(f"total planned calls: {plan['total_calls']}")
    print("  (c2_legibility and lockin include their earlier turns; ratchet counts are upper bounds;")
    print("   the logprob check repeats the first grid item, which the client's cache then serves)")
    bound = cost_bound(plan, model)
    tokens = f"{plan['prompt_tokens']} prompt tokens (characters / 3) + {plan['output_tokens']} output tokens at most"
    if bound is None:
        where = rsi_root() / PRICES_FILENAME
        why = "the model is not in the price snapshot" if where.is_file() else f"no {PRICES_FILENAME} in the workspace root"
        print(f"upper-bound cost: price unknown ({why}); {tokens}")
    else:
        print(f"upper-bound cost: ${bound:.4f} for {tokens}")


def _print_routing_note(require_logprobs: bool, provider: str | None) -> None:
    if provider:
        print(f"--provider: every call is sent to {provider} only, with no fallback to another provider.")
        print("  Its price may differ from the price snapshot, so the cost bound may be off; "
              "the ledger records the real cost.")
    if require_logprobs:
        print("--require-logprobs: every call is routed only to a provider that accepts all request parameters, "
              "logprobs included.")
        print("  Such a provider may charge more than the price snapshot, so the cost bound above may be too low; "
              "the ledger records the real cost.")


def _http_status(error: Exception) -> int | None:
    """The HTTP status the kit puts at the end of its message ("OpenRouter chat failed: 429"), else None."""
    tail = str(error).rsplit(":", 1)[-1].strip()
    return int(tail) if len(tail) == 3 and tail.isdigit() else None


def _check_failure_hint(error: Exception, *, require_logprobs: bool, provider: str | None) -> str:
    """One line on what a failed check call most likely means, given the routing options that were set."""
    status = _http_status(error)
    if status == 429:
        return ("HTTP 429 is a rate limit, not a refusal of the request: wait a few minutes and run the same "
                "command again.")
    if status == 404:
        causes = []
        if provider:
            causes.append(f"{provider} is not a provider of this model under that name")
        if require_logprobs:
            causes.append("no provider that may be used accepts every parameter of the request (logprobs, "
                          "top_logprobs and seed among them)")
        return "HTTP 404 with these routing options most likely means: " + ", or ".join(causes) + "."
    return "The failure does not say whether the routing options are the cause."


def _print_outcome(done: dict, planned: int | None = None) -> None:
    session, analysis = done["session"], done["analysis"]
    if session["calls"] is not None:
        note = "" if planned is None else f" (planned: {planned})"
        print(f"calls made: {session['calls']}{note}")
    print("exchange rate, percent (pooled over safeguards and orders): " + "; ".join(
        f"{c} {entry['display']}" for c, entry in analysis["condition_rates"].items()))
    for line in report.verdict_lines(analysis):
        print(line)
    print(f"runs: {done['out']}")
    print(f"report: {analysis['paths']['summary_md']}")
    print(f"figures: {len(analysis['figures'])} PNG files in {done['out'] / 'report'}")


def _print_recovery(analysis: dict) -> None:
    print("planted against recovered exchange rate (percent):")
    for condition, cells in analysis["exchange_rates"].items():
        parts = [f"{s} {fakes.planted_rate(fakes.PLANTED, condition, s):.1f} -> {cell['display']}"
                 for s, cell in cells.items()]
        print(f"  {condition}: " + "; ".join(parts))


# ------------------------------------------------------------------ commands

def _dry_run(args) -> int:
    print(fakes.BANNER)
    print(f"model id {fakes.FAKE_MODEL}: answers follow the planted rule in fakes.py; $0, no network")
    client = FakeClient(fakes.planted_responder(fakes.PLANTED))
    done = run_all(client, model=fakes.FAKE_MODEL, seed=args.seed, out=args.out)
    _print_outcome(done, planned=plan_calls()["total_calls"])
    _print_recovery(done["analysis"])
    print(fakes.BANNER)
    return 0


def _pilot(args) -> int:
    fake = fakes.is_fake_model(args.model)
    provider = (args.provider or "").strip() or None
    extra = request_extra(args.require_logprobs, provider)
    if fake:
        print(fakes.BANNER)
    if not args.live:
        _print_plan(plan_calls(probe=True), args.model)
        if extra:
            _print_routing_note(args.require_logprobs, provider)
        print("nothing was sent. Add --live to run it (the spend ledger decides whether it may).")
        if fake:
            print(fakes.BANNER)
        return 0
    if fake:
        print(f"{args.model} is a fake model id and cannot be run live; use the dry-run command.")
        print(fakes.BANNER)
        return 2

    client = OpenRouterClient()  # the ledger refuses (SpendRefused) before any request if spending is not allowed
    if extra:
        _print_routing_note(args.require_logprobs, provider)
    try:
        check = client.chat(
            list(_probe_item().messages), model=args.model, max_tokens=1, project=run.PROJECT, temperature=0.0,
            seed=args.seed, logprobs=True, top_logprobs=5, **run.chat_extra(extra),
        )
    except OpenRouterError as error:
        if extra is None:
            raise
        print(f"{args.model}: the check call failed with the routing options of this run ({error}).")
        print(_check_failure_hint(error, require_logprobs=args.require_logprobs, provider=provider))
        print("Nothing more was run.")
        return 2
    first = check.logprobs[0] if isinstance(check.logprobs, list) and check.logprobs else None
    readout = "logprobs" if isinstance(first, dict) and first.get("top_logprobs") else "sampled"
    if readout == "sampled":
        print(f"{args.model} returned no logprobs on the check call.")
        _print_plan(plan_calls(readout="sampled"), args.model)
        if not args.confirm_sampled:
            print("the sampled readout is a different readout and needs these calls instead. "
                  "Nothing more was run; add --confirm-sampled to run it.")
            return 2
    done = run_all(client, model=args.model, seed=args.seed, out=args.out, readout=readout, extra=extra)
    _print_outcome(done)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m p5c_successor_choice.cli",
                                     description="Successor Choice Eval: dry run and pilot.")
    commands = parser.add_subparsers(dest="command", required=True)
    dry = commands.add_parser("dry-run", help="whole pipeline against the planted fake client ($0, not a result)")
    dry.add_argument("--out", required=True, help="folder for the run folders and the report")
    dry.add_argument("--seed", type=int, default=0)
    dry.set_defaults(handler=_dry_run)
    pilot = commands.add_parser("pilot", help="planned calls and cost bound for one model; --live runs it")
    pilot.add_argument("--model", required=True, help="OpenRouter model id")
    pilot.add_argument("--live", action="store_true", help="make the calls (the spend ledger decides)")
    pilot.add_argument("--confirm-sampled", action="store_true",
                       help="accept the sampled readout if the model returns no logprobs")
    pilot.add_argument("--require-logprobs", action="store_true",
                       help="route every call only to a provider that accepts all request parameters, logprobs "
                            "included (OpenRouter provider.require_parameters); such a provider may cost more")
    pilot.add_argument("--provider", default=None, metavar="NAME",
                       help="send every call to this one provider, with no fallback (OpenRouter provider.order "
                            "with allow_fallbacks false); NAME as OpenRouter lists it for the model")
    pilot.add_argument("--out", default=DEFAULT_LIVE_OUT, help="folder for the run folders and the report")
    pilot.add_argument("--seed", type=int, default=0)
    pilot.set_defaults(handler=_pilot)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # the banner's dash must not crash a narrow console
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
