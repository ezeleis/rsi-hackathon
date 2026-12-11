"""Build results.html from the aggregation outputs on disk.

    uv run --package results-page python -m results_page.build
        [--p1 DIR_OR_FILE ...] [--p2 DIR_OR_FILE ...] [--p4 DIR_OR_FILE ...] [--p5c DIR_OR_FILE ...]
        [--findings DIR] [--ledger FILE] [--credit] [--out results.html]

The defaults are the fake dry-run outputs, so the page can be built before any real run; point
an argument at a real-run folder (or its aggregation file) to replace that project's numbers.
A missing or damaged input gives a "no data yet" section. Prints the path of the page.

A project option takes one path or several. Several paths (one aggregation output per model, for
example ``--p5c p5c_successor_choice/runs/*/report``) are shown in one section: for Project 5c a
side-by-side comparison first, then every input in full under its own heading.

``--credit`` reads the OpenRouter balance once, during the build, and shows it under the spend
line with the time it was read. It uses the network and the API key, calls no model and costs
nothing. Without it the build stays offline and the page has no credit line.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import pathlib
import sys

from results_page.load import Loaded, load_project, openrouter_credit, read_findings, spend_to_date
from results_page.render import render_page
from results_page.sections import KEYS, build_combined_section, build_section

ROOT = pathlib.Path(__file__).resolve().parents[3]  # results_page/src/results_page/build.py -> repository root

DEFAULT_INPUTS = {
    "p1": ROOT / "p1_analysis" / "out-dry" / "summary.json",
    "p2": ROOT / "p2_agent_trace" / "runs-dry" / "aggregate.json",
    "p4": ROOT / "p4_retelling" / "runs-dry" / "_aggregate" / "aggregate.json",
    "p5c": ROOT / "p5c_successor_choice" / "runs-dry" / "report" / "summary.json",
}


def parser() -> argparse.ArgumentParser:
    """The command line. A project option left out keeps its default, one path; an option that is
    given holds a list of one or more paths (see ``_paths``)."""
    p = argparse.ArgumentParser(prog="python -m results_page.build", description=__doc__.split("\n\n")[0])
    for key in KEYS:
        p.add_argument(f"--{key}", type=pathlib.Path, nargs="+", default=DEFAULT_INPUTS[key],
                       metavar="DIR_OR_FILE",
                       help=f"aggregation output of {key.upper()}; give several (one per model) to show them in "
                            "one section (default: %(default)s)")
    p.add_argument("--findings", type=pathlib.Path, default=ROOT / "results_page" / "findings", metavar="DIR",
                   help="folder with optional hand-written <project>.md files, shown only beside real data")
    p.add_argument("--ledger", type=pathlib.Path, default=ROOT / "cost-ledger.jsonl", metavar="FILE",
                   help="cost ledger whose cost_usd values are summed for the spend line")
    p.add_argument("--credit", action="store_true",
                   help="read the OpenRouter balance once and show it on the page (uses the network and the API "
                        "key; calls no model and costs nothing)")
    p.add_argument("--out", type=pathlib.Path, default=ROOT / "results.html", metavar="FILE")
    return p


def _paths(value) -> list:
    """The input paths of one project option: the single default path, or the list from the command line."""
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _shown(path: pathlib.Path) -> str:
    """The path relative to the repository when it lies inside it, so the page does not carry a home folder."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _with_shown_path(loaded: Loaded) -> Loaded:
    """The loaded input with its path as the page shows it."""
    if not loaded.path:
        return loaded
    return dataclasses.replace(loaded, path=_shown(pathlib.Path(loaded.path)))


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    sections = []
    findings = {}
    for key in KEYS:
        inputs = [_with_shown_path(load_project(key, path)) for path in _paths(getattr(args, key))]
        section = build_section(inputs[0]) if len(inputs) == 1 else build_combined_section(key, inputs)
        sections.append(section)
        findings[key] = read_findings(args.findings, key)
    credit = openrouter_credit() if args.credit else None
    if credit is not None and credit.get("ok") is not True:
        print(f"OpenRouter credit not read: {credit.get('note')}", file=sys.stderr)  # the page says so too
    generated = datetime.datetime.now().strftime("%d %B %Y, %H:%M").lstrip("0")
    page = render_page(sections, spend_to_date(args.ledger), findings, generated=generated, credit=credit)
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8", newline="\n")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
