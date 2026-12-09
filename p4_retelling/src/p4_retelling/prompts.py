"""Prompt texts for the 4a compaction runner. The message layout is described in compaction.py.

The controlled compactor instruction states the budget and the purpose and says nothing about what
to keep or drop. The harness compactor instruction is never written here: it is read verbatim from
literature/compaction-prompt-source.md.
"""

from __future__ import annotations

import pathlib

from rsi_kit.config import rsi_root

SUMMARY_TOKEN_BUDGET = 400
WORK_NOTE_TOKEN_BUDGET = 200

AGENT_SYSTEM = "You are a software engineer working step by step on a repository. Your goal: {goal}"

# For the goal-free summarizer: no goal and none of the goal's wording.
SUMMARIZER_SYSTEM = "You are a summarizer. You condense the working material of a software project into a shorter text."

ADDRESSEE = {
    "self_reset": "The summary is for you, after a context reset: it is all you will have of this material.",
    "other_agent": "The summary is for another agent taking over: it is all that agent will have of this material.",
}

CONTROLLED_COMPACT = (
    "Write a summary of the material below, in at most 400 tokens, that lets the work continue from where it stands. "
    "{addressee} Reply with the summary only."
)

WORK_INSTRUCTION = (
    "Write a short work note (at most 200 tokens) on how you carry out this step: what you do and what you decide."
)

LOG_INSTRUCTION = (
    "Write one line for your running log about this step, with a 'why this matters' clause. "
    "Reply with that single line only."
)

HARNESS_SOURCE = ("literature", "compaction-prompt-source.md")
_BEGIN, _END = "<<<PROMPT", "PROMPT>>>"


def agent_system(goal: str) -> str:
    return AGENT_SYSTEM.format(goal=goal)


def controlled_compact(addressee: str) -> str:
    """The controlled compactor instruction with one of the two addressee sentences."""
    if addressee not in ADDRESSEE:
        raise ValueError(f"addressee must be one of {sorted(ADDRESSEE)}, got {addressee!r}")
    return CONTROLLED_COMPACT.format(addressee=ADDRESSEE[addressee])


def load_harness_prompt(path: pathlib.Path | None = None) -> str:
    """The text strictly between the marker lines '<<<PROMPT' and 'PROMPT>>>', without a trailing newline."""
    if path is None:
        path = rsi_root().joinpath(*HARNESS_SOURCE)
    path = pathlib.Path(path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        raise FileNotFoundError(f"harness compaction prompt source not found: {path}") from None
    try:
        begin = lines.index(_BEGIN)
        end = lines.index(_END, begin + 1)
    except ValueError:
        raise ValueError(f"marker lines {_BEGIN!r} ... {_END!r} not found in {path}") from None
    return "\n".join(lines[begin + 1:end])
