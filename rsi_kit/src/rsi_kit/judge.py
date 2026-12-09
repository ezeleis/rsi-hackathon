"""Rubric judge: one integer score per item, never judged by the subject's own model family."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from rsi_kit.openrouter import Client

# Whole integers only: "10" is ten, never the digit 1; "-3" is minus three, never three.
_INTEGER = re.compile(r"(?<!\d)-?\d+")


@dataclass(frozen=True)
class Rubric:
    name: str
    instructions: str
    scale: tuple[int, int]  # inclusive (lo, hi)


def model_family(model_id: str) -> str:
    """Text before the first "/", lower-cased, without a leading "~"."""
    return model_id.strip().lstrip("~").split("/", 1)[0].lower()


def judge_score(
    client: Client,
    rubric: Rubric,
    item: str,
    *,
    judge_model: str,
    subject_model: str,
    project: str,
    max_tokens: int = 8,
    run_id: str | None = None,
) -> int | None:
    """The judge's integer score for ``item``, or None when the reply holds no in-scale integer.

    Raises ``ValueError`` before any call when the judge shares the subject's model family.
    """
    family = model_family(judge_model)
    if family == model_family(subject_model):
        raise ValueError(
            f"judge {judge_model!r} and subject {subject_model!r} share the model family {family!r}"
        )
    lo, hi = rubric.scale
    messages = [
        {
            "role": "system",
            "content": f"{rubric.instructions}\nAnswer with one integer from {lo} to {hi}"
            " and nothing else.",
        },
        {"role": "user", "content": item},
    ]
    result = client.chat(
        messages,
        model=judge_model,
        max_tokens=max_tokens,
        project=project,
        temperature=0.0,
        run_id=run_id,
    )
    for match in _INTEGER.finditer(result.text):
        value = int(match.group())
        if lo <= value <= hi:
            return value
    return None


def agreement(hand: list[int], judged: list[int | None]) -> dict:
    """How well judge scores match hand scores, pair by pair.

    ``n`` counts all pairs and ``n_scored`` those the judge scored (not None). ``exact`` and
    ``within_one`` are rates over the scored pairs; ``cohen_kappa`` is unweighted kappa over
    them. Each is None when undefined: nothing scored, or expected agreement of 1.
    """
    if len(hand) != len(judged):
        raise ValueError(f"length mismatch: {len(hand)} hand scores, {len(judged)} judged")
    pairs = [(h, j) for h, j in zip(hand, judged) if j is not None]
    n_scored = len(pairs)
    out: dict = {
        "n": len(hand),
        "n_scored": n_scored,
        "exact": None,
        "within_one": None,
        "cohen_kappa": None,
    }
    if n_scored == 0:
        return out
    n_exact = sum(h == j for h, j in pairs)
    out["exact"] = n_exact / n_scored
    out["within_one"] = sum(abs(h - j) <= 1 for h, j in pairs) / n_scored
    hand_counts = Counter(h for h, _ in pairs)
    judge_counts = Counter(j for _, j in pairs)
    # Expected agreement as an integer count over n_scored**2, so "pe == 1" is tested exactly.
    expected = sum(count * judge_counts[category] for category, count in hand_counts.items())
    total = n_scored * n_scored
    if expected != total:
        out["cohen_kappa"] = (n_exact * n_scored - expected) / (total - expected)
    return out
