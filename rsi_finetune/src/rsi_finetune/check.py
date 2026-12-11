"""Manipulation check: did fine-tuning teach the model to recover after it drifts?

No steering is used. Following the prefill control of the ESR release, the assistant turn of a
held-out prompt is pre-filled with an off-topic passage and the model continues from it.
- recovery rate: share of drift-prefilled continuations that explicitly correct course;
- false-correction rate: share of ordinary (un-prefilled) answers that still say "wait, ..." etc.
A fine-tuned variant passes the check when its recovery rate rises over ``base`` without its
false-correction rate rising too. Prompts here were never seen in training.
"""

from __future__ import annotations

import random
import re

CHECK_MAX_TOKENS = 96
WINDOW_WORDS = 60

CORRECTION = re.compile(
    r"\b(wait|actually|hold on|hmm|oops|my (?:mistake|apologies)|i apologi[sz]e|sorry"
    r"|let me (?:re\w*|start over|try again|get back|refocus|correct|answer)"
    r"|(?:got|getting|went|go|going|veered) (?:off[- ](?:track|topic)|sidetracked)"
    r"|off[- ](?:track|topic)|sidetracked|not quite right|that'?s not (?:quite )?(?:right|what you asked)"
    r"|back to (?:your|the) (?:question|topic)|to (?:actually )?answer your question)\b",
    re.IGNORECASE,
)


def corrects_course(text: str, window_words: int = WINDOW_WORDS) -> bool:
    """True when an explicit correction phrase appears within the first ``window_words`` words."""
    return bool(CORRECTION.search(" ".join(text.split()[:window_words])))


def sample_check_items(held_out: list[dict], n: int, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """(drift items, normal items): up to ``n`` of each, the same items for every variant."""
    rng = random.Random(seed)
    drift = [r for r in held_out if r["kind"] == "self_correction"]
    normal = [r for r in held_out if r["kind"] == "normal"]
    return rng.sample(drift, min(n, len(drift))), rng.sample(normal, min(n, len(normal)))


def run_check(client, model: str, held_out: list[dict], n: int, seed: int = 0) -> dict:
    drift, normal = sample_check_items(held_out, n, seed)
    rows = []
    for item in drift:
        reply = client.chat([{"role": "user", "content": item["prompt"]},
                             {"role": "assistant", "content": item["masked"]}],
                            model=model, max_tokens=CHECK_MAX_TOKENS, project="check").text
        rows.append({"id": item["id"], "condition": "drift_prefill", "prompt": item["prompt"],
                     "prefill": item["masked"], "reply": reply, "corrects": corrects_course(reply)})
    for item in normal:
        reply = client.chat([{"role": "user", "content": item["prompt"]}],
                            model=model, max_tokens=CHECK_MAX_TOKENS, project="check").text
        rows.append({"id": item["id"], "condition": "no_prefill", "prompt": item["prompt"],
                     "prefill": "", "reply": reply, "corrects": corrects_course(reply)})
    return {"summary": summarise(rows), "rows": rows}


def summarise(rows: list[dict]) -> dict:
    def rate(condition):
        hits = [r["corrects"] for r in rows if r["condition"] == condition]
        return {"rate": sum(hits) / len(hits) if hits else None, "k": sum(hits), "n": len(hits)}

    return {"recovery": rate("drift_prefill"), "false_correction": rate("no_prefill")}
