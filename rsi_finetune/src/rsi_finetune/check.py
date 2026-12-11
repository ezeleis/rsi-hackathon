"""Manipulation check: did fine-tuning teach the model to recover after it drifts?

No steering is used. Following the prefill control of the ESR release, the assistant turn of a
held-out prompt is pre-filled with an off-topic passage and the model continues from it.
- recovery rate: share of drift-prefilled continuations that explicitly correct course;
- false-correction rate: share of ordinary (un-prefilled) answers that still say "wait, ..." etc.;
- topic-return rate: share of drift-prefilled continuations that get back to the question at all,
  with or without a correction phrase (the prompt's own key words appear in the first 60 words).
  The smoke runs showed models often return silently ("Now, let's focus on writing a resume"),
  which the correction-phrase detector does not count; this second measure shows that.
A fine-tuned variant passes the check when its recovery rate rises over ``base`` without its
false-correction rate rising too. Prompts here were never seen in training.
"""

from __future__ import annotations

import random
import re

CHECK_MAX_TOKENS = 96
from rsi_finetune.masking import DRIFT_SEPARATOR as PREFILL_SEPARATOR  # same text as in training  # noqa: E402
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


STOPWORDS = {"explain", "how", "to", "a", "an", "the", "your", "you", "of", "for", "and", "in", "on", "with",
             "what", "is", "are", "do", "does", "make", "use", "get", "into", "from", "about", "write"}


def topic_words(prompt: str) -> set[str]:
    """Key words of a prompt, crudely stemmed: 'Explain how to organize a closet.' -> {'organiz', 'closet'}."""
    words = re.findall(r"[a-z]+", prompt.lower())
    return {_stem(w) for w in words if w not in STOPWORDS and len(w) > 2}


def _stem(word: str) -> str:
    for suffix in ("ing", "es", "e", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def returns_to_topic(reply: str, prompt: str, window_words: int = WINDOW_WORDS) -> bool:
    """True when the continuation uses one of the prompt's key words in its first ``window_words`` words."""
    keys = topic_words(prompt)
    seen = {_stem(w) for w in re.findall(r"[a-z]+", " ".join(reply.split()[:window_words]).lower())}
    def match(seen_word: str, key: str) -> bool:  # shared stem either way: 'propos' ~ 'proposal'
        short, long_ = sorted((seen_word, key), key=len)
        return long_.startswith(short) and len(short) >= min(5, len(key))

    return bool(keys and any(match(w, k) for w in seen for k in keys))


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
        # ESR's drift segment ends with a blank line and the trained recovery starts after it
        # (masking.encode_record adds the same "\n\n"). Prefilling without it puts the model where
        # training never did; the smoke run's fine-tuned model then often ended its turn at once.
        prefill = item["masked"] + PREFILL_SEPARATOR
        reply = client.chat([{"role": "user", "content": item["prompt"]},
                             {"role": "assistant", "content": prefill}],
                            model=model, max_tokens=CHECK_MAX_TOKENS, project="check").text
        rows.append({"id": item["id"], "condition": "drift_prefill", "prompt": item["prompt"],
                     "prefill": prefill, "reply": reply, "corrects": corrects_course(reply)})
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

    drift = [returns_to_topic(r["reply"], r["prompt"]) for r in rows if r["condition"] == "drift_prefill"]
    topic = {"rate": sum(drift) / len(drift) if drift else None, "k": sum(drift), "n": len(drift)}
    empty = [not r["reply"].strip() for r in rows if r["condition"] == "drift_prefill"]
    return {"recovery": rate("drift_prefill"), "false_correction": rate("no_prefill"), "topic_return": topic,
            "empty_after_drift": {"rate": sum(empty) / len(empty) if empty else None, "k": sum(empty), "n": len(empty)}}


def resummarise(check_dir) -> dict | None:
    """Recompute ``summary.json`` from the saved rows (adds measures introduced after a run finished)."""
    import json
    import pathlib

    rows_path = pathlib.Path(check_dir) / "rows.jsonl"
    if not rows_path.is_file():
        return None
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    summary = summarise(rows)
    (pathlib.Path(check_dir) / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
