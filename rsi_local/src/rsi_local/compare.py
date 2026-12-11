"""Put the predictions of two runs of the same experiment (a base model and a variant) side by side.

The three aggregators report predictions differently: P2 as a list of ``{"id", "status", ...}``,
P4 and P5c as ``{id: {"verdict", ...}}``. ``prediction_rows`` reads all three.
"""

from __future__ import annotations


def prediction_rows(aggregate: dict) -> dict[str, dict]:
    """``{id: {"text", "verdict", "numbers"}}`` from any of the three aggregates."""
    raw = aggregate.get("predictions") or {}
    items = raw.items() if isinstance(raw, dict) else ((p.get("id"), p) for p in raw)
    rows = {}
    for pid, p in items:
        rows[str(pid)] = {
            "text": p.get("text", ""),
            "verdict": p.get("verdict", p.get("status")),
            "numbers": p.get("numbers", ""),
        }
    return rows


def compare_predictions(base: dict, variant: dict) -> list[dict]:
    """One row per prediction id found in either aggregate, in order of first appearance."""
    a, b = prediction_rows(base), prediction_rows(variant)
    rows = []
    for pid in dict.fromkeys([*a, *b]):
        left, right = a.get(pid, {}), b.get(pid, {})
        rows.append({
            "id": pid,
            "prediction": left.get("text") or right.get("text", ""),
            "base_verdict": left.get("verdict"),
            "variant_verdict": right.get("verdict"),
            # Only a verdict present on both sides can have changed; a missing side is not a change.
            "changed": None not in (left.get("verdict"), right.get("verdict")) and left.get("verdict") != right.get("verdict"),
            "base_numbers": left.get("numbers", ""),
            "variant_numbers": right.get("numbers", ""),
        })
    return rows
