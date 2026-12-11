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
            "text": p.get("text") or p.get("statement", ""),
            "verdict": p.get("verdict", p.get("status")),
            "numbers": p.get("numbers") or _tests_text(p.get("tests")),
        }
    return rows


def _num(x) -> str:
    return "n/a" if x is None else f"{x:+.3f}" if isinstance(x, float) else str(x)


def _tests_text(tests) -> str:
    """P4 keeps its evidence as a list of tests ``{label, n, diff, lo, hi}``; render them like the others."""
    parts = []
    for t in tests or []:
        if not isinstance(t, dict):
            continue
        ci = f" [{_num(t.get('lo'))}, {_num(t.get('hi'))}]" if t.get("lo") is not None else ""
        parts.append(f"{t.get('label', 'test')}: {_num(t.get('diff'))}{ci} (n={t.get('n', '?')})")
    return "; ".join(parts)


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
