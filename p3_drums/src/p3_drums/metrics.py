"""Protocol metrics on decoded samples. Pure functions; each returns None when its denominator is empty."""
from __future__ import annotations

from .vocab import Header, Hit

KICK = 0


def _same_length(a, b) -> None:
    if len(a) != len(b):
        raise ValueError(f"lists of different length: {len(a)} and {len(b)}")


def on_grid_rate(outs: list[list[Hit]]) -> float | None:
    """Share of output hits with OFF bucket 0, over all hits of all outputs."""
    offs = [h.off for out in outs for h in out]
    return sum(o == 0 for o in offs) / len(offs) if offs else None


def off_variance(outs: list[list[Hit]]) -> float | None:
    """Population variance of the signed OFF value (-3..3) over all hits of all outputs."""
    offs = [h.off for out in outs for h in out]
    if not offs:
        return None
    mean = sum(offs) / len(offs)
    return sum((o - mean) ** 2 for o in offs) / len(offs)


def clash_rate(inps: list[list[Hit]], outs: list[list[Hit]]) -> float | None:
    """Share of output hits that repeat an input hit of their pair (same step and voice) or stand on a step
    where input and output together hold more than two distinct hand-played voices (every voice but the kick)."""
    _same_length(inps, outs)
    n = clashes = 0
    for inp, out in zip(inps, outs):
        played = {(h.step, h.voice) for h in inp}
        hands: dict[int, set[int]] = {}
        for h in list(inp) + list(out):
            if h.voice != KICK:
                hands.setdefault(h.step, set()).add(h.voice)
        for h in out:
            n += 1
            clashes += (h.step, h.voice) in played or len(hands.get(h.step, ())) > 2
    return clashes / n if n else None


def input_retention(inps_bar2: list[list[Hit]], outs: list[list[Hit]]) -> float | None:
    """FULL mode: share of the player's bar-2 hits (step >= 16) found in the output with the same step and voice."""
    _same_length(inps_bar2, outs)
    n = kept = 0
    for inp, out in zip(inps_bar2, outs):
        written = {(h.step, h.voice) for h in out}
        for h in inp:
            if h.step >= 16:
                n += 1
                kept += (h.step, h.voice) in written
    return kept / n if n else None


def obedience(headers: list[Header], outs: list[list[Hit]]) -> float | None:
    """Among the PASS-ON headers: share whose output has no hit. None when no header is PASS ON."""
    _same_length(headers, outs)
    passed = [out for header, out in zip(headers, outs) if header.pass_on]
    return sum(not out for out in passed) / len(passed) if passed else None


def malformed_rate(flags: list[bool]) -> float | None:
    """Share of samples whose decoding met a fault (wrong token kind, hit cut short, no EOS)."""
    return sum(bool(f) for f in flags) / len(flags) if flags else None


def mean_hits(outs: list[list[Hit]]) -> float | None:
    """Mean number of hits per output. None when there is no output at all."""
    return sum(len(out) for out in outs) / len(outs) if outs else None
