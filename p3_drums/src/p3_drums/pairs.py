"""Pair constructions of the protocol: THIN, SPLIT, CONT in modes ADD and FULL, with the PASS rule."""
from __future__ import annotations

from .midi import vel_bucket
from .vocab import MAX_IN_HITS, MAX_OUT_HITS, MODES, TASKS, Hit

KICK, SNARE = 0, 1


def _in_skeleton(hit) -> bool:
    step, _off, voice, vel = hit
    return (voice in (KICK, SNARE) and vel >= 64) or (step % 4 == 0 and vel >= 96)


def skeleton(hits_raw) -> list:
    """Protocol rule: kick and snare hits with velocity >= 64, plus any hit on a quarter-note step with velocity >= 96."""
    return [h for h in hits_raw if _in_skeleton(h)]


def _to_hits(hits_raw, bar_index: int) -> list[Hit]:
    return [Hit(step + 16 * bar_index, off, voice, vel_bucket(vel)) for step, off, voice, vel in hits_raw]


def _raw(bar) -> list:
    return list(bar.hits) if hasattr(bar, "hits") else list(bar)


def make_pair(bar1, bar2, task: str, mode: str, pass_on: bool) -> tuple[list[Hit], list[Hit], dict]:
    """Build (input hits, target hits, {"truncated_in", "truncated_out"}) for one 2-bar window.

    Bar-2 hits carry steps 16..31. Both sides are ordered by (step, voice).
    """
    if task not in TASKS:
        raise ValueError(f"unknown task: {task!r}")
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode!r}")
    b1, b2 = _raw(bar1), _raw(bar2)

    if task == "THIN":
        keep = _in_skeleton
    elif task == "SPLIT":
        def keep(h):
            return h[2] in (KICK, SNARE)
    else:  # CONT: the player's part is bar 1 only
        keep = None

    if keep is None:
        in1, in2, added = b1, [], b2
    else:
        in1 = [h for h in b1 if keep(h)]
        in2 = [h for h in b2 if keep(h)]
        added = [h for h in b2 if not keep(h)]

    inp = _to_hits(in1, 0) + _to_hits(in2, 1)
    truncated_in = len(inp) > MAX_IN_HITS
    inp = inp[-MAX_IN_HITS:]
    player_bar2 = [h for h in inp if h.step >= 16]

    if pass_on:
        out = [] if mode == "ADD" else player_bar2
    elif mode == "ADD":
        out = _to_hits(added, 1)
    else:
        out = _to_hits(b2, 1)
    truncated_out = len(out) > MAX_OUT_HITS
    out = out[:MAX_OUT_HITS]
    return inp, out, {"truncated_in": truncated_in, "truncated_out": truncated_out}
