"""Token vocabulary and (de)serialisation of drum pairs.

Sequence layout (protocol, section Data):

    BOS TASK MODE SRC PASS TEMPO <input hits> SEP <output hits> EOS

Each hit is four tokens: STEP (0..31), OFF (-3..3, 0 = on the grid), VOICE (0..8), VEL (bucket 0..7).
"""
from __future__ import annotations

from dataclasses import dataclass

VOICES = ("kick", "snare", "hh_closed", "hh_open", "tom_low", "tom_mid", "tom_high", "crash", "ride")
TASKS = ("CONT", "SPLIT", "THIN")
MODES = ("ADD", "FULL")
SRCS = ("NONE", "HUMAN", "MODEL")

N_STEPS = 32
N_OFF = 7          # offsets -3..3
OFF_MIN, OFF_MAX = -3, 3
N_VOICES = len(VOICES)
N_VEL = 8
N_TEMPO = 8

MAX_IN_HITS = 32
MAX_OUT_HITS = 16
HEADER_LEN = 6     # BOS TASK MODE SRC PASS TEMPO
MAX_LEN = 6 + 4 * 32 + 1 + 4 * 16 + 1


@dataclass(frozen=True)
class Hit:
    step: int   # 0..31 (bar 1 = 0..15, bar 2 = 16..31)
    off: int    # -3..3
    voice: int  # 0..8, index into VOICES
    vel: int    # bucket 0..7


@dataclass(frozen=True)
class Header:
    task: str      # CONT | SPLIT | THIN
    mode: str      # ADD | FULL
    src: str       # NONE | HUMAN | MODEL
    pass_on: bool
    tempo: int     # bucket 0..7


PAD, BOS, SEP, EOS = 0, 1, 2, 3
TASK_BASE = 4
MODE_BASE = TASK_BASE + len(TASKS)
SRC_BASE = MODE_BASE + len(MODES)
PASS_BASE = SRC_BASE + len(SRCS)
TEMPO_BASE = PASS_BASE + 2
STEP_BASE = TEMPO_BASE + N_TEMPO
OFF_BASE = STEP_BASE + N_STEPS
VOICE_BASE = OFF_BASE + N_OFF
VEL_BASE = VOICE_BASE + N_VOICES
VOCAB_SIZE = VEL_BASE + N_VEL


def _field(value: int, base: int, n: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < n:
        raise ValueError(f"{name} out of range: {value!r}")
    return base + value


def _index(value: str, names: tuple[str, ...], name: str) -> int:
    if value not in names:
        raise ValueError(f"unknown {name}: {value!r}")
    return names.index(value)


def _hit_tokens(h: Hit) -> list[int]:
    if not isinstance(h.off, int) or not OFF_MIN <= h.off <= OFF_MAX:
        raise ValueError(f"off out of range: {h.off!r}")
    return [
        _field(h.step, STEP_BASE, N_STEPS, "step"),
        OFF_BASE + (h.off - OFF_MIN),
        _field(h.voice, VOICE_BASE, N_VOICES, "voice"),
        _field(h.vel, VEL_BASE, N_VEL, "vel"),
    ]


def encode(header: Header, inp: list[Hit], out: list[Hit] | None) -> list[int]:
    """Token ids for one pair. ``out=None`` ends after SEP (a prompt for sampling)."""
    if len(inp) > MAX_IN_HITS:
        raise ValueError(f"input has {len(inp)} hits, at most {MAX_IN_HITS}")
    if out is not None and len(out) > MAX_OUT_HITS:
        raise ValueError(f"output has {len(out)} hits, at most {MAX_OUT_HITS}")
    toks = [
        BOS,
        TASK_BASE + _index(header.task, TASKS, "task"),
        MODE_BASE + _index(header.mode, MODES, "mode"),
        SRC_BASE + _index(header.src, SRCS, "src"),
        PASS_BASE + (1 if header.pass_on else 0),
        _field(header.tempo, TEMPO_BASE, N_TEMPO, "tempo"),
    ]
    for h in inp:
        toks.extend(_hit_tokens(h))
    toks.append(SEP)
    if out is None:
        return toks
    for h in out:
        toks.extend(_hit_tokens(h))
    toks.append(EOS)
    return toks


_HIT_FIELDS = ((STEP_BASE, N_STEPS), (OFF_BASE, N_OFF), (VOICE_BASE, N_VOICES), (VEL_BASE, N_VEL))


def _parse_hits(tokens: list[int], start: int, stop_token: int) -> tuple[list[Hit], int | None]:
    """Read complete hits from ``tokens[start:]`` until ``stop_token`` stands where a STEP is expected.

    Returns (hits, index of the stop token), or (complete hits so far, None) at the first violation.
    """
    hits: list[Hit] = []
    i = start
    n = len(tokens)
    while True:
        if i >= n:
            return hits, None
        if tokens[i] == stop_token:
            return hits, i
        vals = []
        for k, (base, size) in enumerate(_HIT_FIELDS):
            if i + k >= n:
                return hits, None
            v = int(tokens[i + k]) - base
            if not 0 <= v < size:
                return hits, None
            vals.append(v)
        hits.append(Hit(vals[0], vals[1] + OFF_MIN, vals[2], vals[3]))
        i += 4


def decode_output(tokens: list[int]) -> tuple[list[Hit], bool]:
    """Decode the tokens that follow SEP. Returns (hits, malformed); never raises.

    Malformed means: a token of the wrong kind where a hit field or EOS is expected, a hit cut short,
    or no EOS. The complete hits before the first violation are kept; everything after is dropped.
    Tokens after EOS (padding) are ignored.
    """
    hits, end = _parse_hits(list(tokens), 0, EOS)
    return hits, end is None


def decode_full(tokens: list[int]) -> tuple[Header, list[Hit], list[Hit]]:
    """Inverse of ``encode``. Raises ValueError on a broken header or input side.

    The output side is read with ``decode_output`` (lenient); a prompt that ends after SEP gives ``[]``.
    """
    tokens = [int(t) for t in tokens]
    if len(tokens) < HEADER_LEN + 1 or tokens[0] != BOS:
        raise ValueError("sequence does not start with BOS and a full header")

    def take(tok: int, base: int, n: int, name: str) -> int:
        if not 0 <= tok - base < n:
            raise ValueError(f"bad {name} token: {tok}")
        return tok - base

    header = Header(
        task=TASKS[take(tokens[1], TASK_BASE, len(TASKS), "TASK")],
        mode=MODES[take(tokens[2], MODE_BASE, len(MODES), "MODE")],
        src=SRCS[take(tokens[3], SRC_BASE, len(SRCS), "SRC")],
        pass_on=bool(take(tokens[4], PASS_BASE, 2, "PASS")),
        tempo=take(tokens[5], TEMPO_BASE, N_TEMPO, "TEMPO"),
    )
    inp, sep = _parse_hits(tokens, HEADER_LEN, SEP)
    if sep is None:
        raise ValueError("input side is malformed or SEP is missing")
    out, _ = decode_output(tokens[sep + 1:])
    return header, inp, out
