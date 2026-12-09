"""MIDI parsing: Groove MIDI Dataset files to bars of quantised hits with micro-offsets."""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

import mido

from .vocab import VOICES

STEPS_PER_BAR = 16
STEPS_PER_BEAT = 4

_V = {name: i for i, name in enumerate(VOICES)}

# Groove MIDI Dataset "Drum Mapping" table, column "Paper Mapping" (9 classes).
# Source: https://magenta.tensorflow.org/datasets/groove (see DATA.md). Paper class -> our voice name:
# Bass (36) kick, Snare (38) snare, Closed Hi-Hat (42) hh_closed, Open Hi-Hat (46) hh_open,
# High Floor Tom (43) tom_low, Low-Mid Tom (47) tom_mid, High Tom (50) tom_high,
# Crash Cymbal (49) crash, Ride Cymbal (51) ride.
_PITCH_TO_VOICE = {
    36: "kick",
    38: "snare", 40: "snare", 37: "snare",
    48: "tom_high", 50: "tom_high",
    45: "tom_mid", 47: "tom_mid",
    43: "tom_low", 58: "tom_low",
    46: "hh_open", 26: "hh_open",
    42: "hh_closed", 22: "hh_closed", 44: "hh_closed",
    49: "crash", 55: "crash", 57: "crash", 52: "crash",
    51: "ride", 59: "ride", 53: "ride",
}

TEMPO_EDGES = (70, 85, 100, 115, 130, 150, 180)


@dataclass(frozen=True)
class Bar:
    hits: list            # [(step 0..15, off -3..3, voice 0..8, vel 0..127 raw)], ordered by (step, voice)
    bpm: float


def pitch_to_voice(pitch: int) -> int | None:
    """Voice index for a MIDI pitch, or None for a pitch outside the dataset's table."""
    name = _PITCH_TO_VOICE.get(pitch)
    return None if name is None else _V[name]


def tempo_bucket(bpm: float) -> int:
    """Bucket 0..7; a tempo equal to an edge belongs to the bucket above it."""
    return bisect.bisect_right(TEMPO_EDGES, bpm)


def vel_bucket(vel: int) -> int:
    return vel // 16


def off_bucket(frac: float) -> int:
    """frac = offset from the step in 16th-steps, in [-0.5, 0.5). Bucket 0 = within 1/14 step of the grid."""
    return max(-3, min(3, round(frac * 7)))


def load_bars(path, beat_type_ok=("4-4",)) -> list[Bar]:
    """All bars of a file, from bar 0 to the last bar that has a hit (empty bars in between are kept).

    The grid comes from the file's ticks per beat; a bar is 16 sixteenth-steps (4 beats). A hit is assigned
    to the nearest step, so a hit played early before a barline lands on step 0 of the next bar with a
    negative offset. Returns [] when the file's time signature is not in ``beat_type_ok`` or it has no hits.
    """
    mid = mido.MidiFile(str(path))
    tpb = mid.ticks_per_beat
    tempo = None
    timesig = None
    notes = []          # (tick, pitch, velocity)
    for track in mid.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo" and tempo is None:
                tempo = msg.tempo
            elif msg.type == "time_signature" and timesig is None:
                timesig = f"{msg.numerator}-{msg.denominator}"
            elif msg.type == "note_on" and msg.velocity > 0:
                notes.append((tick, msg.note, msg.velocity))
    if (timesig or "4-4") not in beat_type_ok:
        return []
    bpm = mido.tempo2bpm(tempo) if tempo is not None else 120.0

    best: dict[tuple[int, int, int], tuple[int, int]] = {}     # (bar, step, voice) -> (vel, off)
    for tick, pitch, vel in sorted(notes):
        voice = pitch_to_voice(pitch)
        if voice is None:
            continue
        pos = tick * STEPS_PER_BEAT / tpb
        gstep = math.floor(pos + 0.5)
        key = (gstep // STEPS_PER_BAR, gstep % STEPS_PER_BAR, voice)
        if key not in best or vel > best[key][0]:
            best[key] = (vel, off_bucket(pos - gstep))
    if not best:
        return []
    n_bars = max(k[0] for k in best) + 1
    per_bar: list[list] = [[] for _ in range(n_bars)]
    for (bar, step, voice), (vel, off) in best.items():
        per_bar[bar].append((step, off, voice, vel))
    return [Bar(hits=sorted(h, key=lambda x: (x[0], x[2])), bpm=bpm) for h in per_bar]
