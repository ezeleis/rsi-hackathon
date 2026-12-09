"""Test helpers: write tiny MIDI files and a tiny Groove-like raw folder with mido. Nothing here downloads."""
import csv

import mido

TPB = 480
STEP = TPB // 4      # ticks per 16th
BAR = TPB * 4

INFO_FIELDS = ["drummer", "session", "id", "style", "bpm", "beat_type", "time_signature",
               "midi_filename", "audio_filename", "duration", "split"]


def write_midi(path, notes, bpm=100, timesig=(4, 4), tpb=TPB, tempo_msg=True):
    """notes: list of (absolute tick, pitch, velocity)."""
    mid = mido.MidiFile(ticks_per_beat=tpb)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    if tempo_msg:
        tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    if timesig is not None:
        tr.append(mido.MetaMessage("time_signature", numerator=timesig[0], denominator=timesig[1], time=0))
    events = []
    for tick, pitch, vel in notes:
        events.append((tick, "note_on", pitch, vel))
        events.append((tick + 10, "note_off", pitch, 0))
    events.sort(key=lambda e: e[0])
    now = 0
    for tick, kind, pitch, vel in events:
        tr.append(mido.Message(kind, channel=9, note=pitch, velocity=vel, time=tick - now))
        now = tick
    path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(path))
    return path


def groove_notes(n_bars, variant=0):
    """A simple beat: kick on 1 and 3, snare on 2 and 4, soft hats on the off-8ths (10 ticks late), one ride."""
    notes = []
    for b in range(n_bars):
        t = b * BAR
        notes += [(t, 36, 100), (t + 8 * STEP, 36, 90), (t + 4 * STEP, 38, 110), (t + 12 * STEP, 38, 100)]
        notes += [(t + s * STEP + 10, 42, 50) for s in (2, 6, 10, 14)]
        notes.append((t + ((b + variant) % 16) * STEP, 51, 40))
    return notes


def make_raw(root, rows):
    """rows: list of dicts with keys id, split and optional bpm, time_signature, n_bars, notes, variant.

    Writes <root>/groove/info.csv and the MIDI files; returns root.
    """
    base = root / "groove"
    base.mkdir(parents=True, exist_ok=True)
    with open(base / "info.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INFO_FIELDS)
        w.writeheader()
        for i, r in enumerate(rows):
            ts = r.get("time_signature", "4-4")
            bpm = r.get("bpm", 100)
            rel = r.get("midi_filename", f"drummer1/session1/{i}_rock_{bpm}_beat_{ts}.mid")
            notes = r.get("notes")
            if notes is None:
                notes = groove_notes(r.get("n_bars", 4), r.get("variant", i))
            num, den = (int(x) for x in ts.split("-"))
            write_midi(base / rel, notes, bpm=bpm, timesig=(num, den))
            w.writerow({"drummer": "drummer1", "session": "drummer1/session1", "id": r["id"], "style": "rock",
                        "bpm": bpm, "beat_type": "beat", "time_signature": ts, "midi_filename": rel,
                        "audio_filename": "", "duration": 1.0, "split": r["split"]})
    return root
