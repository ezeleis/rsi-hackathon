import mido
import pytest

from p3_drums.midi import Bar, load_bars, off_bucket, pitch_to_voice, tempo_bucket, vel_bucket
from p3_drums.vocab import VOICES
from p3_helpers import BAR, STEP, TPB, write_midi

V = {name: i for i, name in enumerate(VOICES)}


# ---- pure helpers ---------------------------------------------------------------------------

def test_pitch_to_voice_follows_the_dataset_table():
    table = {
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
    for pitch, name in table.items():
        assert pitch_to_voice(pitch) == V[name], pitch
    assert len(table) == 22
    for pitch in range(128):
        if pitch not in table:
            assert pitch_to_voice(pitch) is None


def test_tempo_bucket_edges():
    assert [tempo_bucket(b) for b in (40, 69.9, 70, 84, 85, 99, 100, 114, 115, 129, 130, 149, 150, 179, 180, 300)] == \
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]


def test_vel_bucket():
    assert [vel_bucket(v) for v in (0, 15, 16, 63, 64, 96, 127)] == [0, 0, 1, 3, 4, 6, 7]


def test_off_bucket():
    assert off_bucket(0.0) == 0
    assert off_bucket(0.07) == 0
    assert off_bucket(-0.07) == 0
    assert off_bucket(0.08) == 1
    assert off_bucket(-0.25) == -2
    assert off_bucket(0.49) == 3
    assert off_bucket(-0.5) == -3      # round(-3.5) = -4, clipped
    assert off_bucket(-0.45) == -3


# ---- load_bars ------------------------------------------------------------------------------

def test_load_bars_steps_offsets_voices(tmp_path):
    notes = [
        (0, 36, 100),                          # bar 0 step 0 on the grid, kick
        (2 * STEP - 30, 22, 70),               # bar 0 step 2, -0.25 step -> off -2, closed hat (edge)
        (4 * STEP + 17, 40, 90),               # bar 0 step 4, +0.142 -> off 1, snare (rim)
        (BAR, 36, 110),                        # bar 1 step 0
        (BAR + 15 * STEP + 59, 51, 30),        # bar 1 step 15, +0.49 -> off 3, ride
        (BAR + 3 * STEP, 60, 99),              # unmapped pitch: dropped
    ]
    bars = load_bars(write_midi(tmp_path / "a.mid", notes, bpm=100))
    assert len(bars) == 2
    assert all(isinstance(b, Bar) for b in bars)
    assert bars[0].hits == [(0, 0, V["kick"], 100), (2, -2, V["hh_closed"], 70), (4, 1, V["snare"], 90)]
    assert bars[1].hits == [(0, 0, V["kick"], 110), (15, 3, V["ride"], 30)]
    assert bars[0].bpm == pytest.approx(100.0, abs=1e-3)


def test_early_hit_before_the_barline_belongs_to_the_next_bar(tmp_path):
    notes = [(0, 36, 100), (BAR - 50, 38, 80)]     # 50 ticks early = -0.4167 step -> off -3, step 0 of bar 1
    bars = load_bars(write_midi(tmp_path / "a.mid", notes))
    assert bars[0].hits == [(0, 0, V["kick"], 100)]
    assert bars[1].hits == [(0, -3, V["snare"], 80)]


def test_same_step_same_voice_keeps_the_loudest_and_orders_by_step_then_voice(tmp_path):
    notes = [
        (4 * STEP + 5, 38, 50), (4 * STEP - 20, 40, 90),    # two snares on step 4: keep vel 90 with its own offset
        (4 * STEP, 42, 60), (4 * STEP, 36, 70),             # hat and kick on the same step
        (0, 51, 40),
    ]
    bars = load_bars(write_midi(tmp_path / "a.mid", notes))
    assert bars[0].hits == [
        (0, 0, V["ride"], 40),
        (4, 0, V["kick"], 70), (4, -1, V["snare"], 90), (4, 0, V["hh_closed"], 60),
    ]


def test_ticks_per_beat_of_the_file_is_used(tmp_path):
    notes = [(0, 36, 100), (96 + 24, 38, 100)]     # tpb 96: 24 ticks per 16th -> step 5
    bars = load_bars(write_midi(tmp_path / "a.mid", notes, tpb=96, bpm=140))
    assert bars[0].hits == [(0, 0, V["kick"], 100), (5, 0, V["snare"], 100)]
    assert bars[0].bpm == pytest.approx(140.0, abs=1e-3)


def test_empty_bars_in_the_middle_are_kept_and_trailing_silence_is_not(tmp_path):
    notes = [(0, 36, 100), (2 * BAR, 38, 100)]
    bars = load_bars(write_midi(tmp_path / "a.mid", notes))
    assert [len(b.hits) for b in bars] == [1, 0, 1]


def test_note_on_with_velocity_zero_is_not_a_hit(tmp_path):
    mid = mido.MidiFile(ticks_per_beat=TPB)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.Message("note_on", channel=9, note=36, velocity=100, time=0))
    tr.append(mido.Message("note_on", channel=9, note=36, velocity=0, time=STEP))
    p = tmp_path / "z.mid"
    mid.save(str(p))
    bars = load_bars(p)
    assert bars[0].hits == [(0, 0, V["kick"], 100)]
    assert bars[0].bpm == pytest.approx(120.0)      # MIDI default when the file has no tempo event


def test_other_time_signatures_give_no_bars(tmp_path):
    notes = [(0, 36, 100)]
    assert load_bars(write_midi(tmp_path / "w.mid", notes, timesig=(3, 4))) == []
    assert len(load_bars(write_midi(tmp_path / "w2.mid", notes, timesig=(3, 4)), beat_type_ok=("3-4", "4-4"))) == 1


def test_file_without_notes_gives_no_bars(tmp_path):
    assert load_bars(write_midi(tmp_path / "e.mid", [])) == []
