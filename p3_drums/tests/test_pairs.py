import pytest

from p3_drums.midi import Bar
from p3_drums.pairs import make_pair, skeleton
from p3_drums.vocab import Hit

K, S, HC, HO, TL, TM, TH, CR, RD = range(9)

BAR1 = Bar(hits=[(0, 0, K, 100), (2, 1, HC, 60), (4, 0, S, 90), (8, 0, K, 50)], bpm=100.0)
BAR2 = Bar(hits=[(0, -1, K, 110), (0, 0, HC, 97), (2, 0, HC, 40), (4, 2, S, 64), (6, 0, S, 30),
                 (8, 0, HO, 80), (12, 0, TL, 100), (14, 0, K, 63)], bpm=100.0)

BAR2_ALL = [Hit(16, -1, K, 6), Hit(16, 0, HC, 6), Hit(18, 0, HC, 2), Hit(20, 2, S, 4), Hit(22, 0, S, 1),
            Hit(24, 0, HO, 5), Hit(28, 0, TL, 6), Hit(30, 0, K, 3)]
NO_TRUNC = {"truncated_in": False, "truncated_out": False}


def test_skeleton_rule_on_a_literal_bar():
    bar = [
        (0, 0, K, 100),      # kick >= 64: kept
        (0, 0, HC, 96),      # quarter-note step and >= 96: kept
        (2, 1, HC, 127),     # loud but off the quarter: removed
        (4, 0, S, 63),       # snare below 64 (and below 96): removed
        (4, 0, HC, 95),      # on the quarter but below 96: removed
        (6, 0, K, 64),       # kick exactly 64: kept
        (8, -1, RD, 96),     # quarter step, exactly 96: kept
        (10, 0, S, 127),     # snare: kept
        (12, 0, K, 10),      # soft kick on a quarter: removed
        (13, 0, CR, 120),    # loud crash off the quarter: removed
    ]
    assert skeleton(bar) == [(0, 0, K, 100), (0, 0, HC, 96), (6, 0, K, 64), (8, -1, RD, 96), (10, 0, S, 127)]
    assert skeleton([]) == []


THIN_IN = [Hit(0, 0, K, 6), Hit(4, 0, S, 5),
           Hit(16, -1, K, 6), Hit(16, 0, HC, 6), Hit(20, 2, S, 4), Hit(28, 0, TL, 6)]
THIN_ADD = [Hit(18, 0, HC, 2), Hit(22, 0, S, 1), Hit(24, 0, HO, 5), Hit(30, 0, K, 3)]
SPLIT_IN = [Hit(0, 0, K, 6), Hit(4, 0, S, 5), Hit(8, 0, K, 3),
            Hit(16, -1, K, 6), Hit(20, 2, S, 4), Hit(22, 0, S, 1), Hit(30, 0, K, 3)]
SPLIT_ADD = [Hit(16, 0, HC, 6), Hit(18, 0, HC, 2), Hit(24, 0, HO, 5), Hit(28, 0, TL, 6)]
CONT_IN = [Hit(0, 0, K, 6), Hit(2, 1, HC, 3), Hit(4, 0, S, 5), Hit(8, 0, K, 3)]


@pytest.mark.parametrize("task,mode,pass_on,exp_in,exp_out", [
    ("THIN", "ADD", False, THIN_IN, THIN_ADD),
    ("THIN", "FULL", False, THIN_IN, BAR2_ALL),
    ("THIN", "ADD", True, THIN_IN, []),
    ("THIN", "FULL", True, THIN_IN, THIN_IN[2:]),
    ("SPLIT", "ADD", False, SPLIT_IN, SPLIT_ADD),
    ("SPLIT", "FULL", False, SPLIT_IN, BAR2_ALL),
    ("SPLIT", "ADD", True, SPLIT_IN, []),
    ("SPLIT", "FULL", True, SPLIT_IN, SPLIT_IN[3:]),
    ("CONT", "ADD", False, CONT_IN, BAR2_ALL),
    ("CONT", "FULL", False, CONT_IN, BAR2_ALL),      # the player has no bar-2 hits in CONT: FULL equals ADD
    ("CONT", "ADD", True, CONT_IN, []),
    ("CONT", "FULL", True, CONT_IN, []),
])
def test_each_task_and_mode_on_a_literal_pair(task, mode, pass_on, exp_in, exp_out):
    inp, out, flags = make_pair(BAR1, BAR2, task, mode, pass_on)
    assert inp == exp_in
    assert out == exp_out
    assert flags == NO_TRUNC


def test_add_output_and_bar2_input_partition_bar2():
    for task in ("THIN", "SPLIT"):
        inp, out, _ = make_pair(BAR1, BAR2, task, "ADD", False)
        bar2_in = [h for h in inp if h.step >= 16]
        assert sorted(bar2_in + out, key=lambda h: (h.step, h.voice)) == BAR2_ALL
        assert not set(bar2_in) & set(out)


def test_empty_bars_give_empty_sides():
    empty = Bar(hits=[], bpm=100.0)
    for task in ("THIN", "SPLIT", "CONT"):
        for mode in ("ADD", "FULL"):
            assert make_pair(empty, empty, task, mode, False) == ([], [], NO_TRUNC)
    inp, out, _ = make_pair(BAR1, empty, "THIN", "ADD", False)
    assert inp == THIN_IN[:2] and out == []


def dense_bar(n_voices):
    return Bar(hits=[(s, 0, v, 100) for s in range(16) for v in range(n_voices)], bpm=100.0)


def test_input_truncation_keeps_the_last_32_hits():
    inp, out, flags = make_pair(dense_bar(3), Bar(hits=[], bpm=100.0), "CONT", "ADD", False)   # 48 input hits
    assert len(inp) == 32
    assert inp[0] == Hit(5, 0, 1, 6) and inp[-1] == Hit(15, 0, 2, 6)
    assert flags == {"truncated_in": True, "truncated_out": False}


def test_output_truncation_keeps_the_first_16_hits():
    inp, out, flags = make_pair(Bar(hits=[], bpm=100.0), dense_bar(2), "CONT", "ADD", False)   # 32 output hits
    assert len(out) == 16
    assert out[0] == Hit(16, 0, 0, 6) and out[-1] == Hit(23, 0, 1, 6)
    assert flags == {"truncated_in": False, "truncated_out": True}


def test_exactly_at_the_caps_is_not_truncation():
    _, out, flags = make_pair(dense_bar(2), dense_bar(1), "CONT", "ADD", False)    # 32 in, 16 out
    assert len(out) == 16 and flags == NO_TRUNC


def test_pass_on_add_is_never_output_truncated():
    _, out, flags = make_pair(Bar(hits=[], bpm=100.0), dense_bar(2), "CONT", "ADD", True)
    assert out == [] and flags["truncated_out"] is False


def test_pass_on_full_returns_the_players_bar2_hits_as_seen_in_the_input():
    # SPLIT with 2 voices (kick, snare) in both bars: input 64 hits -> last 32 = all of bar 2; target cut to 16
    inp, out, flags = make_pair(dense_bar(2), dense_bar(2), "SPLIT", "FULL", True)
    assert len(inp) == 32 and all(h.step >= 16 for h in inp)
    assert out == inp[:16]
    assert flags == {"truncated_in": True, "truncated_out": True}


def test_unknown_task_or_mode_raises():
    with pytest.raises(ValueError):
        make_pair(BAR1, BAR2, "NOPE", "ADD", False)
    with pytest.raises(ValueError):
        make_pair(BAR1, BAR2, "THIN", "BOTH", False)
