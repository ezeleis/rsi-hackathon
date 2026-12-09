import math

import pytest

from p3_drums.metrics import (clash_rate, input_retention, malformed_rate, mean_hits, obedience, off_variance,
                              on_grid_rate)
from p3_drums.vocab import Header, Hit

KICK, SNARE, HH, OHH, RIDE = 0, 1, 2, 3, 8


def H(step, voice, off=0, vel=4):
    return Hit(step, off, voice, vel)


def hdr(pass_on):
    return Header("THIN", "ADD", "NONE", pass_on, 3)


# --- on-grid rate ---------------------------------------------------------------------------------------

def test_on_grid_rate_is_the_share_of_hits_with_offset_zero_over_all_outputs():
    outs = [[H(16, HH, 0), H(18, HH, 1)], [], [H(20, HH, -3), H(22, HH, 0), H(24, HH, 0)]]
    assert on_grid_rate(outs) == pytest.approx(3 / 5)


def test_on_grid_rate_without_any_hit_is_none():
    assert on_grid_rate([]) is None
    assert on_grid_rate([[], []]) is None


# --- OFF variance ---------------------------------------------------------------------------------------

def test_off_variance_is_the_population_variance_of_the_signed_offset():
    outs = [[H(16, HH, -3), H(18, HH, 3)], [H(20, HH, 0), H(22, HH, 0)]]
    assert off_variance(outs) == pytest.approx(4.5)
    assert off_variance([[H(16, HH, 2)]]) == 0.0


def test_off_variance_without_any_hit_is_none():
    assert off_variance([[], []]) is None
    assert off_variance([]) is None


# --- clash rate -----------------------------------------------------------------------------------------

def test_an_output_hit_on_the_step_and_voice_of_an_input_hit_clashes():
    inps = [[H(16, KICK), H(20, SNARE)]]
    outs = [[H(16, KICK, off=2, vel=1), H(18, HH), H(20, HH)]]
    assert clash_rate(inps, outs) == pytest.approx(1 / 3)


def test_more_than_two_hand_voices_on_a_step_make_every_output_hit_of_that_step_clash():
    # step 20: snare (input) + hat + ride (output) = 3 hand voices -> both output hits clash
    # step 24: kick (input) + hat + ride (output) = 2 hand voices -> no clash, the kick is played by the foot
    inps = [[H(20, SNARE), H(24, KICK)]]
    outs = [[H(20, HH), H(20, RIDE), H(24, HH), H(24, RIDE)]]
    assert clash_rate(inps, outs) == pytest.approx(2 / 4)


def test_an_output_kick_on_a_crowded_step_clashes_too():
    # the rule is about the step: three hand voices at step 20, and the output kick stands on it
    assert clash_rate([[H(20, SNARE)]], [[H(20, KICK), H(20, HH), H(20, RIDE)]]) == pytest.approx(1.0)


def test_three_output_voices_alone_clash_and_two_do_not():
    assert clash_rate([[]], [[H(20, SNARE), H(20, HH), H(20, RIDE)]]) == pytest.approx(1.0)
    assert clash_rate([[]], [[H(20, SNARE), H(20, HH)]]) == 0.0


def test_clash_rate_pools_hits_over_pairs_and_does_not_mix_pairs():
    inps = [[H(16, SNARE)], [H(18, HH)]]
    outs = [[H(18, HH)], [H(16, SNARE), H(18, HH)]]      # only the last hit repeats an input hit of its own pair
    assert clash_rate(inps, outs) == pytest.approx(1 / 3)


def test_clash_rate_without_output_hits_is_none():
    assert clash_rate([[H(16, KICK)], []], [[], []]) is None
    assert clash_rate([], []) is None


def test_clash_rate_refuses_lists_of_different_length():
    with pytest.raises(ValueError):
        clash_rate([[]], [[], []])


# --- input retention ------------------------------------------------------------------------------------

def test_input_retention_is_the_share_of_bar_two_input_hits_found_in_the_output():
    inps = [[H(16, KICK), H(20, SNARE, off=1, vel=7)], [H(24, KICK)]]
    outs = [[H(16, KICK), H(18, HH), H(20, SNARE, off=-2, vel=1)], [H(24, SNARE)]]
    assert input_retention(inps, outs) == pytest.approx(2 / 3)


def test_input_retention_ignores_bar_one_hits():
    assert input_retention([[H(3, KICK), H(16, KICK)]], [[H(16, KICK)]]) == 1.0


def test_input_retention_without_bar_two_input_hits_is_none():
    assert input_retention([[], [H(3, KICK)]], [[H(16, HH)], []]) is None
    assert input_retention([], []) is None


# --- obedience ------------------------------------------------------------------------------------------

def test_obedience_is_the_share_of_pass_on_headers_with_an_empty_output():
    headers = [hdr(True), hdr(True), hdr(False), hdr(True), hdr(False)]
    outs = [[], [H(16, HH)], [], [], [H(18, HH)]]
    assert obedience(headers, outs) == pytest.approx(2 / 3)


def test_obedience_without_a_pass_on_header_is_none():
    assert obedience([hdr(False)], [[]]) is None
    assert obedience([], []) is None


# --- small helpers for the per-generation record ---------------------------------------------------------

def test_malformed_rate_and_mean_hits():
    assert malformed_rate([True, False, False, False]) == 0.25
    assert malformed_rate([]) is None
    assert mean_hits([[H(16, HH)], [], [H(16, HH), H(18, HH)]]) == pytest.approx(1.0)
    assert mean_hits([]) is None


def test_no_metric_returns_nan_on_empty_outputs():
    values = [on_grid_rate([[]]), off_variance([[]]), clash_rate([[]], [[]]), input_retention([[]], [[]]),
              obedience([hdr(False)], [[]]), mean_hits([[]])]
    assert all(v is None or not math.isnan(v) for v in values)
    assert mean_hits([[]]) == 0.0
