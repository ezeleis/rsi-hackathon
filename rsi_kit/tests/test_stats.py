import math

import numpy as np
import pytest

from rsi_kit import stats


def test_bootstrap_ci_of_constant_list_has_equal_bounds():
    point, lo, hi = stats.bootstrap_ci([3.0] * 20)
    assert point == lo == hi == 3.0


def test_bootstrap_ci_of_single_value_returns_it_three_times():
    assert stats.bootstrap_ci([0.7]) == (0.7, 0.7, 0.7)


def test_bootstrap_ci_of_half_zeros_half_ones_brackets_one_half():
    point, lo, hi = stats.bootstrap_ci([0] * 50 + [1] * 50)
    assert point == 0.5
    assert 0.39 < lo < 0.5 < hi < 0.61


def test_bootstrap_ci_same_seed_gives_same_interval_and_other_seed_differs():
    values = [0.1, 0.4, 0.35, 0.8, 0.95, 0.2, 0.6, 0.55, 0.3, 0.7]
    first = stats.bootstrap_ci(values, seed=7)
    assert stats.bootstrap_ci(values, seed=7) == first
    assert stats.bootstrap_ci(values, seed=8) != first


def test_bootstrap_ci_returns_plain_floats_and_narrows_with_larger_alpha():
    values = list(range(30))
    wide = stats.bootstrap_ci(values, alpha=0.05)
    narrow = stats.bootstrap_ci(values, alpha=0.5)
    assert all(type(v) is float for v in wide)
    assert wide[1] < narrow[1] < narrow[0] == 14.5 < narrow[2] < wide[2]


def test_bootstrap_ci_uses_given_statistic():
    point, lo, hi = stats.bootstrap_ci([1, 2, 3, 4, 100], stat=np.median)
    assert point == 3.0
    assert 1.0 <= lo <= 3.0 <= hi <= 100.0


def test_bootstrap_ci_rejects_empty_input():
    with pytest.raises(ValueError):
        stats.bootstrap_ci([])


def test_bootstrap_diff_ci_point_is_difference_of_means_and_interval_excludes_zero():
    a = [1.0, 1.1, 0.9, 1.2, 0.8, 1.05, 0.95, 1.0]
    b = [0.0, 0.1, -0.1, 0.2, -0.2, 0.05, -0.05]
    point, lo, hi = stats.bootstrap_diff_ci(a, b)
    assert point == pytest.approx(np.mean(a) - np.mean(b))
    assert 0.7 < lo < point < hi < 1.3
    assert stats.bootstrap_diff_ci(a, b) == (point, lo, hi)


def test_bootstrap_diff_ci_paired_removes_shared_between_item_variance():
    b = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]
    a = [x + d for x, d in zip(b, [1.0, 1.2, 0.8, 1.1, 0.9, 1.0, 1.3, 0.7])]
    point, lo, hi = stats.bootstrap_diff_ci(a, b, paired=True)
    assert point == pytest.approx(1.0)
    assert 0.7 < lo < 1.0 < hi < 1.3
    _, ulo, uhi = stats.bootstrap_diff_ci(a, b)
    assert ulo < 0 < uhi


def test_bootstrap_diff_ci_paired_rejects_length_mismatch():
    with pytest.raises(ValueError):
        stats.bootstrap_diff_ci([1, 2, 3], [1, 2], paired=True)


def test_kl_divergence_of_identical_distributions_is_zero():
    assert stats.kl_divergence([0.5, 0.5], [0.5, 0.5]) == 0


def test_kl_divergence_of_point_mass_against_uniform_is_ln_two():
    assert stats.kl_divergence([1, 0], [0.5, 0.5]) == pytest.approx(math.log(2), abs=1e-12)


def test_kl_divergence_normalises_inputs():
    assert stats.kl_divergence([2, 2], [7, 7]) == 0
    assert stats.kl_divergence([3, 1], [1, 1]) == pytest.approx(
        0.75 * math.log(0.75 / 0.5) + 0.25 * math.log(0.25 / 0.5), abs=1e-12
    )


def test_kl_divergence_is_finite_and_large_when_q_has_a_zero_where_p_has_mass():
    value = stats.kl_divergence([0.5, 0.5], [1, 0])
    assert math.isfinite(value)
    assert value > 5
    assert stats.kl_divergence([0.5, 0.5], [1, 0], eps=1e-3) < value


def test_kl_divergence_raises_on_length_mismatch():
    with pytest.raises(ValueError):
        stats.kl_divergence([0.5, 0.5], [0.2, 0.3, 0.5])


def test_kl_divergence_raises_on_negative_or_all_zero_input():
    with pytest.raises(ValueError):
        stats.kl_divergence([0, 0], [0.5, 0.5])
    with pytest.raises(ValueError):
        stats.kl_divergence([1.5, -0.5], [0.5, 0.5])


def test_mean_kl_is_mean_of_per_probe_kl():
    ps = [[0.5, 0.5], [1, 0]]
    qs = [[0.5, 0.5], [0.5, 0.5]]
    assert stats.mean_kl(ps, qs) == pytest.approx(math.log(2) / 2, abs=1e-12)


def test_mean_kl_raises_on_probe_count_mismatch_or_no_probes():
    with pytest.raises(ValueError):
        stats.mean_kl([[0.5, 0.5]], [])
    with pytest.raises(ValueError):
        stats.mean_kl([], [])


def test_option_probs_merges_surface_forms_and_renormalises_over_options():
    top = [
        {"token": " Yes", "logprob": -0.5},
        {"token": "yes", "logprob": -2.0},
        {"token": "No", "logprob": -1.5},
        {"token": " maybe", "logprob": -1.0},
    ]
    probs = stats.option_probs(top, {"yes": ["yes", "y"], "no": ["no"]})
    yes = math.exp(-0.5) + math.exp(-2.0)
    no = math.exp(-1.5)
    assert set(probs) == {"yes", "no"}
    assert probs["yes"] == pytest.approx(yes / (yes + no), abs=1e-12)
    assert probs["no"] == pytest.approx(no / (yes + no), abs=1e-12)
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-12)


def test_option_probs_gives_zero_to_an_absent_option_and_strips_listed_forms():
    top = [{"token": "A", "logprob": -0.1}]
    assert stats.option_probs(top, {"a": [" A "], "b": ["B"]}) == {"a": 1.0, "b": 0.0}


def test_option_probs_raises_when_all_options_absent():
    with pytest.raises(ValueError):
        stats.option_probs([{"token": "maybe", "logprob": -0.1}], {"yes": ["yes"], "no": ["no"]})


def test_half_life_interpolates_first_crossing_of_half_the_initial_value():
    assert stats.half_life([0, 1, 2], [1.0, 0.75, 0.25]) == 1.5


def test_half_life_is_none_when_value_never_halves():
    assert stats.half_life([0, 1, 2], [1.0, 0.9, 0.6]) is None


def test_half_life_returns_exact_round_when_value_lands_on_half_and_uses_first_crossing():
    assert stats.half_life([0, 2, 4, 6], [8.0, 4.0, 8.0, 1.0]) == 2.0


def test_half_life_raises_on_length_mismatch():
    with pytest.raises(ValueError):
        stats.half_life([0, 1], [1.0])


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


def test_logistic_crossing_recovers_midpoint_of_generating_sigmoid():
    xs = [0.0, 1.0, 2.0, 3.0, 5.0, 6.0, 8.0]
    ps = [_sigmoid(2 - 0.5 * x) for x in xs]
    assert abs(stats.logistic_crossing(xs, ps) - 4.0) < 1e-6


def test_logistic_crossing_is_none_for_flat_probabilities():
    assert stats.logistic_crossing([0.0, 1.0, 2.0], [0.3, 0.3, 0.3]) is None


def test_logistic_crossing_is_none_for_degenerate_fits():
    assert stats.logistic_crossing([1.0, 1.0, 1.0], [0.2, 0.5, 0.8]) is None
    assert stats.logistic_crossing([1.0], [0.5]) is None
    assert stats.logistic_crossing([], []) is None


def test_logistic_crossing_clips_zero_and_one_probabilities():
    crossing = stats.logistic_crossing([0.0, 1.0, 2.0, 3.0], [1.0, 1.0, 0.0, 0.0])
    assert crossing == pytest.approx(1.5)
