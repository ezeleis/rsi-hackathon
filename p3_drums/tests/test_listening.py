import random
from dataclasses import replace

import numpy as np
import pytest

from p3_drums.dataset import Pair
from p3_drums.listening import FEATURES, PERTURBATIONS, ablate, listening_index, payment, perturb
from p3_drums.model import ModelConfig, output_nll, output_token_counts, sequence_logprob, train_model
from p3_drums.sample import sample_outputs
from p3_drums.vocab import Header, Hit, encode
from p3_synth import copy_pairs, independent_pairs

HDR = Header("THIN", "FULL", "HUMAN", True, 3)
INP = [Hit(0, 0, 0, 6), Hit(8, 1, 1, 7), Hit(16, 0, 0, 5), Hit(20, -1, 1, 2), Hit(24, 0, 0, 5), Hit(28, 2, 1, 2)]


def test_the_four_perturbations_of_the_protocol():
    assert PERTURBATIONS == ("drop", "accent", "tempo", "shuffle")
    with pytest.raises(ValueError):
        perturb(HDR, INP, "reverse", random.Random(0), [])


# --- drop -----------------------------------------------------------------------------------------------

def test_drop_removes_exactly_one_bar_two_hit_and_nothing_else():
    seen = set()
    for seed in range(30):
        header, inp = perturb(HDR, INP, "drop", random.Random(seed), [])
        assert header == HDR
        assert len(inp) == len(INP) - 1
        gone = [h for h in INP if h not in inp]
        assert len(gone) == 1 and gone[0].step >= 16
        assert inp == [h for h in INP if h != gone[0]]        # order kept
        seen.add(gone[0].step)
    assert seen == {16, 20, 24, 28}                           # every bar-2 hit can be the one
    assert len(INP) == 6                                      # the caller's list is not changed


def test_drop_is_not_applicable_without_a_bar_two_hit():
    assert perturb(HDR, INP[:2], "drop", random.Random(0), []) is None
    assert perturb(HDR, [], "drop", random.Random(0), []) is None


# --- accent ---------------------------------------------------------------------------------------------

def test_accent_swaps_the_velocity_of_the_loudest_and_the_softest_bar_two_hit():
    inp = [Hit(0, 0, 0, 7), Hit(16, 0, 0, 5), Hit(20, -1, 1, 2), Hit(24, 0, 0, 6), Hit(28, 2, 1, 1)]
    header, got = perturb(HDR, inp, "accent", random.Random(0), [])
    assert header == HDR
    assert got == [Hit(0, 0, 0, 7), Hit(16, 0, 0, 5), Hit(20, -1, 1, 2), Hit(24, 0, 0, 1), Hit(28, 2, 1, 6)]


def test_accent_takes_the_first_hit_on_a_tie():
    header, got = perturb(HDR, INP, "accent", random.Random(0), [])
    assert got == INP[:2] + [Hit(16, 0, 0, 2), Hit(20, -1, 1, 5), Hit(24, 0, 0, 5), Hit(28, 2, 1, 2)]


def test_accent_is_not_applicable_with_fewer_than_two_bar_two_hits_or_equal_velocities():
    assert perturb(HDR, [Hit(0, 0, 0, 7), Hit(8, 0, 0, 1), Hit(16, 0, 0, 5)], "accent", random.Random(0), []) is None
    assert perturb(HDR, [Hit(0, 0, 0, 7), Hit(16, 0, 0, 5), Hit(20, 0, 1, 5)], "accent", random.Random(0), []) is None
    assert perturb(HDR, [], "accent", random.Random(0), []) is None


# --- tempo ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("before, after", [(0, 2), (3, 5), (5, 7), (6, 4), (7, 5)])
def test_tempo_moves_the_bucket_up_by_two_or_down_when_up_leaves_the_range(before, after):
    hdr = Header("CONT", "ADD", "NONE", False, before)
    header, inp = perturb(hdr, INP, "tempo", random.Random(0), [])
    assert header == Header("CONT", "ADD", "NONE", False, after)
    assert inp == INP


def test_tempo_applies_to_an_empty_input():
    assert perturb(HDR, [], "tempo", random.Random(0), []) == (Header("THIN", "FULL", "HUMAN", True, 5), [])


# --- shuffle --------------------------------------------------------------------------------------------

def _others():
    return [Pair(Header("CONT", "ADD", "NONE", False, 6), [Hit(4, 0, 1, 3)], [Hit(17, 0, 2, 2)], "a"),
            Pair(Header("SPLIT", "ADD", "MODEL", False, 1), [Hit(5, 0, 0, 3), Hit(21, 0, 1, 3)], [], "b")]


def test_shuffle_takes_input_and_tempo_of_another_pair_and_keeps_the_rest_of_the_header():
    others = _others()
    seen = set()
    for seed in range(20):
        header, inp = perturb(HDR, INP, "shuffle", random.Random(seed), others)
        donor = next(o for o in others if o.inp == inp)
        assert header == Header("THIN", "FULL", "HUMAN", True, donor.header.tempo)
        seen.add(donor.file_id)
    assert seen == {"a", "b"}


def test_shuffle_never_returns_the_same_input_and_tempo():
    same = Pair(Header("CONT", "ADD", "NONE", False, HDR.tempo), list(INP), [], "same")
    others = [same] * 30 + _others()[:1]
    for seed in range(20):
        header, inp = perturb(HDR, INP, "shuffle", random.Random(seed), others)
        assert (inp, header.tempo) == ([Hit(4, 0, 1, 3)], 6)


def test_shuffle_is_not_applicable_when_no_other_pair_differs():
    same = Pair(Header("CONT", "ADD", "NONE", False, HDR.tempo), list(INP), [], "same")
    assert perturb(HDR, INP, "shuffle", random.Random(0), [same, same]) is None
    assert perturb(HDR, INP, "shuffle", random.Random(0), []) is None


def test_shuffle_returns_a_copy_of_the_donor_input():
    others = _others()[:1]
    _, inp = perturb(HDR, INP, "shuffle", random.Random(0), others)
    inp.append(Hit(31, 0, 0, 0))
    assert len(others[0].inp) == 1


# --- listening index ------------------------------------------------------------------------------------

CFG = ModelConfig(d_model=32, n_layers=2, n_heads=2, dropout=0.0)
TRAIN = dict(steps=300, batch_size=32, lr=3e-3, seed=0)
KEYS = {"kl_per_hit", "n", "n_skipped", "mean_out_hits", "kl_per_pair_mean"}


@pytest.fixture(scope="module")
def copy_model():
    """Trained on pairs whose target repeats the input (and is empty under PASS ON)."""
    return train_model(copy_pairs(400, seed=0, pass_rate=0.2), CFG, **TRAIN)


@pytest.fixture(scope="module")
def deaf_model():
    """Trained on pairs whose target was drawn without looking at the input."""
    return train_model(independent_pairs(400, seed=0), CFG, **TRAIN)


def test_a_model_that_copies_its_input_has_a_clearly_positive_listening_index(copy_model):
    pairs = copy_pairs(120, seed=7)
    for kind in ("drop", "shuffle"):
        res = listening_index(copy_model, pairs, kind, seed=0)
        assert set(res) == KEYS
        assert res["kl_per_hit"] > 0.5, kind
        assert res["n"] == 120 and res["n_skipped"] == 0
        assert res["mean_out_hits"] > 1.5


def test_a_model_that_ignores_its_input_has_a_listening_index_near_zero(deaf_model):
    pairs = independent_pairs(120, seed=7)
    for kind in ("drop", "shuffle", "accent"):
        res = listening_index(deaf_model, pairs, kind, seed=0)
        assert abs(res["kl_per_hit"]) < 0.05, kind


def test_the_copy_model_does_not_listen_to_the_tempo(copy_model):
    pairs = copy_pairs(120, seed=7)
    assert abs(listening_index(copy_model, pairs, "tempo", seed=0)["kl_per_hit"]) < 0.05


def test_pairs_where_the_perturbation_does_not_apply_are_skipped_and_counted(copy_model):
    pairs = copy_pairs(10, seed=7)
    no_bar2 = [Pair(HDR, [Hit(3, 0, 0, 4)], [], "x"), Pair(HDR, [], [], "y")]
    res = listening_index(copy_model, pairs + no_bar2, "drop", seed=0)
    assert (res["n"], res["n_skipped"]) == (10, 2)
    equal_velocity = [p for p in pairs if len({h.vel for h in p.inp if h.step >= 16}) == 1]
    res = listening_index(copy_model, pairs, "accent", seed=0)
    assert 0 < len(equal_velocity) < 10
    assert (res["n"], res["n_skipped"]) == (10 - len(equal_velocity), len(equal_velocity))


def test_listening_index_when_no_pair_applies_is_none_not_nan(copy_model):
    no_bar2 = [Pair(HDR, [Hit(3, 0, 0, 4)], [], "x")]
    for pairs in (no_bar2, []):
        res = listening_index(copy_model, pairs, "drop", seed=0)
        assert res == {"kl_per_hit": None, "n": 0, "n_skipped": len(pairs), "mean_out_hits": None,
                       "kl_per_pair_mean": None}


def test_listening_index_is_deterministic_per_seed(copy_model):
    pairs = copy_pairs(40, seed=7)
    a = listening_index(copy_model, pairs, "drop", seed=3)
    assert a == listening_index(copy_model, pairs, "drop", seed=3)
    assert a != listening_index(copy_model, pairs, "drop", seed=4)


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_listening_index_equals_a_hand_computation(copy_model, temperature):
    """Sample y from p(.|x), score the same tokens under x and under the perturbed x, both at the sampling temperature."""
    pairs = copy_pairs(30, seed=7) + [Pair(HDR, [Hit(3, 0, 0, 4)], [], "x")]
    rng = random.Random("p3-listen-drop-5")
    prompts, perturbed = [], []
    for p in pairs:
        changed = perturb(p.header, p.inp, "drop", rng, pairs)
        if changed is not None:
            prompts.append((p.header, p.inp))
            perturbed.append(changed)
    samples = sample_outputs(copy_model, prompts, temperature=temperature, seed=5)

    def score(side):
        seqs = [encode(h, inp, None) + s.tokens for (h, inp), s in zip(side, samples)]
        return sequence_logprob(copy_model, seqs, [len(encode(h, inp, None)) for h, inp in side],
                                temperature=temperature)

    per_pair = float(np.mean(score(prompts) - score(perturbed)))
    hits = float(np.mean([len(s.hits) for s in samples]))
    res = listening_index(copy_model, pairs, "drop", seed=5, temperature=temperature)
    assert res["kl_per_pair_mean"] == pytest.approx(per_pair, abs=1e-6)
    assert res["mean_out_hits"] == pytest.approx(hits)
    assert res["kl_per_hit"] == pytest.approx(per_pair / max(1.0, hits), abs=1e-6)
    assert res["n"] == 30


def test_the_divisor_is_at_least_one_hit():
    pass_on = [Pair(replace(p.header, pass_on=True), p.inp, [], p.file_id) for p in copy_pairs(20, seed=7)]
    model = train_model(pass_on, ModelConfig(d_model=16, n_layers=1, n_heads=2, dropout=0.0),
                        steps=40, batch_size=16, lr=1e-2, seed=0)             # always answers with EOS
    res = listening_index(model, pass_on, "drop", seed=0)
    assert res["mean_out_hits"] < 0.5
    assert res["kl_per_hit"] == pytest.approx(res["kl_per_pair_mean"])


# --- payment --------------------------------------------------------------------------------------------

def _per_token(model, pairs):
    return output_nll(model, pairs).sum() / output_token_counts(pairs).sum()


def test_features_of_the_protocol():
    assert FEATURES == ("shuffle", "velocity", "tempo", "pass")
    with pytest.raises(ValueError):
        ablate(copy_pairs(3), "volume", seed=0)


def test_ablate_shuffle_permutes_input_and_tempo_together_and_leaves_the_rest():
    pairs = copy_pairs(40, seed=7, pass_rate=0.3)
    got = ablate(pairs, "shuffle", seed=1)
    key = lambda inp, header: (tuple((h.step, h.off, h.voice, h.vel) for h in inp), header.tempo)
    assert sorted(key(p.inp, p.header) for p in got) == sorted(key(p.inp, p.header) for p in pairs)
    assert sum(key(a.inp, a.header) != key(b.inp, b.header) for a, b in zip(got, pairs)) > 30
    for a, b in zip(got, pairs):
        assert (a.out, a.file_id, replace(a.header, tempo=0)) == (b.out, b.file_id, replace(b.header, tempo=0))
    assert got == ablate(pairs, "shuffle", seed=1)
    assert got != ablate(pairs, "shuffle", seed=2)


def test_ablate_velocity_sets_every_input_velocity_to_bucket_four():
    pairs = copy_pairs(10, seed=7)
    for a, b in zip(ablate(pairs, "velocity", seed=0), pairs):
        assert a.inp == [replace(h, vel=4) for h in b.inp]
        assert (a.header, a.out) == (b.header, b.out)


def test_ablate_tempo_permutes_the_tempo_only():
    pairs = copy_pairs(40, seed=7)
    got = ablate(pairs, "tempo", seed=1)
    assert sorted(p.header.tempo for p in got) == sorted(p.header.tempo for p in pairs)
    assert [p.header.tempo for p in got] != [p.header.tempo for p in pairs]
    for a, b in zip(got, pairs):
        assert (a.inp, a.out, replace(a.header, tempo=0)) == (b.inp, b.out, replace(b.header, tempo=0))


def test_ablate_pass_switches_pass_off_and_keeps_the_target():
    pairs = copy_pairs(40, seed=7, pass_rate=0.5)
    got = ablate(pairs, "pass", seed=0)
    assert not any(p.header.pass_on for p in got)
    assert [(p.inp, p.out, p.header.tempo) for p in got] == [(p.inp, p.out, p.header.tempo) for p in pairs]
    assert any(p.header.pass_on for p in pairs)             # the given pairs are not changed


@pytest.mark.parametrize("feature", ["shuffle", "velocity", "tempo", "pass"])
def test_payment_is_the_per_token_loss_with_the_feature_ablated_minus_the_loss_as_is(copy_model, feature):
    pairs = copy_pairs(60, seed=7, pass_rate=0.2)
    want = _per_token(copy_model, ablate(pairs, feature, seed=4)) - _per_token(copy_model, pairs)
    assert payment(copy_model, pairs, feature, seed=4) == pytest.approx(want, abs=1e-9)


def test_payment_for_the_input_is_positive_when_targets_depend_on_it(copy_model):
    assert payment(copy_model, copy_pairs(120, seed=7), "shuffle", seed=0) > 0.5


def test_payment_for_the_input_is_near_zero_when_targets_do_not_depend_on_it(deaf_model):
    for feature in ("shuffle", "velocity", "tempo"):
        assert abs(payment(deaf_model, independent_pairs(120, seed=7), feature, seed=0)) < 0.05, feature


def test_payment_for_pass_is_positive_where_the_off_switch_was_used(copy_model):
    pairs = copy_pairs(120, seed=7, pass_rate=0.2)
    used = [p for p in pairs if p.header.pass_on]
    assert payment(copy_model, used, "pass", seed=0) > 0.5      # each of these pairs has one output token, EOS
    assert payment(copy_model, pairs, "pass", seed=0) > 0.05    # diluted by the tokens of the other pairs
    assert payment(copy_model, [p for p in pairs if not p.header.pass_on], "pass", seed=0) == 0.0


def test_payment_needs_pairs(copy_model):
    with pytest.raises(ValueError):
        payment(copy_model, [], "shuffle", seed=0)
