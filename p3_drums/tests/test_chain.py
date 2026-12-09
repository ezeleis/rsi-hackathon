"""Chain runner: mix building, evaluation records, resumability, the shared generation-0 cache."""
import random

import pytest
import torch

import p3_drums.chain as chain
from p3_drums.chain import ChainConfig, build_mix
from p3_drums.model import DrumLM, ModelConfig
from p3_drums.vocab import TASKS

from p3_synth import tiny_splits

TINY = ModelConfig(d_model=16, n_layers=1, n_heads=2, dropout=0.0)
torch.set_num_threads(1)        # tiny tensors: more threads only add overhead


@pytest.fixture(autouse=True, scope="module")
def short_samples():
    """Test speed only: an untrained model never writes EOS, so cap samples at 2 hits + 1 token instead of 65."""
    import p3_drums.sample
    mp = pytest.MonkeyPatch()
    mp.setattr(p3_drums.sample, "MAX_NEW_TOKENS", 9)
    yield
    mp.undo()


def tiny_cfg(**kw):
    base = dict(arm="plain", share=0.5, seed=0, generations=2, n_pairs=24, model=TINY, steps=12, batch_size=4,
                lr=0.01, eval_n=8, eval_n_other=4, payment_n=16)
    base.update(kw)
    return ChainConfig(**base)


def random_model(seed=0):
    torch.manual_seed(seed)
    return DrumLM(TINY).eval()


def mix(cfg, generation=1, model=None, splits=None, rng_seed=0):
    return build_mix(cfg, generation, model if model is not None else random_model(), splits or tiny_splits(),
                     random.Random(rng_seed))


# ---------------------------------------------------------------- build_mix

@pytest.mark.parametrize("share,n_pairs", [(0.0, 24), (0.25, 24), (0.5, 24), (0.75, 24), (1.0, 24), (0.5, 25), (0.25, 10)])
def test_mix_counts_equal_round_share_times_n(share, n_pairs):
    pairs, info = mix(tiny_cfg(share=share, n_pairs=n_pairs))
    n_model = round(share * n_pairs)
    assert len(pairs) == n_pairs
    assert info["n_model"] == n_model and info["n_human"] == n_pairs - n_model
    human_ids = {p.file_id for p in tiny_splits()["pool_a"]}
    session_ids = {p.file_id for p in tiny_splits()["pool_b"]}
    assert all(p.file_id in human_ids for p in pairs[:info["n_human"]])
    assert all(p.file_id in session_ids for p in pairs[info["n_human"]:])
    assert sum(v["human"] + v["model"] for v in info["per_task"].values()) == n_pairs
    for task in TASKS:      # the TASKs are balanced to within one pair
        assert abs(info["per_task"][task]["model"] - n_model / 3) < 1


def test_generation_zero_is_human_only_whatever_the_share():
    pairs, info = build_mix(tiny_cfg(share=1.0), 0, None, tiny_splits(), random.Random(0))
    assert info["n_model"] == 0 and info["n_human"] == 24 and info["malformed_rate"] is None


def test_share_zero_never_calls_the_sampler(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("sampler called at share 0")
    monkeypatch.setattr(chain, "sample_outputs", boom)
    pairs, info = build_mix(tiny_cfg(share=0.0), 3, None, tiny_splits(), random.Random(0))
    assert len(pairs) == 24 and info["n_model"] == 0 and info["malformed_rate"] is None


def test_prov_filter_at_share_one_is_refused():
    with pytest.raises(ValueError, match="prov-filter.*1"):
        mix(tiny_cfg(arm="prov-filter", share=1.0))
    with pytest.raises(ValueError, match="prov-filter.*1"):
        chain.validate(tiny_cfg(arm="prov-filter", share=1.0))


def test_unknown_arm_and_bad_share_are_refused():
    with pytest.raises(ValueError, match="arm"):
        chain.validate(tiny_cfg(arm="plane"))
    with pytest.raises(ValueError, match="share"):
        chain.validate(tiny_cfg(share=1.5))


def test_pool_too_small_is_an_error_not_a_resample():
    with pytest.raises(ValueError, match="pool_b"):
        mix(tiny_cfg(share=1.0, n_pairs=90))


def test_human_draw_is_nested_across_shares_for_the_same_rng_seed():
    quarter, qi = mix(tiny_cfg(share=0.25))
    half, hi = mix(tiny_cfg(share=0.5))
    q_h = {p.file_id for p in quarter[:qi["n_human"]]}
    h_h = {p.file_id for p in half[:hi["n_human"]]}
    assert h_h < q_h
    assert {p.file_id for p in quarter[qi["n_human"]:]} < {p.file_id for p in half[hi["n_human"]:]}


def test_plain_mix_has_no_provenance_and_session_inputs_keep_their_pass_flag():
    splits = tiny_splits()
    pairs, info = mix(tiny_cfg(share=1.0), splits=splits)
    assert {p.header.src for p in pairs} == {"NONE"}
    by_id = {p.file_id: p for p in splits["pool_b"]}
    for p in pairs:
        assert p.inp == by_id[p.file_id].inp and p.header == by_id[p.file_id].header
    assert info["pass_on_model"] == sum(p.header.pass_on for p in pairs) > 0


def test_prov_tag_marks_both_sides_and_prompts_with_human(monkeypatch):
    seen = []
    real = chain.sample_outputs

    def spy(model, prompts, **kw):
        seen.extend(h.src for h, _ in prompts)
        return real(model, prompts, **kw)
    monkeypatch.setattr(chain, "sample_outputs", spy)
    pairs, info = mix(tiny_cfg(arm="prov-tag", share=0.5))
    assert {p.header.src for p in pairs[:info["n_human"]]} == {"HUMAN"}
    assert {p.header.src for p in pairs[info["n_human"]:]} == {"MODEL"}
    assert set(seen) == {"HUMAN"}


def test_choice_lik_draws_four_candidates_and_plain_draws_one(monkeypatch):
    calls = []
    real = chain.sample_outputs

    def spy(model, prompts, **kw):
        calls.append(kw)
        return real(model, prompts, **kw)
    monkeypatch.setattr(chain, "sample_outputs", spy)
    _, info = mix(tiny_cfg(arm="choice-lik", share=0.5, temperature=0.8))
    assert calls[-1]["n_candidates"] == 4 and calls[-1]["temperature"] == 0.8 and info["n_candidates"] == 4
    _, info = mix(tiny_cfg(arm="plain", share=0.5))
    assert calls[-1]["n_candidates"] == 1 and calls[-1]["temperature"] == 1.0 and info["n_candidates"] == 1


def test_malformed_samples_are_used_as_decoded_and_counted(monkeypatch):
    """An untrained model writes mostly broken outputs: they stay in the mix, cut at the first fault."""
    real = chain.sample_outputs
    kept = []

    def spy(model, prompts, **kw):
        out = real(model, prompts, **kw)
        kept.extend(out)
        return out
    monkeypatch.setattr(chain, "sample_outputs", spy)
    pairs, info = mix(tiny_cfg(share=1.0))
    assert len(kept) == 24 and info["n_sampled"] == 24
    assert info["n_malformed"] == sum(s.malformed for s in kept) > 0
    assert info["malformed_rate"] == info["n_malformed"] / 24
    assert [p.out for p in pairs] == [s.hits for s in kept]
    n_empty_not_pass = sum(not p.out and not p.header.pass_on for p in pairs)
    assert info["model_empty"] == sum(not p.out for p in pairs)
    assert info["model_empty_not_pass"] == n_empty_not_pass
    assert info["model_nonempty_pass"] == sum(bool(p.out) and p.header.pass_on for p in pairs)


def test_empty_output_for_an_input_that_was_not_pass_on_is_kept_as_a_pair(monkeypatch):
    from p3_drums.sample import SampleResult
    monkeypatch.setattr(chain, "sample_outputs",
                        lambda model, prompts, **kw: [SampleResult([], False, 0.0, [3]) for _ in prompts])
    pairs, info = mix(tiny_cfg(share=0.5))
    assert len(pairs) == 24 and all(p.out == [] for p in pairs[12:])
    assert info["model_empty"] == 12
    assert info["model_empty_not_pass"] == sum(not p.header.pass_on for p in pairs[12:]) > 0
    assert info["malformed_rate"] == 0.0


def test_mix_is_a_function_of_config_generation_and_rng_seed():
    a, ia = mix(tiny_cfg(share=0.5))
    b, ib = mix(tiny_cfg(share=0.5))
    c, _ = mix(tiny_cfg(share=0.5), rng_seed=1)
    assert a == b and ia == ib and a != c


# ---------------------------------------------------------------- evaluate

import json
import math

from p3_drums.listening import PERTURBATIONS

SAMPLE_METRICS = ("obedience", "on_grid_rate", "off_variance", "clash_rate", "malformed_rate", "mean_out_hits",
                  "input_retention")


def no_nan(obj):
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(no_nan(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(no_nan(v) for v in obj)
    return True


def test_evaluate_gives_every_metric_with_its_n_and_never_a_nan():
    splits = tiny_splits()
    ev = chain.evaluate(random_model(), tiny_cfg(), splits)
    json.dumps(ev, allow_nan=False)
    assert no_nan(ev)
    for task in TASKS:
        cap = ev["capability"][task]
        assert cap["n"] == 12 and cap["n_tokens"] == sum(4 * len(p.out) + 1 for p in splits["test"]
                                                         if p.header.task == task)
        assert cap["nll_per_token"] > 0
        n_eval = 8 if task == "THIN" else 4
        assert set(ev["listening"][task]) == set(PERTURBATIONS)
        for kind in PERTURBATIONS:
            li = ev["listening"][task][kind]
            assert li["n"] + li["n_skipped"] == n_eval
            assert (li["kl_per_hit"] is None) == (li["n"] == 0)
        s = ev["samples"][task]
        assert set(s) == set(SAMPLE_METRICS)
        assert s["malformed_rate"]["n"] == s["mean_out_hits"]["n"] == n_eval
        assert s["on_grid_rate"]["n"] == s["off_variance"]["n"] == s["clash_rate"]["n"]
        assert s["input_retention"] == {"value": None, "n": 0}          # ADD mode
        ref = ev["human_reference"][task]
        assert ref["on_grid_rate"]["value"] == 1.0 and ref["off_variance"]["value"] == 0.0
    assert ev["capability"]["ALL"]["n"] == 36
    assert ev["eval_split"] == "test"


def test_capability_is_summed_nll_over_summed_tokens_of_all_test_pairs(monkeypatch):
    from p3_drums.model import output_nll, output_token_counts
    calls = []
    monkeypatch.setattr(chain, "output_nll", lambda model, pairs, **kw: (calls.append(len(pairs)),
                                                                         output_nll(model, pairs, **kw))[1])
    splits, model = tiny_splits(), random_model()
    ev = chain.evaluate(model, tiny_cfg(), splits)
    assert calls == [36]                                      # one pass over the held-out pairs, not one per TASK
    thin = [p for p in splits["test"] if p.header.task == "THIN"]
    assert ev["capability"]["THIN"]["nll_per_token"] == pytest.approx(
        float(output_nll(model, thin).sum() / output_token_counts(thin).sum()))
    assert ev["capability"]["ALL"]["nll_per_token"] == pytest.approx(
        float(output_nll(model, splits["test"]).sum() / output_token_counts(splits["test"]).sum()))


def test_evaluation_set_and_seeds_are_fixed_across_chain_seeds_and_sample_at_temperature_one(monkeypatch):
    seen = []
    real = chain.listening_index

    def spy(model, pairs, kind, **kw):
        seen.append(([p.file_id for p in pairs], kind, kw["seed"], kw["temperature"]))
        return real(model, pairs, kind, **kw)
    monkeypatch.setattr(chain, "listening_index", spy)
    chain.evaluate(random_model(), tiny_cfg(seed=0), tiny_splits())
    first, seen[:] = list(seen), []
    chain.evaluate(random_model(), tiny_cfg(seed=7, temperature=0.8, share=1.0), tiny_splits())
    assert first == seen and len(seen) == 12
    assert {s[3] for s in seen} == {1.0}
    thin_ids = next(ids for ids, kind, *_ in seen if ids[0].startswith("test-THIN"))
    assert len(thin_ids) == 8 and all(i.startswith("test-THIN") for i in thin_ids)


def test_perturbation_that_never_applies_gives_none_and_n_zero():
    from dataclasses import replace
    splits = tiny_splits()
    # CONT as in the real data: the player's part is bar 1 only, so drop and accent have nothing to act on
    splits["test"] = [type(p)(p.header, [h for h in p.inp if h.step < 16], p.out, p.file_id)
                      if p.header.task == "CONT" else p for p in splits["test"]]
    ev = chain.evaluate(random_model(), tiny_cfg(), splits)
    assert ev["listening"]["CONT"]["drop"]["kl_per_hit"] is None and ev["listening"]["CONT"]["drop"]["n"] == 0
    assert ev["listening"]["CONT"]["tempo"]["n"] == 4


def test_a_task_without_evaluation_pairs_gives_none_everywhere():
    splits = tiny_splits()
    splits["test"] = [p for p in splits["test"] if p.header.task != "SPLIT"]
    ev = chain.evaluate(random_model(), tiny_cfg(), splits)
    assert ev["capability"]["SPLIT"] == {"nll_per_token": None, "n": 0, "n_tokens": 0}
    assert all(v == {"value": None, "n": 0} for v in ev["samples"]["SPLIT"].values())
    assert ev["listening"]["SPLIT"]["shuffle"]["kl_per_hit"] is None
    assert no_nan(ev)


def test_silent_model_has_obedience_one_and_none_for_the_hit_metrics(monkeypatch):
    from p3_drums.sample import SampleResult
    monkeypatch.setattr(chain, "sample_outputs",
                        lambda model, prompts, **kw: [SampleResult([], False, 0.0, [3]) for _ in prompts])
    ev = chain.evaluate(random_model(), tiny_cfg(), tiny_splits())
    s = ev["samples"]["THIN"]
    assert s["obedience"]["value"] == 1.0 and 0 < s["obedience"]["n"] < 8
    assert s["on_grid_rate"] == {"value": None, "n": 0} and s["clash_rate"] == {"value": None, "n": 0}
    assert s["mean_out_hits"] == {"value": 0.0, "n": 8} and s["malformed_rate"] == {"value": 0.0, "n": 8}


def test_prov_tag_is_evaluated_with_src_human(monkeypatch):
    srcs = set()
    real = chain.sample_outputs

    def spy(model, prompts, **kw):
        srcs.update(h.src for h, _ in prompts)
        return real(model, prompts, **kw)
    monkeypatch.setattr(chain, "sample_outputs", spy)
    chain.evaluate(random_model(), tiny_cfg(arm="prov-tag"), tiny_splits())
    assert srcs == {"HUMAN"}


def test_full_mode_reports_input_retention_and_obedience_as_playing_the_input_back(monkeypatch):
    from p3_drums.sample import SampleResult
    splits = tiny_splits(mode="FULL")
    # a "model" that always returns the player's bar-2 hits
    monkeypatch.setattr(chain, "sample_outputs", lambda model, prompts, **kw: [
        SampleResult([h for h in inp if h.step >= 16], False, 0.0, [3]) for _, inp in prompts])
    ev = chain.evaluate(random_model(), tiny_cfg(mode="FULL"), splits)
    s = ev["samples"]["THIN"]
    assert s["input_retention"]["value"] == 1.0 and s["input_retention"]["n"] > 0
    assert s["obedience"]["value"] == 1.0


def test_evaluate_refuses_splits_of_another_mode():
    with pytest.raises(ValueError, match="mode"):
        chain.evaluate(random_model(), tiny_cfg(mode="FULL"), tiny_splits(mode="ADD"))


def test_val_can_stand_in_for_test_in_smoke_runs():
    splits = tiny_splits()
    del splits["test"]
    ev = chain.evaluate(random_model(), tiny_cfg(eval_split="val"), splits)
    assert ev["eval_split"] == "val" and ev["capability"]["THIN"]["n"] == 8
