import random

import pytest
import torch

from p3_drums.model import DrumLM, ModelConfig, sequence_logprob
from p3_drums.sample import MAX_NEW_TOKENS, sample_outputs
from p3_drums.vocab import EOS, VOCAB_SIZE, Header, Hit, decode_output, encode

CFG = ModelConfig(d_model=32, n_layers=2, n_heads=2, dropout=0.0)


def test_cached_next_token_logits_equal_uncached_logits():
    torch.manual_seed(0)
    model = DrumLM(CFG).eval()
    toks = torch.randint(0, VOCAB_SIZE, (5, 30))
    with torch.no_grad():
        full = model(toks)
        logits, state = model.start(toks[:, :11], max_new=19)
        assert torch.allclose(logits, full[:, 10], atol=1e-5)
        for t in range(11, 30):
            logits = model.step(toks[:, t], state)
            assert torch.allclose(logits, full[:, t], atol=1e-5), t


def test_cache_rows_can_be_dropped_mid_way():
    torch.manual_seed(0)
    model = DrumLM(CFG).eval()
    toks = torch.randint(0, VOCAB_SIZE, (5, 20))
    keep = torch.tensor([0, 3, 4])
    with torch.no_grad():
        full = model(toks)
        _, state = model.start(toks[:, :8], max_new=12)
        model.step(toks[:, 8], state)
        state.keep(keep)
        for t in range(9, 20):
            logits = model.step(toks[keep, t], state)
            assert torch.allclose(logits, full[keep, t], atol=1e-5), t


def test_stepping_beyond_the_reserved_length_is_refused():
    model = DrumLM(CFG).eval()
    toks = torch.randint(0, VOCAB_SIZE, (2, 6))
    with torch.no_grad():
        _, state = model.start(toks[:, :5], max_new=1)
        model.step(toks[:, 5], state)
        with pytest.raises(ValueError):
            model.step(toks[:, 5], state)


def _prompts(n=24, seed=0):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        inp = [Hit(s, 0, rng.randrange(2), rng.randrange(8)) for s in sorted(rng.sample(range(32), rng.randrange(0, 6)))]
        out.append((Header("THIN", "ADD", "NONE", i % 5 == 0, rng.randrange(8)), inp))
    return out


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(5)
    return DrumLM(CFG).eval()


def _same(a, b):
    return [(r.tokens, r.hits, r.malformed, r.logprob) for r in a] == [(r.tokens, r.hits, r.malformed, r.logprob) for r in b]


def test_sampling_is_deterministic_per_seed(model):
    prompts = _prompts()
    a = sample_outputs(model, prompts, temperature=1.0, seed=11)
    torch.manual_seed(321)
    b = sample_outputs(model, prompts, temperature=1.0, seed=11)
    c = sample_outputs(model, prompts, temperature=1.0, seed=12)
    assert len(a) == len(prompts)
    assert _same(a, b)
    assert [r.tokens for r in a] != [r.tokens for r in c]


def test_sampling_stops_at_eos_or_at_the_maximum_length(model):
    res = sample_outputs(model, _prompts(), temperature=1.0, seed=11)
    ended = [r for r in res if r.tokens[-1] == EOS]
    cut = [r for r in res if r.tokens[-1] != EOS]
    assert ended and cut                      # an untrained model does both
    assert MAX_NEW_TOKENS == 4 * 16 + 1
    for r in res:
        assert EOS not in r.tokens[:-1]
        assert 1 <= len(r.tokens) <= MAX_NEW_TOKENS
    for r in cut:
        assert len(r.tokens) == MAX_NEW_TOKENS and r.malformed


def test_samples_are_decoded_with_decode_output(model):
    for r in sample_outputs(model, _prompts(), temperature=1.0, seed=11):
        assert (r.hits, r.malformed) == decode_output(r.tokens)


def test_logprob_is_the_teacher_forced_logprob_of_the_sampled_tokens(model):
    prompts = _prompts()
    for temperature in (1.0, 0.7):
        res = sample_outputs(model, prompts, temperature=temperature, seed=3)
        seqs = [encode(h, inp, None) + r.tokens for (h, inp), r in zip(prompts, res)]
        n_prompt = [len(encode(h, inp, None)) for h, inp in prompts]
        want = sequence_logprob(model, seqs, n_prompt, temperature=temperature)
        assert [r.logprob for r in res] == pytest.approx(want.tolist(), abs=1e-4)


def test_samples_do_not_depend_on_the_batch_size(model):
    prompts = _prompts()
    a = sample_outputs(model, prompts, temperature=1.0, seed=11, batch_size=256)
    b = sample_outputs(model, prompts, temperature=1.0, seed=11, batch_size=3)
    assert [r.tokens for r in a] == [r.tokens for r in b]
    assert [r.logprob for r in a] == pytest.approx([r.logprob for r in b], abs=1e-4)


def test_a_very_low_temperature_picks_the_most_probable_token(model):
    prompts = _prompts()
    cold = sample_outputs(model, prompts, temperature=0.001, seed=1)
    seqs = [encode(h, inp, None) + r.tokens for (h, inp), r in zip(prompts, cold)]
    with torch.no_grad():
        for s, r in zip(seqs[:5], cold[:5]):
            first = model(torch.tensor([s[:-len(r.tokens)]]))[0, -1]
            assert r.tokens[0] == int(first.argmax())


def test_four_candidates_return_the_one_with_the_highest_logprob(model):
    prompts = _prompts()
    best = sample_outputs(model, prompts, temperature=1.0, seed=11, n_candidates=4)
    single = sample_outputs(model, prompts, temperature=1.0, seed=11)
    assert len(best) == len(prompts)
    for b, s in zip(best, single):
        assert len(b.candidate_logprobs) == 4
        assert b.logprob == max(b.candidate_logprobs)
        assert b.candidate_logprobs[0] == pytest.approx(s.logprob, abs=1e-9)    # candidate 0 is the single draw
        assert s.candidate_logprobs == [s.logprob]
    assert len({tuple(b.candidate_logprobs) for b in best}) == len(best)
    assert any(b.logprob > b.candidate_logprobs[0] for b in best)
    # the returned tokens are those of the winning candidate
    seqs = [encode(h, inp, None) + r.tokens for (h, inp), r in zip(prompts, best)]
    want = sequence_logprob(model, seqs, [len(encode(h, inp, None)) for h, inp in prompts])
    assert [r.logprob for r in best] == pytest.approx(want.tolist(), abs=1e-4)


def test_sampling_edge_cases(model):
    assert sample_outputs(model, [], temperature=1.0, seed=0) == []
    with pytest.raises(ValueError):
        sample_outputs(model, _prompts(2), temperature=0.0, seed=0)
    with pytest.raises(ValueError):
        sample_outputs(model, _prompts(2), temperature=1.0, seed=0, n_candidates=0)


def test_sampling_switches_dropout_off_and_restores_the_mode():
    torch.manual_seed(5)
    m = DrumLM(ModelConfig(d_model=32, n_layers=2, n_heads=2, dropout=0.5)).train()
    a = sample_outputs(m, _prompts(6), temperature=1.0, seed=2)
    b = sample_outputs(m, _prompts(6), temperature=1.0, seed=2)
    assert _same(a, b) and m.training
