import random

import numpy as np
import pytest
import torch

from p3_drums.dataset import Pair
from p3_drums.model import DrumLM, ModelConfig, output_nll, output_token_counts, sequence_logprob, train_model
from p3_drums.vocab import EOS, MAX_LEN, SEP, VOCAB_SIZE, Header, Hit, encode
from p3_synth import HDR, copy_pairs

TINY = ModelConfig(d_model=32, n_layers=1, n_heads=2, dropout=0.0)


def test_config_defaults_are_the_plan_values():
    cfg = ModelConfig()
    assert (cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.dropout, cfg.max_len) == (96, 3, 4, 0.1, MAX_LEN)


def test_forward_returns_logits_for_every_position():
    torch.manual_seed(0)
    model = DrumLM(TINY).eval()
    logits = model(torch.randint(0, VOCAB_SIZE, (3, 11)))
    assert logits.shape == (3, 11, VOCAB_SIZE)


def test_forward_is_causal():
    torch.manual_seed(0)
    model = DrumLM(ModelConfig(d_model=32, n_layers=2, n_heads=2, dropout=0.0)).eval()
    a = torch.randint(0, VOCAB_SIZE, (1, 12))
    b = a.clone()
    b[0, 8:] = (b[0, 8:] + 1) % VOCAB_SIZE
    la, lb = model(a), model(b)
    assert torch.allclose(la[0, :8], lb[0, :8], atol=1e-6)
    assert not torch.allclose(la[0, 8:], lb[0, 8:], atol=1e-3)


def test_position_matters():
    torch.manual_seed(0)
    model = DrumLM(TINY).eval()
    logits = model(torch.full((1, 6), 30))
    assert not torch.allclose(logits[0, 1], logits[0, 5], atol=1e-4)


def test_output_layer_is_tied_to_the_embedding():
    model = DrumLM(TINY)
    n_matrices_vocab_sized = sum(1 for p in model.parameters() if p.ndim == 2 and VOCAB_SIZE in p.shape)
    assert n_matrices_vocab_sized == 1


def test_sequence_longer_than_max_len_is_refused():
    model = DrumLM(TINY).eval()
    with pytest.raises(ValueError):
        model(torch.zeros((1, MAX_LEN + 1), dtype=torch.long))


def test_logits_at_chosen_positions_equal_the_full_forward():
    """Training needs logits on the output side only; the last block is then run for those positions alone."""
    torch.manual_seed(0)
    for cfg in (TINY, ModelConfig(d_model=32, n_layers=3, n_heads=4, dropout=0.0)):
        model = DrumLM(cfg).eval()
        toks = torch.randint(0, VOCAB_SIZE, (4, 21))
        positions = torch.tensor([[0, 5, 20], [7, 8, 9], [19, 3, 3], [20, 20, 0]])
        with torch.no_grad():
            full = model(toks)
            got = model.forward_at(toks, positions)
        assert got.shape == (4, 3, VOCAB_SIZE)
        want = full.gather(1, positions[:, :, None].expand(-1, -1, VOCAB_SIZE))
        assert torch.allclose(got, want, atol=1e-5)


def test_logits_at_chosen_positions_carry_gradients_like_the_full_forward():
    torch.manual_seed(0)
    toks = torch.randint(0, VOCAB_SIZE, (3, 14))
    positions = torch.tensor([[4, 9], [13, 2], [6, 7]])
    grads = []
    for use_positions in (False, True):
        torch.manual_seed(1)
        model = DrumLM(ModelConfig(d_model=32, n_layers=2, n_heads=2, dropout=0.0))
        if use_positions:
            logits = model.forward_at(toks, positions)
        else:
            logits = model(toks).gather(1, positions[:, :, None].expand(-1, -1, VOCAB_SIZE))
        logits.logsumexp(-1).sum().backward()
        grads.append([p.grad.clone() for p in model.parameters()])
    for a, b in zip(*grads):
        assert torch.allclose(a, b, atol=1e-5)


def _hand_nll(model, pair):
    toks = encode(pair.header, pair.inp, pair.out)
    sep = toks.index(SEP)
    with torch.no_grad():
        logp = torch.log_softmax(model(torch.tensor([toks]))[0].double(), dim=-1)
    return -sum(float(logp[i, toks[i + 1]]) for i in range(sep, len(toks) - 1))


def _memory_pairs(n=8, seed=0):
    """Targets that cannot be guessed from the input: each pair has to be memorised."""
    rng = random.Random(seed)
    pairs = []
    for i in range(n):
        inp = [Hit(s, 0, rng.randrange(2), rng.randrange(8)) for s in sorted(rng.sample(range(32), 3))]
        out = [Hit(s, rng.randrange(-3, 4), 2 + rng.randrange(7), rng.randrange(8))
               for s in sorted(rng.sample(range(16, 32), 1 + i % 3))]
        pairs.append(Pair(Header("THIN", "ADD", "NONE", False, i % 8), inp, out, f"m{i}"))
    return pairs


FIT = dict(steps=250, batch_size=8, lr=3e-3)
SMALL = ModelConfig(d_model=48, n_layers=2, n_heads=2, dropout=0.0)


def _per_token(model, pairs):
    return output_nll(model, pairs).sum() / output_token_counts(pairs).sum()


def test_overfits_eight_pairs_to_near_zero_loss():
    pairs = _memory_pairs()
    untrained = _per_token(DrumLM(SMALL), pairs)
    model = train_model(pairs, SMALL, seed=0, **FIT)
    assert untrained > 2.0
    assert _per_token(model, pairs) < 0.05
    assert not model.training


def test_training_is_reproducible_and_ignores_global_random_state():
    pairs = _memory_pairs()
    kw = dict(steps=12, batch_size=4, lr=1e-3)
    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=2, dropout=0.1)
    a = train_model(pairs, cfg, seed=3, **kw)
    torch.manual_seed(999)
    random.seed(999)
    np.random.seed(999)
    b = train_model(pairs, cfg, seed=3, **kw)
    c = train_model(pairs, cfg, seed=4, **kw)
    for (name, pa), pb in zip(a.state_dict().items(), b.state_dict().values()):
        assert torch.equal(pa, pb), name
    assert not torch.equal(a.tok.weight, c.tok.weight)


def test_loss_mask_false_means_the_pair_is_not_learned():
    pairs = _memory_pairs()
    kept, dropped = pairs[:4], pairs[4:]
    names = {p.file_id for p in kept}
    model = train_model(pairs, SMALL, seed=0, loss_mask=lambda p: p.file_id in names, **FIT)
    assert _per_token(model, kept) < 0.05
    assert _per_token(model, dropped) > 1.0


def test_a_batch_without_any_contributing_pair_is_skipped_without_error():
    pairs = _memory_pairs()
    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=2, dropout=0.0)
    model = train_model(pairs, cfg, steps=5, batch_size=4, lr=1e-2, seed=7, loss_mask=lambda p: False)
    torch.manual_seed(7)
    fresh = DrumLM(cfg)
    for (name, got), want in zip(model.state_dict().items(), fresh.state_dict().values()):
        assert torch.equal(got, want), name


def test_training_on_no_pairs_is_refused():
    with pytest.raises(ValueError):
        train_model([], TINY, steps=1, batch_size=4, lr=1e-3, seed=0)


def test_training_sets_the_thread_count():
    before = torch.get_num_threads()
    try:
        train_model(_memory_pairs(), TINY, steps=1, batch_size=4, lr=1e-3, seed=0, threads=2)
        assert torch.get_num_threads() == 2
        train_model(_memory_pairs(), TINY, steps=1, batch_size=4, lr=1e-3, seed=0)
        assert torch.get_num_threads() == 1
        assert torch.are_deterministic_algorithms_enabled()
    finally:
        torch.set_num_threads(before)


def test_output_nll_equals_a_hand_loop_on_one_pair():
    torch.manual_seed(1)
    model = DrumLM(TINY).eval()
    pair = Pair(HDR, [Hit(0, 0, 0, 5), Hit(16, 1, 1, 6)], [Hit(18, -1, 2, 3), Hit(20, 0, 2, 4)], "f")
    got = output_nll(model, [pair])
    assert isinstance(got, np.ndarray) and got.shape == (1,)
    assert got[0] == pytest.approx(_hand_nll(model, pair), abs=1e-4)
    assert got[0] > 5.0          # 9 tokens of an untrained model: a real sum, not a mean


def test_output_nll_of_an_empty_target_is_the_nll_of_eos():
    torch.manual_seed(1)
    model = DrumLM(TINY).eval()
    pair = Pair(HDR, [], [], "f")
    with torch.no_grad():
        logp = torch.log_softmax(model(torch.tensor([encode(HDR, [], None)]))[0, -1].double(), dim=-1)
    assert output_nll(model, [pair])[0] == pytest.approx(-float(logp[EOS]), abs=1e-4)


def test_output_nll_does_not_depend_on_batching_or_padding():
    torch.manual_seed(1)
    model = DrumLM(TINY).eval()
    pairs = copy_pairs(5) + [Pair(HDR, [], [], "e"), Pair(HDR, [Hit(3, 0, 0, 1)] * 9, [Hit(17, 0, 2, 2)], "l")]
    whole = output_nll(model, pairs, batch_size=256)
    assert whole == pytest.approx(output_nll(model, pairs, batch_size=2), abs=1e-4)
    assert whole == pytest.approx([_hand_nll(model, p) for p in pairs], abs=1e-4)


def test_output_nll_runs_without_dropout_and_restores_the_training_mode():
    torch.manual_seed(1)
    model = DrumLM(ModelConfig(d_model=32, n_layers=1, n_heads=2, dropout=0.5)).train()
    pairs = copy_pairs(3)
    assert output_nll(model, pairs) == pytest.approx(output_nll(model, pairs), abs=1e-6)
    assert model.training


def test_output_nll_of_no_pairs_is_an_empty_array():
    assert output_nll(DrumLM(TINY), []).shape == (0,)


def test_output_token_counts_include_eos():
    pairs = [Pair(HDR, [Hit(0, 0, 0, 5)], [], "a"), Pair(HDR, [], [Hit(18, 0, 2, 3), Hit(20, 0, 2, 4)], "b")]
    assert output_token_counts(pairs).tolist() == [1, 9]


def test_sequence_logprob_scores_the_given_suffix_only():
    torch.manual_seed(1)
    model = DrumLM(TINY).eval()
    pair = copy_pairs(1)[0]
    toks = encode(pair.header, pair.inp, pair.out)
    n_prompt = toks.index(SEP) + 1
    assert sequence_logprob(model, [toks], [n_prompt])[0] == pytest.approx(-_hand_nll(model, pair), abs=1e-4)
    # a suffix without EOS (a sample cut at the maximum length) is scored as far as it goes
    with torch.no_grad():
        logp = torch.log_softmax(model(torch.tensor([toks]))[0].double(), dim=-1)
    assert sequence_logprob(model, [toks[:-1]], [n_prompt])[0] == pytest.approx(
        -_hand_nll(model, pair) - float(logp[len(toks) - 2, EOS]), abs=1e-4)


def test_sequence_logprob_at_a_temperature_uses_the_tempered_distribution():
    torch.manual_seed(1)
    model = DrumLM(TINY).eval()
    pair = copy_pairs(1)[0]
    toks = encode(pair.header, pair.inp, pair.out)
    sep = toks.index(SEP)
    with torch.no_grad():
        logp = torch.log_softmax(model(torch.tensor([toks]))[0].double() / 0.5, dim=-1)
    want = sum(float(logp[i, toks[i + 1]]) for i in range(sep, len(toks) - 1))
    assert sequence_logprob(model, [toks], [sep + 1], temperature=0.5)[0] == pytest.approx(want, abs=1e-4)
    assert sequence_logprob(model, [toks], [sep + 1])[0] != pytest.approx(want, abs=1e-2)
