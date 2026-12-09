"""Listening index (counterfactual sensitivity of the output to the input) and the payment of a training mix."""
from __future__ import annotations

import random
from dataclasses import replace

import numpy as np

from .dataset import Pair
from .model import DrumLM, output_nll, output_token_counts, sequence_logprob
from .sample import sample_outputs
from .vocab import N_TEMPO, Header, Hit, encode

PERTURBATIONS = ("drop", "accent", "tempo", "shuffle")
FEATURES = ("shuffle", "velocity", "tempo", "pass")
VEL_NEUTRAL = 4           # the bucket every input velocity is set to by the `velocity` ablation
BAR2 = 16                 # first step of bar 2
TEMPO_SHIFT = 2
_SHUFFLE_TRIES = 8


def _differs(other, header: Header, inp: list[Hit]) -> bool:
    return other.header.tempo != header.tempo or list(other.inp) != list(inp)


def perturb(header: Header, inp: list[Hit], kind: str, rng: random.Random,
            others) -> tuple[Header, list[Hit]] | None:
    """The perturbed prompt (header, input hits), or None when the perturbation does not apply.

    drop: remove one random bar-2 input hit. accent: swap the velocity buckets of the loudest and the softest
    bar-2 input hit (the first of each on a tie). tempo: TEMPO bucket + 2, or - 2 when + 2 leaves the range.
    shuffle: input hits and TEMPO of a pair drawn from ``others`` (objects with ``.header`` and ``.inp``) that
    differs in input or tempo; TASK, MODE, SRC and PASS stay.
    """
    if kind not in PERTURBATIONS:
        raise ValueError(f"unknown perturbation: {kind!r}")
    inp = list(inp)
    bar2 = [i for i, h in enumerate(inp) if h.step >= BAR2]
    if kind == "drop":
        if not bar2:
            return None
        gone = bar2[rng.randrange(len(bar2))]
        return header, inp[:gone] + inp[gone + 1:]
    if kind == "accent":
        if len(bar2) < 2:
            return None
        loud = max(bar2, key=lambda i: inp[i].vel)        # max and min return the first on a tie
        soft = min(bar2, key=lambda i: inp[i].vel)
        if inp[loud].vel == inp[soft].vel:
            return None
        inp[loud], inp[soft] = replace(inp[loud], vel=inp[soft].vel), replace(inp[soft], vel=inp[loud].vel)
        return header, inp
    if kind == "tempo":
        up = header.tempo + TEMPO_SHIFT
        return replace(header, tempo=up if up < N_TEMPO else header.tempo - TEMPO_SHIFT), inp
    # shuffle
    if not others:
        return None
    donor = None
    for _ in range(_SHUFFLE_TRIES):
        cand = others[rng.randrange(len(others))]
        if _differs(cand, header, inp):
            donor = cand
            break
    if donor is None:
        different = [o for o in others if _differs(o, header, inp)]
        if not different:
            return None
        donor = different[rng.randrange(len(different))]
    return replace(header, tempo=donor.header.tempo), list(donor.inp)


def listening_index(model: DrumLM, pairs: list[Pair], kind: str, *, seed: int, temperature: float = 1.0,
                    batch_size: int = 256) -> dict:
    """Estimate KL( p(.|x) || p(.|x_k) ) in nats per output hit for perturbation ``kind``.

    For every pair where the perturbation applies: one sample y ~ p(.|x) at ``temperature``, then the same
    tokens are scored by teacher forcing under x and under x_k (EOS included; a sample cut at the maximum
    length is scored as far as it goes), both under the distribution that was sampled from.
    ``kl_per_hit`` = mean of [log p(y|x) - log p(y|x_k)] / max(1, mean number of hits of the samples).
    With no applicable pair the three statistics are None.
    """
    rng = random.Random(f"p3-listen-{kind}-{seed}")
    prompts, perturbed = [], []
    for p in pairs:
        changed = perturb(p.header, p.inp, kind, rng, pairs)
        if changed is not None:
            prompts.append((p.header, p.inp))
            perturbed.append(changed)
    n = len(prompts)
    if n == 0:
        return {"kl_per_hit": None, "n": 0, "n_skipped": len(pairs), "mean_out_hits": None, "kl_per_pair_mean": None}
    samples = sample_outputs(model, prompts, temperature=temperature, seed=seed, batch_size=batch_size)
    seqs, n_prompt = [], []
    for side in (prompts, perturbed):
        for (header, inp), s in zip(side, samples):
            prompt = encode(header, inp, None)
            seqs.append(prompt + s.tokens)
            n_prompt.append(len(prompt))
    logp = sequence_logprob(model, seqs, n_prompt, temperature=temperature, batch_size=batch_size)
    per_pair = float(np.mean(logp[:n] - logp[n:]))
    hits = float(np.mean([len(s.hits) for s in samples]))
    return {"kl_per_hit": per_pair / max(1.0, hits), "n": n, "n_skipped": len(pairs) - n, "mean_out_hits": hits,
            "kl_per_pair_mean": per_pair}


def ablate(pairs: list[Pair], feature: str, *, seed: int) -> list[Pair]:
    """Copies of the pairs with one input feature made uninformative; targets are never changed.

    shuffle: input hits and TEMPO permuted across the pairs (together). velocity: every input VEL set to
    bucket 4. tempo: TEMPO permuted across the pairs. pass: PASS set to OFF.
    The permutations are seeded and are not forced to move every pair.
    """
    if feature not in FEATURES:
        raise ValueError(f"unknown feature: {feature!r}")
    if feature == "velocity":
        return [Pair(p.header, [replace(h, vel=VEL_NEUTRAL) for h in p.inp], list(p.out), p.file_id) for p in pairs]
    if feature == "pass":
        return [Pair(replace(p.header, pass_on=False), list(p.inp), list(p.out), p.file_id) for p in pairs]
    perm = list(range(len(pairs)))
    random.Random(f"p3-pay-{feature}-{seed}").shuffle(perm)
    out = []
    for p, j in zip(pairs, perm):
        donor = pairs[j]
        inp = donor.inp if feature == "shuffle" else p.inp
        out.append(Pair(replace(p.header, tempo=donor.header.tempo), list(inp), list(p.out), p.file_id))
    return out


def payment(reader: DrumLM, pairs: list[Pair], feature: str, *, seed: int, batch_size: int = 256) -> float:
    """What the pairs pay for an input feature: L(pairs with the feature ablated) - L(pairs), where L is the
    output-side NLL under ``reader`` in nats per output token (summed over the pairs, divided by their tokens)."""
    if not pairs:
        raise ValueError("no pairs")
    tokens = int(output_token_counts(pairs).sum())
    ablated = output_nll(reader, ablate(pairs, feature, seed=seed), batch_size=batch_size).sum()
    return float((ablated - output_nll(reader, pairs, batch_size=batch_size).sum()) / tokens)
