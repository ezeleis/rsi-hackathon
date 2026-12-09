"""Batched, seeded sampling of output sides with cached decoding."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .model import DrumLM
from .vocab import EOS, MAX_OUT_HITS, VOCAB_SIZE, Header, Hit, decode_output, encode

MAX_NEW_TOKENS = 4 * MAX_OUT_HITS + 1
_COMPACT_BELOW = 0.75      # drop finished rows from the cache once fewer than this share of a batch is running


@dataclass
class SampleResult:
    hits: list[Hit]
    malformed: bool
    logprob: float                # summed over the generated tokens, EOS included, under the sampling distribution
    tokens: list[int]             # generated tokens; the last one is EOS unless the maximum length was reached
    candidate_logprobs: list[float] = field(default_factory=list)   # all candidates, in draw order


def _candidate_seed(seed: int, candidate: int) -> int:
    return int(np.random.SeedSequence([seed, candidate]).generate_state(1, dtype=np.uint64)[0] >> 1)


def _draw(model: DrumLM, prompt_tokens: list[list[int]], temperature: float, seed: int,
          batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One sample per prompt: (tokens [N, MAX_NEW_TOKENS], number of tokens [N], summed log-probability [N])."""
    n = len(prompt_tokens)
    # One uniform number per prompt and position, drawn up front in prompt order, so a prompt's sample
    # depends on the seed and on its place in the list but not on how the prompts are batched.
    u = torch.rand((n, MAX_NEW_TOKENS), generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    out = torch.zeros((n, MAX_NEW_TOKENS), dtype=torch.long)
    n_tok = torch.zeros(n, dtype=torch.long)
    logprob = torch.zeros(n, dtype=torch.float64)

    by_length: dict[int, list[int]] = {}
    for i, toks in enumerate(prompt_tokens):
        by_length.setdefault(len(toks), []).append(i)
    for length in sorted(by_length):
        group = by_length[length]
        for b in range(0, len(group), batch_size):
            rows = torch.tensor(group[b:b + batch_size])
            live = torch.ones(len(rows), dtype=torch.bool)
            logits, state = model.start(torch.tensor([prompt_tokens[i] for i in rows.tolist()]), MAX_NEW_TOKENS)
            for t in range(MAX_NEW_TOKENS):
                logp = torch.log_softmax(logits.double() / temperature, dim=-1)
                tok = torch.searchsorted(logp.exp().cumsum(-1), u[rows, t:t + 1], right=True).squeeze(1)
                tok.clamp_(max=VOCAB_SIZE - 1)
                on = rows[live]
                out[on, t] = tok[live]
                n_tok[on] = t + 1
                logprob[on] += logp.gather(1, tok[:, None]).squeeze(1)[live]
                live = live & (tok != EOS)
                if t == MAX_NEW_TOKENS - 1 or not bool(live.any()):
                    break
                if int(live.sum()) < _COMPACT_BELOW * len(rows):
                    keep = live.nonzero().squeeze(1)
                    state.keep(keep)
                    rows, tok, live = rows[keep], tok[keep], live[keep]
                logits = model.step(tok, state)
    return out, n_tok, logprob


def sample_outputs(model: DrumLM, prompts: list[tuple[Header, list[Hit]]], *, temperature: float, seed: int,
                   batch_size: int = 256, n_candidates: int = 1) -> list[SampleResult]:
    """Sample one output side per prompt (header, input hits) from ``softmax(logits / temperature)``.

    A sequence stops at EOS or after ``MAX_NEW_TOKENS`` tokens. Nothing constrains the tokens: a broken sample
    comes back with ``malformed=True`` and the complete hits before the fault. With ``n_candidates > 1`` that
    many samples are drawn per prompt (candidate c uses a seed derived from (seed, c); candidate 0 is the draw
    of ``n_candidates=1``) and the one with the highest log-probability is returned.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if n_candidates < 1:
        raise ValueError("n_candidates must be at least 1")
    if not prompts:
        return []
    prompt_tokens = [encode(header, inp, None) for header, inp in prompts]
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            draws = [_draw(model, prompt_tokens, temperature, _candidate_seed(seed, c), batch_size)
                     for c in range(n_candidates)]
    finally:
        model.train(was_training)
    logprobs = torch.stack([d[2] for d in draws], dim=1)      # [N, C]
    best = logprobs.argmax(dim=1).tolist()                    # the first one on a tie
    results = []
    for i, c in enumerate(best):
        out, n_tok, _ = draws[c]
        tokens = out[i, :int(n_tok[i])].tolist()
        hits, malformed = decode_output(tokens)
        cand = logprobs[i].tolist()
        results.append(SampleResult(hits, malformed, cand[c], tokens, cand))
    return results
