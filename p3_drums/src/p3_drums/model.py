"""The drum language model: a small decoder-only transformer, its training loop and teacher-forced likelihoods."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .dataset import Pair
from .vocab import HEADER_LEN, MAX_LEN, PAD, VOCAB_SIZE, encode

ADAM_BETAS = (0.9, 0.99)
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
WARMUP_SHARE = 0.05
LR_FLOOR = 0.1


@dataclass
class ModelConfig:
    d_model: int = 96
    n_layers: int = 3
    n_heads: int = 4
    dropout: float = 0.1
    max_len: int = MAX_LEN


class Block(nn.Module):
    """Pre-norm transformer block with causal self-attention."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.d_model % cfg.n_heads:
            raise ValueError("d_model must be a multiple of n_heads")
        self.n_heads = cfg.n_heads
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.fc1 = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.fc2 = nn.Linear(4 * cfg.d_model, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        return x.view(b, t, self.n_heads, d // self.n_heads).transpose(1, 2)

    def _finish(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, t, d)))
        return x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))

    def forward(self, x: torch.Tensor, keys: torch.Tensor | None = None,
                values: torch.Tensor | None = None) -> torch.Tensor:
        """Causal block over a whole sequence. With ``keys``/``values`` ([B, H, T_max, d_head]) the keys and
        values of the sequence are also written into their first T positions (the start of cached decoding)."""
        q, k, v = (self._heads(z) for z in self.qkv(self.ln1(x)).chunk(3, dim=-1))
        if keys is not None:
            keys[:, :, :x.shape[1]] = k
            values[:, :, :x.shape[1]] = v
        return self._finish(x, F.scaled_dot_product_attention(q, k, v, is_causal=True))

    def step(self, x: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, t: int) -> torch.Tensor:
        """One new position ``t`` (x is [B, 1, d]) attending to the cached positions 0..t-1 and to itself."""
        q, k, v = (self._heads(z) for z in self.qkv(self.ln1(x)).chunk(3, dim=-1))
        keys[:, :, t:t + 1] = k
        values[:, :, t:t + 1] = v
        return self._finish(x, F.scaled_dot_product_attention(q, keys[:, :, :t + 1], values[:, :, :t + 1]))

    def forward_at(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """The block's output at ``positions`` ([B, P]) only; keys and values still come from every position."""
        d = x.shape[2]
        normed = self.ln1(x)
        index = positions[:, :, None].expand(-1, -1, d)
        w, b = self.qkv.weight, self.qkv.bias
        q = self._heads(F.linear(normed.gather(1, index), w[:d], b[:d]))
        k, v = (self._heads(z) for z in F.linear(normed, w[d:], b[d:]).chunk(2, dim=-1))
        visible = torch.arange(x.shape[1])[None, None, None, :] <= positions[:, None, :, None]
        return self._finish(x.gather(1, index), F.scaled_dot_product_attention(q, k, v, attn_mask=visible))


class DecodeState:
    """Keys and values of every layer for a batch that is being decoded one token at a time."""

    def __init__(self, keys: list[torch.Tensor], values: list[torch.Tensor], length: int):
        self.keys, self.values, self.length = keys, values, length

    def keep(self, rows: torch.Tensor) -> None:
        """Keep only the given batch rows (the sequences that are not finished)."""
        self.keys = [k[rows] for k in self.keys]
        self.values = [v[rows] for v in self.values]


class DrumLM(nn.Module):
    """Decoder-only transformer: learned positions, pre-norm blocks, output layer tied to the token embedding."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(VOCAB_SIZE, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Logits [B, T, V] for the token that follows each position."""
        t = tokens.shape[1]
        if t > self.cfg.max_len:
            raise ValueError(f"sequence of {t} tokens is longer than max_len {self.cfg.max_len}")
        x = self.drop(self.tok(tokens) + self.pos.weight[:t])
        for block in self.blocks:
            x = block(x)
        return self.ln_f(x) @ self.tok.weight.T

    def forward_at(self, tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Logits [B, P, V] at the given positions ([B, P]) only: the same numbers as ``forward`` there, but the
        last block is run for those positions alone (training has no loss on the input side)."""
        t = tokens.shape[1]
        if t > self.cfg.max_len:
            raise ValueError(f"sequence of {t} tokens is longer than max_len {self.cfg.max_len}")
        x = self.drop(self.tok(tokens) + self.pos.weight[:t])
        for block in self.blocks[:-1]:
            x = block(x)
        return self.ln_f(self.blocks[-1].forward_at(x, positions)) @ self.tok.weight.T

    def start(self, tokens: torch.Tensor, max_new: int) -> tuple[torch.Tensor, DecodeState]:
        """Cached decoding, first call: run the prompts [B, T] (all of one length, no padding) and reserve room
        for ``max_new`` more tokens. Returns the logits [B, V] after the last prompt token and the cache."""
        b, t = tokens.shape
        if t + max_new > self.cfg.max_len:
            raise ValueError(f"{t} + {max_new} tokens are more than max_len {self.cfg.max_len}")
        shape = (b, self.cfg.n_heads, t + max_new, self.cfg.d_model // self.cfg.n_heads)
        state = DecodeState([torch.empty(shape) for _ in self.blocks], [torch.empty(shape) for _ in self.blocks], t)
        x = self.drop(self.tok(tokens) + self.pos.weight[:t])
        for block, keys, values in zip(self.blocks, state.keys, state.values):
            x = block(x, keys, values)
        return self.ln_f(x[:, -1]) @ self.tok.weight.T, state

    def step(self, tokens: torch.Tensor, state: DecodeState) -> torch.Tensor:
        """Cached decoding: append one token per row ([B]) and return the logits [B, V] for the next one."""
        t = state.length
        if t >= state.keys[0].shape[2]:
            raise ValueError("the cache is full: more steps than the max_new given to start()")
        x = self.drop(self.tok(tokens)[:, None, :] + self.pos.weight[t])
        for block, keys, values in zip(self.blocks, state.keys, state.values):
            x = block.step(x, keys, values, t)
        state.length = t + 1
        return self.ln_f(x[:, 0]) @ self.tok.weight.T


def _length_batches(lengths: list[int], batch_size: int) -> list[list[int]]:
    """Indices sorted by length and cut into batches, so that a batch holds sequences of similar length."""
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


def _padded(seqs: list[list[int]]) -> torch.Tensor:
    width = max(len(s) for s in seqs)
    return torch.tensor([s + [PAD] * (width - len(s)) for s in seqs], dtype=torch.long)


def sequence_logprob(model: DrumLM, seqs: list[list[int]], n_prompt: list[int], *, temperature: float = 1.0,
                     batch_size: int = 256) -> np.ndarray:
    """Teacher forcing. Per sequence: the summed log-probability (nats) of ``seq[n_prompt:]`` given what precedes.

    ``temperature`` divides the logits before the softmax (1.0 = the model's own distribution). Dropout is off.
    Padding is on the right and attention is causal, so the result does not depend on the batch.
    """
    out = np.zeros(len(seqs), dtype=np.float64)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for idx in _length_batches([len(s) for s in seqs], batch_size):
                toks = _padded([seqs[i] for i in idx])
                if toks.shape[1] < 2:
                    continue
                logp = torch.log_softmax(model(toks[:, :-1]).double() / temperature, dim=-1)
                picked = logp.gather(2, toks[:, 1:, None]).squeeze(2)
                pos = torch.arange(1, toks.shape[1])[None, :]
                start = torch.tensor([n_prompt[i] for i in idx])[:, None]
                end = torch.tensor([len(seqs[i]) for i in idx])[:, None]
                scored = (pos >= start) & (pos < end)
                out[idx] = (picked * scored).sum(1).numpy()
    finally:
        model.train(was_training)
    return out


def _epoch_batches(lengths: list[int], batch_size: int, gen: torch.Generator) -> list[list[int]]:
    """One pass over the data in a seeded order: shuffle, sort chunks of 16 batches by length, shuffle the batches."""
    perm = torch.randperm(len(lengths), generator=gen).tolist()
    chunk = 16 * batch_size
    batches = []
    for c in range(0, len(perm), chunk):
        part = sorted(perm[c:c + chunk], key=lambda i: lengths[i])
        batches.extend(part[i:i + batch_size] for i in range(0, len(part), batch_size))
    return [batches[i] for i in torch.randperm(len(batches), generator=gen).tolist()]


def lr_at(step: int, steps: int, lr: float) -> float:
    """Linear warm-up over the first 5% of the steps (at least 1), then a cosine down to 10% of ``lr``."""
    warm = max(1, round(WARMUP_SHARE * steps))
    if step < warm:
        return lr * (step + 1) / warm
    progress = (step - warm) / max(1, steps - warm)
    return lr * (LR_FLOOR + (1 - LR_FLOOR) * 0.5 * (1 + math.cos(math.pi * progress)))


def train_model(pairs: list[Pair], cfg: ModelConfig, *, steps: int, batch_size: int, lr: float, seed: int,
                loss_mask: Callable[[Pair], bool] | None = None, threads: int = 1) -> DrumLM:
    """Train a fresh model for ``steps`` batches. Cross-entropy on the output side only (after SEP, EOS included).

    ``loss_mask(pair)`` False: the pair contributes no loss (it is left out of its batch, which gives the same
    gradient). A batch with no contributing pair is skipped; it still counts as a step.
    Same pairs, config and seed give the same weights on this machine. Returns the model in eval mode.
    """
    if not pairs:
        raise ValueError("no pairs to train on")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)                       # initial weights and dropout
    order = torch.Generator().manual_seed(seed)   # data order
    model = DrumLM(cfg)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=ADAM_BETAS, weight_decay=WEIGHT_DECAY)

    seqs = [encode(p.header, p.inp, p.out) for p in pairs]
    n_prompt = [HEADER_LEN + 4 * len(p.inp) + 1 for p in pairs]
    lengths = [len(s) for s in seqs]
    counted = [True] * len(pairs) if loss_mask is None else [bool(loss_mask(p)) for p in pairs]

    queue: list[list[int]] = []
    for step in range(steps):
        if not queue:
            queue = _epoch_batches(lengths, batch_size, order)[::-1]
        idx = [i for i in queue.pop() if counted[i]]
        if not idx:
            continue
        toks = _padded([seqs[i] for i in idx])
        # Logits are needed on the output side only: position n_prompt - 1 (SEP) predicts the first output token.
        start = torch.tensor([n_prompt[i] - 1 for i in idx])[:, None]
        n_out = torch.tensor([lengths[i] - n_prompt[i] for i in idx])[:, None]
        j = torch.arange(int(n_out.max()))[None, :]
        valid = j < n_out
        positions = torch.where(valid, start + j, 0)
        target = toks.gather(1, positions + 1).masked_fill(~valid, -100)
        logits = model.forward_at(toks[:, :-1], positions)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), target.reshape(-1), ignore_index=-100)
        for group in opt.param_groups:
            group["lr"] = lr_at(step, steps, lr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
    model.eval()
    return model


def output_token_counts(pairs: list[Pair]) -> np.ndarray:
    """Per pair: the number of output-side tokens, EOS included."""
    return np.array([4 * len(p.out) + 1 for p in pairs], dtype=np.int64)


def output_nll(model: DrumLM, pairs: list[Pair], batch_size: int = 256) -> np.ndarray:
    """Per pair: the summed NLL (nats) of the output side, EOS included. Token counts: ``output_token_counts``."""
    seqs = [encode(p.header, p.inp, p.out) for p in pairs]
    n_prompt = [HEADER_LEN + 4 * len(p.inp) + 1 for p in pairs]
    return -sequence_logprob(model, seqs, n_prompt, batch_size=batch_size)
