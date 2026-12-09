"""A stand-in for ``OpenRouterClient`` that never touches the network, the ledger or the key.

It has the same call signatures as the real client, so code developed against it cannot
forget ``max_tokens`` or pass a keyword the real client would reject.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Callable

from rsi_kit.openrouter import ChatResult

Responder = Callable[[list[dict], dict], "str | ChatResult"]


def _content_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    return json.dumps(content, sort_keys=True)


def _default_responder(messages: list[dict], kwargs: dict) -> str:
    last = _content_text(messages[-1].get("content")) if messages else ""
    return "FAKE:" + hashlib.sha256(last.encode("utf-8")).hexdigest()[:12]


def _unit_vector(text: str, dim: int) -> list[float]:
    """A deterministic unit vector derived from sha256 of the text."""
    values = []
    for i in range(dim):
        digest = hashlib.sha256(f"{i}:{text}".encode("utf-8")).digest()
        values.append(int.from_bytes(digest[:8], "big") / 2**63 - 1.0)  # in [-1, 1)
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0:
        return [1.0] + [0.0] * (dim - 1)
    return [v / norm for v in values]


class FakeClient:
    """Implements ``rsi_kit.openrouter.Client`` at $0."""

    def __init__(self, responder: Responder | None = None, embed_dim: int = 8):
        self.responder = responder if responder is not None else _default_responder
        self.embed_dim = embed_dim
        self.calls: list[dict] = []  # one entry per chat call: messages plus every keyword
        self.embed_calls: list[list[str]] = []

    def chat(
        self,
        messages: list[dict],
        *,
        model: str,
        max_tokens: int,
        project: str,
        temperature: float = 0.0,
        seed: int | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        sample_index: int = 0,
        run_id: str | None = None,
        extra: dict | None = None,
    ) -> ChatResult:
        kwargs = {
            "model": model,
            "max_tokens": max_tokens,
            "project": project,
            "temperature": temperature,
            "seed": seed,
            "logprobs": logprobs,
            "top_logprobs": top_logprobs,
            "sample_index": sample_index,
            "run_id": run_id,
            "extra": extra,
        }
        self.calls.append({"messages": messages, **kwargs})
        reply = self.responder(messages, dict(kwargs))
        if isinstance(reply, ChatResult):
            return reply
        if not isinstance(reply, str):
            raise TypeError(
                f"FakeClient responder must return str or ChatResult, got {type(reply).__name__}"
            )
        prompt_chars = sum(len(_content_text(m.get("content"))) for m in messages)
        return ChatResult(
            text=reply,
            logprobs=None,
            prompt_tokens=math.ceil(prompt_chars / 3),
            completion_tokens=math.ceil(len(reply) / 3),
            cost_usd=0.0,
            cached=False,
            model=model,
            finish_reason="stop",
        )

    def embed(
        self, texts: list[str], *, model: str, project: str, run_id: str | None = None
    ) -> list[list[float]]:
        texts = list(texts)
        self.embed_calls.append(texts)
        return [_unit_vector(text, self.embed_dim) for text in texts]
