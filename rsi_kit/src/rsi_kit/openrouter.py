"""The guarded OpenRouter client: every live call reserves its worst-case cost with the ledger
first, records the real cost after, and then releases the reservation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import time
import typing
import uuid
from dataclasses import dataclass
from typing import Callable

import httpx

from rsi_kit.config import load_env, rsi_root
from rsi_kit.ledger import Ledger

BASE_URL = "https://openrouter.ai/api/v1"
TIMEOUT_S = 120.0
RETRY_SLEEPS_S = (2, 4, 8)  # after a 429 or 5xx


@dataclass
class ChatResult:
    text: str
    logprobs: list[dict] | None  # choices[0].logprobs.content as returned
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    cached: bool
    model: str
    finish_reason: str | None


class Client(typing.Protocol):
    """What every project codes against. ``OpenRouterClient`` and ``FakeClient`` implement it."""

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
    ) -> ChatResult: ...

    def embed(
        self, texts: list[str], *, model: str, project: str, run_id: str | None = None
    ) -> list[list[float]]: ...


class OpenRouterError(Exception):
    """A failed call. The message never holds the key, the request or the response body."""


class OpenRouterClient:
    def __init__(
        self,
        ledger: Ledger | None = None,
        env: dict[str, str] | None = None,
        cache_dir: pathlib.Path | None = None,
        transport: "httpx.BaseTransport | None" = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.ledger = ledger if ledger is not None else Ledger()
        self._env = env
        self.cache_dir = (
            pathlib.Path(cache_dir) if cache_dir is not None else rsi_root() / ".cache" / "openrouter"
        )
        self._transport = transport
        self._sleep = sleep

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
        est_prompt_tokens = _estimate_tokens(messages)
        cache_path = self._cache_path(
            [
                model,
                messages,
                seed,
                float(temperature),
                max_tokens,
                bool(logprobs),
                top_logprobs,
                sample_index,
                extra or None,
            ]
        )
        hit = _read_json(cache_path)
        if _is_cached_chat(hit):
            # Before the ledger check and before the key is read: a hit is free in any phase.
            self.ledger.record(
                project=project,
                model=model,
                kind="chat",
                prompt_tokens=hit["prompt_tokens"],
                completion_tokens=hit["completion_tokens"],
                cost_usd=0.0,
                cached=True,
                run_id=run_id,
            )
            return ChatResult(
                text=hit["text"],
                logprobs=hit.get("logprobs"),
                prompt_tokens=hit["prompt_tokens"],
                completion_tokens=hit["completion_tokens"],
                cost_usd=0.0,
                cached=True,
                model=model,
                finish_reason=hit.get("finish_reason"),
            )
        token = self._guard(project, model, est_prompt_tokens, max_tokens)
        try:
            body: dict = {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            if seed is not None:
                body["seed"] = seed
            if logprobs:
                body["logprobs"] = True
            if top_logprobs is not None:
                body["top_logprobs"] = top_logprobs
            if extra:
                body.update(extra)
            data = self._post("/chat/completions", body, "chat")

            usage = data.get("usage")
            prompt_tokens, completion_tokens, cost, estimated = self._cost(
                model, usage, est_prompt_tokens, max_tokens
            )
            choices = data.get("choices")
            choice = choices[0] if isinstance(choices, list) and choices else None
            message = choice.get("message") if isinstance(choice, dict) else None
            text = message.get("content") if isinstance(message, dict) else None
            if not isinstance(text, str) and not usage:
                # Nothing came back and nothing says we were charged.
                raise OpenRouterError("OpenRouter chat failed: empty content")
            # The money is spent whether or not the answer is usable: record before anything else.
            self.ledger.record(
                project=project,
                model=model,
                kind="chat",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost,
                cached=False,
                run_id=run_id,
                estimated=estimated,
            )
        finally:
            # The estimate was held against the caps for the whole call; the real cost is in the
            # ledger now (or the call failed), so let it go.
            self.ledger.release(token)
        if not isinstance(text, str):
            raise OpenRouterError("OpenRouter chat failed: empty content")
        logprobs_block = choice.get("logprobs")
        result = ChatResult(
            text=text,
            logprobs=logprobs_block.get("content") if isinstance(logprobs_block, dict) else None,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost,
            cached=False,
            model=model,
            finish_reason=choice.get("finish_reason"),
        )
        # Result fields only: the key and the request headers never reach the cache.
        self._cache_store(
            cache_path,
            {
                "text": result.text,
                "logprobs": result.logprobs,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "cost_usd": result.cost_usd,
                "model": result.model,
                "finish_reason": result.finish_reason,
            },
        )
        return result

    def embed(
        self, texts: list[str], *, model: str, project: str, run_id: str | None = None
    ) -> list[list[float]]:
        texts = list(texts)
        if not texts:
            return []
        cache_path = self._cache_path(["embed", model, texts])
        hit = _read_json(cache_path)
        if _is_cached_embed(hit, len(texts)):
            self.ledger.record(
                project=project,
                model=model,
                kind="embed",
                prompt_tokens=hit["prompt_tokens"],
                completion_tokens=0,
                cost_usd=0.0,
                cached=True,
                run_id=run_id,
            )
            return hit["embeddings"]
        est_prompt_tokens = math.ceil(sum(len(text) for text in texts) / 3)
        token = self._guard(project, model, est_prompt_tokens, 0)
        try:
            data = self._post("/embeddings", {"model": model, "input": texts}, "embeddings")

            usage = data.get("usage")
            prompt_tokens, _, cost, estimated = self._cost(model, usage, est_prompt_tokens, 0)
            vectors = _ordered_embeddings(data.get("data"), len(texts))
            if vectors is None and not usage:
                raise OpenRouterError("OpenRouter embeddings failed: empty content")
            self.ledger.record(
                project=project,
                model=model,
                kind="embed",
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                cost_usd=cost,
                cached=False,
                run_id=run_id,
                estimated=estimated,
            )
        finally:
            self.ledger.release(token)
        if vectors is None:
            raise OpenRouterError("OpenRouter embeddings failed: empty content")
        self._cache_store(
            cache_path,
            {"embeddings": vectors, "prompt_tokens": prompt_tokens, "cost_usd": cost, "model": model},
        )
        return vectors

    # -- internals -----------------------------------------------------------------------

    def _cache_path(self, key_fields: list) -> pathlib.Path:
        canonical = json.dumps(key_fields, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _cache_store(self, path: pathlib.Path, payload: dict) -> None:
        try:
            _write_json_atomic(path, payload)
        except OSError:
            pass  # the call is paid for and recorded; a cache that cannot be written must not lose it

    def _post(self, path: str, body: dict, what: str) -> dict:
        """POST with retries on 429/5xx. Errors carry the status only: no key, no body."""
        headers = self._headers()
        with httpx.Client(transport=self._transport, timeout=TIMEOUT_S) as http:
            for attempt in range(len(RETRY_SLEEPS_S) + 1):
                response = None
                try:
                    response = http.post(BASE_URL + path, headers=headers, json=body)
                except httpx.HTTPError:
                    pass
                if response is None:
                    # Raised outside the except block on purpose: the httpx exception holds the
                    # request, Authorization header included, and must not ride along as context.
                    raise OpenRouterError(f"OpenRouter {what} failed: network error")
                status = response.status_code
                retryable = status == 429 or status >= 500
                if not retryable or attempt == len(RETRY_SLEEPS_S):
                    break
                self._sleep(RETRY_SLEEPS_S[attempt])
        if not 200 <= status < 300:
            raise OpenRouterError(f"OpenRouter {what} failed: {status}")
        try:
            data = response.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise OpenRouterError(f"OpenRouter {what} failed: invalid response")
        return data

    def _cost(
        self, model: str, usage: object, est_prompt_tokens: int, est_completion_tokens: int
    ) -> tuple[int, int, float, bool]:
        """(prompt_tokens, completion_tokens, cost_usd, estimated) for a response's usage block.

        ``usage.cost`` is the truth when usable. Otherwise the cost is computed from the price
        snapshot and marked estimated; token counts the response did not give fall back to the
        worst-case estimate the ledger check was made with.
        """
        usage = usage if isinstance(usage, dict) else {}
        prompt_tokens = _token_count(usage.get("prompt_tokens"), est_prompt_tokens)
        completion_tokens = _token_count(usage.get("completion_tokens"), est_completion_tokens)
        cost = usage.get("cost")
        if _is_cost(cost):
            return prompt_tokens, completion_tokens, float(cost), False
        computed = self.ledger.estimate(model, prompt_tokens, completion_tokens)
        if not math.isfinite(computed):
            computed = 0.0  # a named model with no snapshot price: nothing to compute from
        return prompt_tokens, completion_tokens, computed, True

    def _guard(self, project: str, model: str, prompt_tokens: int, max_tokens: int) -> str:
        """Reserve the worst-case cost with the ledger before the network. Raises ``SpendRefused``.

        Returns the reservation token: the caller releases it in a ``finally`` once the real
        cost is recorded or the call has failed.
        """
        estimate = self.ledger.estimate(model, prompt_tokens, max_tokens)
        if math.isinf(estimate) and model in self.ledger.current_policy().named_models:
            # A user-named model with no snapshot price: the caps are enforced on the next
            # call, from the real cost recorded after this one.
            estimate = 0.0
        return self.ledger.reserve(project, model, estimate)

    def _headers(self) -> dict[str, str]:
        """Read the key only now, after the ledger allowed the call."""
        if self._env is None:
            self._env = load_env()
        key = self._env.get("OPENROUTER_API_KEY")
        if not key:
            raise OpenRouterError("OPENROUTER_API_KEY is missing")
        return {
            "Authorization": f"Bearer {key}",
            "HTTP-Referer": self._env.get("OPENROUTER_HTTP_REFERER") or "http://localhost",
            "X-Title": self._env.get("OPENROUTER_APP_TITLE") or "rsi-hackathon",
        }


def _read_json(path: pathlib.Path) -> object:
    """The decoded file, or None when it is missing or unreadable (a torn write is a miss)."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json_atomic(path: pathlib.Path, payload: object) -> None:
    """Write to a temp file beside the target, then move it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _is_cached_chat(entry: object) -> typing.TypeGuard[dict]:
    return (
        isinstance(entry, dict)
        and isinstance(entry.get("text"), str)
        and _token_count(entry.get("prompt_tokens"), -1) >= 0
        and _token_count(entry.get("completion_tokens"), -1) >= 0
        and isinstance(entry.get("logprobs"), (list, type(None)))
        and isinstance(entry.get("finish_reason"), (str, type(None)))
    )


def _is_vector(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) > 0
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value)
    )


def _is_cached_embed(entry: object, count: int) -> typing.TypeGuard[dict]:
    return (
        isinstance(entry, dict)
        and isinstance(entry.get("embeddings"), list)
        and len(entry["embeddings"]) == count
        and all(_is_vector(vector) for vector in entry["embeddings"])
        and _token_count(entry.get("prompt_tokens"), -1) >= 0
    )


def _ordered_embeddings(data: object, count: int) -> list[list[float]] | None:
    """``data[].embedding`` sorted by ``data[].index``; None unless there is exactly one per input."""
    if not isinstance(data, list) or len(data) != count:
        return None
    by_index: dict[int, list[float]] = {}
    for item in data:
        if not isinstance(item, dict) or not _is_vector(item.get("embedding")):
            return None
        index = item.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            return None
        by_index[index] = item["embedding"]
    if sorted(by_index) != list(range(count)):
        return None
    return [by_index[i] for i in range(count)]


def _is_cost(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _token_count(value: object, default: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return default


def _estimate_tokens(messages: list[dict]) -> int:
    """ceil(characters of all message contents / 3): deliberately on the high side."""
    chars = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            chars += len(content)
        elif content is not None:
            chars += len(json.dumps(content))
    return math.ceil(chars / 3)
