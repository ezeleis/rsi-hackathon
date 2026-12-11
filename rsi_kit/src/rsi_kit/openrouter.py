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
    """A failed call. The message never holds the key, the request or the text of a reply.

    For a chat reply without text it names the finish reason, the shape of the reply and the
    token counts (see ``_empty_reply_detail``), so the cause can be told apart.
    """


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
                raise OpenRouterError(
                    f"OpenRouter chat failed: empty content ({_empty_reply_detail(choice, usage, max_tokens)})"
                )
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
            raise OpenRouterError(
                f"OpenRouter chat failed: empty content ({_empty_reply_detail(choice, usage, max_tokens)})"
            )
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
        headers = {
            "Authorization": f"Bearer {key}",
            "HTTP-Referer": self._env.get("OPENROUTER_HTTP_REFERER") or "http://localhost",
            "X-Title": self._env.get("OPENROUTER_APP_TITLE") or "rsi-hackathon",
        }
        # Add credit header from API response
        if hasattr(self, '_last_credit'):
            headers["X-OpenRouter-Credit"] = str(self._last_credit)
        return headers

    def _post(self, path: str, body: dict, what: str) -> dict:
        """POST with retries on 429/5xx. Errors carry the status only: no key, no body."""
        headers = self._headers()
        with httpx.Client(transport=self._transport, timeout=TIMEOUT_S) as http:
            for attempt in range(len(RETRY_SLEEPS_S) + 1):
                response = None
                try:
                    response = http.post(BASE_URL + path, headers=headers, json=body)
                    # Store credit from response if available
                    if response.status_code == 200 and 'X-OpenRouter-Credit' in response.headers:
                        self._last_credit = response.headers['X-OpenRouter-Credit']
                except httpx.HTTPError:
                    pass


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


def _plain_word(value: object) -> str:
    """A finish reason as given when it is one short plain word; otherwise a placeholder.
    
    Nothing free-form from a response may reach an error message, so anything else is not shown.
    """
    if value is None:
        return "none"
    if (
        isinstance(value, str)
        and 0 < len(value) <= 40
        and all((ch.isascii() and ch.isalnum()) or ch in "_-." for ch in value)
    ):
        return value
    return "unreadable"

def _empty_reply_detail(choice: object, usage: object, max_tokens: int) -> str:
    """Why a chat reply has no text, for the error message: its shape and counts, never its text.
    
    Parts are joined with "; " and hold no colon, so a caller that reads the end of the message
    for an HTTP status is not misled.
    """
    if not isinstance(choice, dict):
        return "no choices in the response"
    finish = choice.get("finish_reason")
    parts = [f"finish_reason {_plain_word(finish)}"]
    native = choice.get("native_finish_reason")
    if native is not None and native != finish:
        parts.append(f"native_finish_reason {_plain_word(native)}")
    message = choice.get("message")
    if not isinstance(message, dict):
        parts.append("no message")
    else:
        content = message.get("content")
        parts.append("content null" if content is None else f"content of type {type(content).__name__}")
        for field in ("reasoning", "refusal", "tool_calls"):
            if message.get(field):
                parts.append(f"{field} present")
    usage = usage if isinstance(usage, dict) else {}
    completion = _token_count(usage.get("completion_tokens"), -1)
    if completion >= 0:
        parts.append(f"{completion} completion tokens of at most {max_tokens}")
    details = usage.get("completion_tokens_details")
    reasoning = _token_count(details.get("reasoning_tokens"), -1) if isinstance(details, dict) else -1
    if reasoning >= 0:
        parts.append(f"{reasoning} reasoning tokens")
    return "; ".join(parts)

def _token_count(value: object, default: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return default


def _plain_word(value: object) -> str:
    """A finish reason as given when it is one short plain word; otherwise a placeholder.

    Nothing free-form from a response may reach an error message, so anything else is not shown.
    """
    if value is None:
        return "none"
    if (
        isinstance(value, str)
        and 0 < len(value) <= 40
        and all((ch.isascii() and ch.isalnum()) or ch in "_-." for ch in value)
    ):
        return value
    return "unreadable"


def _empty_reply_detail(choice: object, usage: object, max_tokens: int) -> str:
    """Why a chat reply has no text, for the error message: its shape and counts, never its text.

    Parts are joined with "; " and hold no colon, so a caller that reads the end of the message
    for an HTTP status is not misled.
    """
    if not isinstance(choice, dict):
        return "no choices in the response"
    finish = choice.get("finish_reason")
    parts = [f"finish_reason {_plain_word(finish)}"]
    native = choice.get("native_finish_reason")
    if native is not None and native != finish:
        parts.append(f"native_finish_reason {_plain_word(native)}")
    message = choice.get("message")
    if not isinstance(message, dict):
        parts.append("no message")
    else:
        content = message.get("content")
        parts.append("content null" if content is None else f"content of type {type(content).__name__}")
        for field in ("reasoning", "refusal", "tool_calls"):
            if message.get(field):
                parts.append(f"{field} present")
    usage = usage if isinstance(usage, dict) else {}
    completion = _token_count(usage.get("completion_tokens"), -1)
    if completion >= 0:
        parts.append(f"{completion} completion tokens of at most {max_tokens}")
    details = usage.get("completion_tokens_details")
    reasoning = _token_count(details.get("reasoning_tokens"), -1) if isinstance(details, dict) else -1
    if reasoning >= 0:
        parts.append(f"{reasoning} reasoning tokens")
    return "; ".join(parts)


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
