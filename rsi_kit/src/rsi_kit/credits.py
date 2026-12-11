"""OpenRouter credit: what the account has bought, used and has left.

``python -m rsi_kit.credits report`` prints the balance. It calls no model and costs nothing,
so the spend ledger is not involved and it works in any phase. It does send the API key to
openrouter.ai, as every live call does; the key is never printed, logged or put in an error.

Two endpoints are tried in turn:

* ``/api/v1/credits``: the account's total credits bought and used. Some keys are not allowed
  to read it.
* ``/api/v1/key``: the usage and limit of this key only. A key without a limit has no
  "remaining" figure, so ``remaining_usd`` is then None.

OpenRouter's figure covers every use of the account, on any machine. The cost ledger covers
only what this machine recorded, so the two need not agree.
"""

from __future__ import annotations

import datetime
import math
import sys
from dataclasses import dataclass
from typing import Callable

from rsi_kit.config import load_env

CREDITS_URL = "https://openrouter.ai/api/v1/credits"
KEY_URL = "https://openrouter.ai/api/v1/key"
KEY_NAME = "OPENROUTER_API_KEY"


class CreditError(Exception):
    """The balance could not be read.

    The message never contains the API key or a web address: the results page shows it as is.
    """


@dataclass(frozen=True)
class Credit:
    source: str  # "account" (from /credits) or "key" (from /key)
    bought_usd: float | None  # account: credits bought; key: the key's limit, None if it has none
    used_usd: float
    remaining_usd: float | None  # None when the key has no limit
    fetched_at: str  # UTC, ISO 8601


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _data(body: object) -> dict:
    data = body.get("data") if isinstance(body, dict) else None
    return data if isinstance(data, dict) else {}


def _endpoint(url: str) -> str:
    """'/credits' or '/key': an error names the endpoint without a web address."""
    return "/" + url.rstrip("/").rsplit("/", 1)[-1]


def _get(url: str, key: str) -> tuple[int, object]:
    """GET with the key as bearer token -> (HTTP status, decoded JSON or None)."""
    import httpx

    try:
        response = httpx.get(url, headers={"Authorization": f"Bearer {key}"}, timeout=30)
    except httpx.HTTPError as exc:
        raise CreditError(f"request to OpenRouter {_endpoint(url)} failed ({type(exc).__name__})") from None
    try:
        return response.status_code, response.json()
    except ValueError:
        return response.status_code, None


def fetch_credit(
    key: str | None = None, get: Callable[[str, str], tuple[int, object]] | None = None
) -> Credit:
    """Read the balance from OpenRouter. No model is called and nothing is charged.

    ``key`` defaults to ``OPENROUTER_API_KEY`` as ``rsi_kit.config.load_env`` finds it: in
    ``<root>/.env``, else in ``<root>/AI-Alignment/.env``. ``get`` takes (url, key) and returns
    (HTTP status, decoded JSON); tests inject it. Raises ``CreditError`` when there is no key
    or neither endpoint returns usable numbers.
    """
    if key is None:
        key = load_env().get(KEY_NAME, "")
    if not key:
        raise CreditError(f"{KEY_NAME} is not set in .env at the workspace root or in AI-Alignment/.env")
    get = get or _get
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()

    account_status, body = get(CREDITS_URL, key)
    data = _data(body)
    bought = _number(data.get("total_credits"))
    used = _number(data.get("total_usage"))
    if account_status == 200 and bought is not None and used is not None:
        return Credit("account", bought, used, bought - used, now)

    key_status, body = get(KEY_URL, key)
    data = _data(body)
    used = _number(data.get("usage"))
    if key_status == 200 and used is not None:
        limit = _number(data.get("limit"))
        left = _number(data.get("limit_remaining"))
        if limit is None:
            left = None  # a key without a limit has no remaining figure
        elif left is None:
            left = limit - used
        return Credit("key", limit, used, left, now)

    raise CreditError(
        f"OpenRouter returned no balance (HTTP {account_status} from /credits, HTTP {key_status} from /key)"
    )


def describe(credit: Credit) -> str:
    """One line of plain text for the terminal."""
    when = f"read {credit.fetched_at}"
    if credit.source == "account":
        return (
            f"OpenRouter credit: ${credit.remaining_usd:.4f} left "
            f"(${credit.bought_usd:.4f} bought, ${credit.used_usd:.4f} used), whole account, {when}"
        )
    if credit.remaining_usd is None:
        return (
            f"OpenRouter key: ${credit.used_usd:.4f} used; the key has no limit, so the credit left "
            f"is unknown (this key may not read the account balance), {when}"
        )
    return (
        f"OpenRouter key: ${credit.remaining_usd:.4f} left of a ${credit.bought_usd:.4f} limit "
        f"(${credit.used_usd:.4f} used), this key only, {when}"
    )


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args != ["report"]:
        print("usage: python -m rsi_kit.credits report", file=sys.stderr)
        return 2
    try:
        credit = fetch_credit()
    except CreditError as exc:
        print(f"credit not read: {exc}", file=sys.stderr)
        return 1
    print(describe(credit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
