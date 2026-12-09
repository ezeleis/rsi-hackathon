"""Price snapshot: load ``prices.json`` and refresh it from the public OpenRouter catalogue."""

from __future__ import annotations

import datetime
import json
import math
import os
import pathlib
import sys
from dataclasses import dataclass
from typing import Callable

from rsi_kit.config import rsi_root

MODELS_URL = "https://openrouter.ai/api/v1/models"
PRICES_FILENAME = "prices.json"


@dataclass(frozen=True)
class Price:
    input_per_mtok: float
    output_per_mtok: float


def _usable(value: float) -> bool:
    return math.isfinite(value) and value >= 0


def load_prices(path: pathlib.Path | None = None) -> dict[str, Price]:
    """Read the snapshot written by ``refresh_prices``. A missing file gives {}."""
    if path is None:
        path = rsi_root() / PRICES_FILENAME
    try:
        raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    prices: dict[str, Price] = {}
    for model_id, entry in raw.get("models", {}).items():
        price = Price(float(entry["input_per_mtok"]), float(entry["output_per_mtok"]))
        if _usable(price.input_per_mtok) and _usable(price.output_per_mtok):
            prices[model_id] = price
    return prices


def parse_catalogue(models_json: dict) -> dict[str, Price]:
    """OpenRouter /api/v1/models -> prices per million tokens.

    ``pricing.prompt`` / ``pricing.completion`` are USD per token, as strings. Models with a
    missing, unparseable or negative price (OpenRouter uses -1 for "varies") are left out, so
    the ledger treats them as unknown and refuses them.
    """
    prices: dict[str, Price] = {}
    for model in models_json.get("data", []):
        try:
            model_id = model["id"]
            pricing = model["pricing"]
            price_in = float(pricing["prompt"]) * 1e6
            price_out = float(pricing["completion"]) * 1e6
        except (KeyError, TypeError, ValueError):
            continue
        if isinstance(model_id, str) and _usable(price_in) and _usable(price_out):
            prices[model_id] = Price(price_in, price_out)
    return prices


def _fetch_json(url: str) -> dict:
    import httpx

    response = httpx.get(url, timeout=30)
    response.raise_for_status()
    return response.json()


def refresh_prices(
    path: pathlib.Path | None = None, fetch: Callable[[str], dict] | None = None
) -> int:
    """Fetch the public catalogue (no key, no cost), write the snapshot, return the model count.

    ``fetch`` takes the URL and returns the decoded JSON; tests inject it. An empty result
    raises ValueError and leaves any existing snapshot untouched.
    """
    if path is None:
        path = rsi_root() / PRICES_FILENAME
    path = pathlib.Path(path)
    prices = parse_catalogue((fetch or _fetch_json)(MODELS_URL))
    if not prices:
        raise ValueError("price catalogue has no usable models; snapshot not written")
    snapshot = {
        "fetched_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "models": {
            model_id: {"input_per_mtok": p.input_per_mtok, "output_per_mtok": p.output_per_mtok}
            for model_id, p in sorted(prices.items())
        },
    }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return len(prices)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args != ["refresh"]:
        print("usage: python -m rsi_kit.prices refresh", file=sys.stderr)
        return 2
    count = refresh_prices()
    print(f"wrote {count} model prices to {rsi_root() / PRICES_FILENAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
