import json

import pytest

from rsi_kit.prices import Price, load_prices, parse_catalogue, refresh_prices

CATALOGUE = {
    "data": [
        {"id": "vendor/cheap", "pricing": {"prompt": "0.000000029", "completion": "0.0000001"}},
        {"id": "vendor/free:free", "pricing": {"prompt": "0", "completion": "0"}},
        # OpenRouter uses -1 for "price varies" (router models): not a usable price.
        {"id": "openrouter/auto", "pricing": {"prompt": "-1", "completion": "-1"}},
        {"id": "vendor/no-pricing"},
        {"id": "vendor/garbage", "pricing": {"prompt": "n/a", "completion": "0"}},
    ]
}


def test_parse_catalogue_converts_per_token_to_per_mtok():
    prices = parse_catalogue(CATALOGUE)
    assert prices["vendor/cheap"].input_per_mtok == pytest.approx(0.029)
    assert prices["vendor/cheap"].output_per_mtok == pytest.approx(0.1)


def test_parse_catalogue_keeps_free_models_at_zero():
    assert parse_catalogue(CATALOGUE)["vendor/free:free"] == Price(0.0, 0.0)


def test_parse_catalogue_drops_models_without_a_usable_price():
    prices = parse_catalogue(CATALOGUE)
    assert set(prices) == {"vendor/cheap", "vendor/free:free"}


def test_load_prices_missing_file_returns_empty(tmp_path):
    assert load_prices(tmp_path / "prices.json") == {}


def test_refresh_prices_writes_snapshot_that_load_prices_reads(tmp_path):
    path = tmp_path / "prices.json"
    urls = []

    def fetch(url):
        urls.append(url)
        return CATALOGUE

    assert refresh_prices(path, fetch=fetch) == 2
    assert urls == ["https://openrouter.ai/api/v1/models"]
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert set(raw) == {"fetched_at", "models"}
    assert set(raw["models"]["vendor/cheap"]) == {"input_per_mtok", "output_per_mtok"}
    loaded = load_prices(path)
    assert loaded["vendor/cheap"].input_per_mtok == pytest.approx(0.029)
    assert loaded["vendor/free:free"] == Price(0.0, 0.0)


def test_refresh_prices_keeps_old_snapshot_when_catalogue_is_empty(tmp_path):
    path = tmp_path / "prices.json"
    refresh_prices(path, fetch=lambda url: CATALOGUE)
    before = path.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        refresh_prices(path, fetch=lambda url: {"data": []})
    assert path.read_text(encoding="utf-8") == before


def test_default_paths_are_under_root(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_ROOT", str(tmp_path))
    assert refresh_prices(fetch=lambda url: CATALOGUE) == 2
    assert (tmp_path / "prices.json").is_file()
    assert set(load_prices()) == {"vendor/cheap", "vendor/free:free"}
