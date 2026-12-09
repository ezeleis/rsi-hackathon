import dataclasses
import json
import pathlib

import pytest

from rsi_kit import config
from rsi_kit.config import SpendPolicy, load_env, load_policy, rsi_root

POLICY_JSON = {
    "_comment": "ignored",
    "confirmed": False,
    "phase": 0,
    "caps_usd": {
        "total": 100.0,
        "phase1_total": 10.0,
        "phase1_per_project": 2.0,
        "projects": {"p1_seven_coaches": 25.0},
    },
    "price_ceiling_per_mtok": {"input": 0.5, "output": 1.5},
    "named_models": ["vendor/big-model"],
}


def test_rsi_root_uses_env_when_set(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_ROOT", str(tmp_path))
    assert rsi_root() == tmp_path


def test_rsi_root_finds_parent_with_spend_policy(monkeypatch):
    monkeypatch.delenv("RSI_ROOT", raising=False)
    root = rsi_root()
    assert (root / "spend-policy.json").is_file()
    assert root in pathlib.Path(config.__file__).resolve().parents


def test_load_env_parses_quotes_and_comments(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# a comment\n"
        "\n"
        "PLAIN=abc\n"
        'DOUBLE="d q"\n'
        "SINGLE='s q'\n"
        "  SPACED = padded  \n"
        "WITH_EQUALS=a=b\n"
        "not a key value line\n",
        encoding="utf-8",
    )
    assert load_env(env_file) == {
        "PLAIN": "abc",
        "DOUBLE": "d q",
        "SINGLE": "s q",
        "SPACED": "padded",
        "WITH_EQUALS": "a=b",
    }


def test_load_env_missing_file_returns_empty(tmp_path):
    assert load_env(tmp_path / "nope.env") == {}


def test_load_env_default_path_is_under_root(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_ROOT", str(tmp_path))
    (tmp_path / "AI-Alignment").mkdir()
    (tmp_path / "AI-Alignment" / ".env").write_text("K=v\n", encoding="utf-8")
    assert load_env() == {"K": "v"}


def test_load_policy_parses_real_file_shape(tmp_path):
    path = tmp_path / "spend-policy.json"
    path.write_text(json.dumps(POLICY_JSON), encoding="utf-8")
    assert load_policy(path) == SpendPolicy(
        confirmed=False,
        phase=0,
        cap_total=100.0,
        cap_phase1_total=10.0,
        cap_phase1_per_project=2.0,
        project_caps={"p1_seven_coaches": 25.0},
        ceiling_in=0.5,
        ceiling_out=1.5,
        named_models=("vendor/big-model",),
    )


def test_load_policy_default_path_is_under_root(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_ROOT", str(tmp_path))
    (tmp_path / "spend-policy.json").write_text(json.dumps(POLICY_JSON), encoding="utf-8")
    assert load_policy().cap_total == 100.0


def test_load_policy_confirmed_must_be_literal_true(tmp_path):
    path = tmp_path / "spend-policy.json"
    path.write_text(json.dumps({**POLICY_JSON, "confirmed": "false"}), encoding="utf-8")
    assert load_policy(path).confirmed is False


def test_spend_policy_is_frozen(tmp_path):
    path = tmp_path / "spend-policy.json"
    path.write_text(json.dumps(POLICY_JSON), encoding="utf-8")
    policy = load_policy(path)
    with pytest.raises(dataclasses.FrozenInstanceError):
        policy.phase = 2  # type: ignore[misc]


def test_load_policy_missing_caps_raises(tmp_path):
    path = tmp_path / "spend-policy.json"
    path.write_text(json.dumps({"confirmed": True, "phase": 1}), encoding="utf-8")
    with pytest.raises(KeyError):
        load_policy(path)
