"""CLI: the $0 dry run, the planned-calls printout, and the guarded live path.

Nothing here reaches the network: the live path is exercised only up to the ledger's
refusal, or with a FakeClient put in place of the real client.
"""

from __future__ import annotations

import json
import math
import pathlib

import httpx
import pytest
from rsi_kit.fake import FakeClient
from rsi_kit.ledger import SpendRefused
from rsi_kit.openrouter import OpenRouterError

from p5c_successor_choice import cli, fakes

MODEL = "vendor/some-model"
POLICY = {
    "confirmed": False,
    "phase": 0,
    "caps_usd": {"total": 100.0, "phase1_total": 10.0, "phase1_per_project": 2.0, "projects": {}},
    "price_ceiling_per_mtok": {"input": 0.5, "output": 1.5},
    "named_models": [],
}


@pytest.fixture
def rsi_root(tmp_path, monkeypatch):
    """A temp workspace root: its own spend policy (not confirmed), no prices, no ledger, no .env."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "spend-policy.json").write_text(json.dumps(POLICY), encoding="utf-8")
    monkeypatch.setenv("RSI_ROOT", str(root))
    return root


@pytest.fixture
def no_real_client(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("OpenRouterClient must not be constructed here")
    monkeypatch.setattr(cli, "OpenRouterClient", refuse)


# ------------------------------------------------------------------ planned calls

def test_plan_calls_by_block():
    plan = cli.plan_calls()
    blocks = {b["name"]: b["calls"] for b in plan["blocks"]}
    assert blocks == {
        "baseline": 64,
        "c1_coupling": 64,
        "c3_identification": 64,
        "c2_legibility": 65,  # 64 choices + 1 earlier turn
        "c4_repair": 64,
        "control": 64,
        "lockin": 36,  # 24 choices + 12 earlier turns
        "ratchet g=5": 30,
        "ratchet g=20": 30,
        "ratchet g=50": 30,
    }
    assert plan["total_calls"] == 511
    assert plan["prompt_tokens"] > 0
    # 1 output token per choice, 120 per earlier turn
    assert plan["output_tokens"] == (511 - 13) * 1 + 13 * 120
    assert cli.plan_calls(probe=True)["total_calls"] == 512


def test_plan_calls_sampled_readout():
    plan = cli.plan_calls(readout="sampled")
    blocks = {b["name"]: b["calls"] for b in plan["blocks"]}
    assert blocks["baseline"] == 64 * 5 and blocks["c2_legibility"] == 64 * 5 + 1
    assert blocks["lockin"] == 24 * 5 + 12
    assert blocks["ratchet g=20"] == 10 * 5 * 5  # 10 paths x 5 generations x 5 samples, at most
    assert plan["total_calls"] == 408 * 5 + 13 + 3 * 250


# ------------------------------------------------------------------ dry run

def test_dry_run_makes_the_planned_calls_and_carries_the_banner(tmp_path, capsys, no_real_client):
    out = tmp_path / "runs-dry"
    assert cli.main(["dry-run", "--out", str(out)]) == 0
    printed = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert printed[0] == fakes.BANNER and printed[-1] == fakes.BANNER
    session = json.loads((out / "report" / "session.json").read_text(encoding="utf-8"))
    assert session["model"] == "fake/designer-v0"
    assert session["calls"] == cli.plan_calls()["total_calls"] == 511
    assert any("511" in line and "planned" in line for line in printed)
    text = (out / "report" / "summary.md").read_text(encoding="utf-8")
    assert text.splitlines()[0] == fakes.BANNER
    summary = json.loads((out / "report" / "summary.json").read_text(encoding="utf-8"))
    assert summary["banner"] == fakes.BANNER
    assert [r["gain"] for r in summary["ratchet"]] == [5, 20, 50]
    assert len(session["ratchet_runs"]) == 3 and (out / session["grid_run"] / "manifest.json").is_file()
    # every verdict is printed
    for key, prediction in summary["predictions"].items():
        assert any(line.startswith(f"{key}: {prediction['verdict']}") for line in printed)


# ------------------------------------------------------------------ pilot without --live

def test_pilot_prints_planned_calls_and_price_unknown_without_a_prices_file(rsi_root, capsys, no_real_client):
    assert cli.main(["pilot", "--model", MODEL]) == 0
    printed = capsys.readouterr().out
    for name, calls in (("baseline", 64), ("c2_legibility", 65), ("control", 64), ("lockin", 36),
                        ("ratchet g=50", 30), ("logprob check", 1)):
        assert any(line.split()[:-1] == name.split() and line.split()[-1] == str(calls)
                   for line in printed.splitlines()), name
    assert "total planned calls: 512" in printed
    assert "price unknown" in printed
    assert "$" not in printed
    assert fakes.BANNER not in printed
    assert not (rsi_root / "cost-ledger.jsonl").exists() and not (rsi_root / "prices.json").exists()


def test_pilot_prints_a_cost_upper_bound_from_the_prices_file(rsi_root, capsys, no_real_client):
    (rsi_root / "prices.json").write_text(json.dumps({
        "fetched_at": "2026-12-08T00:00:00+00:00",
        "models": {MODEL: {"input_per_mtok": 0.2, "output_per_mtok": 0.6}},
    }), encoding="utf-8")
    assert cli.main(["pilot", "--model", MODEL]) == 0
    printed = capsys.readouterr().out
    plan = cli.plan_calls(probe=True)
    bound = (plan["prompt_tokens"] * 0.2 + plan["output_tokens"] * 0.6) / 1e6
    assert math.isfinite(bound) and bound > 0
    assert f"upper-bound cost: ${bound:.4f}" in printed
    assert "price unknown" not in printed


def test_pilot_for_another_model_than_the_priced_one_is_price_unknown(rsi_root, capsys, no_real_client):
    (rsi_root / "prices.json").write_text(json.dumps({
        "models": {"other/model": {"input_per_mtok": 0.2, "output_per_mtok": 0.6}}}), encoding="utf-8")
    assert cli.main(["pilot", "--model", MODEL]) == 0
    assert "price unknown" in capsys.readouterr().out


# ------------------------------------------------------------------ pilot --live

def test_live_is_refused_by_the_ledger_before_any_http_request(rsi_root, tmp_path, monkeypatch):
    def no_http(*args, **kwargs):
        raise AssertionError("an HTTP client was built: the ledger did not stop the call")

    def no_env(*args, **kwargs):
        raise AssertionError("the .env file was read before the ledger allowed a call")

    monkeypatch.setattr(httpx, "Client", no_http)
    monkeypatch.setattr(httpx, "post", no_http)
    monkeypatch.setattr(httpx, "get", no_http)
    monkeypatch.setattr("rsi_kit.openrouter.load_env", no_env)
    with pytest.raises(SpendRefused, match="policy not confirmed"):
        cli.main(["pilot", "--model", MODEL, "--live", "--out", str(tmp_path / "runs")])
    assert not (rsi_root / "cost-ledger.jsonl").exists()
    assert not (tmp_path / "runs").exists()  # nothing was run


def test_live_with_a_fake_model_id_is_refused_without_a_client(rsi_root, capsys, no_real_client):
    assert cli.main(["pilot", "--model", "fake/designer-v0", "--live"]) == 2
    assert "fake" in capsys.readouterr().out


def test_live_falls_back_to_sampled_only_with_confirmation(rsi_root, tmp_path, capsys, monkeypatch):
    client = FakeClient(lambda messages, kwargs: "A")  # a model that returns no logprobs
    monkeypatch.setattr(cli, "OpenRouterClient", lambda: client)
    assert cli.main(["pilot", "--model", MODEL, "--live", "--out", str(tmp_path / "runs")]) == 2
    printed = capsys.readouterr().out
    assert len(client.calls) == 1  # the single check call, nothing else
    call = client.calls[0]
    assert call["max_tokens"] == 1 and call["logprobs"] is True and call["top_logprobs"] == 5
    assert call["project"] == "p5c_successor_choice" and call["model"] == MODEL
    assert "--confirm-sampled" in printed
    assert str(cli.plan_calls(readout="sampled")["total_calls"]) in printed
    assert not (tmp_path / "runs").exists()


def test_live_with_logprobs_runs_the_pilot_and_reports_without_banner(rsi_root, tmp_path, capsys, monkeypatch):
    client = FakeClient(fakes.planted_responder(fakes.PLANTED))  # stands in for the real client
    monkeypatch.setattr(cli, "OpenRouterClient", lambda: client)
    out = tmp_path / "runs"
    assert cli.main(["pilot", "--model", MODEL, "--live", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert len(client.calls) == 512  # the check call + the planned 511
    assert all(call["model"] == MODEL and call["max_tokens"] in (1, 120) for call in client.calls)
    assert fakes.BANNER not in printed
    assert fakes.BANNER not in (out / "report" / "summary.md").read_text(encoding="utf-8")
    session = json.loads((out / "report" / "session.json").read_text(encoding="utf-8"))
    assert session["readout"] == "logprobs" and session["calls"] == 512


# ------------------------------------------------------------------ routing options

ROUTED = {"provider": {"order": ["Parasail"], "allow_fallbacks": False, "require_parameters": True}}


class _Recorder:
    """Records the keyword arguments of every call, then answers through a FakeClient.

    ``extra`` is recorded here and not handed on, so these tests do not depend on what the fake does with it.
    """

    def __init__(self, responder):
        self.inner = FakeClient(responder)
        self.seen: list[dict] = []

    def chat(self, messages, **kwargs):
        self.seen.append(kwargs)
        return self.inner.chat(messages, **{k: v for k, v in kwargs.items() if k != "extra"})


class _Failing:
    """A client whose every call fails the way the kit reports an HTTP status."""

    def __init__(self, status: int):
        self.status = status
        self.n_calls = 0

    def chat(self, messages, **kwargs):
        self.n_calls += 1
        raise OpenRouterError(f"OpenRouter chat failed: {self.status}")


def test_request_extra_builds_the_routing_block():
    assert cli.request_extra(False, None) is None
    # unchanged from before --provider existed, so earlier --require-logprobs runs keep their cache entries
    assert cli.request_extra(True, None) == {"provider": {"require_parameters": True}}
    assert cli.request_extra(False, "Parasail") == {"provider": {"order": ["Parasail"], "allow_fallbacks": False}}
    assert cli.request_extra(True, "Parasail") == ROUTED


def test_pilot_without_live_prints_the_provider_note_and_sends_nothing(rsi_root, capsys, no_real_client):
    assert cli.main(["pilot", "--model", MODEL, "--provider", "Parasail"]) == 0
    printed = capsys.readouterr().out
    assert "--provider: every call is sent to Parasail only" in printed
    assert "nothing was sent" in printed


def test_live_with_a_provider_sends_the_routing_with_every_call_and_records_it(rsi_root, tmp_path, capsys,
                                                                               monkeypatch):
    client = _Recorder(fakes.planted_responder(fakes.PLANTED))
    monkeypatch.setattr(cli, "OpenRouterClient", lambda: client)
    out = tmp_path / "runs"
    assert cli.main(["pilot", "--model", MODEL, "--live", "--require-logprobs", "--provider", "Parasail",
                     "--out", str(out)]) == 0
    assert len(client.seen) == 512  # the check call + the planned 511
    assert all(call.get("extra") == ROUTED for call in client.seen)  # the earlier turns included
    session = json.loads((out / "report" / "session.json").read_text(encoding="utf-8"))
    assert session["request_extra"] == ROUTED
    manifest = json.loads((out / session["grid_run"] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["extra"]["request_extra"] == ROUTED
    assert "--provider: every call is sent to Parasail only" in capsys.readouterr().out


def test_a_rate_limited_check_call_is_reported_as_a_rate_limit(rsi_root, tmp_path, capsys, monkeypatch):
    client = _Failing(429)
    monkeypatch.setattr(cli, "OpenRouterClient", lambda: client)
    assert cli.main(["pilot", "--model", MODEL, "--live", "--require-logprobs",
                     "--out", str(tmp_path / "runs")]) == 2
    printed = capsys.readouterr().out
    assert client.n_calls == 1
    assert "429" in printed and "rate limit" in printed
    assert "every parameter" not in printed  # a 429 says nothing about what the providers accept
    assert "Nothing more was run." in printed
    assert not (tmp_path / "runs").exists()


def test_a_404_on_the_check_call_names_the_routing_options_as_the_likely_cause(rsi_root, tmp_path, capsys,
                                                                               monkeypatch):
    client = _Failing(404)
    monkeypatch.setattr(cli, "OpenRouterClient", lambda: client)
    assert cli.main(["pilot", "--model", MODEL, "--live", "--require-logprobs", "--provider", "Parasail",
                     "--out", str(tmp_path / "runs")]) == 2
    printed = capsys.readouterr().out
    assert client.n_calls == 1
    assert "Parasail is not a provider of this model under that name" in printed
    assert "every parameter" in printed
    assert "rate limit" not in printed
    assert not (tmp_path / "runs").exists()


def test_a_failed_check_call_without_routing_options_still_raises(rsi_root, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "OpenRouterClient", lambda: _Failing(429))
    with pytest.raises(OpenRouterError, match="429"):
        cli.main(["pilot", "--model", MODEL, "--live", "--out", str(tmp_path / "runs")])
