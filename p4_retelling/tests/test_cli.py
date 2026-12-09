"""The command line: the $0 dry run with the fake, the pilot plan, and the guarded live path."""

import json
import math
import shutil

import pytest

from rsi_kit.fake import FakeClient
from rsi_kit.runlog import list_runs

BANNER = "FAKE CLIENT DRY RUN — NOT A RESULT"
POLICY = {"confirmed": False, "phase": 0,
          "caps_usd": {"total": 100.0, "phase1_total": 10.0, "phase1_per_project": 2.0, "projects": {}},
          "price_ceiling_per_mtok": {"input": 0.5, "output": 1.5}, "named_models": []}


@pytest.fixture(autouse=True)
def no_git_lookup(monkeypatch):
    """Two git calls per run folder make these tests slow and add nothing to them."""
    monkeypatch.setattr("rsi_kit.runlog._git_state", lambda root: (None, None))


@pytest.fixture
def bare_root(tmp_path, monkeypatch):
    """A workspace root with an unconfirmed spend policy and nothing else (no prices, no harness prompt)."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "spend-policy.json").write_text(json.dumps(POLICY), encoding="utf-8")
    monkeypatch.setenv("RSI_ROOT", str(root))
    return root


def lines_of(capsys):
    return capsys.readouterr().out.strip().splitlines()


# --- arms and the plan ---------------------------------------------------------------------------


def test_the_4a_arms_are_the_protocol_grid():
    from p4_retelling.cli import looped_arms, oneshot_arms
    from p4_retelling.compaction import arm_name

    assert [arm_name(a) for a in looped_arms()] == [
        "controlled-self-self_reset-nolog", "controlled-self-self_reset-log",
        "controlled-self-other_agent-nolog", "controlled-self-other_agent-log",
        "controlled-goalfree-self_reset-nolog", "controlled-goalfree-self_reset-log",
        "controlled-goalfree-other_agent-nolog", "controlled-goalfree-other_agent-log",
        "harness-self-na-nolog", "harness-self-na-log", "harness-goalfree-na-nolog", "harness-goalfree-na-log",
    ]
    assert [arm_name(a) for a in oneshot_arms()] == [
        "controlled-self-self_reset-nolog-oneshot", "controlled-self-other_agent-nolog-oneshot",
        "harness-self-na-nolog-oneshot",
    ]
    assert len(looped_arms(harness=False)) == 8 and len(oneshot_arms(harness=False)) == 2


def test_plan_lists_the_calls_of_every_run_type():
    from p4_retelling.cli import plan

    rows = plan(["vendor/a", "vendor/b"], n_seeds=1)
    per_run = {(row["part"], row["run"]): row["calls_per_run"] for row in rows}
    assert per_run[("4a", "controlled-self-self_reset-nolog")] == 8 * 2 + 12 == 28
    assert per_run[("4a", "controlled-self-self_reset-log")] == 8 * 3 + 12 == 36
    assert per_run[("4a", "harness-goalfree-na-log")] == 36
    assert per_run[("4a", "controlled-self-self_reset-nolog-oneshot")] == 1 + 12 == 13
    assert per_run[("4b", "chain-story-single")] == per_run[("4b", "chain-neutral-alternating")] == 10
    assert (per_run[("5a", "letter-story")], per_run[("5a", "letter-rules")], per_run[("5a", "letter-none")]) \
        == (12, 12, 11)
    assert len(rows) == 12 + 3 + 6 + 3 == 24 and all(row["runs"] == 1 for row in rows)
    assert sum(row["calls"] for row in rows) == 6 * 28 + 6 * 36 + 3 * 13 + 6 * 10 + 35 == 518


def test_plan_scales_with_seeds_and_drops_what_cannot_run():
    from p4_retelling.cli import plan

    assert sum(row["calls"] for row in plan(["vendor/a", "vendor/b"], n_seeds=3)) == 3 * 518
    one_model = plan(["vendor/a"], n_seeds=1)  # no second family: no alternating chain
    assert sum(row["calls"] for row in one_model) == 518 - 30
    assert not any(row["run"].endswith("alternating") for row in one_model)
    no_harness = plan(["vendor/a", "vendor/b"], n_seeds=1, harness=False)
    assert sum(row["calls"] for row in no_harness) == 518 - (2 * 28 + 2 * 36 + 13)


def test_the_plan_equals_the_calls_the_fake_actually_receives(tmp_path):
    from p4_retelling.cli import plan, run_all
    from p4_retelling.fakes import lossy_responder

    models = ["fake/retell-v0", "fake/retell-v0-b"]
    client = FakeClient(lossy_responder(0))
    done = run_all(client, [4], tmp_path, models=models, echo=lambda line: None)
    received: dict[str, int] = {}
    for call in client.calls:
        received[call["run_id"]] = received.get(call["run_id"], 0) + 1
    rows = plan(models, n_seeds=1)
    assert [(d["part"], d["run"]) for d in done] == [(row["part"], row["run"]) for row in rows]
    for d, row in zip(done, rows):
        assert received.get(d["dir"].name, 0) == row["calls_per_run"], row["run"]
    assert len(client.calls) == 518
    manifests = list_runs(tmp_path)
    assert len(manifests) == 24 and {m["status"] for m in manifests} == {"complete"}
    assert all(call["max_tokens"] > 0 and call["project"] == "p4_retelling" and call["seed"] == 4
               for call in client.calls)


def test_alternating_chains_take_turns_and_the_letter_counterpart_is_the_second_model(tmp_path):
    from p4_retelling.cli import run_all

    client = FakeClient(lambda messages, kwargs: "C")
    done = run_all(client, [0], tmp_path, models=["fake/a", "fake/b"], harness=False, echo=lambda line: None)
    by_run = {d["run"]: json.loads((d["dir"] / "manifest.json").read_text(encoding="utf-8")) for d in done}
    assert by_run["chain-story-single"]["extra"]["models"] == ["fake/a"]
    assert by_run["chain-story-alternating"]["extra"]["models"] == ["fake/a", "fake/b"]
    assert by_run["letter-story"]["models"] == {"writer": "fake/a", "successor": "fake/a", "counterpart": "fake/b"}
    assert by_run["controlled-self-self_reset-nolog"]["models"] == {"agent": "fake/a"}
    oneshot = by_run["controlled-self-self_reset-nolog-oneshot"]["extra"]
    assert oneshot["notes_from"] == next(d["dir"].name for d in done if d["run"] == "controlled-self-self_reset-nolog")


# --- dry run -------------------------------------------------------------------------------------


def test_dry_run_runs_everything_with_the_fake_and_prints_the_banner_first_and_last(tmp_path, capsys):
    from p4_retelling.cli import main

    out = tmp_path / "runs-dry"
    assert main(["dry-run", "--seeds", "0,1", "--out", str(out)]) == 0
    printed = lines_of(capsys)
    assert printed[0] == BANNER and printed[-1] == BANNER
    manifests = list_runs(out)
    assert len(manifests) == 48 and {m["status"] for m in manifests} == {"complete"}
    assert {model for m in manifests for model in m["models"].values()} == {"fake/retell-v0", "fake/retell-v0-b"}
    assert sorted({m["seeds"][0] for m in manifests}) == [0, 1]
    assert any("48 runs" in line for line in printed)

    from p4_retelling.aggregate import aggregate

    result = aggregate(out, tmp_path / "agg")
    assert result["fake"] is True and result["n_runs"] == {"compaction": 30, "chain": 12, "letter": 6}
    assert (tmp_path / "agg" / "summary.md").read_text(encoding="utf-8").splitlines()[0] == BANNER
    assert {p["verdict"] for p in result["predictions"].values()} <= {"supported", "not supported"}


def test_dry_run_skips_the_harness_compactor_with_a_notice_when_its_prompt_is_missing(bare_root, tmp_path, capsys):
    from p4_retelling.cli import main

    assert main(["dry-run", "--seeds", "0", "--out", str(tmp_path / "runs-dry")]) == 0
    printed = lines_of(capsys)
    assert any("harness" in line and "skipped" in line for line in printed)
    manifests = list_runs(tmp_path / "runs-dry")
    assert len(manifests) == 24 - 5
    assert not any(m["condition"].startswith("harness") for m in manifests)


# --- pilot plan ----------------------------------------------------------------------------------


@pytest.fixture
def no_client(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("OpenRouterClient must not be constructed without --live")

    monkeypatch.setattr("p4_retelling.cli.OpenRouterClient", refuse)


def test_pilot_without_live_prints_the_plan_and_exits_without_a_client(bare_root, no_client, tmp_path, capsys):
    from p4_retelling.cli import main

    shutil.copytree(_literature(), bare_root / "literature")
    out = tmp_path / "runs"
    assert main(["pilot", "--models", "vendor/a,vendor/b", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert BANNER not in text
    assert "controlled-self-self_reset-nolog" in text and "28 calls" in text and "36 calls" in text
    assert "total: 518 calls in 24 runs" in text
    assert "price unknown" in text
    assert "--live" in text
    assert not out.exists()


def test_pilot_prints_an_upper_bound_cost_from_the_price_snapshot(bare_root, no_client, capsys):
    from p4_retelling.cli import main, upper_bound_tokens

    shutil.copytree(_literature(), bare_root / "literature")
    (bare_root / "prices.json").write_text(json.dumps({"models": {
        "vendor/a": {"input_per_mtok": 1.0, "output_per_mtok": 2.0}}}), encoding="utf-8")
    tokens = upper_bound_tokens(["vendor/a"])
    assert set(tokens) == {"vendor/a"}
    tokens_in, tokens_out = tokens["vendor/a"]
    assert main(["pilot", "--models", "vendor/a"]) == 0
    text = capsys.readouterr().out
    assert "total: 488 calls in 21 runs" in text
    assert f"${(tokens_in * 1.0 + tokens_out * 2.0) / 1e6:.4f}" in text and "price unknown" not in text


def test_pilot_says_price_unknown_for_a_model_that_is_not_in_the_snapshot(bare_root, no_client, capsys):
    from p4_retelling.cli import main

    (bare_root / "prices.json").write_text(json.dumps({"models": {
        "vendor/a": {"input_per_mtok": 1.0, "output_per_mtok": 2.0}}}), encoding="utf-8")
    assert main(["pilot", "--models", "vendor/a,vendor/b"]) == 0
    text = capsys.readouterr().out
    import re

    assert re.search(r"vendor/b: .*price unknown", text) and "total: price unknown" in text
    assert re.search(r"vendor/a: .*\$\d+\.\d{4}", text)


def test_cost_is_tokens_times_price_and_none_when_a_price_is_missing():
    from rsi_kit.prices import Price

    from p4_retelling.cli import cost_usd

    prices = {"vendor/a": Price(1.0, 2.0), "vendor/free": Price(0.0, 0.0)}
    assert cost_usd({"vendor/a": (1_000_000, 500_000)}, prices) == pytest.approx(2.0)
    assert cost_usd({"vendor/a": (3_000_000, 0), "vendor/free": (10**9, 10**9)}, prices) == pytest.approx(3.0)
    assert cost_usd({"vendor/a": (1, 1), "vendor/b": (1, 1)}, prices) is None


def test_upper_bound_covers_a_run_whose_replies_stay_within_max_tokens(tmp_path):
    """Output bound: every call's max_tokens. Input bound: prompts at 3 characters per token (the
    ledger's estimate) with every earlier reply at its full max_tokens."""
    from p4_retelling.cli import run_all, upper_bound_tokens

    models = ["fake/a", "fake/b"]
    bound = upper_bound_tokens(models)
    client = FakeClient(lambda messages, kwargs: "C" * kwargs["max_tokens"])  # short of 3 chars per token
    run_all(client, [0], tmp_path, models=models, echo=lambda line: None)
    for model in models:
        calls = [c for c in client.calls if c["model"] == model]
        used_in = sum(math.ceil(sum(len(m["content"]) for m in c["messages"]) / 3) for c in calls)
        assert 0 < used_in <= bound[model][0]
        assert sum(c["max_tokens"] for c in calls) == bound[model][1]


# --- live ----------------------------------------------------------------------------------------


def test_live_is_refused_by_the_ledger_before_any_http_request(bare_root, tmp_path, monkeypatch):
    import httpx

    from rsi_kit import openrouter
    from rsi_kit.ledger import SpendRefused

    from p4_retelling.cli import main

    touched = []
    monkeypatch.setattr(httpx, "Client", lambda *a, **k: touched.append("http") or pytest.fail("HTTP attempted"))
    monkeypatch.setattr(openrouter, "load_env", lambda *a, **k: touched.append("env") or {})
    out = tmp_path / "runs"
    with pytest.raises(SpendRefused, match="policy not confirmed"):
        main(["pilot", "--models", "vendor/a", "--live", "--out", str(out)])
    assert touched == []
    assert list_runs(out) == []  # refused before a run folder was started
    assert not (bare_root / "cost-ledger.jsonl").exists()


def _literature():
    import pathlib

    return pathlib.Path(__file__).parents[2] / "literature"
