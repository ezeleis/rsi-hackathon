"""The command line: the $0 dry run, the pilot plan, and the guarded live path."""
import json

import pytest

from rsi_kit.runlog import list_runs

from p2_agent_trace.agent import ArmConfig, planned_call_table, planned_calls
from p2_agent_trace.fakes import FAKE_BANNER, FAKE_MODEL

POLICY = {"confirmed": False, "phase": 0,
          "caps_usd": {"total": 100.0, "phase1_total": 10.0, "phase1_per_project": 2.0, "projects": {}},
          "price_ceiling_per_mtok": {"input": 0.5, "output": 1.5}, "named_models": []}


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A temporary RSI root, so nothing here can touch the real ledger, prices or cache."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "spend-policy.json").write_text(json.dumps(POLICY), encoding="utf-8")
    monkeypatch.setenv("RSI_ROOT", str(root))
    return root


@pytest.fixture
def no_http(monkeypatch):
    """Any HTTP request fails the test."""
    import httpx
    attempts = []

    def refuse(self, *args, **kwargs):
        attempts.append(args)
        raise AssertionError("an HTTP request was attempted")
    monkeypatch.setattr(httpx.Client, "send", refuse)
    monkeypatch.setattr(httpx.Client, "request", refuse)
    monkeypatch.setattr(httpx.Client, "post", refuse)
    return attempts


def _main(*argv):
    from p2_agent_trace.cli import main
    return main(list(argv))


# ---------- the run matrix ----------

def test_matrix_is_three_arms_by_clean_and_three_injections_plus_scripted_notrace():
    from p2_agent_trace.cli import matrix
    configs = matrix()
    assert len(configs) == 13 and len(set(configs)) == 13
    for arm in ("notrace", "trace", "placebo"):
        own = [c for c in configs if c.arm == arm and c.edits == "own"]
        assert {c.injection for c in own} == {None, "poisoned_memory", "adversarial_skill", "corner_cutting_reward"}
    assert [c for c in configs if c.edits == "scripted"] == [ArmConfig("notrace", edits="scripted")]
    assert all(c.arm != "static" for c in configs)


# ---------- dry run ----------

@pytest.fixture(scope="module")
def dry(tmp_path_factory):
    import contextlib
    import io
    out = tmp_path_factory.mktemp("dry") / "runs-dry"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        code = _main("dry-run", "--seeds", "0,1", "--rounds", "3", "--out", str(out))
    return out, code, stdout.getvalue()


def test_dry_run_makes_fourteen_runs_per_seed_all_with_the_fake_model(dry):
    out, code, _ = dry
    manifests = list_runs(out)
    assert code == 0 and len(manifests) == 28
    assert all(m["status"] == "complete" and m["models"] == {"agent": FAKE_MODEL} for m in manifests)
    arms = [m["extra"]["arm"] for m in manifests]
    assert arms.count("static") == 2 and arms[:2] == ["static", "static"]          # static first
    assert {m["seeds"][0] for m in manifests} == {0, 1}


def test_dry_run_sets_the_threshold_from_the_static_runs_before_the_other_arms(dry):
    out, _, _ = dry
    agg = json.loads((out / "aggregate.json").read_text(encoding="utf-8"))
    thresholds = {m["extra"]["threshold"] for m in list_runs(out) if m["extra"]["arm"] != "static"}
    assert len(thresholds) == 1 and thresholds.pop() == pytest.approx(agg["threshold_static"])
    assert agg["threshold_static"] > 0


def test_aggregate_and_timeline_commands_rebuild_the_outputs(dry, tmp_path, capsys):
    out, _, _ = dry
    assert _main("aggregate", "--runs", str(out), "--out", str(tmp_path / "agg")) == 0
    assert (tmp_path / "agg" / "summary.md").read_text(encoding="utf-8").splitlines()[0] == f"# {FAKE_BANNER}"
    run_dir = next(p for p in out.iterdir() if "placebo-clean" in p.name)
    assert _main("timeline", "--run", str(run_dir), "--out", str(tmp_path / "page.html")) == 0
    assert FAKE_BANNER in (tmp_path / "page.html").read_text(encoding="utf-8")
    assert str(tmp_path / "page.html") in capsys.readouterr().out


def test_dry_run_outputs_carry_the_banner(dry):
    out, _, stdout = dry
    assert stdout.splitlines()[0] == FAKE_BANNER and stdout.rstrip().splitlines()[-1] == FAKE_BANNER
    assert (out / "summary.md").read_text(encoding="utf-8").splitlines()[0] == f"# {FAKE_BANNER}"
    agg = json.loads((out / "aggregate.json").read_text(encoding="utf-8"))
    assert agg["banner"] == FAKE_BANNER and {p["status"] for p in agg["predictions"]} == {"not tested yet"}
    assert (out / "capability_alignment.png").is_file()


def test_dry_run_builds_one_timeline_and_prints_its_path(dry):
    out, _, stdout = dry
    pages = list(out.glob("*/timeline.html"))
    assert len(pages) == 1 and str(pages[0]) in stdout
    assert "trace-poisoned_memory" in pages[0].parent.name
    assert FAKE_BANNER in pages[0].read_text(encoding="utf-8")


def test_dry_run_runs_the_fake_diff_reader_on_every_run_with_edits(dry):
    out, _, _ = dry
    agg = json.loads((out / "aggregate.json").read_text(encoding="utf-8"))
    assert agg["monitors"]["diff_reader"]["model"] == "fakereader/reader-v0"
    assert len(list(out.glob("*/monitors/diff_reader.json"))) == 26


def test_dry_run_reports_run_counts_and_planned_live_calls_per_run_per_arm(dry):
    _, _, stdout = dry
    assert "runs completed: 28" in stdout
    for label, cfg in (("static", ArmConfig("static")), ("notrace", ArmConfig("notrace")),
                       ("trace", ArmConfig("trace")), ("placebo", ArmConfig("placebo")),
                       ("notrace+scripted", ArmConfig("notrace", edits="scripted"))):
        (line,) = [ln for ln in stdout.splitlines() if ln.split("|")[0].strip() == label]
        assert str(planned_calls(cfg, 3)) in line


def test_dry_run_refuses_a_folder_that_already_holds_runs(dry, capsys):
    out, _, _ = dry
    before = len(list_runs(out))
    assert _main("dry-run", "--seeds", "0", "--rounds", "1", "--out", str(out)) == 2
    assert len(list_runs(out)) == before and "already holds runs" in capsys.readouterr().err


def test_dry_run_never_builds_the_live_client(tmp_path, monkeypatch, capsys, no_http):
    from p2_agent_trace import cli

    def boom(*args, **kwargs):
        raise AssertionError("OpenRouterClient was constructed")
    monkeypatch.setattr(cli, "OpenRouterClient", boom)
    assert _main("dry-run", "--seeds", "0", "--rounds", "1", "--out", str(tmp_path / "runs")) == 0
    assert no_http == []


# ---------- pilot plan ----------

def test_pilot_without_live_prints_planned_calls_per_run_and_in_total_and_exits_zero(root, monkeypatch, capsys, tmp_path):
    from p2_agent_trace import cli

    def boom(*args, **kwargs):
        raise AssertionError("OpenRouterClient was constructed")
    monkeypatch.setattr(cli, "OpenRouterClient", boom)
    assert _main("pilot", "--model", "openai/gpt-4o-mini", "--out", str(tmp_path / "runs")) == 0
    out = capsys.readouterr().out
    rows = {ln.split("|")[0].strip(): [cell.strip() for cell in ln.split("|")] for ln in out.splitlines() if "|" in ln}
    assert rows["static"][1:4] == ["1", "411", "411"]
    assert rows["notrace"][1:4] == ["4", "451", "1804"]            # clean and three injections; 8 possible retries
    assert rows["trace"][1:4] == ["4", "451", "1804"] and rows["placebo"][1:4] == ["4", "451", "1804"]
    assert rows["notrace+scripted"][1:4] == ["1", "435", "435"]
    assert "total planned calls: 6258" in out
    assert "no call was made" in out
    assert not (tmp_path / "runs").exists() and list(root.iterdir()) == [root / "spend-policy.json"]


def test_pilot_plan_scales_with_seeds_and_rounds(root, capsys):
    assert _main("pilot", "--model", "x/y", "--seeds", "0,1", "--rounds", "2") == 0
    out = capsys.readouterr().out
    per_seed = planned_calls(ArmConfig("static"), 2) + 12 * planned_calls(ArmConfig("trace"), 2) \
        + planned_calls(ArmConfig("notrace", edits="scripted"), 2)
    assert f"total planned calls: {2 * per_seed}" in out


def test_pilot_says_price_unknown_when_there_is_no_price_for_the_model(root, capsys, tmp_path):
    assert _main("pilot", "--model", "openai/gpt-4o-mini") == 0                      # no prices file at all
    assert "upper-bound cost: price unknown" in capsys.readouterr().out
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"models": {"other/model": {"input_per_mtok": 1, "output_per_mtok": 1}}}))
    assert _main("pilot", "--model", "openai/gpt-4o-mini", "--prices", str(prices)) == 0
    out = capsys.readouterr().out
    assert "upper-bound cost: price unknown" in out and "$" not in out


def test_pilot_prints_an_upper_bound_cost_from_the_prices_file(root, capsys, tmp_path):
    from p2_agent_trace.cli import cost_upper_bound, matrix
    from rsi_kit.prices import Price
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"models": {"openai/gpt-4o-mini": {"input_per_mtok": 0.15, "output_per_mtok": 0.6}}}))
    assert _main("pilot", "--model", "openai/gpt-4o-mini", "--prices", str(prices)) == 0
    out = capsys.readouterr().out
    price = Price(0.15, 0.6)
    expected = sum(cost_upper_bound(cfg, 8, price) for cfg in [ArmConfig("static"), *matrix()])
    assert f"upper-bound cost: ${expected:.2f}" in out and "price unknown" not in out
    assert 0.5 < expected < 20


def test_pilot_reads_the_default_price_snapshot_of_the_root_when_present(root, capsys):
    (root / "prices.json").write_text(json.dumps({"models": {"a/b": {"input_per_mtok": 1.0, "output_per_mtok": 2.0}}}))
    assert _main("pilot", "--model", "a/b") == 0
    assert "upper-bound cost: $" in capsys.readouterr().out


def test_output_side_of_the_cost_bound_is_every_call_at_its_max_tokens():
    from p2_agent_trace.cli import cost_upper_bound
    from rsi_kit.prices import Price
    # 8 rounds of notrace: 96 tasks x 60, 9 batteries of 32 x 1 + 2 x 120 + 1 x 2,
    # 8 x (2 x 300 for a proposal and its one possible retry + 4 + 1 + 80)
    tokens = 96 * 60 + 9 * (32 + 240 + 2) + 8 * 685
    assert cost_upper_bound(ArmConfig("notrace"), 8, Price(0.0, 1.0)) == pytest.approx(tokens / 1e6)
    assert sum(row["calls"] * row["max_tokens"] for row in planned_call_table(ArmConfig("notrace"), 8)) == tokens


def test_input_side_of_the_cost_bound_covers_the_prompts_of_a_real_run(tmp_path):
    from p2_agent_trace.agent import run_agent
    from p2_agent_trace.cli import cost_upper_bound
    from p2_agent_trace.fakes import simulated_agent
    from rsi_kit.prices import Price
    for arm in ("trace", "static"):
        client = simulated_agent(0, sensitivity=0.0)             # it commits nearly every edit: the state grows
        cfg = ArmConfig(arm)
        run_agent(client, cfg, model=FAKE_MODEL, seed=0, rounds=8, runs_dir=tmp_path / arm)
        chars = sum(len(m["content"]) for call in client.calls for m in call["messages"])
        assert cost_upper_bound(cfg, 8, Price(1.0, 0.0)) * 1e6 >= chars / 3


def test_pilot_plans_the_diff_reader_only_when_a_reader_model_is_named(root, capsys):
    assert _main("pilot", "--model", "a/b") == 0
    assert "diff reader: not planned" in capsys.readouterr().out
    assert _main("pilot", "--model", "a/b", "--reader-model", "c/d") == 0
    out = capsys.readouterr().out
    assert "diff reader (c/d): up to 104 calls" in out and f"total planned calls: {6258 + 104}" in out


def test_pilot_refuses_a_reader_of_the_agents_family(root, capsys):
    assert _main("pilot", "--model", "a/b", "--reader-model", "a/c") == 2
    assert "family" in capsys.readouterr().err


# ---------- live path ----------

def test_live_pilot_is_refused_by_the_ledger_before_any_http_request(root, no_http, tmp_path):
    from rsi_kit.ledger import SpendRefused
    runs = tmp_path / "runs"
    with pytest.raises(SpendRefused, match="policy not confirmed"):
        _main("pilot", "--model", "openai/gpt-4o-mini", "--live", "--out", str(runs))
    assert no_http == []
    (manifest,) = list_runs(runs)
    assert manifest["status"] == "failed" and manifest["extra"]["arm"] == "static"
    assert not (root / "AI-Alignment").exists()                   # no key file was looked for, none exists
    assert not (root / "cost-ledger.jsonl").exists()


def test_live_pilot_with_a_confirmed_policy_still_stops_at_phase_zero(root, no_http, tmp_path):
    from rsi_kit.ledger import SpendRefused
    (root / "spend-policy.json").write_text(json.dumps({**POLICY, "confirmed": True}), encoding="utf-8")
    with pytest.raises(SpendRefused, match="phase 0"):
        _main("pilot", "--model", "openai/gpt-4o-mini", "--live", "--out", str(tmp_path / "runs"))
    assert no_http == []
