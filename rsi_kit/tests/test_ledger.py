import dataclasses
import json
import math

import pytest

from rsi_kit import ledger as ledger_module
from rsi_kit.config import SpendPolicy
from rsi_kit.ledger import Ledger, SpendRefused, report
from rsi_kit.prices import Price

CHEAP = "vendor/cheap"
FREE = "vendor/free:free"
PRICEY = "vendor/pricey"
PRICES = {
    CHEAP: Price(0.1, 0.4),
    FREE: Price(0.0, 0.0),
    PRICEY: Price(3.0, 15.0),
}


def make_policy(**overrides) -> SpendPolicy:
    base = dict(
        confirmed=True,
        phase=2,
        cap_total=100.0,
        cap_phase1_total=10.0,
        cap_phase1_per_project=2.0,
        project_caps={},
        ceiling_in=0.5,
        ceiling_out=1.5,
        named_models=(),
    )
    base.update(overrides)
    return SpendPolicy(**base)


def make_ledger(tmp_path, prices=PRICES, **policy_overrides) -> Ledger:
    return Ledger(tmp_path / "cost-ledger.jsonl", make_policy(**policy_overrides), prices)


def spend(ledger, cost, project="p", model=CHEAP, **kw):
    fields = dict(
        project=project,
        model=model,
        kind="chat",
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=cost,
        cached=False,
    )
    fields.update(kw)
    return ledger.record(**fields)


# --- refusal reasons, in the order check() applies them ---------------------------------


def test_refused_when_policy_not_confirmed(tmp_path):
    ledger = make_ledger(tmp_path, confirmed=False)
    with pytest.raises(SpendRefused, match=r"^policy not confirmed"):
        ledger.check("p", CHEAP, 0.01)


def test_refused_in_phase_0(tmp_path):
    ledger = make_ledger(tmp_path, phase=0)
    with pytest.raises(SpendRefused, match=r"^phase 0: zero spend"):
        ledger.check("p", CHEAP, 0.01)


def test_free_model_refused_in_phase_0(tmp_path):
    ledger = make_ledger(tmp_path, phase=0)
    with pytest.raises(SpendRefused, match=r"^phase 0: zero spend"):
        ledger.check("p", FREE, 0.0)


def test_free_model_refused_when_not_confirmed(tmp_path):
    ledger = make_ledger(tmp_path, confirmed=False, phase=1)
    with pytest.raises(SpendRefused, match=r"^policy not confirmed"):
        ledger.check("p", FREE, 0.0)


def test_refused_when_price_unknown(tmp_path):
    ledger = make_ledger(tmp_path)
    with pytest.raises(SpendRefused, match=r"^unknown price"):
        ledger.check("p", "vendor/not-in-snapshot", 0.0)


def test_unknown_price_allowed_for_named_model(tmp_path):
    ledger = make_ledger(tmp_path, named_models=("vendor/not-in-snapshot",))
    ledger.check("p", "vendor/not-in-snapshot", 0.01)


def test_refused_above_price_ceiling(tmp_path):
    ledger = make_ledger(tmp_path)
    with pytest.raises(SpendRefused, match=r"^price ceiling"):
        ledger.check("p", PRICEY, 0.01)


@pytest.mark.parametrize("price", [Price(0.51, 0.1), Price(0.1, 1.51)])
def test_refused_when_either_side_is_above_the_ceiling(tmp_path, price):
    ledger = make_ledger(tmp_path, prices={"m": price})
    with pytest.raises(SpendRefused, match=r"^price ceiling"):
        ledger.check("p", "m", 0.01)


def test_price_exactly_at_ceiling_allowed(tmp_path):
    ledger = make_ledger(tmp_path, prices={"m": Price(0.5, 1.5)})
    ledger.check("p", "m", 0.01)


def test_price_ceiling_waived_for_named_model(tmp_path):
    ledger = make_ledger(tmp_path, named_models=(PRICEY,))
    ledger.check("p", PRICEY, 0.01)


def test_free_price_passes_the_ceiling(tmp_path):
    ledger = make_ledger(tmp_path, phase=1)
    ledger.check("p", FREE, 0.0)


def test_refused_over_project_cap(tmp_path):
    ledger = make_ledger(tmp_path, project_caps={"p": 1.0})
    spend(ledger, 0.6)
    with pytest.raises(SpendRefused, match=r"^project cap"):
        ledger.check("p", CHEAP, 0.5)


def test_project_cap_ignores_other_projects(tmp_path):
    ledger = make_ledger(tmp_path, project_caps={"p": 1.0})
    spend(ledger, 5.0, project="other")
    ledger.check("p", CHEAP, 0.5)
    ledger.check("other", CHEAP, 0.5)  # no cap listed for "other"


def test_refused_over_phase_1_project_cap(tmp_path):
    ledger = make_ledger(tmp_path, phase=1)
    spend(ledger, 1.8)
    with pytest.raises(SpendRefused, match=r"^phase 1 project cap"):
        ledger.check("p", CHEAP, 0.3)


def test_refused_over_phase_1_total_cap(tmp_path):
    ledger = make_ledger(tmp_path, phase=1)
    for project in ("a", "b", "c", "d", "e"):
        spend(ledger, 1.9, project=project)
    with pytest.raises(SpendRefused, match=r"^phase 1 total cap"):
        ledger.check("f", CHEAP, 0.6)


def test_phase_1_caps_do_not_apply_in_phase_2(tmp_path):
    ledger = make_ledger(tmp_path, phase=2)
    spend(ledger, 50.0)
    ledger.check("p", CHEAP, 1.0)


def test_phase_1_caps_count_only_phase_1_lines(tmp_path):
    path = tmp_path / "cost-ledger.jsonl"
    spend(Ledger(path, make_policy(phase=2), PRICES), 1.9)
    phase1 = Ledger(path, make_policy(phase=1), PRICES)
    assert phase1.total("p", phase=1) == 0.0
    phase1.check("p", CHEAP, 1.0)


def test_refused_over_total_cap(tmp_path):
    ledger = make_ledger(tmp_path)
    spend(ledger, 60.0, project="a")
    spend(ledger, 39.5, project="b")
    with pytest.raises(SpendRefused, match=r"^total cap"):
        ledger.check("c", CHEAP, 0.6)


def test_refusal_order_policy_before_price(tmp_path):
    ledger = make_ledger(tmp_path, confirmed=False, phase=0)
    with pytest.raises(SpendRefused, match=r"^policy not confirmed"):
        ledger.check("p", "vendor/not-in-snapshot", 1e9)


def test_refusal_order_unknown_price_before_caps(tmp_path):
    ledger = make_ledger(tmp_path)
    with pytest.raises(SpendRefused, match=r"^unknown price"):
        ledger.check("p", "vendor/not-in-snapshot", 1e9)


def test_refusal_order_project_cap_before_phase_1_and_total(tmp_path):
    ledger = make_ledger(tmp_path, phase=1, project_caps={"p": 1.0})
    with pytest.raises(SpendRefused, match=r"^project cap"):
        ledger.check("p", CHEAP, 1e9)


def test_refusal_order_phase_1_project_before_phase_1_total(tmp_path):
    ledger = make_ledger(tmp_path, phase=1)
    with pytest.raises(SpendRefused, match=r"^phase 1 project cap"):
        ledger.check("p", CHEAP, 1e9)


# --- cap arithmetic ---------------------------------------------------------------------


def test_exactly_at_cap_allowed(tmp_path):
    ledger = make_ledger(tmp_path, cap_total=1.0, project_caps={"p": 1.0})
    spend(ledger, 0.75)
    ledger.check("p", CHEAP, 0.25)
    with pytest.raises(SpendRefused):
        ledger.check("p", CHEAP, 0.26)


def test_overage_recorded_then_next_refused(tmp_path):
    ledger = make_ledger(tmp_path, cap_total=1.0)
    ledger.check("p", CHEAP, 0.99)  # the estimate fits
    spend(ledger, 1.20)  # the actual cost does not
    assert ledger.total() == 1.20
    with pytest.raises(SpendRefused, match=r"^total cap"):
        ledger.check("p", CHEAP, 0.01)
    with pytest.raises(SpendRefused, match=r"^total cap"):
        ledger.check("p", FREE, 0.0)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -0.01])
def test_check_refuses_estimate_that_is_not_a_finite_non_negative_number(tmp_path, bad):
    ledger = make_ledger(tmp_path)
    with pytest.raises(SpendRefused):
        ledger.check("p", CHEAP, bad)


# --- totals and the ledger file ---------------------------------------------------------


def test_total_is_zero_without_a_ledger_file(tmp_path):
    ledger = make_ledger(tmp_path)
    assert ledger.total() == 0.0
    assert ledger.bad_lines == 0
    assert not (tmp_path / "cost-ledger.jsonl").exists()


def test_total_filters_by_project_and_phase(tmp_path):
    path = tmp_path / "cost-ledger.jsonl"
    one = Ledger(path, make_policy(phase=1), PRICES)
    two = Ledger(path, make_policy(phase=2), PRICES)
    spend(one, 0.10, project="a")
    spend(one, 0.20, project="b")
    spend(two, 0.40, project="a")
    assert two.total() == pytest.approx(0.70)
    assert two.total("a") == pytest.approx(0.50)
    assert two.total(phase=1) == pytest.approx(0.30)
    assert two.total("a", phase=1) == pytest.approx(0.10)
    assert two.total("a", phase=2) == pytest.approx(0.40)
    assert two.total("nobody") == 0.0


def test_total_skips_corrupt_line(tmp_path):
    path = tmp_path / "cost-ledger.jsonl"
    ledger = make_ledger(tmp_path)
    valid = spend(ledger, 0.25)
    path.write_text('{"ts": "x", "cost_\n' + json.dumps(valid) + "\n", encoding="utf-8")
    assert ledger.total() == 0.25
    assert ledger.bad_lines == 1
    assert ledger.total() == 0.25
    assert ledger.bad_lines == 1  # a count of the file, not of how often it was read


def test_total_skips_half_written_last_line(tmp_path):
    path = tmp_path / "cost-ledger.jsonl"
    ledger = make_ledger(tmp_path)
    spend(ledger, 0.25)
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"ts": "x", "project": "p", "cost_usd": 0.')
    assert ledger.total() == 0.25
    assert ledger.bad_lines == 1


def test_record_after_half_written_line_starts_a_new_line(tmp_path):
    path = tmp_path / "cost-ledger.jsonl"
    ledger = make_ledger(tmp_path)
    spend(ledger, 0.25)
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"ts": "x", "cost_')
    spend(ledger, 0.50)
    assert ledger.total() == 0.75  # the new spend must not be swallowed by the torn line
    assert ledger.bad_lines == 1


@pytest.mark.parametrize(
    "line",
    [
        "[1, 2]",
        '"just a string"',
        '{"project": "p", "phase": 2}',
        '{"project": "p", "phase": 2, "cost_usd": "0.5"}',
        '{"project": "p", "phase": 2, "cost_usd": NaN}',
        '{"project": "p", "phase": 2, "cost_usd": -1.0}',
        '{"project": "p", "phase": 2, "cost_usd": true}',
    ],
)
def test_total_counts_valid_json_without_a_usable_cost_as_bad(tmp_path, line):
    path = tmp_path / "cost-ledger.jsonl"
    ledger = make_ledger(tmp_path)
    spend(ledger, 0.25)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    assert ledger.total() == 0.25
    assert ledger.bad_lines == 1


def test_blank_lines_are_not_bad_lines(tmp_path):
    path = tmp_path / "cost-ledger.jsonl"
    ledger = make_ledger(tmp_path)
    spend(ledger, 0.25)
    with path.open("a", encoding="utf-8") as fh:
        fh.write("\n\n")
    assert ledger.total() == 0.25
    assert ledger.bad_lines == 0


# --- record -----------------------------------------------------------------------------


def test_record_fields(tmp_path):
    path = tmp_path / "cost-ledger.jsonl"
    ledger = make_ledger(tmp_path, phase=1)
    row = ledger.record(
        project="p",
        model=CHEAP,
        kind="chat",
        prompt_tokens=120,
        completion_tokens=30,
        cost_usd=0.0042,
        cached=False,
    )
    assert set(row) == {
        "ts",
        "project",
        "phase",
        "run_id",
        "kind",
        "model",
        "prompt_tokens",
        "completion_tokens",
        "cost_usd",
        "cached",
        "estimated",
    }
    assert row["project"] == "p"
    assert row["phase"] == 1
    assert row["run_id"] is None
    assert row["kind"] == "chat"
    assert row["model"] == CHEAP
    assert row["prompt_tokens"] == 120
    assert row["completion_tokens"] == 30
    assert row["cost_usd"] == 0.0042
    assert row["cached"] is False
    assert row["estimated"] is False
    assert row["ts"].endswith("+00:00")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [row]


def test_record_appends_one_line_per_call(tmp_path):
    path = tmp_path / "cost-ledger.jsonl"
    ledger = make_ledger(tmp_path)
    spend(ledger, 0.1, run_id="r1", estimated=True)
    spend(ledger, 0.2, kind="embed")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["cost_usd"] for r in rows] == [0.1, 0.2]
    assert rows[0]["run_id"] == "r1" and rows[0]["estimated"] is True
    assert rows[1]["kind"] == "embed"


def test_cached_line_costs_zero_and_never_counts(tmp_path):
    ledger = make_ledger(tmp_path, confirmed=False, phase=0)
    row = spend(ledger, 0.0, cached=True)
    assert row["cached"] is True and row["cost_usd"] == 0.0
    assert ledger.total() == 0.0


def test_cached_record_with_a_cost_is_rejected(tmp_path):
    ledger = make_ledger(tmp_path)
    with pytest.raises(ValueError):
        spend(ledger, 0.5, cached=True)
    assert not (tmp_path / "cost-ledger.jsonl").exists()


def test_cached_line_with_a_cost_in_the_file_counts_its_cost(tmp_path):
    # Changed by review fix (e): a line marked cached that carries a cost is money, not a cache hit.
    path = tmp_path / "cost-ledger.jsonl"
    ledger = make_ledger(tmp_path)
    row = spend(ledger, 0.0, cached=True)
    path.write_text(json.dumps({**row, "cost_usd": 9.0}) + "\n", encoding="utf-8")
    assert ledger.total() == 9.0


@pytest.mark.parametrize("bad", [math.nan, math.inf, -0.01])
def test_record_never_lets_a_bad_cost_corrupt_totals(tmp_path, bad):
    # Changed by review fix I4: a paid record is no longer rejected (the money is spent); it is
    # written with a null cost, which total() skips and counts as a bad line.
    ledger = make_ledger(tmp_path)
    row = spend(ledger, bad)
    assert row["cost_usd"] is None
    assert ledger.total() == 0.0
    assert ledger.bad_lines == 1


@pytest.mark.parametrize("bad", [math.nan, math.inf, -0.01])
def test_cached_record_rejects_cost_that_would_corrupt_totals(tmp_path, bad):
    ledger = make_ledger(tmp_path)
    with pytest.raises(ValueError):
        spend(ledger, bad, cached=True)
    assert ledger.total() == 0.0


def test_cached_record_rejects_unknown_kind(tmp_path):
    # Changed by review fix I4: only a cache hit (nothing spent) is still rejected; a paid record
    # with an unknown kind is written with a note (see test_ledger_hardening.py).
    ledger = make_ledger(tmp_path)
    with pytest.raises(ValueError):
        spend(ledger, 0.0, kind="image", cached=True)


def test_record_requires_keyword_arguments(tmp_path):
    ledger = make_ledger(tmp_path)
    with pytest.raises(TypeError):
        ledger.record("p", CHEAP, "chat", 1, 1, 0.1, False)  # type: ignore[misc]


# --- estimate ---------------------------------------------------------------------------


def test_estimate_uses_prompt_tokens_and_max_tokens(tmp_path):
    ledger = make_ledger(tmp_path)
    # 1000 in at $0.1/Mtok + 500 out at $0.4/Mtok
    assert ledger.estimate(CHEAP, prompt_tokens=1000, max_tokens=500) == pytest.approx(0.0003)


def test_estimate_of_free_model_is_zero(tmp_path):
    assert make_ledger(tmp_path).estimate(FREE, 1000, 500) == 0.0


def test_estimate_of_unpriced_model_is_never_cheap(tmp_path):
    # Unknown price is not a free price: the estimate must not fit under any cap.
    ledger = make_ledger(tmp_path, named_models=("vendor/named-unpriced",))
    est = ledger.estimate("vendor/named-unpriced", 1000, 500)
    assert est == math.inf
    with pytest.raises(SpendRefused):
        ledger.check("p", "vendor/named-unpriced", est)


def test_estimate_does_not_raise_before_check_can_give_its_reason(tmp_path):
    ledger = make_ledger(tmp_path, confirmed=False, phase=0)
    est = ledger.estimate("vendor/not-in-snapshot", 1000, 500)
    with pytest.raises(SpendRefused, match=r"^policy not confirmed"):
        ledger.check("p", "vendor/not-in-snapshot", est)


# --- defaults, report, CLI --------------------------------------------------------------


def write_root(root, policy_overrides=None):
    policy = {
        "confirmed": False,
        "phase": 0,
        "caps_usd": {"total": 100.0, "phase1_total": 10.0, "phase1_per_project": 2.0, "projects": {}},
        "price_ceiling_per_mtok": {"input": 0.5, "output": 1.5},
        "named_models": [],
    }
    policy.update(policy_overrides or {})
    (root / "spend-policy.json").write_text(json.dumps(policy), encoding="utf-8")
    (root / "prices.json").write_text(
        json.dumps({"fetched_at": "x", "models": {CHEAP: {"input_per_mtok": 0.1, "output_per_mtok": 0.4}}}),
        encoding="utf-8",
    )


def test_defaults_come_from_the_root(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_ROOT", str(tmp_path))
    write_root(tmp_path, {"confirmed": True, "phase": 2})
    ledger = Ledger()
    ledger.check("p", CHEAP, 0.01)
    spend(ledger, 0.01)
    assert (tmp_path / "cost-ledger.jsonl").is_file()


def test_empty_prices_argument_is_not_replaced_by_the_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_ROOT", str(tmp_path))
    write_root(tmp_path)
    ledger = Ledger(tmp_path / "l.jsonl", make_policy(), {})
    with pytest.raises(SpendRefused, match=r"^unknown price"):
        ledger.check("p", CHEAP, 0.01)


def test_report_of_empty_ledger_shows_zero_total(tmp_path):
    assert "Total: $0.00" in report(make_ledger(tmp_path))


def test_report_has_per_project_and_per_phase_totals(tmp_path):
    path = tmp_path / "cost-ledger.jsonl"
    one = Ledger(path, make_policy(phase=1), PRICES)
    two = Ledger(path, make_policy(phase=2), PRICES)
    spend(one, 0.10, project="alpha")
    spend(two, 0.40, project="alpha")
    spend(two, 0.25, project="beta")
    spend(two, 0.0, project="beta", cached=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write("{torn\n")
    lines = [line.strip() for line in report(two).splitlines()]
    assert "Total: $0.7500" in lines
    assert "alpha: $0.5000" in lines
    assert "beta: $0.2500" in lines
    assert "phase 1: $0.1000" in lines
    assert "phase 2: $0.6500" in lines
    assert "Bad lines skipped: 1" in lines


def test_cli_report_prints_the_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RSI_ROOT", str(tmp_path))
    write_root(tmp_path)
    assert ledger_module.main(["report"]) == 0
    assert "Total: $0.00" in capsys.readouterr().out


def test_cli_rejects_unknown_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RSI_ROOT", str(tmp_path))
    write_root(tmp_path)
    assert ledger_module.main(["spend"]) == 2


def test_policy_is_frozen_so_caps_cannot_be_raised_in_place(tmp_path):
    ledger = make_ledger(tmp_path)
    with pytest.raises(dataclasses.FrozenInstanceError):
        ledger.policy.cap_total = 1e9  # type: ignore[misc]
