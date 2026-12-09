"""Review fixes in the ledger: lock protocol, fail-closed on damage, live policy, reservations,
never losing a paid record, and the smaller parsing rules."""

import json
import math
import os
import stat
import threading
import time

import numpy as np
import pytest

from rsi_kit import ledger as ledger_module
from rsi_kit.config import SpendPolicy
from rsi_kit.ledger import Ledger, LedgerLockTimeout, SpendRefused, report
from rsi_kit.prices import Price

CHEAP = "vendor/cheap"
PRICES = {CHEAP: Price(0.1, 0.4)}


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


def file_rows(ledger):
    return [json.loads(line) for line in ledger.path.read_text(encoding="utf-8").split("\n") if line]


def write_root(root, **policy_overrides):
    policy = {
        "confirmed": True,
        "phase": 2,
        "caps_usd": {"total": 100.0, "phase1_total": 10.0, "phase1_per_project": 2.0, "projects": {}},
        "price_ceiling_per_mtok": {"input": 0.5, "output": 1.5},
        "named_models": [],
    }
    policy.update(policy_overrides)
    (root / "spend-policy.json").write_text(json.dumps(policy), encoding="utf-8")
    (root / "prices.json").write_text(
        json.dumps({"fetched_at": "x", "models": {CHEAP: {"input_per_mtok": 0.1, "output_per_mtok": 0.4}}}),
        encoding="utf-8",
    )


# --- C1: the lock file protocol ----------------------------------------------------------


def lock_file(ledger):
    return ledger.path.with_name(ledger.path.name + ".lock")


def test_lock_protocol_numbers_are_the_documented_ones():
    assert ledger_module.LOCK_RETRY_MIN_S == 0.010
    assert ledger_module.LOCK_RETRY_MAX_S == 0.025
    assert ledger_module.LOCK_STALE_S == 10.0
    assert ledger_module.LOCK_TIMEOUT_S == 30.0
    doc = ledger_module.__doc__
    assert "Lock protocol" in doc
    for needle in (".lock", "O_EXCL", "10 seconds", "30 seconds", "LedgerLockTimeout", "'wx'"):
        assert needle in doc


def test_record_holds_the_lock_file_while_appending_and_removes_it_after(tmp_path, monkeypatch):
    ledger = make_ledger(tmp_path)
    seen = []
    real_open = ledger_module.pathlib.Path.open

    def spy(self, *a, **k):
        if self == ledger.path:
            seen.append(lock_file(ledger).read_text(encoding="utf-8"))
        return real_open(self, *a, **k)

    monkeypatch.setattr(ledger_module.pathlib.Path, "open", spy)
    spend(ledger, 0.1)
    assert len(seen) == 1
    pid, stamp = seen[0].split()
    assert int(pid) == os.getpid()
    assert stamp.endswith("+00:00") or stamp.endswith("Z")
    assert not lock_file(ledger).exists()


def test_total_takes_the_lock_while_reading(tmp_path, monkeypatch):
    ledger = make_ledger(tmp_path)
    spend(ledger, 0.1)
    held = []
    real = ledger_module.pathlib.Path.read_bytes

    def spy(self):
        if self == ledger.path:
            held.append(lock_file(ledger).exists())
        return real(self)

    monkeypatch.setattr(ledger_module.pathlib.Path, "read_bytes", spy)
    assert ledger.total() == 0.1
    assert held == [True]
    assert not lock_file(ledger).exists()


def test_a_fresh_foreign_lock_blocks_until_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger_module, "LOCK_TIMEOUT_S", 0.3)
    ledger = make_ledger(tmp_path)
    spend(ledger, 0.1)
    lock_file(ledger).write_text("99999 2026-01-01T00:00:00+00:00\n", encoding="utf-8")
    started = time.monotonic()
    with pytest.raises(LedgerLockTimeout):
        ledger.total()
    assert time.monotonic() - started >= 0.3
    assert lock_file(ledger).exists()  # a live holder's lock is never removed


def test_check_refuses_when_the_lock_cannot_be_acquired(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger_module, "LOCK_TIMEOUT_S", 0.2)
    ledger = make_ledger(tmp_path)
    spend(ledger, 0.1)
    lock_file(ledger).write_text("99999 x\n", encoding="utf-8")
    with pytest.raises(SpendRefused, match=r"^ledger locked"):
        ledger.check("p", CHEAP, 0.01)


def test_record_waits_for_a_lock_that_is_released(tmp_path):
    ledger = make_ledger(tmp_path)
    spend(ledger, 0.1)
    lock = lock_file(ledger)
    lock.write_text("99999 x\n", encoding="utf-8")
    timer = threading.Timer(0.3, lock.unlink)
    timer.start()
    try:
        started = time.monotonic()
        spend(ledger, 0.2)
        assert time.monotonic() - started >= 0.25
    finally:
        timer.join()
    assert ledger.total() == pytest.approx(0.3)


def test_a_stale_lock_older_than_ten_seconds_is_taken_over(tmp_path):
    ledger = make_ledger(tmp_path)
    spend(ledger, 0.1)
    lock = lock_file(ledger)
    lock.write_text("99999 x\n", encoding="utf-8")
    old = time.time() - 11
    os.utime(lock, (old, old))
    started = time.monotonic()
    spend(ledger, 0.2)
    assert time.monotonic() - started < 5
    assert ledger.total() == pytest.approx(0.3)
    assert not lock.exists()


def test_a_lock_younger_than_ten_seconds_is_not_stale(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger_module, "LOCK_TIMEOUT_S", 0.2)
    ledger = make_ledger(tmp_path)
    spend(ledger, 0.1)
    lock = lock_file(ledger)
    lock.write_text("99999 x\n", encoding="utf-8")
    recent = time.time() - 8
    os.utime(lock, (recent, recent))
    with pytest.raises(LedgerLockTimeout):
        ledger.total()


def test_reading_a_missing_ledger_needs_no_lock_and_creates_nothing(tmp_path):
    ledger = Ledger(tmp_path / "no-such-dir" / "cost-ledger.jsonl", make_policy(), PRICES)
    assert ledger.total() == 0.0
    ledger.check("p", CHEAP, 0.01)
    assert not (tmp_path / "no-such-dir").exists()


def test_threads_sharing_one_ledger_lose_no_line(tmp_path):
    ledger = make_ledger(tmp_path)

    def work(name):
        for _ in range(25):
            spend(ledger, 0.01, project=name)

    threads = [threading.Thread(target=work, args=(f"t{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(file_rows(ledger)) == 100
    assert ledger.total() == pytest.approx(1.0)
    assert ledger.bad_lines == 0


# --- I1: a damaged ledger fails closed ---------------------------------------------------


def test_check_refuses_when_the_ledger_has_an_unreadable_line(tmp_path):
    ledger = make_ledger(tmp_path)
    spend(ledger, 0.25)
    with ledger.path.open("a", encoding="utf-8") as fh:
        fh.write("{torn\n")
    with pytest.raises(SpendRefused, match=r"^ledger damaged: 1 unreadable line$"):
        ledger.check("p", CHEAP, 0.01)
    assert ledger.total() == 0.25 and ledger.bad_lines == 1  # total() still skips and counts


def test_check_reports_the_number_of_unreadable_lines(tmp_path):
    ledger = make_ledger(tmp_path)
    ledger.path.write_text('{torn\n{"project": "p", "cost_usd": "9"}\n', encoding="utf-8")
    with pytest.raises(SpendRefused, match=r"^ledger damaged: 2 unreadable lines$"):
        ledger.check("p", CHEAP, 0.01)


def test_ledger_damaged_comes_after_phase_0_and_before_unknown_price(tmp_path):
    path = tmp_path / "cost-ledger.jsonl"
    path.write_text("{torn\n", encoding="utf-8")
    with pytest.raises(SpendRefused, match=r"^policy not confirmed"):
        Ledger(path, make_policy(confirmed=False), PRICES).check("p", "vendor/unknown", 0.01)
    with pytest.raises(SpendRefused, match=r"^phase 0"):
        Ledger(path, make_policy(phase=0), PRICES).check("p", "vendor/unknown", 0.01)
    with pytest.raises(SpendRefused, match=r"^ledger damaged"):
        Ledger(path, make_policy(), PRICES).check("p", "vendor/unknown", 0.01)


def test_check_reason_list_in_the_docstring_names_the_new_reasons():
    doc = Ledger.check.__doc__
    order = [
        "policy not confirmed",
        "phase 0",
        "ledger unwritable",
        "ledger damaged",
        "unknown price",
        "price ceiling",
        "invalid estimate",
        "project cap",
        "phase 1 project cap",
        "phase 1 total cap",
        "total cap",
    ]
    positions = [doc.index(reason) for reason in order]
    assert positions == sorted(positions)


# --- I2: the policy file is re-read on every check and record ----------------------------


def test_flipping_the_policy_file_to_unconfirmed_stops_a_running_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_ROOT", str(tmp_path))
    write_root(tmp_path)
    ledger = Ledger()
    ledger.check("p", CHEAP, 0.01)
    write_root(tmp_path, confirmed=False)
    with pytest.raises(SpendRefused, match=r"^policy not confirmed"):
        ledger.check("p", CHEAP, 0.01)
    assert ledger.policy.confirmed is False


def test_lowering_a_cap_in_the_policy_file_applies_to_the_next_check(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_ROOT", str(tmp_path))
    write_root(tmp_path)
    ledger = Ledger()
    spend(ledger, 5.0)
    ledger.check("p", CHEAP, 0.01)
    write_root(
        tmp_path, caps_usd={"total": 5.0, "phase1_total": 10.0, "phase1_per_project": 2.0, "projects": {}}
    )
    with pytest.raises(SpendRefused, match=r"^total cap"):
        ledger.check("p", CHEAP, 0.01)


def test_record_stamps_the_phase_in_the_policy_file_at_record_time(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_ROOT", str(tmp_path))
    write_root(tmp_path, phase=1)
    ledger = Ledger()
    assert spend(ledger, 0.1)["phase"] == 1
    write_root(tmp_path, phase=2)
    assert spend(ledger, 0.1)["phase"] == 2
    assert ledger.total(phase=1) == pytest.approx(0.1)


def test_an_unreadable_policy_file_refuses_the_check_but_never_blocks_a_record(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_ROOT", str(tmp_path))
    write_root(tmp_path, phase=1)
    ledger = Ledger()
    (tmp_path / "spend-policy.json").write_text('{"confirmed": tr', encoding="utf-8")
    with pytest.raises(SpendRefused, match=r"^policy unreadable"):
        ledger.check("p", CHEAP, 0.01)
    assert spend(ledger, 0.1)["phase"] == 1  # the last phase known to this process
    (tmp_path / "spend-policy.json").unlink()
    with pytest.raises(SpendRefused, match=r"^policy unreadable"):
        ledger.check("p", CHEAP, 0.01)


def test_an_injected_policy_is_kept_whatever_the_file_says(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_ROOT", str(tmp_path))
    write_root(tmp_path, confirmed=False, phase=0)
    ledger = make_ledger(tmp_path, phase=2)
    ledger.check("p", CHEAP, 0.01)
    assert spend(ledger, 0.1)["phase"] == 2


# --- I3: reservations --------------------------------------------------------------------


def test_reserve_counts_against_later_checks_until_released(tmp_path):
    ledger = make_ledger(tmp_path, cap_total=1.0)
    token = ledger.reserve("p", CHEAP, 0.6)
    with pytest.raises(SpendRefused, match=r"^total cap"):
        ledger.check("p", CHEAP, 0.5)
    with pytest.raises(SpendRefused, match=r"^total cap"):
        ledger.reserve("p", CHEAP, 0.5)
    ledger.check("p", CHEAP, 0.4)
    ledger.release(token)
    ledger.check("p", CHEAP, 0.5)


def test_a_refused_reserve_registers_nothing(tmp_path):
    ledger = make_ledger(tmp_path, cap_total=1.0)
    with pytest.raises(SpendRefused):
        ledger.reserve("p", CHEAP, 1.5)
    ledger.check("p", CHEAP, 1.0)


def test_release_is_idempotent_and_ignores_unknown_tokens(tmp_path):
    ledger = make_ledger(tmp_path, cap_total=1.0)
    token = ledger.reserve("p", CHEAP, 0.6)
    ledger.release(token)
    ledger.release(token)
    ledger.release("never-issued")
    ledger.check("p", CHEAP, 1.0)


def test_reservations_count_per_project_for_the_project_caps(tmp_path):
    ledger = make_ledger(tmp_path, phase=1, project_caps={"a": 1.0})
    ledger.reserve("b", CHEAP, 1.5)
    ledger.check("a", CHEAP, 1.0)  # b's reservation is not a's spend
    ledger.reserve("a", CHEAP, 0.7)
    with pytest.raises(SpendRefused, match=r"^project cap"):
        ledger.check("a", CHEAP, 0.4)
    with pytest.raises(SpendRefused, match=r"^phase 1 project cap"):
        ledger.check("b", CHEAP, 0.6)


def test_reservations_are_shared_by_ledger_objects_on_the_same_file_in_one_process(tmp_path):
    first = make_ledger(tmp_path, cap_total=1.0)
    second = make_ledger(tmp_path, cap_total=1.0)
    token = first.reserve("p", CHEAP, 0.6)
    with pytest.raises(SpendRefused, match=r"^total cap"):
        second.check("p", CHEAP, 0.5)
    second.release(token)
    second.check("p", CHEAP, 0.5)


def test_reservations_of_another_ledger_file_do_not_count(tmp_path):
    (tmp_path / "other").mkdir()
    make_ledger(tmp_path / "other", cap_total=1.0).reserve("p", CHEAP, 0.9)
    make_ledger(tmp_path, cap_total=1.0).check("p", CHEAP, 0.9)


def test_twenty_threads_reserving_against_a_cap_never_overshoot_it(tmp_path):
    ledger = make_ledger(tmp_path, cap_total=1.0)
    start = threading.Barrier(20)
    outcomes = []

    def call():
        start.wait()
        try:
            token = ledger.reserve("p", CHEAP, 0.1)
        except SpendRefused:
            outcomes.append("refused")
            return
        try:
            time.sleep(0.02)  # the network call
            spend(ledger, 0.1)
        finally:
            ledger.release(token)
        outcomes.append("paid")

    threads = [threading.Thread(target=call) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(outcomes) == 20
    assert ledger.total() <= 1.0 + 1e-9
    assert outcomes.count("paid") == round(ledger.total() / 0.1)
    assert outcomes.count("paid") >= 1


def test_the_cross_process_overshoot_bound_is_documented():
    doc = ledger_module.__doc__
    assert "one process at a time" in doc
    assert "number of concurrent processes" in doc


# --- I4: a paid record always reaches the file -------------------------------------------


def test_record_with_missing_token_counts_still_writes_the_cost(tmp_path):
    ledger = make_ledger(tmp_path)
    row = spend(ledger, 0.25, prompt_tokens=None, completion_tokens=None)
    assert row["prompt_tokens"] is None and row["completion_tokens"] is None
    assert file_rows(ledger) == [row]
    assert ledger.total() == 0.25 and ledger.bad_lines == 0


@pytest.mark.parametrize(
    "cost, expected",
    [("0.25", 0.25), (" 0.25 ", 0.25), (np.float32(0.25), 0.25), (np.float64(0.25), 0.25), (np.int64(2), 2.0), (1, 1.0)],
)
def test_record_coerces_numeric_costs(tmp_path, cost, expected):
    ledger = make_ledger(tmp_path)
    row = spend(ledger, cost)
    assert type(row["cost_usd"]) is float and row["cost_usd"] == expected
    assert ledger.total() == expected and ledger.bad_lines == 0
    assert "note" not in row


def test_record_coerces_numeric_token_counts(tmp_path):
    ledger = make_ledger(tmp_path)
    row = spend(ledger, 0.1, prompt_tokens=np.int64(12), completion_tokens="7")
    assert row["prompt_tokens"] == 12 and type(row["prompt_tokens"]) is int
    assert row["completion_tokens"] == 7
    assert file_rows(ledger) == [row]


def test_record_with_an_unknown_kind_is_written_as_given_with_a_note(tmp_path):
    ledger = make_ledger(tmp_path)
    row = spend(ledger, 0.25, kind="embedding")
    assert row["kind"] == "embedding" and row["note"] == "invalid kind"
    assert file_rows(ledger) == [row]
    assert ledger.total() == 0.25 and ledger.bad_lines == 0
    ledger.check("p", CHEAP, 0.01)  # the cost is known: the ledger is not damaged


@pytest.mark.parametrize("bad", [math.nan, math.inf, -0.01, "abc", None, True, [1]])
def test_record_with_an_unusable_cost_writes_a_null_cost_and_later_checks_fail_closed(tmp_path, bad):
    ledger = make_ledger(tmp_path)
    row = spend(ledger, bad)
    assert row["cost_usd"] is None and row["note"] == "cost unknown"
    assert file_rows(ledger) == [row]
    assert ledger.total() == 0.0 and ledger.bad_lines == 1
    with pytest.raises(SpendRefused, match=r"^ledger damaged"):
        ledger.check("p", CHEAP, 0.01)


def test_record_with_an_unusable_cost_uses_the_fallback_when_one_is_given(tmp_path):
    ledger = make_ledger(tmp_path)
    row = spend(ledger, math.nan, fallback_cost_usd=0.5)
    assert row["cost_usd"] == 0.5 and row["estimated"] is True
    assert row["note"] == "cost unusable, fallback used"
    assert ledger.total() == 0.5 and ledger.bad_lines == 0
    ledger.check("p", CHEAP, 0.01)


def test_the_fallback_is_ignored_when_the_cost_is_usable_and_null_is_written_when_both_are_bad(tmp_path):
    ledger = make_ledger(tmp_path)
    assert spend(ledger, 0.1, fallback_cost_usd=9.0)["cost_usd"] == 0.1
    row = spend(ledger, "abc", fallback_cost_usd=math.nan)
    assert row["cost_usd"] is None and row["note"] == "cost unknown"


def test_record_with_several_problems_joins_the_notes(tmp_path):
    ledger = make_ledger(tmp_path)
    row = spend(ledger, None, kind="image")
    assert row["note"] == "invalid kind; cost unknown"


def test_record_with_fields_json_cannot_encode_still_writes_a_line(tmp_path):
    ledger = make_ledger(tmp_path)
    spend(ledger, 0.25, run_id=object(), model=b"bytes-model")
    assert ledger.total() == 0.25 and ledger.bad_lines == 0


def test_cached_records_keep_the_strict_rules(tmp_path):
    ledger = make_ledger(tmp_path)
    for bad in (0.5, "0.5", math.nan, None):
        with pytest.raises(ValueError):
            spend(ledger, bad, cached=True)
    with pytest.raises(ValueError):
        spend(ledger, 0.0, cached=True, kind="embedding")
    assert not ledger.path.exists()


def make_read_only(path):
    os.chmod(path, stat.S_IREAD)


def make_writable(path):
    os.chmod(path, stat.S_IREAD | stat.S_IWRITE)


def test_record_retries_a_failed_write_three_times_then_marks_the_ledger_unwritable(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr(ledger_module, "_sleep", sleeps.append)
    ledger = make_ledger(tmp_path)
    spend(ledger, 0.1)
    ledger.check("p", CHEAP, 0.01)
    make_read_only(ledger.path)
    try:
        with pytest.raises(OSError):
            spend(ledger, 0.2)
    finally:
        make_writable(ledger.path)
    assert sleeps == [0.1, 0.1, 0.1]
    with pytest.raises(SpendRefused, match=r"^ledger unwritable"):
        ledger.check("p", CHEAP, 0.01)
    # Every ledger object on that file in this process refuses, even though it is writable again.
    with pytest.raises(SpendRefused, match=r"^ledger unwritable"):
        make_ledger(tmp_path).check("p", CHEAP, 0.01)
    with pytest.raises(SpendRefused, match=r"^ledger unwritable"):
        ledger.reserve("p", CHEAP, 0.01)


def test_record_succeeds_when_a_retry_gets_through(tmp_path, monkeypatch):
    ledger = make_ledger(tmp_path)
    spend(ledger, 0.1)
    make_read_only(ledger.path)
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 2:
            make_writable(ledger.path)

    monkeypatch.setattr(ledger_module, "_sleep", sleep)
    spend(ledger, 0.2)
    assert sleeps == [0.1, 0.1]
    assert ledger.total() == pytest.approx(0.3)
    ledger.check("p", CHEAP, 0.01)


def test_ledger_unwritable_comes_after_phase_0(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger_module, "_sleep", lambda s: None)
    ledger = make_ledger(tmp_path)
    spend(ledger, 0.1)
    make_read_only(ledger.path)
    try:
        with pytest.raises(OSError):
            spend(ledger, 0.2)
    finally:
        make_writable(ledger.path)
    with pytest.raises(SpendRefused, match=r"^phase 0"):
        make_ledger(tmp_path, phase=0).check("p", CHEAP, 0.01)


# --- (a) only "\n" ends a ledger line ----------------------------------------------------


@pytest.mark.parametrize("sep", ["\u2028", "\u2029", "\u0085"])
def test_unicode_line_separators_inside_a_json_string_do_not_split_a_line(tmp_path, sep):
    ledger = make_ledger(tmp_path)
    row = {"project": f"a{sep}b", "phase": 2, "cost_usd": 0.25, "cached": False}
    ledger.path.write_bytes((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
    assert ledger.total() == 0.25
    assert ledger.total(f"a{sep}b") == 0.25
    assert ledger.bad_lines == 0


def test_crlf_line_ends_are_read(tmp_path):
    ledger = make_ledger(tmp_path)
    ledger.path.write_bytes(b'{"project": "p", "phase": 2, "cost_usd": 0.25}\r\n{"project": "p", "phase": 2, "cost_usd": 0.5}\r\n')
    assert ledger.total() == 0.75 and ledger.bad_lines == 0


# --- (c) a row without an integer phase counts toward the phase-1 caps -------------------


@pytest.mark.parametrize("phase", [None, "1", "x", 1.5, True, "missing"])
def test_rows_whose_phase_is_not_an_int_count_toward_the_phase_1_caps_and_the_total(tmp_path, phase):
    ledger = make_ledger(tmp_path, phase=1)
    row = {"project": "p", "cost_usd": 1.8, "cached": False}
    if phase != "missing":
        row["phase"] = phase
    ledger.path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert ledger.total() == 1.8
    assert ledger.total(phase=1) == 1.8
    assert ledger.total(phase=2) == 0.0
    with pytest.raises(SpendRefused, match=r"^phase 1 project cap"):
        ledger.check("p", CHEAP, 0.3)
    assert ledger.bad_lines == 0


def test_phase_2_rows_still_do_not_count_toward_the_phase_1_caps(tmp_path):
    ledger = make_ledger(tmp_path, phase=1)
    ledger.path.write_text(json.dumps({"project": "p", "phase": 2, "cost_usd": 1.8}) + "\n", encoding="utf-8")
    ledger.check("p", CHEAP, 0.3)


# --- (d) the price ceiling refuses NaN and negative prices -------------------------------


@pytest.mark.parametrize(
    "price",
    [Price(math.nan, 0.1), Price(0.1, math.nan), Price(-0.1, 0.1), Price(0.1, -0.1), Price(math.inf, 0.1)],
)
def test_price_ceiling_refuses_nan_and_negative_prices(tmp_path, price):
    ledger = make_ledger(tmp_path, prices={"m": price})
    with pytest.raises(SpendRefused, match=r"^price ceiling"):
        ledger.check("p", "m", 0.01)


# --- (e) a line marked cached that carries a cost counts ---------------------------------


def test_a_cached_line_with_a_cost_counts_its_cost(tmp_path):
    ledger = make_ledger(tmp_path, cap_total=1.0)
    ledger.path.write_text(
        json.dumps({"project": "p", "phase": 2, "cost_usd": 0.9, "cached": True}) + "\n"
        + json.dumps({"project": "p", "phase": 2, "cost_usd": 0.0, "cached": True}) + "\n",
        encoding="utf-8",
    )
    assert ledger.total() == 0.9
    with pytest.raises(SpendRefused, match=r"^total cap"):
        ledger.check("p", CHEAP, 0.2)
    lines = [line.strip() for line in report(ledger).splitlines()]
    assert "Total: $0.9000" in lines
    assert "Paid calls: 1" in lines
    assert "Cached calls: 1" in lines
