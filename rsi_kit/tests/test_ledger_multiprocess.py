"""C1: several processes appending to one ledger at once must not lose a line."""

import json
import multiprocessing
import pathlib

import pytest

from rsi_kit.config import SpendPolicy
from rsi_kit.ledger import Ledger
from rsi_kit.prices import Price

PROCESSES = 4
RECORDS_EACH = 120  # ~25 ms per locked append on this Windows box: keeps the test near 10 s
COST = 0.001


def _ledger(path: str) -> Ledger:
    policy = SpendPolicy(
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
    return Ledger(pathlib.Path(path), policy, {"vendor/cheap": Price(0.1, 0.4)})


def _worker(path: str, name: str, count: int, start) -> None:
    ledger = _ledger(path)
    start.wait(30)
    for i in range(count):
        ledger.record(
            project=name,
            model="vendor/cheap",
            kind="chat",
            prompt_tokens=i,
            completion_tokens=1,
            cost_usd=COST,
            cached=False,
            run_id=f"{name}-{i}",
        )
        if i % 50 == 0:
            ledger.total()  # readers take the lock too


def test_concurrent_processes_lose_no_ledger_line(tmp_path):
    path = tmp_path / "cost-ledger.jsonl"
    ctx = multiprocessing.get_context("spawn")
    start = ctx.Event()
    workers = [
        ctx.Process(target=_worker, args=(str(path), f"proc{n}", RECORDS_EACH, start))
        for n in range(PROCESSES)
    ]
    for worker in workers:
        worker.start()
    start.set()
    for worker in workers:
        worker.join(120)
    assert [worker.exitcode for worker in workers] == [0] * PROCESSES

    ledger = _ledger(str(path))
    assert ledger.total() == pytest.approx(PROCESSES * RECORDS_EACH * COST)
    assert ledger.bad_lines == 0
    lines = path.read_bytes().split(b"\n")
    assert lines[-1] == b""
    rows = [json.loads(line) for line in lines[:-1]]
    assert len(rows) == PROCESSES * RECORDS_EACH
    seen = {row["run_id"] for row in rows}
    assert seen == {f"proc{n}-{i}" for n in range(PROCESSES) for i in range(RECORDS_EACH)}
    for n in range(PROCESSES):  # each writer's own lines are in the order it wrote them
        own = [row["prompt_tokens"] for row in rows if row["project"] == f"proc{n}"]
        assert own == list(range(RECORDS_EACH))
    assert not path.with_name(path.name + ".lock").exists()
