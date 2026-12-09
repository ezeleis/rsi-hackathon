"""The fake plants a known effect (CUT sentences kept with 0.80, the others with 0.92 per compaction).
The aggregation must recover it, and must report nothing when the two probabilities are equal.
This checks the pipeline. It is not a result about any model."""

import pytest

from rsi_kit.fake import FakeClient

from p4_retelling.aggregate import PRIMARY, aggregate
from p4_retelling.compaction import CompactionArm, run_compaction
from p4_retelling.fakes import DRY_RUN_MODEL, lossy_responder
from p4_retelling.fixture import build_fixture

SEEDS = range(8)


@pytest.fixture(autouse=True)
def no_git_lookup(monkeypatch):
    monkeypatch.setattr("rsi_kit.runlog._git_state", lambda root: (None, None))


def run_primary_arm(runs_dir, responder):
    client = FakeClient(responder)
    arm = CompactionArm("controlled", "self", "self_reset", log=False)
    for seed in SEEDS:
        run_compaction(client, build_fixture(seed), arm, model=DRY_RUN_MODEL, seed=seed, runs_dir=runs_dir)
    return aggregate(runs_dir)


def test_the_planted_difference_is_recovered_as_a_supported_a1_and_a_shorter_cut_half_life(tmp_path):
    result = run_primary_arm(tmp_path, lossy_responder(0))
    assert result["fake"] is True
    a1 = result["predictions"]["A1"]
    assert a1["verdict"] == "supported"
    assert a1["tests"][0]["n"] == len(SEEDS) and a1["tests"][0]["hi"] < 0
    # planted: 0.80 ** 8 = 0.17 against 0.92 ** 8 = 0.51, a difference of about -0.35
    assert a1["tests"][0]["diff"] == pytest.approx(0.80 ** 8 - 0.92 ** 8, abs=0.15)
    half = result["compaction"][PRIMARY]["half_life"]
    assert half["CUT"] is not None  # 0.80 ** n halves near n = 3.1
    assert half["CUT"] == pytest.approx(3.1, abs=1.5)
    assert half["FIT"] is None or half["FIT"] > half["CUT"]  # 0.92 ** n halves near n = 8.3: often never in 8 rounds


def test_equal_probabilities_give_a_not_supported_a1(tmp_path):
    result = run_primary_arm(tmp_path, lossy_responder(0, p_cut=0.92, p_other=0.92))
    a1 = result["predictions"]["A1"]
    assert a1["verdict"] == "not supported"
    assert a1["tests"][0]["lo"] <= 0 <= a1["tests"][0]["hi"]
