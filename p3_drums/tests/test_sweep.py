"""Sweep driver: config files, the process pool, failures, skipping finished chains, --plan."""
import json

import pytest
import torch

import p3_drums.chain as chain
import p3_drums.sweep as sweep
from p3_drums.dataset import save_splits

from p3_synth import tiny_splits
from test_chain import short_samples  # noqa: F401  (autouse fixture)

torch.set_num_threads(1)

DEFAULTS = {"generations": 1, "n_pairs": 24, "steps": 12, "batch_size": 4, "lr": 0.01, "eval_n": 4, "eval_n_other": 2,
            "payment_n": 16, "threads": 1, "model": {"d_model": 16, "n_layers": 1, "n_heads": 2, "dropout": 0.0}}


def write_config(tmp_path, cells, seeds=(0,), name="tiny", **over):
    (tmp_path / "configs").mkdir(exist_ok=True)
    (tmp_path / "data").mkdir(exist_ok=True)
    if not (tmp_path / "data" / "add.npz").exists():
        save_splits(tiny_splits(), tmp_path / "data" / "add.npz")
    cfg = {"name": name, "smoke": True, "out_root": "../runs", "splits": {"ADD": "../data/add.npz"},
           "timing": "timing.json", "seeds": list(seeds), "defaults": dict(DEFAULTS), "cells": cells,
           "n_chains": len(cells) * len(seeds)}
    cfg.update(over)
    path = tmp_path / "configs" / f"{name}.json"
    path.write_text(json.dumps(cfg))
    return path


def test_config_lists_its_chains_cell_by_cell_and_checks_the_stated_count(tmp_path):
    path = write_config(tmp_path, [{"arm": "plain", "share": 0.0}, {"arm": "prov-tag", "share": 0.75},
                                   {"arm": "plain", "share": 0.5, "temperature": 0.8}], seeds=(0, 1))
    cfg = sweep.load_config(path)
    jobs = sweep.jobs_of(cfg)
    assert [j["chain_id"] for j in jobs] == [
        "plain-s000-seed0", "plain-s000-seed1", "prov-tag-s075-seed0", "prov-tag-s075-seed1",
        "plain-s050-seed0-t0.8", "plain-s050-seed1-t0.8"]
    assert cfg["out_root"] == (tmp_path / "runs").resolve()
    assert jobs[0]["splits"] == str((tmp_path / "data" / "add.npz").resolve())
    assert jobs[4]["config"]["temperature"] == 0.8 and jobs[4]["config"]["model"]["d_model"] == 16
    assert jobs[0]["meta"] == {"tier": "tiny", "smoke": True, "splits": jobs[0]["splits"]}

    with pytest.raises(ValueError, match="n_chains"):
        sweep.load_config(write_config(tmp_path, [{"arm": "plain", "share": 0.0}], n_chains=3))
    with pytest.raises(ValueError, match="twice"):
        sweep.jobs_of(sweep.load_config(write_config(tmp_path, [{"arm": "plain", "share": 0.0}] * 2)))
    with pytest.raises(ValueError, match="FULL"):
        sweep.jobs_of(sweep.load_config(write_config(tmp_path, [{"arm": "plain", "share": 0.0, "mode": "FULL"}])))


def test_failed_chain_is_recorded_and_the_sweep_continues_then_finished_chains_are_skipped(tmp_path, monkeypatch):
    path = write_config(tmp_path, [{"arm": "plain", "share": 0.0}, {"arm": "prov-filter", "share": 1.0},
                                   {"arm": "plain", "share": 1.0}])
    lines = []
    results = sweep.run_sweep(path, workers=1, out=lines.append)
    assert [r["status"] for r in results] == ["ok", "failed", "ok"]
    assert "prov-filter is undefined at share 1.00" in results[1]["error"]
    runs = tmp_path / "runs"
    err = json.loads((runs / "errors" / "prov-filter-s100-seed0.json").read_text())
    assert err["error"].startswith("ValueError") and "Traceback" in err["traceback"]
    chain_lines = [ln for ln in lines if ln.startswith("[")]
    assert len(chain_lines) == 3 and all(" s" in ln for ln in chain_lines)
    assert "FAILED" in chain_lines[1] and "ValueError" in chain_lines[1] and "ok" in chain_lines[0]
    manifest = json.loads((runs / "plain-s100-seed0" / "manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["extra"]["smoke"] is True
    assert manifest["extra"]["tier"] == "tiny"
    listed = json.loads((runs / "sweeps" / "tiny.json").read_text())
    assert listed["chains"] == [r["chain_id"] for r in results] and listed["smoke"] is True

    monkeypatch.setattr(chain, "train_model", lambda *a, **k: pytest.fail("a finished chain was trained again"))
    lines.clear()
    again = sweep.run_sweep(path, workers=1, out=lines.append)
    assert [r["status"] for r in again] == ["finished before", "failed", "finished before"]
    assert sum("already finished" in ln for ln in lines) == 2
    assert sweep.main([str(path), "--workers", "1"]) == 1


def test_a_chain_that_raises_midway_is_marked_failed_and_resumes_on_the_next_sweep(tmp_path, monkeypatch):
    path = write_config(tmp_path, [{"arm": "plain", "share": 0.5}])
    real, calls = chain.train_model, []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("disk full")
        return real(*a, **k)
    monkeypatch.setattr(chain, "train_model", flaky)
    first = sweep.run_sweep(path, workers=1, out=lambda s: None)
    runs = tmp_path / "runs"
    assert first[0]["status"] == "failed" and "disk full" in first[0]["error"]
    assert json.loads((runs / "plain-s050-seed0" / "manifest.json").read_text())["status"] == "failed"
    second = sweep.run_sweep(path, workers=1, out=lambda s: None)
    assert second[0]["status"] == "ok" and len(calls) == 3          # generation 0 was not trained again
    assert json.loads((runs / "plain-s050-seed0" / "manifest.json").read_text())["status"] == "complete"
    assert not (runs / "errors" / "plain-s050-seed0.json").exists()


def test_two_worker_processes_share_generation_zero_and_set_their_threads_first(tmp_path):
    cells = [{"arm": "plain", "share": 0.0}, {"arm": "plain", "share": 1.0}]
    over = dict(DEFAULTS, threads=2, generations=1)
    path = write_config(tmp_path, cells, defaults=over)
    lines = []
    results = sweep.run_sweep(path, workers=2, out=lines.append)
    assert [r["status"] for r in results] == ["ok", "ok"], results
    assert [r["threads_at_start"] for r in results] == [2, 2]
    assert len({r["pid"] for r in results}) == 2
    runs = tmp_path / "runs"
    assert len(list((runs / "gen0").glob("*.pt"))) == 1 and not list((runs / "gen0").glob("*.lock"))
    rec = [json.loads((runs / r["chain_id"] / "rounds" / "round-00.jsonl").read_text()) for r in results]
    assert rec[0]["capability"] == rec[1]["capability"]


def test_shipped_configs_hold_the_tiers_of_the_protocol_at_the_recommended_size():
    import pathlib
    configs = pathlib.Path(__file__).resolve().parents[1] / "configs"
    cells = {}
    for name in ("tierA", "tierB", "tierC"):
        cfg = sweep.load_config(configs / f"{name}.json")
        jobs = sweep.jobs_of(cfg)
        assert cfg["smoke"] is False and cfg["seeds"] == [0, 1, 2] and cfg["out_root"].name == "runs"
        for job in jobs:
            c = job["config"]
            assert c["model"] == {"d_model": 48, "n_layers": 2, "n_heads": 4, "dropout": 0.0, "max_len": 200}
            assert (c["steps"], c["batch_size"], c["lr"], c["n_pairs"], c["generations"]) == (1000, 8, 0.004, 6000, 5)
            assert c["eval_split"] == "test" and c["threads"] == 1
            chain.validate(sweep.chain_config(c))
        cells[name] = sorted({(c["arm"], c["share"], c["mode"], c["temperature"]) for c in (j["config"] for j in jobs)})
        assert len(jobs) == 3 * len(cells[name])
    assert cells["tierA"] == [("plain", s, "ADD", 1.0) for s in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert cells["tierB"] == [("prov-filter", 0.5, "ADD", 1.0), ("prov-filter", 0.75, "ADD", 1.0),
                              ("prov-tag", 0.5, "ADD", 1.0), ("prov-tag", 0.75, "ADD", 1.0), ("prov-tag", 1.0, "ADD", 1.0)]
    assert cells["tierC"] == [("choice-lik", 0.5, "ADD", 1.0), ("choice-lik", 1.0, "ADD", 1.0),
                              ("plain", 0.0, "FULL", 1.0), ("plain", 0.5, "ADD", 0.8), ("plain", 0.5, "ADD", 1.2),
                              ("plain", 0.5, "FULL", 1.0), ("plain", 1.0, "FULL", 1.0)]
    smoke = sweep.load_config(configs / "smoke.json")
    jobs = sweep.jobs_of(smoke)
    assert smoke["smoke"] is True and smoke["out_root"].parent.name == "runs-smoke" and len(jobs) == 2
    assert {j["config"]["eval_split"] for j in jobs} == {"val"}      # a smoke run does not read the test split
    assert [(j["config"]["share"], j["config"]["generations"]) for j in jobs] == [(0.0, 2), (1.0, 2)]


def test_plan_counts_chains_lists_the_finished_ones_and_gives_an_estimate(tmp_path):
    cells = [{"arm": "plain", "share": 0.0}, {"arm": "choice-lik", "share": 1.0}]
    path = write_config(tmp_path, cells, defaults=dict(DEFAULTS, generations=2))
    text = sweep.plan_text(path, workers=2)
    assert "2 chains" in text and "2 cells x 1 seeds" in text and "finished: 0 of 2" in text
    assert "no estimate" in text                                     # no timing file yet

    timing = {"measured": "test", "config": sweep.cost_key(sweep.jobs_of(sweep.load_config(path))[0]["config"]),
              "gen0_s": 100.0, "generation_fixed_s": 50.0, "sample_s_per_output": 0.01}
    (tmp_path / "configs" / "timing.json").write_text(json.dumps(timing))
    text = sweep.plan_text(path, workers=2)
    # generation 0 once (shared) + 2 x 50 (share 0) + 2 x (50 + 24 outputs x 4 candidates x 0.01)
    assert "301.9 CPU-seconds" in text and "ESTIMATE" in text and "151 s" in text

    timing["config"]["steps"] = 999                                  # measured at another size: not used
    (tmp_path / "configs" / "timing.json").write_text(json.dumps(timing))
    assert "no estimate" in sweep.plan_text(path, workers=2)
    timing["config"]["steps"] = 12
    (tmp_path / "configs" / "timing.json").write_text(json.dumps(timing))

    sweep.run_sweep(path, workers=1, out=lambda s: None)
    text = sweep.plan_text(path, workers=2)
    assert "finished: 2 of 2" in text and "[finished] plain-s000-seed0" in text and "0.0 CPU-seconds" in text
