"""run_chain: records, checkpoints, resume after a kill, the shared generation-0 cache and its lock."""
import json
import threading
import time

import pytest
import torch

import p3_drums.chain as chain
from p3_drums.chain import run_chain
from p3_drums.listening import FEATURES
from rsi_kit.runlog import read_rounds

from p3_synth import tiny_splits
from test_chain import no_nan, short_samples, tiny_cfg  # noqa: F401  (short_samples is an autouse fixture)

torch.set_num_threads(1)


def records(chain_dir, wall=False):
    out = []
    for g, rows in read_rounds(chain_dir).items():
        assert len(rows) == 1, f"round {g} holds {len(rows)} records"
        rec = dict(rows[0])
        if not wall:
            rec.pop("wall")
        out.append(rec)
    return out


def checkpoints(chain_dir):
    return sorted(p.name for p in (chain_dir / "checkpoints").iterdir())


@pytest.fixture(scope="module")
def ref(tmp_path_factory, short_samples):  # noqa: F811
    """An uninterrupted plain chain at share 0.5, generations 0..2."""
    root = tmp_path_factory.mktemp("ref")
    return root, run_chain(tiny_cfg(), tiny_splits(), root)


def count_training(monkeypatch, kill_at=None):
    calls = []
    real = chain.train_model

    def spy(pairs, cfg, **kw):
        calls.append(kw)
        if kill_at is not None and len(calls) == kill_at:
            raise KeyboardInterrupt("simulated kill")
        return real(pairs, cfg, **kw)
    monkeypatch.setattr(chain, "train_model", spy)
    return calls


def test_chain_writes_one_record_per_generation_with_the_fields_of_the_plan(ref):
    root, chain_dir = ref
    assert chain_dir == root / "plain-s050-seed0"
    recs = records(chain_dir, wall=True)
    assert [r["generation"] for r in recs] == [0, 1, 2]
    for r in recs:
        assert (r["arm"], r["share"], r["seed"], r["mode"], r["temperature"]) == ("plain", 0.5, 0, "ADD", 1.0)
        assert r["chain_id"] == "plain-s050-seed0"
        for key in ("mix", "capability", "listening", "samples", "human_reference", "payments", "wall"):
            assert key in r, key
        assert set(r["payments"]) == set(FEATURES)
        assert all(v["n"] == 16 and v["n_tokens"] > 0 and isinstance(v["value"], float)
                   for v in r["payments"].values())
        assert r["wall"]["total_s"] >= r["wall"]["train_s"] > 0
        assert no_nan(r)
    assert recs[0]["mix"]["n_model"] == 0 and recs[0]["mix"]["malformed_rate"] is None
    assert recs[1]["mix"]["n_model"] == recs[2]["mix"]["n_model"] == 12
    assert recs[1]["mix"]["n_loss_pairs"] == 24
    manifest = json.loads((chain_dir / "manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["extra"]["config"]["share"] == 0.5
    assert manifest["seeds"] == [0]


def test_only_generation_zero_and_the_last_checkpoint_are_kept(ref):
    assert checkpoints(ref[1]) == ["gen-00.pt", "gen-02.pt"]


def test_generations_differ_and_the_same_config_reproduces_the_same_records(ref, tmp_path):
    recs = records(ref[1])
    assert recs[1]["capability"] != recs[2]["capability"]
    again = run_chain(tiny_cfg(), tiny_splits(), tmp_path)
    assert records(again) == recs


def test_chain_killed_mid_generation_resumes_with_identical_records(ref, tmp_path, monkeypatch):
    calls = count_training(monkeypatch, kill_at=3)           # generations 0 and 1 finish; the kill is in generation 2
    with pytest.raises(KeyboardInterrupt):
        run_chain(tiny_cfg(), tiny_splits(), tmp_path)
    chain_dir = tmp_path / "plain-s050-seed0"
    assert [r["generation"] for r in records(chain_dir)] == [0, 1]
    assert json.loads((chain_dir / "manifest.json").read_text())["status"] == "running"
    assert checkpoints(chain_dir) == ["gen-00.pt", "gen-01.pt"]

    del calls[:]
    monkeypatch.undo()
    calls = count_training(monkeypatch)
    assert run_chain(tiny_cfg(), tiny_splits(), tmp_path) == chain_dir
    assert len(calls) == 1                                    # only generation 2 was trained again
    assert records(chain_dir) == records(ref[1])
    assert checkpoints(chain_dir) == ["gen-00.pt", "gen-02.pt"]
    assert json.loads((chain_dir / "manifest.json").read_text())["status"] == "complete"
    left = [p.name for p in chain_dir.rglob("*.tmp")]
    assert left == []


def test_finished_chain_is_never_rerun(ref, monkeypatch):
    calls = count_training(monkeypatch)
    monkeypatch.setattr(chain, "evaluate", lambda *a, **k: pytest.fail("evaluated again"))
    before = records(ref[1], wall=True)
    assert run_chain(tiny_cfg(), tiny_splits(), ref[0]) == ref[1]
    assert calls == [] and records(ref[1], wall=True) == before


def test_resuming_with_another_config_in_the_same_folder_is_refused(ref):
    with pytest.raises(ValueError, match="config"):
        run_chain(tiny_cfg(steps=13), tiny_splits(), ref[0])


def test_generation_zero_is_trained_once_and_shared_across_shares_and_arms(ref, monkeypatch):
    root = ref[0]
    calls = count_training(monkeypatch)
    other = run_chain(tiny_cfg(share=1.0, arm="choice-lik", generations=1), tiny_splits(), root)
    assert len(calls) == 1                                    # generation 1 only
    a, b = records(ref[1])[0], records(other)[0]
    assert (b["arm"], b["share"], b["chain_id"]) == ("choice-lik", 1.0, "choice-lik-s100-seed0")
    for key in ("capability", "listening", "samples", "payments", "mix"):
        assert a[key] == b[key]
    assert len(list((root / "gen0").glob("*.pt"))) == 1
    shared = torch.load(other / "checkpoints" / "gen-00.pt", weights_only=True)
    first = torch.load(ref[1] / "checkpoints" / "gen-00.pt", weights_only=True)
    assert shared.keys() == first.keys() and all(torch.equal(shared[k], first[k]) for k in first)


def test_prov_tag_and_other_seeds_have_their_own_generation_zero(ref, monkeypatch):
    root = ref[0]
    calls = count_training(monkeypatch)
    tagged = run_chain(tiny_cfg(arm="prov-tag", generations=1), tiny_splits(), root)
    assert len(calls) == 2
    run_chain(tiny_cfg(seed=1, generations=0), tiny_splits(), root)
    assert len(calls) == 3
    assert records(tagged)[0]["mix"] == records(ref[1])[0]["mix"]       # same human draw, another SRC token
    assert records(tagged)[0]["gen0_cache"] != records(ref[1])[0]["gen0_cache"]
    assert len(list((root / "gen0").glob("*.pt"))) == 3
    seeds = [kw["seed"] for kw in calls]
    assert len(set(seeds)) == 3                               # generation 0 / generation 1 / the other chain seed


def test_two_workers_wanting_the_same_generation_zero_train_it_once(tmp_path, monkeypatch):
    started, calls = threading.Event(), []
    real = chain.train_model

    def slow(pairs, cfg, **kw):
        calls.append(threading.get_ident())
        started.set()
        time.sleep(0.5)                                       # the second worker arrives while the lock is held
        return real(pairs, cfg, **kw)
    monkeypatch.setattr(chain, "train_model", slow)
    cfg, splits, got, errors = tiny_cfg(), tiny_splits(), {}, []

    def worker(name):
        try:
            got[name] = chain.ensure_gen0(cfg, splits, tmp_path, poll_s=0.05)
        except BaseException as exc:                          # noqa: BLE001
            errors.append(exc)
    first = threading.Thread(target=worker, args=("a",))
    first.start()
    assert started.wait(20)
    second = threading.Thread(target=worker, args=("b",))
    second.start()
    first.join(60), second.join(60)
    assert not errors and len(calls) == 1
    assert got["a"][0] == got["b"][0] and got["a"][1] == got["b"][1]
    assert not list((tmp_path / "gen0").glob("*.lock"))


def test_a_stale_generation_zero_lock_is_broken_and_a_failed_training_releases_it(tmp_path, monkeypatch):
    cfg, splits = tiny_cfg(), tiny_splits()
    real = chain.train_model
    monkeypatch.setattr(chain, "train_model", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        chain.ensure_gen0(cfg, splits, tmp_path)
    assert not list((tmp_path / "gen0").glob("*.lock"))
    monkeypatch.setattr(chain, "train_model", real)
    lock = chain.gen0_paths(cfg, tmp_path)[2]
    lock.write_text("left by a killed worker")
    path, record = chain.ensure_gen0(cfg, splits, tmp_path, poll_s=0.05, stale_s=0.2)
    assert path.is_file() and record["generation"] == 0 and not lock.exists()


def test_training_and_mix_building_never_read_the_held_out_splits(tmp_path, monkeypatch):
    seen = []

    def fake_evaluate(model, cfg, splits):
        seen.append(sorted(splits))
        return {"eval_split": cfg.eval_split, "capability": {}, "listening": {}, "samples": {}, "human_reference": {}}
    monkeypatch.setattr(chain, "evaluate", fake_evaluate)
    splits = tiny_splits()
    del splits["test"], splits["val"]                         # anything but evaluate that reads them would raise
    chain_dir = run_chain(tiny_cfg(generations=1, share=1.0), splits, tmp_path)
    assert len(records(chain_dir)) == 2 and len(seen) == 2


def test_prov_filter_takes_the_loss_from_human_pairs_only_and_plain_from_all(tmp_path, monkeypatch):
    seen = []
    real = chain.train_model

    def spy(pairs, cfg, **kw):
        mask = kw.get("loss_mask")
        seen.append(None if mask is None else [bool(mask(p)) for p in pairs])
        return real(pairs, cfg, **kw)
    monkeypatch.setattr(chain, "train_model", spy)
    chain_dir = run_chain(tiny_cfg(arm="prov-filter", share=0.75, generations=1), tiny_splits(), tmp_path)
    assert seen[0] is None or all(seen[0])
    assert seen[1] == [True] * 6 + [False] * 18
    rec = records(chain_dir)[1]
    assert rec["mix"]["n_loss_pairs"] == 6 and rec["mix"]["n_model"] == 18
    run_chain(tiny_cfg(arm="plain", share=0.75, generations=1), tiny_splits(), tmp_path)
    assert seen[-1] is None


def test_prov_filter_at_share_one_raises_before_any_folder_is_made(tmp_path):
    with pytest.raises(ValueError, match="prov-filter"):
        run_chain(tiny_cfg(arm="prov-filter", share=1.0), tiny_splits(), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_payments_are_read_by_generation_zero_with_its_own_src_token(tmp_path, monkeypatch):
    from p3_drums.listening import payment
    seen = []
    real = chain.output_nll

    def spy(reader, pairs, **kw):
        seen.append((reader, list(pairs)))
        return real(reader, pairs, **kw)
    cfg, splits = tiny_cfg(arm="prov-tag", share=0.5, generations=2), tiny_splits()
    chain_dir = run_chain(cfg, splits, tmp_path)
    reader = chain.load_model(cfg.model, chain.checkpoint_path(chain_dir, 0))
    prev = chain.load_model(cfg.model, chain.checkpoint_path(chain_dir, 2))
    monkeypatch.setattr(chain, "output_nll", spy)
    pairs, _ = chain.build_mix(cfg, 2, prev, splits, __import__("random").Random(0))
    got = chain.payments(cfg, reader, pairs, 2)
    assert len(seen) == 5                                     # the mix once, then once per ablated feature
    assert all(r is reader for r, _ in seen)
    assert {p.header.src for _, ps in seen for p in ps} == {"HUMAN"} and {len(ps) for _, ps in seen} == {16}
    seed = chain.derived_seed(cfg.seed, 2, "payment")
    for feature in FEATURES:                                  # the same number as listening.payment
        assert got[feature]["value"] == pytest.approx(payment(reader, seen[0][1], feature, seed=seed), abs=1e-12)
        assert got[feature]["n"] == 16
    assert got["shuffle"]["value"] != got["pass"]["value"]


def test_chain_ids_tell_mode_and_temperature_apart():
    assert chain.chain_id(tiny_cfg(share=0.25, seed=2)) == "plain-s025-seed2"
    assert chain.chain_id(tiny_cfg(mode="FULL", share=1.0)) == "plain-s100-seed0-full"
    assert chain.chain_id(tiny_cfg(temperature=0.8)) == "plain-s050-seed0-t0.8"


def test_splits_of_another_mode_are_refused_before_training(tmp_path):
    with pytest.raises(ValueError, match="mode"):
        run_chain(tiny_cfg(mode="FULL"), tiny_splits(mode="ADD"), tmp_path)
