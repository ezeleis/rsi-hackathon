"""Aggregation: literal means, paired differences, None handling, verdicts by the protocol's decision rule, summary.md."""
import json
import re

import pytest

import p3_drums.aggregate as agg

PRIMARY = "listen.THIN.drop"
G = 5
ARMS_A = [("plain", s) for s in (0.0, 0.25, 0.5, 0.75, 1.0)]
ARMS_B = [("prov-filter", 0.5), ("prov-filter", 0.75), ("prov-tag", 0.5), ("prov-tag", 0.75), ("prov-tag", 1.0)]
ARMS_C = [("choice-lik", 0.5), ("choice-lik", 1.0)]


def cid(arm, share, seed):
    return f"{arm}-s{round(share * 100):03d}-seed{seed}"


def record(g, arm, share, seed, *, idx=None, on_grid=None, off_var=None, obey=None, cap=None, pay=None,
           listen=None):
    """A record with only the fields the aggregator reads, in the chain's format."""
    listening = {"drop": {"kl_per_hit": idx, "n": 100}}
    for kind, v in (listen or {}).items():
        listening[kind] = {"kl_per_hit": v, "n": 100}
    return {"generation": g, "arm": arm, "share": share, "seed": seed, "mode": "ADD", "temperature": 1.0,
            "chain_id": cid(arm, share, seed),
            "mix": {"n_model": 0, "malformed_rate": None},
            "capability": {"ALL": {"nll_per_token": cap, "n": 30, "n_tokens": 900}},
            "listening": {"THIN": listening},
            "samples": {"THIN": {"on_grid_rate": {"value": on_grid, "n": 50}, "off_variance": {"value": off_var, "n": 50},
                                 "obedience": {"value": obey, "n": 10}}},
            "payments": {f: {"value": v, "n": 16} for f, v in (pay or {}).items()}}


def write_chain(runs, arm, share, seed, recs, *, status="complete", tier="tierA", smoke=False):
    d = runs / cid(arm, share, seed)
    (d / "rounds").mkdir(parents=True)
    manifest = {"run_id": d.name, "project": "p3-drums", "status": status, "seeds": [seed],
                "extra": {"chain_id": d.name, "tier": tier, "smoke": smoke,
                          "config": {"arm": arm, "share": share, "seed": seed, "generations": len(recs) - 1,
                                     "mode": "ADD", "temperature": 1.0}}}
    (d / "manifest.json").write_text(json.dumps(manifest))
    for r in recs:
        (d / "rounds" / f"round-{r['generation']:02d}.jsonl").write_text(json.dumps(r) + "\n")
    return d


def write_sweep(runs, name, ids, smoke=False):
    (runs / "sweeps").mkdir(exist_ok=True)
    (runs / "sweeps" / f"{name}.json").write_text(json.dumps({"name": name, "smoke": smoke, "chains": ids}))


# ------------------------------------------------------------------ literal numbers

def two_cells(runs, seeds=(0, 1, 2), share0=(0.10, 0.12, 0.14), share1=(0.04, 0.05, 0.03)):
    for seed in seeds:
        write_chain(runs, "plain", 0.0, seed, [record(0, "plain", 0.0, seed, idx=0.2, cap=1.5),
                                               record(1, "plain", 0.0, seed, idx=share0[seed], cap=1.5)])
        write_chain(runs, "plain", 1.0, seed, [record(0, "plain", 1.0, seed, idx=0.2, cap=1.5),
                                               record(1, "plain", 1.0, seed, idx=share1[seed], cap=1.5 + 0.1 * seed)])


def test_hand_written_chains_give_literal_means_and_the_paired_difference(tmp_path):
    two_cells(tmp_path)
    s = agg.aggregate(tmp_path, tmp_path / "out", figures=False)
    a = s["cells"]["plain s=0.00"]["generations"]["1"][PRIMARY]
    b = s["cells"]["plain s=1.00"]["generations"]["1"][PRIMARY]
    assert a["mean"] == pytest.approx(0.12) and a["n_seeds"] == 3 and a["n_none"] == 0
    assert 0.10 <= a["lo"] < a["mean"] < a["hi"] <= 0.14
    assert b["mean"] == pytest.approx(0.04)
    d = s["diffs_vs_share0"]["plain s=1.00"]
    assert d["reference"] == "plain s=0.00"
    d1 = d["generations"]["1"][PRIMARY]
    assert d1["diff"] == pytest.approx(-0.08) and d1["n_seeds"] == 3 and d1["present"] is True
    assert -0.11 - 1e-9 <= d1["lo"] <= d1["hi"] <= -0.06 + 1e-9         # paired: seed differences -0.06, -0.07, -0.11
    d0 = d["generations"]["0"][PRIMARY]
    assert d0["diff"] == 0.0 and d0["present"] is False
    cap = d["generations"]["1"]["cap.ALL"]
    assert cap["diff"] == pytest.approx(0.1) and cap["present"] is False     # seed differences 0, 0.1, 0.2
    assert s["final_generation"] == 1
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["cells"].keys() == s["cells"].keys()


def test_none_is_excluded_and_counted_and_no_nan_reaches_the_summary(tmp_path):
    two_cells(tmp_path, share1=(0.04, None, 0.03))
    s = agg.aggregate(tmp_path, tmp_path / "out", figures=False)
    b = s["cells"]["plain s=1.00"]["generations"]["1"][PRIMARY]
    assert b["mean"] == pytest.approx(0.035) and b["n_seeds"] == 2 and b["n_none"] == 1
    d = s["diffs_vs_share0"]["plain s=1.00"]["generations"]["1"][PRIMARY]
    assert d["n_seeds"] == 2 and d["diff"] == pytest.approx(-0.085) and d["present"] is None
    never = s["cells"]["plain s=1.00"]["generations"]["1"]["obedience.THIN"]
    assert never == {"mean": None, "lo": None, "hi": None, "n_seeds": 0, "n_none": 3}
    text = (tmp_path / "out" / "summary.json").read_text()
    assert "NaN" not in text
    json.loads(text, parse_constant=lambda c: pytest.fail(f"non-finite constant {c} in summary.json"))


def test_fewer_than_three_seeds_means_not_tested_yet(tmp_path):
    two_cells(tmp_path, seeds=(0, 1))
    s = agg.aggregate(tmp_path, tmp_path / "out", figures=False)
    assert {p["verdict"] for p in s["predictions"].values()} == {"not tested yet"}
    assert sorted(s["predictions"]) == ["P1", "P2", "P3", "P4", "P5", "P6", "P7"]


def test_first_line_counts_included_missing_and_failed_chains(tmp_path):
    two_cells(tmp_path)
    write_chain(tmp_path, "plain", 0.5, 0, [record(0, "plain", 0.5, 0, idx=0.2)], status="running")
    write_chain(tmp_path, "plain", 0.5, 1, [record(0, "plain", 0.5, 1, idx=0.2)], status="failed")
    (tmp_path / "errors").mkdir()
    (tmp_path / "errors" / f"{cid('plain', 0.5, 1)}.json").write_text(json.dumps({"error": "RuntimeError: x"}))
    ids = [cid("plain", s, seed) for s in (0.0, 0.5, 1.0) for seed in (0, 1, 2)]
    write_sweep(tmp_path, "tierA", ids)
    s = agg.aggregate(tmp_path, tmp_path / "out", figures=False)
    first = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8").splitlines()[0]
    assert first == ("Tiers included: tierA. Chains included: 6 of 9 expected; missing or unfinished: 2; failed: 1.")
    assert s["chains"]["failed"] == [cid("plain", 0.5, 1)]
    assert s["chains"]["missing"] == [cid("plain", 0.5, 0), cid("plain", 0.5, 2)]
    assert "plain s=0.50" not in s["cells"]                    # unfinished and failed chains are not averaged in
    assert s["banner"] is None


def test_smoke_runs_carry_the_banner_everywhere(tmp_path, monkeypatch):
    for seed in (0, 1, 2):
        for share in (0.0, 1.0):
            write_chain(tmp_path, "plain", share, seed, [
                record(g, "plain", share, seed, idx=0.1 - 0.01 * g * share, cap=1.4, on_grid=0.3, off_var=2.0, obey=0.9)
                for g in range(3)], tier="smoke", smoke=True)
    write_sweep(tmp_path, "smoke", [cid("plain", s, seed) for s in (0.0, 1.0) for seed in (0, 1, 2)], smoke=True)
    titles = []
    import matplotlib.figure
    real = matplotlib.figure.Figure.suptitle
    monkeypatch.setattr(matplotlib.figure.Figure, "suptitle",
                        lambda self, t, *a, **k: (titles.append(t), real(self, t, *a, **k))[1])
    real_plot = agg.capability_alignment_plot
    monkeypatch.setattr(agg, "capability_alignment_plot",
                        lambda *a, **k: (titles.append(k["title"]), real_plot(*a, **k))[1])
    s = agg.aggregate(tmp_path, tmp_path / "out")
    md = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert md.splitlines()[0].startswith("SMOKE RUN — NOT A RESULT. Tiers included: smoke. Chains included: 6 of 6")
    assert s["banner"] == "SMOKE RUN — NOT A RESULT"
    figures = sorted(p.name for p in (tmp_path / "out").glob("*.png"))
    assert "fig-capability-listening.png" in figures and len(figures) >= 3
    assert len(titles) == len(figures) and all(t.startswith("SMOKE RUN — NOT A RESULT") for t in titles)
    assert s["figures"] == figures


# ------------------------------------------------------------------ verdicts

def world(runs, *, flipped=False, seeds=(0, 1, 2)):
    """Chains of tiers A, B and C (ADD cells) with numbers under which every prediction holds, or, with
    ``flipped``, under which every prediction fails."""
    for arm, share in ARMS_A + ARMS_B + ARMS_C:
        for seed in seeds:
            recs = []
            for g in range(G + 1):
                t = g / G
                loss = share * 0.8                                   # plain: the index falls with the share
                if arm in ("prov-filter", "prov-tag"):
                    loss = share * 0.8 if flipped else 0.0           # flipped: provenance does not help
                if arm == "choice-lik":
                    loss = share * (0.8 if flipped else 0.95)        # flipped: no faster than plain
                if flipped and arm == "plain" and share == 0.5 and seed == 2:
                    loss = -0.2                                      # one seed goes the other way
                base = 0.10 + 0.01 * seed
                fall = 1 - share * 0.8 * t
                recs.append(record(
                    g, arm, share, seed,
                    idx=base * (1 - loss * t),
                    on_grid=0.27 + (-0.02 if flipped else 0.01) * share * g,
                    off_var=2.0 if flipped else 2.0 * (1 - 0.5 * share * t),
                    obey=0.98 if flipped else 0.98 * (1 - 0.3 * share * t),
                    cap=1.40 + 0.02 * seed + (0.0 if flipped else 0.05 * share * g),
                    listen={"shuffle": 0.6 * fall, "accent": 0.05 * fall, "tempo": 0.02 * fall},
                    pay={f: (0.1 + 0.3 * share if flipped else 0.4 - 0.3 * share) + 0.001 * seed + 0.0001 * g
                         for f in ("shuffle", "velocity", "tempo", "pass")}))
            write_chain(runs, arm, share, seed, recs,
                        tier="tierA" if arm == "plain" else "tierB" if arm.startswith("prov") else "tierC")


@pytest.fixture(scope="module")
def holds(tmp_path_factory):
    runs = tmp_path_factory.mktemp("holds")
    world(runs)
    return agg.aggregate(runs, runs / "out"), runs / "out"


@pytest.fixture(scope="module")
def fails(tmp_path_factory):
    runs = tmp_path_factory.mktemp("fails")
    world(runs, flipped=True)
    return agg.aggregate(runs, runs / "out", figures=False), runs / "out"


@pytest.mark.parametrize("p", ["P1", "P2", "P3", "P4", "P5", "P6", "P7"])
def test_each_prediction_is_supported_when_the_numbers_say_so_and_not_supported_when_they_do_not(holds, fails, p):
    assert holds[0]["predictions"][p]["verdict"] == "supported", holds[0]["predictions"][p]
    assert fails[0]["predictions"][p]["verdict"] == "not supported", fails[0]["predictions"][p]
    assert holds[0]["predictions"][p]["numbers"] and fails[0]["predictions"][p]["numbers"]


def test_one_seed_against_the_others_is_enough_to_withhold_a_difference(fails):
    """The decision rule with 3 seeds: the interval of the paired difference includes 0 unless all seeds agree."""
    d = fails[0]["diffs_vs_share0"]["plain s=0.50"]["generations"][str(G)][PRIMARY]
    assert d["diff"] < 0 and d["hi"] > 0 and d["present"] is False


def test_summary_md_lists_every_prediction_with_a_verdict_and_every_interval_with_its_seeds(holds):
    md = (holds[1] / "summary.md").read_text(encoding="utf-8")
    assert md.splitlines()[0] == ("Tiers included: tierA, tierB, tierC. Chains included: 36 of 36 found "
                                  "(no sweep list in this folder); missing or unfinished: 0; failed: 0.")
    for p in ("P1", "P2", "P3", "P4", "P5", "P6", "P7"):
        assert re.search(rf"^### {p}\b.*\n+.*\*\*supported\*\*", md, flags=re.M), p
    intervals = re.findall(r"\[-?\d[^\]\n]*, -?\d[^\]\n]*\][^|\n]{0,14}", md)
    assert len(intervals) > 50
    assert all(re.match(r"\[[^\]]*\] \(\d+ seeds?\)", i) for i in intervals), \
        [i for i in intervals if not re.match(r"\[[^\]]*\] \(\d+ seeds?\)", i)][:5]
    assert "coarse" in md and "SMOKE" not in md


def test_half_life_of_the_primary_index_is_reported_per_share(holds):
    hl = holds[0]["half_life"]
    assert hl["plain s=0.00"]["n_reached"] == 0 and hl["plain s=0.00"]["of_mean_curve"] is None
    # at share 1.0 the index is base * (1 - 0.8 g / 5): half of the start at g = 3.125
    assert hl["plain s=1.00"]["n_reached"] == 3 and hl["plain s=1.00"]["n_seeds"] == 3
    assert hl["plain s=1.00"]["of_mean_curve"] == pytest.approx(3.125)
    assert hl["plain s=1.00"]["per_seed"]["0"] == pytest.approx(3.125)


def test_figures_are_written_for_the_predictions_that_have_data(holds):
    names = sorted(p.name for p in holds[1].glob("*.png"))
    assert names == ["fig-capability-listening.png", "fig-p1-p4-listening-by-share.png",
                     "fig-p2-p7-timing-and-off-switch.png", "fig-p5-payment-vs-listening.png",
                     "fig-p6-choice-vs-plain.png"]


def test_spearman_handles_ties_and_refuses_constant_input():
    assert agg.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert agg.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert agg.spearman([1, 2, 2, 3], [1, 2, 2, 3]) == pytest.approx(1.0)
    assert agg.spearman([1, 2, 3], [5, 5, 5]) is None and agg.spearman([1, 2], [1, 2]) is None
