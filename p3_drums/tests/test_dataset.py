import pytest

from p3_drums.dataset import Pair, build_splits, build_splits_with_stats, load_splits, save_splits
from p3_drums.midi import load_bars, tempo_bucket
from p3_drums.pairs import make_pair
from p3_drums.vocab import Header, Hit
from p3_helpers import BAR, STEP, make_raw

SPLITS = ("pool_a", "pool_b", "val", "test")


def rows_standard(n_train=20, n_val=3, n_test=3, n_bars=9):
    rows = [{"id": f"tr{i}", "split": "train", "n_bars": n_bars, "bpm": 60 + 7 * i} for i in range(n_train)]
    rows += [{"id": f"va{i}", "split": "validation", "n_bars": n_bars} for i in range(n_val)]
    rows += [{"id": f"te{i}", "split": "test", "n_bars": n_bars} for i in range(n_test)]
    return rows


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    rows = rows_standard() + [{"id": "waltz", "split": "train", "time_signature": "3-4"}]
    return make_raw(tmp_path_factory.mktemp("raw"), rows)


@pytest.fixture(scope="module")
def splits(raw):
    return build_splits(raw, seed=0)


def files(pairs):
    return {p.file_id for p in pairs}


def test_keys_and_file_disjointness(splits):
    assert tuple(splits) == SPLITS
    sets = [files(splits[k]) for k in SPLITS]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not sets[i] & sets[j]


def test_dataset_split_column_is_kept_and_train_is_divided_70_30_by_file(splits):
    a, b = files(splits["pool_a"]), files(splits["pool_b"])
    assert a | b == {f"tr{i}" for i in range(20)}
    assert (len(a), len(b)) == (14, 6)
    assert files(splits["val"]) == {"va0", "va1", "va2"}
    assert files(splits["test"]) == {"te0", "te1", "te2"}


def test_only_four_four_files_are_used(splits):
    assert all("waltz" not in files(splits[k]) for k in SPLITS)


def test_every_window_gives_one_pair_per_task_with_hop_one_bar(splits):
    for k in SPLITS:
        by_file = {}
        for p in splits[k]:
            by_file.setdefault(p.file_id, []).append(p.header.task)
        for tasks in by_file.values():
            assert len(tasks) == 8 * 3                       # 9 bars -> 8 windows
            assert {t: tasks.count(t) for t in set(tasks)} == {"CONT": 8, "SPLIT": 8, "THIN": 8}


def test_headers_are_add_none_and_carry_the_files_tempo_bucket(splits):
    for p in splits["pool_a"] + splits["pool_b"]:
        assert isinstance(p, Pair) and isinstance(p.header, Header)
        assert (p.header.mode, p.header.src) == ("ADD", "NONE")
        bpm = 60 + 7 * int(p.file_id[2:])
        assert p.header.tempo == tempo_bucket(bpm)


def test_pairs_equal_make_pair_on_the_files_bars(raw, splits):
    te0 = [p for p in splits["test"] if p.file_id == "te0"]
    path = next((raw / "groove").rglob("23_rock_*.mid"))        # te0 is row 23
    bars = load_bars(path)
    i = 0
    for w in range(len(bars) - 1):
        for task in ("CONT", "SPLIT", "THIN"):
            p = te0[i]
            i += 1
            assert p.header.task == task
            inp, out, _ = make_pair(bars[w], bars[w + 1], task, "ADD", p.header.pass_on)
            assert (p.inp, p.out) == (inp, out)
    assert i == len(te0)


def test_pass_on_is_drawn_at_about_ten_percent_and_has_an_empty_target(splits):
    allp = [p for k in SPLITS for p in splits[k]]
    assert len(allp) == 26 * 8 * 3
    on = [p for p in allp if p.header.pass_on]
    assert 0.05 < len(on) / len(allp) < 0.15
    assert all(p.out == [] for p in on)
    assert any(p.out for p in allp if not p.header.pass_on)


def test_same_seed_reproduces_and_another_seed_differs(raw, splits):
    again = build_splits(raw, seed=0)
    assert again == splits
    other = build_splits(raw, seed=1)
    assert files(other["pool_a"]) != files(splits["pool_a"])
    assert [p.header.pass_on for p in other["test"]] != [p.header.pass_on for p in splits["test"]]
    assert files(other["test"]) == files(splits["test"])


def test_full_mode_keyword(raw):
    full = build_splits(raw, seed=0, mode="FULL")
    assert all(p.header.mode == "FULL" for k in SPLITS for p in full[k])
    thin = [p for p in full["test"] if p.header.task == "THIN"]
    assert all(p.out == [h for h in p.inp if h.step >= 16] for p in thin if p.header.pass_on)
    assert all(set(h for h in p.inp if h.step >= 16) <= set(p.out) for p in thin)


def test_windows_with_two_empty_bars_are_skipped_and_one_bar_files_give_nothing(tmp_path):
    sparse = [(0, 36, 100), (3 * BAR, 38, 100)]                  # bars: hit, empty, empty, hit
    rows = [{"id": "sparse", "split": "test", "notes": sparse},
            {"id": "short", "split": "test", "n_bars": 1},
            {"id": "t0", "split": "train", "n_bars": 2}, {"id": "t1", "split": "train", "n_bars": 2},
            {"id": "v0", "split": "validation", "n_bars": 2}]
    s = build_splits(make_raw(tmp_path, rows), seed=0)
    assert files(s["test"]) == {"sparse"}
    assert len(s["test"]) == 2 * 3                               # windows (0,1) and (2,3); (1,2) is silent
    cont = [p for p in s["test"] if p.header.task == "CONT"]
    assert [(len(p.inp), len(p.out) if not p.header.pass_on else 0) for p in cont] in ([(1, 0), (0, 1)], [(1, 0), (0, 0)])


def test_a_file_listed_in_two_splits_is_refused(tmp_path):
    rows = rows_standard(4, 1, 1, n_bars=2)
    rows.append({"id": "tr0", "split": "test", "n_bars": 2})
    with pytest.raises(AssertionError, match="more than one"):
        build_splits(make_raw(tmp_path, rows), seed=0)


def test_missing_info_csv_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="info.csv"):
        build_splits(tmp_path, seed=0)


def test_save_and_load_round_trip_in_one_file(tmp_path, splits):
    path = tmp_path / "processed" / "splits.npz"
    save_splits(splits, path)
    assert path.is_file() and len(list(path.parent.iterdir())) == 1
    assert load_splits(path) == splits


def test_save_and_load_with_an_empty_split(tmp_path):
    h = Header("THIN", "ADD", "NONE", True, 2)
    s = {"pool_a": [Pair(h, [Hit(0, 0, 0, 7)], [], "f1")], "pool_b": [], "val": [], "test": []}
    save_splits(s, tmp_path / "s.npz")
    assert load_splits(tmp_path / "s.npz") == s


def test_stats_on_a_literal_dataset(tmp_path):
    # one file per split; every bar: kick on step 0 (on grid, vel 100), soft hat on step 2 played 30 ticks late
    def notes(n_bars):
        out = []
        for b in range(n_bars):
            out += [(b * BAR, 36, 100), (b * BAR + 2 * STEP + 30, 42, 50)]
        return out
    rows = [{"id": "a", "split": "train", "notes": notes(3), "bpm": 100},
            {"id": "b", "split": "train", "notes": notes(3), "bpm": 100},
            {"id": "v", "split": "validation", "notes": notes(5), "bpm": 60},
            {"id": "t", "split": "test", "notes": notes(2), "bpm": 200},
            {"id": "w", "split": "test", "time_signature": "3-4"}]
    splits, st = build_splits_with_stats(make_raw(tmp_path, rows), seed=0)
    assert splits == build_splits(tmp_path, seed=0)
    assert st["files_excluded_time_signature"] == 1
    assert {k: st["files"][k]["with_pairs"] for k in SPLITS} == {"pool_a": 1, "pool_b": 1, "val": 1, "test": 1}
    assert st["pairs"]["val"] == {"CONT": 4, "SPLIT": 4, "THIN": 4}
    assert st["pairs"]["test"] == {"CONT": 1, "SPLIT": 1, "THIN": 1}
    assert st["tempo_hist_pairs"]["val"] == [12, 0, 0, 0, 0, 0, 0, 0]
    assert st["tempo_hist_pairs"]["test"] == [0, 0, 0, 0, 0, 0, 0, 3]
    assert st["tempo_hist_files"]["pool_a"] == [0, 0, 0, 1, 0, 0, 0, 0]
    # all hits: half on the grid (kick), half at off bucket round(0.25 * 7) = 2 -> variance of {0, 2} = 1
    t = st["human_timing"]["val"]["all_hits"]
    assert (t["n"], t["on_grid_rate"], t["off_variance"]) == (10, 0.5, 1.0)
    assert t["off_hist"] == [0, 0, 0, 5, 0, 5, 0]            # buckets -3..3
    # natural THIN target (PASS not applied) = the hat of bar 2 only
    t = st["human_timing"]["val"]["thin_targets"]
    assert (t["n"], t["on_grid_rate"], t["off_variance"]) == (4, 0.0, 0.0)
    assert st["truncation"]["val"]["THIN"] == {"in": 0.0, "out": 0.0}
    assert st["empty_target_share"]["val"]["THIN"]["natural"] == 0.0
    assert st["empty_target_share"]["val"]["SPLIT"]["natural"] == 0.0
    n_pass = sum(p.header.pass_on for p in splits["val"])
    assert st["pass_on_share"]["val"] == pytest.approx(n_pass / 12)
