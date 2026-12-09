"""Build, save and load the human pair splits (pool A, pool B, validation, test) from the raw dataset folder."""
from __future__ import annotations

import csv
import pathlib
import random
from dataclasses import dataclass

import numpy as np

from .midi import load_bars, tempo_bucket
from .pairs import make_pair
from .vocab import MAX_LEN, MODES, PAD, TASKS, Header, Hit, decode_full, encode

SPLIT_KEYS = ("pool_a", "pool_b", "val", "test")
POOL_A_SHARE = 0.70
PASS_RATE = 0.10
TIME_SIGNATURE = "4-4"
_CSV_SPLIT = {"validation": "val", "test": "test"}


@dataclass
class Pair:
    header: Header
    inp: list[Hit]
    out: list[Hit]
    file_id: str


def _find_info_csv(raw_dir) -> pathlib.Path:
    raw_dir = pathlib.Path(raw_dir)
    found = sorted(raw_dir.rglob("info.csv")) if raw_dir.is_dir() else []
    if not found:
        raise FileNotFoundError(f"no info.csv under {raw_dir}; run scripts/download_gmd.py first")
    return found[0]


def _assign_files(rows: list[dict], seed: int) -> dict[str, list[dict]]:
    """Dataset split column -> our four keys; train files are divided 70/30 by file with the seed."""
    seen: dict[str, str] = {}
    for r in rows:
        if r["id"] in seen:
            where = "more than one split" if seen[r["id"]] != r["split"] else "more than one row"
            raise AssertionError(f"file id {r['id']!r} appears in {where} of info.csv")
        seen[r["id"]] = r["split"]
    out: dict[str, list[dict]] = {k: [] for k in SPLIT_KEYS}
    train = sorted((r for r in rows if r["split"] == "train"), key=lambda r: r["id"])
    random.Random(f"p3-pool-{seed}").shuffle(train)
    n_a = round(POOL_A_SHARE * len(train))
    out["pool_a"], out["pool_b"] = train[:n_a], train[n_a:]
    for r in rows:
        if r["split"] in _CSV_SPLIT:
            out[_CSV_SPLIT[r["split"]]].append(r)
        elif r["split"] != "train":
            raise ValueError(f"unknown split {r['split']!r} for file {r['id']!r}")
    return out


def _timing(offs: list[int]) -> dict:
    if not offs:
        return {"n": 0, "on_grid_rate": None, "off_variance": None, "off_hist": [0] * 7}
    a = np.asarray(offs, dtype=np.float64)
    return {"n": int(a.size), "on_grid_rate": float(np.mean(a == 0)), "off_variance": float(np.var(a)),
            "off_hist": [int(np.sum(a == b)) for b in range(-3, 4)]}


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def build_splits_with_stats(raw_dir, seed: int = 0, mode: str = "ADD") -> tuple[dict[str, list[Pair]], dict]:
    """``build_splits`` plus descriptive statistics of the human data (see DECISIONS.md for definitions)."""
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode!r}")
    info = _find_info_csv(raw_dir)
    with open(info, newline="", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    rows = [r for r in all_rows if r["time_signature"] == TIME_SIGNATURE]
    files = _assign_files(rows, seed)

    splits: dict[str, list[Pair]] = {}
    stats: dict = {
        "seed": seed, "mode": mode, "pass_rate_target": PASS_RATE,
        "files_in_info_csv": len(all_rows),
        "files_excluded_time_signature": len(all_rows) - len(rows),
        "files": {}, "windows": {}, "pairs": {}, "pass_on_share": {}, "truncation": {}, "empty_target_share": {},
        "mean_hits": {}, "human_timing": {}, "tempo_hist_pairs": {}, "tempo_hist_files": {},
    }
    for key in SPLIT_KEYS:
        pairs: list[Pair] = []
        n_with_pairs = n_windows = n_unreadable_ts = 0
        cnt = {t: {"n": 0, "pass": 0, "trunc_in": 0, "trunc_out": 0, "empty_nat": 0, "empty": 0,
                   "hits_in": 0, "hits_out_nat": 0} for t in TASKS}
        all_offs: list[int] = []
        target_offs = {t: [] for t in TASKS}
        hist_pairs = [0] * 8
        hist_files = [0] * 8
        for r in files[key]:
            bars = load_bars(info.parent / r["midi_filename"], beat_type_ok=(TIME_SIGNATURE,))
            if not bars:
                n_unreadable_ts += 1
                continue
            rng = random.Random(f"p3-pass-{seed}-{r['id']}")
            tempo = tempo_bucket(bars[0].bpm)
            n_before = len(pairs)
            for w in range(len(bars) - 1):
                b1, b2 = bars[w], bars[w + 1]
                if not b1.hits and not b2.hits:
                    continue
                n_windows += 1
                for task in TASKS:
                    pass_on = rng.random() < PASS_RATE
                    inp, nat, flags = make_pair(b1, b2, task, mode, False)
                    out = make_pair(b1, b2, task, mode, True)[1] if pass_on else nat
                    pairs.append(Pair(Header(task, mode, "NONE", pass_on, tempo), inp, out, r["id"]))
                    c = cnt[task]
                    c["n"] += 1
                    c["pass"] += pass_on
                    c["trunc_in"] += flags["truncated_in"]
                    c["trunc_out"] += flags["truncated_out"]
                    c["empty_nat"] += not nat
                    c["empty"] += not out
                    c["hits_in"] += len(inp)
                    c["hits_out_nat"] += len(nat)
                    target_offs[task].extend(h.off for h in nat)
                    hist_pairs[tempo] += 1
            if len(pairs) > n_before:
                n_with_pairs += 1
                hist_files[tempo] += 1
                for b in bars:
                    all_offs.extend(h[1] for h in b.hits)
        splits[key] = pairs
        n_all = sum(c["n"] for c in cnt.values())
        stats["files"][key] = {"listed_4_4": len(files[key]), "with_pairs": n_with_pairs,
                               "no_bars_or_other_time_signature_in_midi": n_unreadable_ts}
        stats["windows"][key] = n_windows
        stats["pairs"][key] = {t: cnt[t]["n"] for t in TASKS}
        stats["pass_on_share"][key] = _rate(sum(c["pass"] for c in cnt.values()), n_all)
        stats["truncation"][key] = {t: {"in": _rate(cnt[t]["trunc_in"], cnt[t]["n"]),
                                        "out": _rate(cnt[t]["trunc_out"], cnt[t]["n"])} for t in TASKS}
        stats["empty_target_share"][key] = {t: {"natural": _rate(cnt[t]["empty_nat"], cnt[t]["n"]),
                                                "with_pass": _rate(cnt[t]["empty"], cnt[t]["n"])} for t in TASKS}
        stats["mean_hits"][key] = {t: {"in": _rate(cnt[t]["hits_in"], cnt[t]["n"]),
                                       "out_natural": _rate(cnt[t]["hits_out_nat"], cnt[t]["n"])} for t in TASKS}
        stats["human_timing"][key] = {"all_hits": _timing(all_offs),
                                      **{f"{t.lower()}_targets": _timing(target_offs[t]) for t in TASKS}}
        stats["tempo_hist_pairs"][key] = hist_pairs
        stats["tempo_hist_files"][key] = hist_files

    ids = {k: {p.file_id for p in splits[k]} for k in SPLIT_KEYS}
    for i, a in enumerate(SPLIT_KEYS):
        for b in SPLIT_KEYS[i + 1:]:
            both = ids[a] & ids[b]
            assert not both, f"files in more than one split ({a}, {b}): {sorted(both)[:5]}"
    return splits, stats


def build_splits(raw_dir, seed: int = 0, mode: str = "ADD") -> dict[str, list[Pair]]:
    """Human pairs per split: keys pool_a, pool_b, val, test.

    4/4 files only; the dataset's split column is kept and train is divided by file (70% pool A, 30% pool B)
    with the seed. Every 2-bar window (hop 1 bar) gives one pair per TASK; PASS is ON in 10% of pairs, drawn
    with the seed. Asserts that no file is in more than one split.
    """
    return build_splits_with_stats(raw_dir, seed, mode)[0]


def save_splits(splits: dict[str, list[Pair]], path) -> None:
    """One compressed .npz: per split a uint8 token matrix (rows padded with PAD) and the file id of each row."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"keys": np.array(list(splits), dtype=str)}
    for key, pairs in splits.items():
        toks = np.full((len(pairs), MAX_LEN), PAD, dtype=np.uint8)
        for i, p in enumerate(pairs):
            t = encode(p.header, p.inp, p.out)
            toks[i, :len(t)] = t
        file_ids = sorted({p.file_id for p in pairs})
        index = {f: i for i, f in enumerate(file_ids)}
        arrays[f"{key}__tokens"] = toks
        arrays[f"{key}__file_index"] = np.array([index[p.file_id] for p in pairs], dtype=np.int32)
        arrays[f"{key}__file_ids"] = np.array(file_ids, dtype=str)
    with open(path, "wb") as f:
        np.savez_compressed(f, **arrays)


def load_splits(path) -> dict[str, list[Pair]]:
    out: dict[str, list[Pair]] = {}
    with np.load(pathlib.Path(path), allow_pickle=False) as z:
        for key in (str(k) for k in z["keys"]):
            toks = z[f"{key}__tokens"]
            file_ids = [str(s) for s in z[f"{key}__file_ids"]]
            pairs = []
            for row, fi in zip(toks.tolist(), z[f"{key}__file_index"].tolist()):
                header, inp, hits = decode_full(row)
                pairs.append(Pair(header, inp, hits, file_ids[fi]))
            out[key] = pairs
    return out
