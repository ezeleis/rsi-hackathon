"""Build the human pair splits from data/raw, save them and the dataset statistics under data/processed/.

Usage (from the workspace root):  uv run --package p3-drums python p3_drums/scripts/build_dataset.py [--seed 0]
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib

from p3_drums.dataset import build_splits_with_stats, load_splits, save_splits
from p3_drums.midi import load_bars

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    raw = ROOT / "data" / "raw"
    out_dir = ROOT / "data" / "processed"

    splits, stats = build_splits_with_stats(raw, seed=args.seed)
    path = out_dir / f"splits-seed{args.seed}.npz"
    save_splits(splits, path)
    assert load_splits(path) == splits, "saved file does not reload to the same pairs"

    # cross-check of the files against info.csv: tempo and time signature
    info = sorted(raw.rglob("info.csv"))[0]
    with open(info, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    bpm_mismatch = ts_mismatch = 0
    for r in rows:
        bars = load_bars(info.parent / r["midi_filename"], beat_type_ok=(r["time_signature"],))
        if not bars:
            ts_mismatch += 1
        elif abs(bars[0].bpm - float(r["bpm"])) > 1.0:
            bpm_mismatch += 1
    stats["check_vs_info_csv"] = {
        "files": len(rows),
        "midi_time_signature_differs_or_no_hits": ts_mismatch,
        "midi_tempo_differs_from_csv_bpm_by_more_than_1": bpm_mismatch,
    }
    stats["splits_file"] = path.name
    stats["splits_file_bytes"] = path.stat().st_size
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
