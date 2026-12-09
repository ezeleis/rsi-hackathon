"""Build the FULL-mode splits (tier C comparison runs): the same files, windows and PASS draws as the ADD splits.

Usage (from the workspace root):  uv run --package p3-drums python p3_drums/scripts/build_full_splits.py [--seed 0]
Writes data/processed/splits-seed<seed>-full.npz. Nothing is evaluated here.
"""
from __future__ import annotations

import argparse
import pathlib

from p3_drums.dataset import build_splits, load_splits, save_splits

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_dir = ROOT / "data" / "processed"
    full = build_splits(ROOT / "data" / "raw", seed=args.seed, mode="FULL")
    path = out_dir / f"splits-seed{args.seed}-full.npz"
    save_splits(full, path)
    assert load_splits(path) == full, "saved file does not reload to the same pairs"
    add_path = out_dir / f"splits-seed{args.seed}.npz"
    if add_path.is_file():
        add = load_splits(add_path)
        for key in full:
            assert len(add[key]) == len(full[key]), f"{key}: {len(add[key])} ADD pairs, {len(full[key])} FULL pairs"
            same = all(a.inp == f.inp and a.file_id == f.file_id and a.header.pass_on == f.header.pass_on
                       and a.header.task == f.header.task for a, f in zip(add[key], full[key]))
            assert same, f"{key}: FULL and ADD splits differ in inputs, files or PASS flags"
        print("inputs, files and PASS flags equal the ADD splits")
    print({k: len(v) for k, v in full.items()}, path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
