"""Measure what one generation costs at the size of a sweep config, for `python -m p3_drums.sweep <config> --plan`.

    uv run --package p3-drums python p3_drums/scripts/measure_generation.py [--config p3_drums/configs/tierA.json]

Runs ONE chain with the config's defaults: plain, share 0.5, seed 0, generation 0 and generation 1, one thread,
evaluated on the VALIDATION split (the test split is not read; the chain is flagged as smoke and its numbers are
not a result). Writes configs/timing.json with the seconds per generation that --plan multiplies out.
"""
from __future__ import annotations

import argparse
import datetime
import json
import pathlib

from rsi_kit.runlog import read_rounds

from p3_drums import chain, sweep
from p3_drums.dataset import load_splits

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "tierA.json"))
    ap.add_argument("--out-root", default=str(ROOT / "runs-smoke" / "timing"))
    args = ap.parse_args()
    cfg = sweep.load_config(args.config)
    fields = {**cfg["defaults"], "arm": "plain", "share": 0.5, "seed": 0}
    cost = sweep.cost_key(chain.config_dict(sweep.chain_config(fields)))
    cc = sweep.chain_config({**fields, "generations": 1, "eval_split": "val"})
    splits = load_splits(cfg["splits"][cc.mode])
    splits.pop("test")                                    # make sure of it: nothing here can read the test split
    chain_dir = chain.run_chain(cc, splits, args.out_root, meta={"tier": "timing", "smoke": True})
    rounds = read_rounds(chain_dir)
    gen0, gen1 = rounds[0][0], rounds[1][0]
    n_model = gen1["mix"]["n_model"]
    timing = {
        "measured": f"{datetime.date.today().isoformat()} by scripts/measure_generation.py: one chain, plain, share 0.5, "
                    f"seed 0, 1 thread, validation split as the evaluation set",
        "config": cost,
        "gen0_s": gen0["wall"]["total_s"],
        "generation_fixed_s": gen1["wall"]["total_s"] - gen1["wall"]["mix_s"],
        "sample_s_per_output": gen1["wall"]["mix_s"] / n_model,
        "generation_at_share_050_s": gen1["wall"]["total_s"],
        "wall_generation_0": gen0["wall"],
        "wall_generation_1": gen1["wall"],
        "note": "generation_fixed_s = training + evaluation + payments; sampling the model side of the mix is "
                "sample_s_per_output per sampled output (x4 for choice-lik). FULL-mode outputs are longer than "
                "ADD ones, so FULL chains will take longer than this estimate.",
    }
    out = cfg["timing"]
    out.write_text(json.dumps(timing, indent=1), encoding="utf-8")
    print(json.dumps(timing, indent=1))
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
