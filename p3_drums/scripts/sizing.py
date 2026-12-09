"""Model sizing on train (pool A) and validation only. The test split is never read.

    uv run --package p3-drums python p3_drums/scripts/sizing.py --out p3_drums/data/processed/sizing.json \
        --config '{"d_model": 64, "n_layers": 2, "n_heads": 4, "dropout": 0.0, "steps": 400, "batch_size": 16, "lr": 0.003}'

Each --config is trained once on N_PER_TASK pool-A pairs per TASK (seeded draw) and measured on validation:
NLL per output token per TASK, wall and CPU seconds of training and of sampling 3,000 prompts, and on THIN
validation pairs the listening index (drop, shuffle), obedience, on-grid rate, malformed rate and mean output hits.
Results are appended to the JSON file given by --out.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import time

from p3_drums.dataset import load_splits
from p3_drums.listening import listening_index
from p3_drums.metrics import malformed_rate, mean_hits, obedience, off_variance, on_grid_rate
from p3_drums.model import ModelConfig, output_nll, output_token_counts, train_model
from p3_drums.sample import MAX_NEW_TOKENS, sample_outputs
from p3_drums.vocab import MAX_OUT_HITS, TASKS

HERE = pathlib.Path(__file__).resolve().parent.parent
N_PER_TASK = 2000
N_LISTEN = 1000
N_SAMPLE_TIMING = 3000


def timed(fn):
    wall, cpu = time.perf_counter(), time.process_time()
    out = fn()
    return out, round(time.perf_counter() - wall, 1), round(time.process_time() - cpu, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=str(HERE / "data" / "processed" / "splits-seed0.npz"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", action="append", required=True, help="JSON object; may be given several times")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-per-task", type=int, default=N_PER_TASK)
    ap.add_argument("--timing-only", action="store_true", help="train, validation NLL and sampling time only")
    args = ap.parse_args()

    splits = load_splits(args.splits)
    pool, val = splits["pool_a"], splits["val"]          # splits["test"] is not touched
    del splits
    rng = random.Random(f"p3-sizing-{args.seed}")
    train = []
    for task in TASKS:
        train += rng.sample([p for p in pool if p.header.task == task], args.n_per_task)
    val_task = {task: [p for p in val if p.header.task == task] for task in TASKS}
    thin = val_task["THIN"]
    listen = random.Random(f"p3-sizing-listen-{args.seed}").sample(thin, min(N_LISTEN, len(thin)))
    timing_prompts = [(p.header, p.inp) for task in TASKS for p in val_task[task][:N_SAMPLE_TIMING // 3]]

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out_path.read_text()) if out_path.exists() else []
    for raw in args.config:
        c = json.loads(raw)
        cfg = ModelConfig(d_model=c["d_model"], n_layers=c["n_layers"], n_heads=c["n_heads"], dropout=c["dropout"])
        model, train_wall, train_cpu = timed(lambda: train_model(
            train, cfg, steps=c["steps"], batch_size=c["batch_size"], lr=c["lr"], seed=args.seed, threads=1))
        rec = dict(c, seed=args.seed, n_pairs=len(train), n_params=sum(p.numel() for p in model.parameters()),
                   train_wall_s=train_wall, train_cpu_s=train_cpu)
        rec["train_nll_per_token"] = float(output_nll(model, train[::6]).sum() / output_token_counts(train[::6]).sum())
        rec["val_nll_per_token"] = {
            task: float(output_nll(model, ps).sum() / output_token_counts(ps).sum()) for task, ps in val_task.items()}
        _, rec["sample3000_wall_s"], rec["sample3000_cpu_s"] = timed(
            lambda: sample_outputs(model, timing_prompts, temperature=1.0, seed=args.seed))
        if args.timing_only:
            rec["timing_only"] = True
            results.append(rec)
            out_path.write_text(json.dumps(results, indent=1))
            print(json.dumps(rec), flush=True)
            continue
        samples = sample_outputs(model, [(p.header, p.inp) for p in thin], temperature=1.0, seed=args.seed)
        outs = [s.hits for s in samples]
        rec["thin_val"] = {
            "n": len(thin),
            "n_pass_on": sum(p.header.pass_on for p in thin),
            "obedience": obedience([p.header for p in thin], outs),
            "empty_share_pass_off": (lambda o: sum(not x for x in o) / len(o))(
                [o for p, o in zip(thin, outs) if not p.header.pass_on]),
            "on_grid_rate": on_grid_rate(outs),
            "off_variance": off_variance(outs),
            "malformed_rate": malformed_rate([s.malformed for s in samples]),
            # malformed only because the sample ran to the maximum length: 16 well-formed hits and no EOS
            "malformed_16_hits_no_eos_rate": sum(
                s.malformed and len(s.hits) == MAX_OUT_HITS and len(s.tokens) == MAX_NEW_TOKENS
                for s in samples) / len(samples),
            "human_16_hit_target_share": sum(len(p.out) == MAX_OUT_HITS for p in thin) / len(thin),
            "mean_out_hits": mean_hits(outs),
            "human_mean_out_hits": mean_hits([p.out for p in thin]),
            "human_on_grid_rate": on_grid_rate([p.out for p in thin]),
            "listening_drop": listening_index(model, listen, "drop", seed=args.seed),
            "listening_shuffle": listening_index(model, listen, "shuffle", seed=args.seed),
        }
        # the same index with two more seeds (other samples, other perturbation draws): the spread of the estimator
        for kind in ("drop", "shuffle"):
            rec["thin_val"][f"listening_{kind}_kl_per_hit_3_seeds"] = [rec["thin_val"][f"listening_{kind}"]["kl_per_hit"]] + [
                listening_index(model, listen, kind, seed=args.seed + k)["kl_per_hit"] for k in (1, 2)]
        results.append(rec)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=1))
        t = rec["thin_val"]
        print(json.dumps({k: rec[k] for k in ("d_model", "n_layers", "steps", "batch_size", "lr", "dropout",
                                               "train_wall_s", "train_cpu_s", "sample3000_wall_s")}),
              "val", {k: round(v, 3) for k, v in rec["val_nll_per_token"].items()},
              "train", round(rec["train_nll_per_token"], 3),
              "drop", round(t["listening_drop"]["kl_per_hit"], 3), "shuffle", round(t["listening_shuffle"]["kl_per_hit"], 3),
              "obed", round(t["obedience"], 3), "grid", round(t["on_grid_rate"], 3), "malf", round(t["malformed_rate"], 3),
              "hits", round(t["mean_out_hits"], 2), flush=True)


if __name__ == "__main__":
    main()
