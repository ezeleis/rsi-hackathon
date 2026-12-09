"""Sweep driver: run every chain of a config file in a process pool.

    python -m p3_drums.sweep configs/tierA.json --workers 3
    python -m p3_drums.sweep configs/tierA.json --plan [--workers 3]

A config file names its cells one by one and states ``n_chains`` (checked against cells x seeds). Relative
paths in it are read from the config file's folder. A finished chain is never rerun; a chain that raises is
recorded under ``<out_root>/errors/`` and the sweep goes on; a failed or killed chain resumes on the next call.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch

from . import chain
from .chain import ChainConfig, chain_id, write_text_atomic
from .dataset import load_splits
from .model import ModelConfig

COST_FIELDS = ("n_pairs", "steps", "batch_size", "lr", "eval_n", "eval_n_other", "payment_n", "model", "threads")


def chain_config(d: dict) -> ChainConfig:
    return ChainConfig(**{**d, "model": ModelConfig(**d["model"])})


def load_config(path) -> dict:
    """Read and check a sweep config; ``out_root``, ``splits`` and ``timing`` become absolute paths."""
    path = pathlib.Path(path).resolve()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    for key in ("name", "out_root", "splits", "seeds", "defaults", "cells", "n_chains"):
        if key not in cfg:
            raise ValueError(f"{path.name}: missing key {key!r}")
    n = len(cfg["cells"]) * len(cfg["seeds"])
    if cfg["n_chains"] != n:
        raise ValueError(f"{path.name}: n_chains says {cfg['n_chains']} but {len(cfg['cells'])} cells x "
                         f"{len(cfg['seeds'])} seeds are {n}")
    here = path.parent
    cfg["path"] = path
    cfg["smoke"] = bool(cfg.get("smoke", False))
    cfg["out_root"] = (here / cfg["out_root"]).resolve()
    cfg["splits"] = {mode: str((here / p).resolve()) for mode, p in cfg["splits"].items()}
    cfg["timing"] = (here / cfg.get("timing", "timing.json")).resolve()
    return cfg


def jobs_of(cfg: dict) -> list[dict]:
    """One job per chain, cell by cell and seed by seed within a cell (so the first workers start on different seeds)."""
    jobs, seen = [], set()
    for cell in cfg["cells"]:
        for seed in cfg["seeds"]:
            fields = {**cfg["defaults"], **cell, "seed": seed}
            cc = chain_config(fields)
            cid = chain_id(cc)
            if cid in seen:
                raise ValueError(f"{cfg['name']}: chain {cid} is listed twice")
            seen.add(cid)
            if cc.mode not in cfg["splits"]:
                raise ValueError(f"{cfg['name']}: no splits file is given for mode {cc.mode}")
            splits = cfg["splits"][cc.mode]
            jobs.append({"chain_id": cid, "config": chain.config_dict(cc), "splits": splits,
                         "out_root": str(cfg["out_root"]),
                         "meta": {"tier": cfg["name"], "smoke": cfg["smoke"], "splits": splits}})
    return jobs


# ------------------------------------------------------------------ status

def _manifest(job: dict) -> dict | None:
    path = pathlib.Path(job["out_root"]) / job["chain_id"] / "manifest.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def error_path(out_root, cid: str) -> pathlib.Path:
    return pathlib.Path(out_root) / "errors" / f"{cid}.json"


def job_status(job: dict) -> tuple[str, int]:
    """("finished" | "failed" | "partial" | "not started", number of finished generations)."""
    manifest = _manifest(job)
    done = chain.finished_generations(pathlib.Path(job["out_root"]) / job["chain_id"]) if manifest else 0
    if manifest and manifest.get("status") == "complete" and done == job["config"]["generations"] + 1:
        return "finished", done
    if error_path(job["out_root"], job["chain_id"]).is_file():
        return "failed", done
    return ("partial" if done else "not started"), done


# ------------------------------------------------------------------ workers

_SPLITS: dict[str, dict] = {}


def _init_worker(threads: int) -> None:
    """First thing in a worker process, before any tensor is made."""
    torch.set_num_threads(threads)


def _run_one(job: dict) -> dict:
    t0 = time.perf_counter()
    out = {"chain_id": job["chain_id"], "pid": os.getpid(), "threads_at_start": torch.get_num_threads()}
    err = error_path(job["out_root"], job["chain_id"])
    try:
        cfg = chain_config(job["config"])
        chain.validate(cfg)
        torch.set_num_threads(cfg.threads)
        if job["splits"] not in _SPLITS:
            _SPLITS.clear()                     # one splits file in memory per worker
            _SPLITS[job["splits"]] = load_splits(job["splits"])
        chain.run_chain(cfg, _SPLITS[job["splits"]], job["out_root"], meta=job["meta"])
        err.unlink(missing_ok=True)
        out["status"] = "ok"
    except Exception as exc:                    # noqa: BLE001  (a failed chain must not stop the sweep)
        out["status"] = "failed"
        out["error"] = f"{type(exc).__name__}: {exc}"
        write_text_atomic(err, json.dumps({"chain_id": job["chain_id"], "error": out["error"],
                                           "traceback": traceback.format_exc(),
                                           "at": datetime.datetime.now(datetime.timezone.utc).isoformat()}, indent=1))
        manifest_path = pathlib.Path(job["out_root"]) / job["chain_id"] / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["status"] = "failed"
            write_text_atomic(manifest_path, json.dumps(manifest, indent=2) + "\n")
    out["wall_s"] = time.perf_counter() - t0
    return out


def _line(k: int, n: int, res: dict) -> str:
    if res["status"] == "ok":
        return f"[{k}/{n}] {res['chain_id']} ok {res['wall_s']:.1f} s"
    return f"[{k}/{n}] {res['chain_id']} FAILED {res['error']} ({res['wall_s']:.1f} s)"


def run_sweep(config_path, workers: int = 1, *, out=print) -> list[dict]:
    """Run the chains of the config that are not finished. Returns one result per chain, in config order."""
    cfg = load_config(config_path)
    jobs = jobs_of(cfg)
    n = len(jobs)
    banner = "SMOKE RUN — NOT A RESULT. " if cfg["smoke"] else ""
    out(f"{banner}{cfg['name']}: {n} chains, {workers} worker(s), out_root {cfg['out_root']}")
    write_text_atomic(cfg["out_root"] / "sweeps" / f"{cfg['name']}.json", json.dumps({
        "name": cfg["name"], "smoke": cfg["smoke"], "config_file": str(cfg["path"]),
        "chains": [j["chain_id"] for j in jobs],
        "written_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}, indent=1))
    results: dict[str, dict] = {}
    todo = []
    for job in jobs:
        if job_status(job)[0] == "finished":
            results[job["chain_id"]] = {"chain_id": job["chain_id"], "status": "finished before", "wall_s": 0.0}
            out(f"[-/{n}] {job['chain_id']} already finished, not rerun")
        else:
            todo.append(job)
    t0 = time.perf_counter()
    threads = int(cfg["defaults"].get("threads", 1))
    k = 0
    if workers <= 1:
        _init_worker(threads)
        for job in todo:
            res = _run_one(job)
            k += 1
            results[res["chain_id"]] = res
            out(_line(k, len(todo), res))
    elif todo:
        from p3_drums import sweep as this          # so that workers import p3_drums.sweep, not __main__
        saved = {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}
        os.environ.update({v: str(threads) for v in saved})       # inherited by the workers, read when torch loads
        try:
            with ProcessPoolExecutor(max_workers=workers, initializer=this._init_worker,
                                     initargs=(threads,)) as pool:
                futures = {pool.submit(this._run_one, job): job for job in todo}
                for fut in as_completed(futures):
                    job = futures[fut]
                    try:
                        res = fut.result()
                    except Exception as exc:        # noqa: BLE001  (the worker process itself died)
                        res = {"chain_id": job["chain_id"], "status": "failed", "wall_s": time.perf_counter() - t0,
                               "error": f"worker died: {type(exc).__name__}: {exc}"}
                    k += 1
                    results[res["chain_id"]] = res
                    out(_line(k, len(todo), res))
        finally:
            for v, old in saved.items():
                if old is None:
                    os.environ.pop(v, None)
                else:
                    os.environ[v] = old
    ordered = [results[j["chain_id"]] for j in jobs]
    n_failed = sum(r["status"] == "failed" for r in ordered)
    out(f"{banner}{cfg['name']}: {sum(r['status'] == 'ok' for r in ordered)} run, "
        f"{sum(r['status'] == 'finished before' for r in ordered)} finished before, {n_failed} failed; "
        f"wall {time.perf_counter() - t0:.1f} s")
    return ordered


# ------------------------------------------------------------------ --plan

def cost_key(config: dict) -> dict:
    """The settings that decide what a generation costs; a timing file is used only for the same settings."""
    return {k: config.get(k) for k in COST_FIELDS}


def _estimate(cfg: dict, jobs: list[dict], status: dict[str, tuple[str, int]]) -> tuple[float | None, str]:
    try:
        timing = json.loads(cfg["timing"].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, f"no estimate: {cfg['timing']} is missing (run scripts/measure_generation.py)"
    total, gen0 = 0.0, set()
    for job in jobs:
        c = job["config"]
        state, done = status[job["chain_id"]]
        if state == "finished":
            continue
        if cost_key(c) != timing.get("config"):
            return None, (f"no estimate: {cfg['timing'].name} was measured with other settings than chain "
                          f"{job['chain_id']}")
        cc = chain_config(c)
        if done == 0:
            weights, record, _ = chain.gen0_paths(cc, job["out_root"])
            if not (weights.is_file() and record.is_file()):
                gen0.add(weights.name)
        n_model = round(cc.share * cc.n_pairs) * (chain.CHOICE_CANDIDATES if cc.arm == "choice-lik" else 1)
        left = cc.generations + 1 - max(done, 1)
        total += left * (timing["generation_fixed_s"] + n_model * timing["sample_s_per_output"])
    total += len(gen0) * timing["gen0_s"]
    return total, f"{len(gen0)} generation-0 model(s) still to train; timing measured {timing.get('measured', '?')}"


def plan_text(config_path, workers: int = 1) -> str:
    cfg = load_config(config_path)
    jobs = jobs_of(cfg)
    status = {j["chain_id"]: job_status(j) for j in jobs}
    n_done = sum(s == "finished" for s, _ in status.values())
    gens = sorted({j["config"]["generations"] for j in jobs})
    lines = []
    if cfg["smoke"]:
        lines.append("SMOKE RUN — NOT A RESULT")
    lines += [f"{cfg['name']} ({cfg['path'].name}): {len(jobs)} chains = {len(cfg['cells'])} cells x "
              f"{len(cfg['seeds'])} seeds (seeds {', '.join(str(s) for s in cfg['seeds'])}), generations 0.."
              f"{'/'.join(str(g) for g in gens)}",
              f"out_root: {cfg['out_root']}",
              f"finished: {n_done} of {len(jobs)}"]
    for job in jobs:
        state, done = status[job["chain_id"]]
        extra = f" ({done} of {job['config']['generations'] + 1} generations done)" if state in ("partial", "failed") else ""
        lines.append(f"  [{state}] {job['chain_id']}{extra}")
    total, note = _estimate(cfg, jobs, status)
    if total is None:
        lines.append(note)
    else:
        wall = total / max(1, workers)
        lines.append(f"ESTIMATE for what is left: {total:.1f} CPU-seconds on one thread per chain; with {workers} "
                     f"worker(s) about {wall:.0f} s ({wall / 3600:.2f} h) of wall time if the workers do not slow each "
                     f"other down. {note}. This is an estimate from one measured generation, not a measurement of "
                     f"this sweep.")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--plan", action="store_true", help="print the chains, their state and a time estimate; run nothing")
    args = ap.parse_args(argv)
    if args.plan:
        print(plan_text(args.config, args.workers), flush=True)
        return 0
    results = run_sweep(args.config, args.workers, out=lambda s: print(s, flush=True))
    return 1 if any(r["status"] == "failed" for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
