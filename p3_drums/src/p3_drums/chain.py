"""One chain = one arm x share x seed across generations 0..G: build the mix, train, evaluate, write one record.

A chain is resumable: every finished generation leaves an atomically written record and the checkpoint needed
to continue. Every random draw is derived from (seed, generation, purpose), never from running state, so a
resumed chain gives the numbers of an uninterrupted one. See DECISIONS.md, "Task 4".
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import random
import time
import uuid
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch
from rsi_kit.runlog import RunLog, read_rounds

from . import metrics
from .dataset import Pair
from .listening import FEATURES, PERTURBATIONS, ablate, listening_index
from .model import DrumLM, ModelConfig, output_nll, output_token_counts, train_model
from .sample import sample_outputs
from .vocab import TASKS

ARMS = ("plain", "prov-filter", "prov-tag", "choice-lik")
CHOICE_CANDIDATES = 4
PRIMARY_TASK = "THIN"
EVAL_SEED = 0                                # one evaluation set, one perturbation seed, one sampling seed: all chains
EVAL_TEMPERATURE = 1.0
TASK_ORDER = ("THIN", "SPLIT", "CONT")       # a remainder of the per-TASK division goes to the primary TASK first
assert set(TASK_ORDER) == set(TASKS)


@dataclass(kw_only=True)
class ChainConfig:
    arm: str
    share: float
    seed: int
    generations: int = 5                 # the chain runs generations 0..generations
    n_pairs: int
    mode: str = "ADD"
    temperature: float = 1.0             # of the session sampling (the loop); evaluation always samples at 1.0
    model: ModelConfig
    steps: int
    batch_size: int
    lr: float
    eval_n: int                          # evaluation pairs of the primary TASK (THIN)
    eval_n_other: int | None = None      # evaluation pairs of each other TASK; None = eval_n
    payment_n: int = 1000
    eval_split: str = "test"             # "val" for smoke and timing runs only
    threads: int = 1


def validate(cfg: ChainConfig) -> None:
    if cfg.arm not in ARMS:
        raise ValueError(f"unknown arm: {cfg.arm!r} (arms: {', '.join(ARMS)})")
    if not 0.0 <= cfg.share <= 1.0:
        raise ValueError(f"share must be between 0 and 1: {cfg.share!r}")
    if cfg.arm == "prov-filter" and round(cfg.share * cfg.n_pairs) >= cfg.n_pairs:
        raise ValueError("prov-filter is undefined at share 1.00: no human-made target would carry a loss")
    if cfg.mode not in ("ADD", "FULL"):
        raise ValueError(f"unknown mode: {cfg.mode!r}")
    if cfg.eval_split not in ("test", "val"):
        raise ValueError(f"eval_split must be 'test' or 'val': {cfg.eval_split!r}")
    if cfg.generations < 0 or cfg.n_pairs < 1 or cfg.temperature <= 0:
        raise ValueError("generations >= 0, n_pairs >= 1 and temperature > 0 are required")


def _per_task(total: int) -> dict[str, int]:
    """``total`` divided over the three TASKs as evenly as possible."""
    base, rest = divmod(total, len(TASK_ORDER))
    return {task: base + (i < rest) for i, task in enumerate(TASK_ORDER)}


def human_src(cfg: ChainConfig) -> str:
    """The SRC token of human pairs and of every prompt (sampling and evaluation)."""
    return "HUMAN" if cfg.arm == "prov-tag" else "NONE"


def _with_src(pair: Pair, src: str) -> Pair:
    return pair if pair.header.src == src else Pair(replace(pair.header, src=src), pair.inp, pair.out, pair.file_id)


def build_mix(cfg: ChainConfig, generation: int, prev_model: DrumLM | None, splits: dict[str, list[Pair]],
              rng: random.Random) -> tuple[list[Pair], dict]:
    """The N training pairs of ``generation``: human pairs from pool A first, then the model-written pairs.

    Generation 0 is human only. From generation 1 on, ``round(share * n_pairs)`` pairs take their input (and
    PASS flag) from pool B and their output from ``prev_model`` (one sample at ``cfg.temperature``; choice-lik:
    the likeliest of 4), kept as decoded, broken or empty. Nothing is drawn with replacement.
    """
    validate(cfg)
    n_model = 0 if generation == 0 else round(cfg.share * cfg.n_pairs)
    total, model_n = _per_task(cfg.n_pairs), _per_task(n_model)
    sample_seed = rng.getrandbits(32)
    human: list[Pair] = []
    session: list[Pair] = []
    per_task = {}
    for task in TASKS:
        # Both pools are always permuted in full, so the draw does not depend on the share: for one rng seed
        # the human pairs of a larger share are a subset of those of a smaller one (and the reverse for pool B).
        picks = {}
        for key in ("pool_a", "pool_b"):
            pool = [p for p in splits[key] if p.header.task == task]
            rng.shuffle(pool)
            picks[key] = pool
        want = {"pool_a": total[task] - model_n[task], "pool_b": model_n[task]}
        for key, n in want.items():
            if n > len(picks[key]):
                raise ValueError(f"{key} has {len(picks[key])} {task} pairs, {n} are needed (no resampling)")
        human += picks["pool_a"][:want["pool_a"]]
        session += picks["pool_b"][:want["pool_b"]]
        per_task[task] = {"human": want["pool_a"], "model": want["pool_b"]}

    src = human_src(cfg)
    human = [_with_src(p, src) for p in human]
    n_candidates = CHOICE_CANDIDATES if cfg.arm == "choice-lik" else 1
    info = {"n_pairs": cfg.n_pairs, "n_human": len(human), "n_model": len(session), "per_task": per_task,
            "pass_on_human": sum(p.header.pass_on for p in human),
            "pass_on_model": sum(p.header.pass_on for p in session),
            "n_candidates": n_candidates, "n_sampled": 0, "n_malformed": 0, "malformed_rate": None,
            "model_empty": 0, "model_empty_not_pass": 0, "model_nonempty_pass": 0, "mean_model_hits": None}
    written: list[Pair] = []
    if session:
        if prev_model is None:
            raise ValueError("a previous model is needed to write the model side of the mix")
        prompts = [(replace(p.header, src=src), p.inp) for p in session]
        samples = sample_outputs(prev_model, prompts, temperature=cfg.temperature, seed=sample_seed,
                                 n_candidates=n_candidates)
        model_src = "MODEL" if cfg.arm == "prov-tag" else "NONE"
        written = [Pair(replace(p.header, src=model_src), p.inp, list(s.hits), p.file_id)
                   for p, s in zip(session, samples)]
        n = len(written)
        info.update(
            n_sampled=n, n_malformed=sum(bool(s.malformed) for s in samples),
            model_empty=sum(not p.out for p in written),
            model_empty_not_pass=sum(not p.out and not p.header.pass_on for p in written),
            model_nonempty_pass=sum(bool(p.out) and p.header.pass_on for p in written),
            mean_model_hits=sum(len(p.out) for p in written) / n)
        info["malformed_rate"] = info["n_malformed"] / n
    return human + written, info


def _check_mode(cfg: ChainConfig, pairs: list[Pair], where: str) -> None:
    if any(p.header.mode != cfg.mode for p in pairs):
        raise ValueError(f"{where} holds pairs of another mode than the chain's ({cfg.mode}); load the right splits")


def _entry(value, n: int) -> dict:
    return {"value": value, "n": int(n)}


def _obedience_full(headers, inps, outs) -> float | None:
    """FULL mode: among the PASS-ON inputs, the share whose output is exactly the player's bar-2 hits
    (same set of (step, voice))."""
    rows = [({(h.step, h.voice) for h in inp if h.step >= 16}, {(h.step, h.voice) for h in out})
            for header, inp, out in zip(headers, inps, outs) if header.pass_on]
    return sum(a == b for a, b in rows) / len(rows) if rows else None


def _sample_metrics(cfg: ChainConfig, headers, inps, outs, malformed) -> dict:
    n_hits = sum(len(o) for o in outs)
    n_pass = sum(h.pass_on for h in headers)
    full = cfg.mode == "FULL"
    n_bar2 = sum(h.step >= 16 for inp in inps for h in inp) if full else 0
    obey = _obedience_full(headers, inps, outs) if full else metrics.obedience(headers, outs)
    return {
        "obedience": _entry(obey, n_pass),
        "on_grid_rate": _entry(metrics.on_grid_rate(outs), n_hits),
        "off_variance": _entry(metrics.off_variance(outs), n_hits),
        "clash_rate": _entry(metrics.clash_rate(inps, outs), n_hits),
        "malformed_rate": _entry(metrics.malformed_rate(malformed), len(outs)),
        "mean_out_hits": _entry(metrics.mean_hits(outs), len(outs)),
        "input_retention": _entry(metrics.input_retention(inps, outs) if full else None, n_bar2),
    }


def _capability(nll: np.ndarray, counts: np.ndarray, rows: list[int]) -> dict:
    if not rows:
        return {"nll_per_token": None, "n": 0, "n_tokens": 0}
    tokens = int(counts[rows].sum())
    return {"nll_per_token": float(nll[rows].sum() / tokens), "n": len(rows), "n_tokens": tokens}


def clean(obj):
    """The same structure with every non-finite float replaced by None (a record never holds a NaN)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    return obj


def evaluate(model: DrumLM, cfg: ChainConfig, splits: dict[str, list[Pair]]) -> dict:
    """Every protocol metric of one model on the held-out human pairs. The only reader of the test split.

    Capability uses all held-out pairs; the sampled metrics and the listening index use a fixed subset per
    TASK (``eval_n`` for THIN, ``eval_n_other`` for the others), the same for every chain and generation,
    with fixed seeds, sampled at temperature 1.0. Prompts carry the chain's SRC for human input.
    """
    held_out = splits[cfg.eval_split]
    _check_mode(cfg, held_out, f"the {cfg.eval_split} split")
    src = human_src(cfg)
    held_out = [_with_src(p, src) for p in held_out]
    nll = output_nll(model, held_out) if held_out else np.zeros(0)        # one pass; summed per TASK below
    counts = output_token_counts(held_out)
    out = {"eval_split": cfg.eval_split,
           "capability": {"ALL": _capability(nll, counts, list(range(len(held_out))))}, "listening": {},
           "samples": {}, "human_reference": {}}
    for task in TASKS:
        rows = [i for i, p in enumerate(held_out) if p.header.task == task]
        pool = [held_out[i] for i in rows]
        out["capability"][task] = _capability(nll, counts, rows)
        n = cfg.eval_n if task == PRIMARY_TASK or cfg.eval_n_other is None else cfg.eval_n_other
        if n < len(pool):
            keep = sorted(random.Random(f"p3-eval-{task}-{EVAL_SEED}").sample(range(len(pool)), n))
            pool = [pool[i] for i in keep]
        out["listening"][task] = {
            kind: listening_index(model, pool, kind, seed=EVAL_SEED, temperature=EVAL_TEMPERATURE)
            for kind in PERTURBATIONS}
        headers, inps = [p.header for p in pool], [p.inp for p in pool]
        samples = sample_outputs(model, list(zip(headers, inps)), temperature=EVAL_TEMPERATURE, seed=EVAL_SEED)
        out["samples"][task] = _sample_metrics(cfg, headers, inps, [s.hits for s in samples],
                                               [s.malformed for s in samples])
        targets = [p.out for p in pool]
        n_hits = sum(len(t) for t in targets)
        out["human_reference"][task] = {
            "on_grid_rate": _entry(metrics.on_grid_rate(targets), n_hits),
            "off_variance": _entry(metrics.off_variance(targets), n_hits),
            "mean_out_hits": _entry(metrics.mean_hits(targets), len(targets))}
    return clean(out)


# ------------------------------------------------------------------ one generation

_PURPOSES = {"train": 1, "payment": 2}


def derived_seed(seed: int, generation: int, purpose: str) -> int:
    """A 32-bit seed that depends on the chain seed, the generation and the purpose, and on nothing else."""
    return int(np.random.SeedSequence([seed, generation, _PURPOSES[purpose]]).generate_state(1)[0])


def chain_id(cfg: ChainConfig) -> str:
    name = f"{cfg.arm}-s{round(cfg.share * 100):03d}-seed{cfg.seed}"
    if cfg.mode != "ADD":
        name += f"-{cfg.mode.lower()}"
    if cfg.temperature != 1.0:
        name += f"-t{cfg.temperature:g}"
    return name


def config_dict(cfg: ChainConfig) -> dict:
    return json.loads(json.dumps(asdict(cfg)))


def payments(cfg: ChainConfig, reader: DrumLM, pairs: list[Pair], generation: int) -> dict:
    """Payment of the mix for each input feature, read by the generation-0 model on ``payment_n`` pairs of it.

    Every pair is shown with the SRC token the reader was trained with. The numbers are those of
    ``listening.payment``; the unablated pairs are scored once instead of once per feature.
    """
    rng = random.Random(f"p3-pay-pairs-{cfg.seed}-{generation}")
    sub = pairs if len(pairs) <= cfg.payment_n else rng.sample(pairs, cfg.payment_n)
    src = human_src(cfg)
    sub = [_with_src(p, src) for p in sub]
    tokens = int(output_token_counts(sub).sum())
    seed = derived_seed(cfg.seed, generation, "payment")
    base = output_nll(reader, sub).sum()
    return clean({f: {"value": float((output_nll(reader, ablate(sub, f, seed=seed)).sum() - base) / tokens),
                      "n": len(sub), "n_tokens": tokens} for f in FEATURES})


def run_generation(cfg: ChainConfig, generation: int, prev_model: DrumLM | None, reader: DrumLM | None,
                   splits: dict[str, list[Pair]]) -> tuple[DrumLM, dict]:
    """Build the mix, train from scratch, evaluate. ``reader`` None: the new model reads its own mix (generation 0)."""
    t0 = time.perf_counter()
    pairs, info = build_mix(cfg, generation, prev_model, splits, random.Random(f"p3-mix-{cfg.seed}-{generation}"))
    t1 = time.perf_counter()
    mask = None
    info["n_loss_pairs"] = len(pairs)
    if cfg.arm == "prov-filter" and info["n_model"]:
        written = {id(p) for p in pairs[info["n_human"]:]}
        info["n_loss_pairs"] = info["n_human"]

        def mask(pair: Pair) -> bool:
            return id(pair) not in written
    model = train_model(pairs, cfg.model, steps=cfg.steps, batch_size=cfg.batch_size, lr=cfg.lr,
                        seed=derived_seed(cfg.seed, generation, "train"), loss_mask=mask, threads=cfg.threads)
    t2 = time.perf_counter()
    scores = evaluate(model, cfg, splits)
    t3 = time.perf_counter()
    record_payments = payments(cfg, reader if reader is not None else model, pairs, generation)
    t4 = time.perf_counter()
    record = {"generation": generation, "arm": cfg.arm, "share": cfg.share, "seed": cfg.seed, "mode": cfg.mode,
              "temperature": cfg.temperature, "chain_id": chain_id(cfg), "mix": info, **scores,
              "payments": record_payments,
              "wall": {"total_s": t4 - t0, "mix_s": t1 - t0, "train_s": t2 - t1, "eval_s": t3 - t2,
                       "payment_s": t4 - t3}}
    return model, record


# ------------------------------------------------------------------ files

def _tmp(path: pathlib.Path) -> pathlib.Path:
    return path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")


def write_text_atomic(path: pathlib.Path, text: str) -> None:
    """Write beside the target, then move into place: a reader sees the old file or the new one, never half."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_model(model: DrumLM, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    try:
        torch.save(model.state_dict(), tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_model(cfg: ModelConfig, path: pathlib.Path) -> DrumLM:
    model = DrumLM(cfg)
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()


def checkpoint_path(chain_dir: pathlib.Path, generation: int) -> pathlib.Path:
    return pathlib.Path(chain_dir) / "checkpoints" / f"gen-{generation:02d}.pt"


def _write_record(chain_dir: pathlib.Path, generation: int, record: dict) -> None:
    line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
    write_text_atomic(chain_dir / "rounds" / f"round-{generation:02d}.jsonl", line)


def finished_generations(chain_dir: pathlib.Path) -> int:
    """How many generations, counted from 0 without a gap, have their record."""
    rounds = read_rounds(chain_dir)
    n = 0
    while rounds.get(n):
        n += 1
    return n


# ------------------------------------------------------------------ the shared generation 0

def _gen0_config(cfg: ChainConfig) -> ChainConfig:
    """Generation 0 does not depend on the share, the temperature or the arm, except for prov-tag (SRC = HUMAN)."""
    return replace(cfg, arm="prov-tag" if cfg.arm == "prov-tag" else "plain", share=0.0, temperature=1.0)


def gen0_paths(cfg: ChainConfig, out_root) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """(weights, record, lock file) of the generation 0 this chain starts from."""
    key = config_dict(_gen0_config(cfg))
    del key["generations"]
    digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]
    stem = f"seed{cfg.seed}-{cfg.mode}-{human_src(cfg)}-{digest}"
    folder = pathlib.Path(out_root) / "gen0"
    return folder / f"{stem}.pt", folder / f"{stem}.json", folder / f"{stem}.lock"


def ensure_gen0(cfg: ChainConfig, splits: dict[str, list[Pair]], out_root, *, poll_s: float = 1.0,
                stale_s: float = 3600.0) -> tuple[pathlib.Path, dict]:
    """Train and evaluate generation 0 unless the cache has it; returns (weights file, record).

    A lock file (created with O_EXCL) lets one worker train; the others wait for its files. The lock is removed
    when the holder finishes or raises. A lock older than ``stale_s`` (its holder was killed) is broken.
    """
    weights, record_path, lock = gen0_paths(cfg, out_root)
    weights.parent.mkdir(parents=True, exist_ok=True)
    while True:
        if weights.is_file() and record_path.is_file():
            return weights, json.loads(record_path.read_text(encoding="utf-8"))["record"]
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > stale_s:
                    lock.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            time.sleep(poll_s)
            continue
        try:
            os.write(fd, f"pid {os.getpid()}\n".encode())
            os.close(fd)
            if not (weights.is_file() and record_path.is_file()):
                base = _gen0_config(cfg)
                model, record = run_generation(base, 0, None, None, splits)
                save_model(model, weights)
                # the record is written last: its presence says that the weights are complete
                write_text_atomic(record_path, json.dumps({"config": config_dict(base), "record": record},
                                                          allow_nan=False))
        finally:
            lock.unlink(missing_ok=True)


# ------------------------------------------------------------------ the chain

def _open_log(cfg: ChainConfig, out_root: pathlib.Path, meta: dict | None) -> tuple[RunLog, str]:
    cid = chain_id(cfg)
    chain_dir = out_root / cid
    manifest_path = chain_dir / "manifest.json"
    config = config_dict(cfg)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("extra", {}).get("config") != config:
            raise ValueError(f"{chain_dir} was started with another config; use another out_root or remove it")
        return RunLog(cid, chain_dir), manifest.get("status", "running")
    if chain_dir.is_dir():
        chain_dir.rmdir()             # only an empty folder (a kill before the manifest) is removed
    m = cfg.model
    log = RunLog.create(out_root, project="p3-drums", condition=cid, seeds=[cfg.seed], run_id=cid,
                        models={"drumlm": f"d{m.d_model}-l{m.n_layers}-h{m.n_heads}"},
                        extra={**(meta or {}), "config": config, "chain_id": cid})
    if log.run_id != cid:
        raise RuntimeError(f"another process created {chain_dir} at the same moment")
    return log, "running"


def run_chain(cfg: ChainConfig, splits: dict[str, list[Pair]], out_root, *, meta: dict | None = None) -> pathlib.Path:
    """Run generations 0..cfg.generations, or what is left of them, and return the chain folder.

    After each generation: the checkpoint is saved, then the record (both atomically), then the checkpoint of
    the generation before is removed unless it is generation 0. A finished chain returns at once.
    """
    validate(cfg)
    _check_mode(cfg, splits["pool_a"], "pool A")
    _check_mode(cfg, splits["pool_b"], "pool B")
    out_root = pathlib.Path(out_root)
    log, status = _open_log(cfg, out_root, meta)
    chain_dir = log.dir
    last = cfg.generations
    done = finished_generations(chain_dir)
    if status == "complete" and done == last + 1:
        return chain_dir
    torch.set_num_threads(cfg.threads)
    torch.use_deterministic_algorithms(True)

    if done == 0:
        weights, record = ensure_gen0(cfg, splits, out_root)
        save_model(load_model(cfg.model, weights), checkpoint_path(chain_dir, 0))
        record = {**record, "arm": cfg.arm, "share": cfg.share, "temperature": cfg.temperature,
                  "chain_id": chain_id(cfg), "gen0_cache": weights.name}
        _write_record(chain_dir, 0, record)
        done = 1
    for g in (0, done - 1):
        if not checkpoint_path(chain_dir, g).is_file():
            raise RuntimeError(f"{checkpoint_path(chain_dir, g)} is missing: the chain cannot continue; remove "
                               f"{chain_dir} to start it again")
    reader = load_model(cfg.model, checkpoint_path(chain_dir, 0))
    prev = reader if done == 1 else load_model(cfg.model, checkpoint_path(chain_dir, done - 1))
    for generation in range(done, last + 1):
        model, record = run_generation(cfg, generation, prev, reader, splits)
        save_model(model, checkpoint_path(chain_dir, generation))
        _write_record(chain_dir, generation, record)
        if generation - 1 > 0:
            checkpoint_path(chain_dir, generation - 1).unlink(missing_ok=True)
        prev = model
    keep = {checkpoint_path(chain_dir, 0).name, checkpoint_path(chain_dir, last).name}
    for path in checkpoint_path(chain_dir, 0).parent.iterdir():
        if path.name not in keep:
            path.unlink()
    log.finish("complete")
    return chain_dir
