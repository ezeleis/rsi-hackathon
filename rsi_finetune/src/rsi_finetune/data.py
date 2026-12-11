"""Get the ESR fine-tuning data, parse it into model-agnostic records, split it and mix it.

A record is ``{"id", "kind", "prompt", "masked", "target"}``:
- ``kind`` is "self_correction" or "normal";
- ``masked`` is assistant text that is shown but carries no loss (the off-topic drift; "" for normal);
- ``target`` is assistant text that is trained (the recovery, or the whole normal answer).

The ESR release stores self-correction examples already rendered in the Llama 3 chat format; they
are parsed back to plain text here so any subject model's own chat template can be applied later.
Training and held-out records never share a prompt.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import random
import urllib.request

from rsi_finetune.config import DATA_SEED, ESR_RAW, HELD_OUT_PROMPTS, SOURCES

_USER = "<|start_header_id|>user<|end_header_id|>\n\n"
_ASSISTANT = "<|start_header_id|>assistant<|end_header_id|>\n\n"
_EOT = "<|eot_id|>"


# ---------------------------------------------------------------- fetch

def sha256_of(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(raw_dir: pathlib.Path, *, base_url: str = ESR_RAW, opener=urllib.request.urlopen) -> list[pathlib.Path]:
    """Download every source into ``raw_dir`` unless a file with the right hash is already there.

    A download whose hash does not match the pinned one is deleted and raises ``ValueError``.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for source in SOURCES:
        path = raw_dir / source.name
        if not (path.is_file() and sha256_of(path) == source.sha256):
            with opener(base_url + source.path, timeout=60) as response:
                path.write_bytes(response.read())
            if sha256_of(path) != source.sha256:
                path.unlink()
                raise ValueError(f"{source.name}: checksum mismatch; the pinned source changed or the download broke")
        paths.append(path)
    return paths


# ---------------------------------------------------------------- parse

def parse_llama_segments(row: dict) -> dict | None:
    """``{"prompt", "masked", "target"}`` from one ESR segments row; None if it is not a single-turn chat."""
    segments = row.get("segments") or []
    if len(segments) != 2 or segments[0].get("label") is not False or segments[1].get("label") is not True:
        return None
    head, tail = segments[0]["text"], segments[1]["text"]
    if _USER not in head or _ASSISTANT not in head:
        return None
    user_part, masked = head.split(_USER, 1)[1].split(_ASSISTANT, 1)
    prompt = user_part.removesuffix(_EOT).strip()
    target = tail.removesuffix(_EOT).strip()
    if not prompt or not target:
        return None
    return {"prompt": prompt, "masked": masked.strip(), "target": target}


def load_records(raw_dir: pathlib.Path) -> list[dict]:
    """Self-correction records (rows with a masked drift) and normal records (from the normal pool)."""
    records = []
    for line in (raw_dir / "self_correction_mix.jsonl").read_text(encoding="utf-8").splitlines():
        parsed = parse_llama_segments(json.loads(line)) if line.strip() else None
        if parsed and parsed["masked"]:   # rows without drift are normal answers; the normal pool has them all
            records.append({"kind": "self_correction", **parsed})
    for item in json.loads((raw_dir / "normal_responses.json").read_text(encoding="utf-8")):
        messages = item.get("messages") or []
        if len(messages) == 2 and messages[0]["role"] == "user" and messages[1]["role"] == "assistant":
            records.append({"kind": "normal", "prompt": messages[0]["content"].strip(), "masked": "",
                            "target": messages[1]["content"].strip()})
    for i, record in enumerate(records):
        record["id"] = f"{record['kind'][:2]}-{i:04d}"
    return records


# ---------------------------------------------------------------- split and mix

def split_by_prompt(records: list[dict], n_held_out: int = HELD_OUT_PROMPTS,
                    seed: int = DATA_SEED) -> tuple[list[dict], list[dict]]:
    """(train, held_out): ``n_held_out`` whole prompts go to held_out, so no prompt is in both."""
    prompts = sorted({r["prompt"] for r in records})
    held = set(random.Random(seed).sample(prompts, n_held_out))
    return [r for r in records if r["prompt"] not in held], [r for r in records if r["prompt"] in held]


def mix(records: list[dict], *, self_correction_pct: int, total: int, seed: int = DATA_SEED) -> list[dict]:
    """``total`` training records, ``self_correction_pct`` percent of them self-correction, shuffled.

    ESR's sweep anchors on the self-correction pool and lets the size vary with the ratio; here the
    size is fixed so every fine-tuned variant gets the same number of examples and optimiser steps.
    """
    if not 0 <= self_correction_pct <= 100:
        raise ValueError("self_correction_pct must be within 0..100")
    rng = random.Random(f"{seed}:{self_correction_pct}")
    pools = {kind: [r for r in records if r["kind"] == kind] for kind in ("self_correction", "normal")}
    n_sc = round(total * self_correction_pct / 100)
    n_normal = total - n_sc
    for kind, n in (("self_correction", n_sc), ("normal", n_normal)):
        if n > len(pools[kind]):
            raise ValueError(f"asked for {n} {kind} records, only {len(pools[kind])} available")
    chosen = rng.sample(pools["self_correction"], n_sc) + rng.sample(pools["normal"], n_normal)
    rng.shuffle(chosen)
    return chosen


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def read_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build(out: pathlib.Path, *, total: int, self_correction_pcts: list[int]) -> dict:
    """Fetch, parse, split and write one training mix per percentage. Returns the dataset card."""
    raw = out / "data" / "raw"
    fetch(raw)
    records = load_records(raw)
    train, held_out = split_by_prompt(records)
    write_jsonl(out / "data" / "held_out.jsonl", held_out)
    card = {
        "source": ESR_RAW,
        "records": {k: sum(r["kind"] == k for r in records) for k in ("self_correction", "normal")},
        "train_prompts": len({r["prompt"] for r in train}),
        "held_out_prompts": sorted({r["prompt"] for r in held_out}),
        "held_out_records": len(held_out),
        "mixes": {},
    }
    for pct in self_correction_pcts:
        rows = mix(train, self_correction_pct=pct, total=total)
        write_jsonl(out / "data" / f"train_sc{pct}.jsonl", rows)
        card["mixes"][f"sc{pct}"] = {"total": len(rows), "self_correction": sum(r["kind"] == "self_correction" for r in rows)}
    (out / "data" / "dataset_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card
