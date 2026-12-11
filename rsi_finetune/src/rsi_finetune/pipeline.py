"""The whole experiment as functions: data, one variant end to end, and the report.

``run_variant`` is what one GPU does for one variant: train the adapter (fine-tuned variants
only), load the subject (with the adapter merged) and the partner model, run the prefill check,
then P5c, P4 and P2 as the profile lists them.
"""

from __future__ import annotations

import gc
import json
import pathlib

from rsi_finetune import check, experiments
from rsi_finetune.config import VARIANTS, Settings
from rsi_finetune.data import build, read_jsonl
from rsi_finetune.train import train_adapter


def library_versions() -> dict:
    from importlib import metadata

    versions = {}
    for package in ("torch", "transformers", "peft", "accelerate"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def variant_dir(settings: Settings, name: str) -> pathlib.Path:
    return settings.out / "variants" / name


def prepare_data(settings: Settings, echo=print) -> dict:
    """Fetch and build the training mixes the profile's fine-tuned variants need (CPU only)."""
    pcts = sorted({VARIANTS[v].self_correction_pct for v in settings.profile.variants if VARIANTS[v].finetuned})
    card = build(settings.out, total=settings.profile.train_examples, self_correction_pcts=pcts)
    (settings.out / "settings.json").write_text(json.dumps(settings.to_dict(), indent=2))
    echo(json.dumps(card | {"held_out_prompts": len(card["held_out_prompts"])}, indent=1))
    return card


def run_variant(settings: Settings, name: str, device: str = "cuda:0", echo=print) -> dict:
    from rsi_local.hf_client import LocalClient, LocalModel

    variant = VARIANTS[name]
    vdir = variant_dir(settings, name)
    vdir.mkdir(parents=True, exist_ok=True)
    echo(f"{name}: library versions {library_versions()}")
    profile = settings.profile
    adapter = None
    if variant.finetuned:
        records = read_jsonl(settings.out / "data" / f"train_sc{variant.self_correction_pct}.jsonl")
        adapter = vdir / "adapter"
        log = train_adapter(settings.subject, records, adapter, settings.train, device=device, echo=echo)
        echo(f"{name}: adapter ready (final validation loss {log['val_loss'][-1]['loss']:.4f})")

    alias = variant.alias(settings.subject)
    subject = LocalModel(settings.subject, device=device, adapter=adapter)
    partner = LocalModel(settings.partner, device=device)
    client = LocalClient({alias: subject, settings.partner: partner}, cache_path=vdir / "cache.jsonl")
    echo(f"{name}: loaded {alias} ({subject.dtype}) and {settings.partner} on {device}")

    held_out = read_jsonl(settings.out / "data" / "held_out.jsonl")

    def check_work(folder):
        result = check.run_check(client, alias, held_out, profile.check_examples)
        (folder / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in result["rows"]))
        (folder / "summary.json").write_text(json.dumps(result["summary"], indent=2))
        return result["summary"]

    info = {"variant": name, "alias": alias, "versions": library_versions(), "check": experiments.step(vdir / "check", check_work, echo)}
    works = {
        "p5c": lambda: experiments.run_p5c(client, model=alias, seed=profile.p5c_seed),
        "p4": lambda: experiments.run_p4(client, model=alias, partner=settings.partner, seeds=profile.p4_seeds),
        "p2": lambda: experiments.run_p2(client, model=alias, partner=settings.partner, seeds=profile.p2_seeds,
                                         rounds=profile.p2_rounds),
    }
    for experiment in profile.experiments:
        info[experiment] = experiments.step(vdir / experiment, works[experiment](), echo)
    info["generation_minutes"] = round(client.seconds / 60, 1)
    info["cache_hits"] = client.cache_hits
    (vdir / "variant.json").write_text(json.dumps(info, indent=2, default=str))

    del client, subject, partner
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass
    return info
