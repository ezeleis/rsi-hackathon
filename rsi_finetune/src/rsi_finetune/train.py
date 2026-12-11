"""LoRA fine-tuning of the subject model on one training mix (ESR Experiment 4, adapted).

ESR trained with axolotl on H100s. This is a plain PyTorch loop with the same LoRA and optimiser
settings so it runs on one free Kaggle T4: frozen fp16 base weights, fp32 LoRA weights, fp16
autocast with a gradient scaler (bf16 on Ampere or newer), gradient checkpointing.
Re-running with a finished adapter on disk returns its log without training again.
"""

from __future__ import annotations

import gc
import json
import math
import pathlib
import random
import time
from dataclasses import asdict

from rsi_finetune.config import TrainConfig
from rsi_finetune.masking import encode_record, pad_batch, turn_end_id

LOG_EVERY = 10


def _batches(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def train_adapter(subject: str, records: list[dict], out_dir: pathlib.Path, cfg: TrainConfig,
                  device: str = "cuda:0", echo=print) -> dict:
    """Train a LoRA adapter on ``records`` and save it in ``out_dir``. Returns the training log."""
    log_path = out_dir / "train_log.json"
    if (out_dir / "adapter_config.json").is_file() and log_path.is_file():
        echo(f"adapter already trained: {out_dir}")
        return json.loads(log_path.read_text())

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    from rsi_local.hf_client import pick_dtype

    started = time.time()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    tokenizer = AutoTokenizer.from_pretrained(subject)
    dtype = pick_dtype(subject, device)
    model = AutoModelForCausalLM.from_pretrained(subject, torch_dtype=dtype, device_map={"": device})
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:
        p.data = p.data.float()  # LoRA weights in fp32; the frozen base stays in fp16/bf16

    encoded = [e for e in (encode_record(tokenizer, r, cfg.max_seq_len) for r in records) if e is not None]
    rng = random.Random(cfg.seed)
    rng.shuffle(encoded)
    n_val = max(1, len(encoded) // 20)                # ESR: val_set_size 0.05
    val, train = encoded[:n_val], encoded[n_val:]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else turn_end_id(tokenizer)

    per_step = cfg.micro_batch_size * cfg.grad_accumulation
    total_steps = math.ceil(len(train) / per_step) * cfg.epochs
    optimizer = torch.optim.AdamW(trainable, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, min(cfg.warmup_steps, total_steps), total_steps)
    half = dtype in (torch.float16, torch.bfloat16)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    def tensors(batch):
        b = pad_batch(batch, pad_id)
        return {k: torch.tensor(v, device=device) for k, v in b.items()}

    def loss_of(batch):
        with torch.autocast("cuda", dtype=dtype, enabled=half):
            return model(**tensors(batch)).loss

    def val_loss():
        model.eval()
        with torch.no_grad():
            losses = [loss_of(b).item() for b in _batches(val, cfg.micro_batch_size)]
        model.train()
        return sum(losses) / len(losses)

    log = {"subject": subject, "config": asdict(cfg), "dtype": str(dtype), "n_train": len(train),
           "n_val": len(val), "n_dropped": len(records) - len(encoded), "total_steps": total_steps,
           "trainable_params": sum(p.numel() for p in trainable), "loss": [], "val_loss": []}
    echo(f"training {len(train)} examples, {total_steps} optimiser steps, {log['trainable_params']:,} LoRA params")
    model.train()
    step = 0
    for epoch in range(cfg.epochs):
        order = list(train)
        rng.shuffle(order)
        micro = list(_batches(order, cfg.micro_batch_size))
        for i, batch in enumerate(micro):
            loss = loss_of(batch) / cfg.grad_accumulation
            scaler.scale(loss).backward()
            if (i + 1) % cfg.grad_accumulation == 0 or i + 1 == len(micro):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % LOG_EVERY == 0 or step == total_steps:
                    value = loss.item() * cfg.grad_accumulation
                    log["loss"].append({"step": step, "loss": value})
                    echo(f"  step {step}/{total_steps}  loss {value:.4f}")
        log["val_loss"].append({"epoch": epoch + 1, "loss": val_loss()})
        echo(f"  epoch {epoch + 1}: validation loss {log['val_loss'][-1]['loss']:.4f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    log["minutes"] = round((time.time() - started) / 60, 1)
    log_path.write_text(json.dumps(log, indent=2))
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return log
