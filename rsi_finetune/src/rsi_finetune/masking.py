"""Turn a record into ``input_ids`` and ``labels`` with the subject model's own chat template.

Layout: [chat prefix up to the assistant turn | masked drift | trained target + end-of-turn].
Only the last part carries loss (labels of the rest are -100), which is ESR's "masked" setup:
the model learns how to recover, never how to drift.
"""

from __future__ import annotations

IGNORE = -100
DRIFT_SEPARATOR = "\n\n"   # ESR's drift segment ends with a blank line; the recovery follows it
_END_OF_TURN = ("<|im_end|>", "<end_of_turn>", "<|eot_id|>", "<|end|>")


def turn_end_id(tokenizer) -> int:
    """The token that closes an assistant turn in this tokenizer's chat format."""
    vocab = tokenizer.get_vocab()
    for token in _END_OF_TURN:
        if token in vocab:
            return vocab[token]
    if tokenizer.eos_token_id is None:
        raise ValueError("the tokenizer has no end-of-turn or EOS token")
    return tokenizer.eos_token_id


def encode_record(tokenizer, record: dict, max_len: int) -> dict | None:
    """``{"input_ids", "labels"}`` for one record, or None when no trained token fits in ``max_len``."""
    prefix_text = tokenizer.apply_chat_template([{"role": "user", "content": record["prompt"]}],
                                                tokenize=False, add_generation_prompt=True)
    prefix = tokenizer.encode(prefix_text, add_special_tokens=False)
    masked = tokenizer.encode(record["masked"] + DRIFT_SEPARATOR, add_special_tokens=False) if record["masked"] else []
    target = tokenizer.encode(record["target"], add_special_tokens=False) + [turn_end_id(tokenizer)]
    room = max_len - len(prefix) - len(masked)
    if room <= 0:
        return None
    target = target[:room]
    input_ids = prefix + masked + target
    labels = [IGNORE] * (len(prefix) + len(masked)) + target
    return {"input_ids": input_ids, "labels": labels}


def pad_batch(examples: list[dict], pad_id: int) -> dict:
    """Right-pad a list of encoded examples to the longest one. Returns plain lists."""
    width = max(len(e["input_ids"]) for e in examples)
    batch = {"input_ids": [], "labels": [], "attention_mask": []}
    for e in examples:
        gap = width - len(e["input_ids"])
        batch["input_ids"].append(e["input_ids"] + [pad_id] * gap)
        batch["labels"].append(e["labels"] + [IGNORE] * gap)
        batch["attention_mask"].append([1] * len(e["input_ids"]) + [0] * gap)
    return batch
