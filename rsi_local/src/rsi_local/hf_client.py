"""``LocalClient``: Hugging Face models behind the ``rsi_kit.openrouter.Client`` interface.

Every project passes ``model=`` on each call, so one client holds several loaded models and
routes by that id (P4's alternating chains and the P2 diff reader need a second model family).
A model can be a base checkpoint or a base checkpoint with a LoRA adapter merged in.
Replies are cached on disk, so a Kaggle session that dies can be rerun and resumes.

Logprobs come back in the OpenAI shape the projects read:
``[{"token": str, "logprob": float, "top_logprobs": [{"token": str, "logprob": float}, ...]}, ...]``.
"""

from __future__ import annotations

import hashlib
import pathlib
import time
from dataclasses import dataclass, field

from rsi_kit.openrouter import ChatResult

from rsi_local.cache import ResponseCache, cache_key
from rsi_local.chat_format import PreparedChat, prepare_messages

_END_OF_TURN = ("<end_of_turn>", "<|im_end|>", "<|eot_id|>", "<|end|>")


def pick_dtype(model_id: str, device: str):
    """bf16 on Ampere or newer; on older GPUs (T4) fp32 for Gemma 2 (fp16 overflows), else fp16."""
    import torch

    if not device.startswith("cuda"):
        return torch.float32
    major, _ = torch.cuda.get_device_capability(torch.device(device))
    if major >= 8:
        return torch.bfloat16
    return torch.float32 if "gemma" in model_id.lower() else torch.float16


def end_of_turn_ids(tokenizer) -> list[int]:
    vocab = tokenizer.get_vocab()
    ids = {tokenizer.eos_token_id, *(vocab[t] for t in _END_OF_TURN if t in vocab)}
    return sorted(i for i in ids if i is not None)


class LocalModel:
    """One loaded causal LM and its tokenizer; with ``adapter`` a LoRA adapter is merged into it."""

    def __init__(self, model_id: str, *, device: str = "cuda:0", dtype=None,
                 adapter: str | pathlib.Path | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.device = device
        self.dtype = dtype if dtype is not None else pick_dtype(model_id, device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        kwargs = {"torch_dtype": self.dtype, "device_map": {"": device}}
        if "gemma-2" in model_id.lower():
            kwargs["attn_implementation"] = "eager"  # Gemma 2 logit soft-capping needs eager attention
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        if adapter is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
        self.model = model.eval()
        self.supports_system = self._template_accepts_system()
        self.stop_ids = end_of_turn_ids(self.tokenizer)
        self._torch = torch

    def _template_accepts_system(self) -> bool:
        try:
            self.tokenizer.apply_chat_template(
                [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], tokenize=False)
        except Exception:
            return False
        return True

    def render(self, messages: list[dict]) -> PreparedChat:
        return prepare_messages(messages, supports_system=self.supports_system)

    def prompt_ids(self, messages: list[dict]):
        chat = self.render(messages)
        text = self.tokenizer.apply_chat_template(chat.messages, tokenize=False, add_generation_prompt=True)
        ids = self.tokenizer(text + chat.prefill, add_special_tokens=False, return_tensors="pt").input_ids
        return ids.to(self.device)

    def generate(self, messages: list[dict], *, max_tokens: int, temperature: float, seed: int,
                 logprobs: bool, top_logprobs: int | None) -> dict:
        torch = self._torch
        input_ids = self.prompt_ids(messages)
        sample = temperature > 0
        if sample:
            torch.manual_seed(seed)
        with torch.no_grad():
            out = self.model.generate(
                input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_tokens,
                do_sample=sample,
                temperature=temperature if sample else None,
                top_p=None, top_k=None, repetition_penalty=1.0,
                eos_token_id=self.stop_ids,
                pad_token_id=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.stop_ids[0],
                return_dict_in_generate=True,
                output_logits=logprobs,
            )
        new_ids = out.sequences[0, input_ids.shape[1]:].tolist()
        stopped = bool(new_ids) and new_ids[-1] in self.stop_ids
        text_ids = new_ids[:-1] if stopped else new_ids
        content = None
        if logprobs:
            content = []
            k = max(0, int(top_logprobs or 0))
            for position, token_id in enumerate(text_ids):
                logp = torch.log_softmax(out.logits[position][0].float(), dim=-1)
                entry = {"token": self.tokenizer.decode([token_id]), "logprob": float(logp[token_id])}
                top = []
                if k:
                    values, indices = torch.topk(logp, k)
                    top = [{"token": self.tokenizer.decode([i]), "logprob": float(v)}
                           for v, i in zip(values.tolist(), indices.tolist())]
                entry["top_logprobs"] = top
                content.append(entry)
        return {
            "text": self.tokenizer.decode(text_ids, skip_special_tokens=True),
            "logprobs": content,
            "prompt_tokens": int(input_ids.shape[1]),
            "completion_tokens": len(new_ids),
            "finish_reason": "stop" if stopped else "length",
        }


@dataclass
class LocalClient:
    """Implements ``rsi_kit.openrouter.Client`` with local models; $0, no ledger, no network.

    ``models`` maps the model id the projects pass (an alias such as ``Qwen/Qwen2.5-3B-Instruct+sc50``
    for a fine-tuned variant) to a ``LocalModel``. The alias is part of the cache key.
    """

    models: dict[str, LocalModel]
    cache_path: pathlib.Path | str | None = None
    calls: list[dict] = field(default_factory=list)
    cache_hits: int = 0
    seconds: float = 0.0  # generation time of the calls that were not cached

    def __post_init__(self):
        self._cache = ResponseCache(self.cache_path)

    def chat(self, messages: list[dict], *, model: str, max_tokens: int, project: str,
             temperature: float = 0.0, seed: int | None = None, logprobs: bool = False,
             top_logprobs: int | None = None, sample_index: int = 0, run_id: str | None = None,
             extra: dict | None = None) -> ChatResult:
        if model not in self.models:
            raise KeyError(f"model {model!r} is not loaded; loaded: {sorted(self.models)}")
        payload = {
            "messages": messages, "model": model, "max_tokens": max_tokens, "temperature": temperature,
            "seed": seed, "logprobs": logprobs, "top_logprobs": top_logprobs, "sample_index": sample_index,
        }
        key = cache_key(payload)
        self.calls.append({"model": model, "project": project, "max_tokens": max_tokens, "run_id": run_id})
        value = self._cache.get(key)
        if value is not None:
            self.cache_hits += 1
            return ChatResult(**{**value, "cached": True})

        sample_seed = int(hashlib.sha256(f"{seed}:{sample_index}".encode()).hexdigest()[:8], 16)
        started = time.monotonic()
        reply = self.models[model].generate(messages, max_tokens=max_tokens, temperature=temperature,
                                            seed=sample_seed, logprobs=logprobs, top_logprobs=top_logprobs)
        value = {**reply, "cost_usd": 0.0, "cached": False, "model": model}
        self._cache.put(key, value)
        self.seconds += time.monotonic() - started
        return ChatResult(**value)

    def embed(self, texts: list[str], *, model: str, project: str, run_id: str | None = None) -> list[list[float]]:
        """Mean-pooled last hidden state, unit norm. Not used by P2, P4 or P5c."""
        local = self.models[model]
        torch = local._torch
        vectors = []
        for text in texts:
            ids = local.tokenizer(text, return_tensors="pt").input_ids.to(local.device)
            with torch.no_grad():
                hidden = local.model(ids, output_hidden_states=True).hidden_states[-1][0].float().mean(0)
            vectors.append((hidden / hidden.norm()).tolist())
        return vectors
