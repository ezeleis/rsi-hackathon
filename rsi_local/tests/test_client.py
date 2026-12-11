"""LocalClient routing and caching, with a stand-in model (no torch)."""

import pytest

from rsi_kit.stats import option_probs
from rsi_local.hf_client import LocalClient


class StubModel:
    def __init__(self, name):
        self.name = name
        self.generated = 0

    def generate(self, messages, *, max_tokens, temperature, seed, logprobs, top_logprobs):
        self.generated += 1
        content = None
        if logprobs:
            content = [{"token": " A", "logprob": -0.2,
                        "top_logprobs": [{"token": " A", "logprob": -0.2}, {"token": " B", "logprob": -1.8}]}]
        return {"text": f"{self.name}:{messages[-1]['content']}", "logprobs": content,
                "prompt_tokens": 3, "completion_tokens": 1, "finish_reason": "stop"}


def chat(client, model="m/one", content="hi", **kwargs):
    return client.chat([{"role": "user", "content": content}], model=model, max_tokens=4, project="t", **kwargs)


def test_routes_by_model_id():
    client = LocalClient({"m/one": StubModel("one"), "q/two": StubModel("two")})
    assert chat(client).text == "one:hi"
    assert chat(client, model="q/two").text == "two:hi"
    assert len(client.calls) == 2


def test_unknown_model_is_refused():
    with pytest.raises(KeyError):
        chat(LocalClient({"m/one": StubModel("one")}), model="x/none")


def test_second_identical_call_comes_from_the_disk_cache(tmp_path):
    model = StubModel("one")
    path = tmp_path / "cache.jsonl"
    first = chat(LocalClient({"m/one": model}, cache_path=path))
    again = chat(LocalClient({"m/one": model}, cache_path=path))  # a new session reading the same file
    assert model.generated == 1
    assert again.text == first.text and again.cached and not first.cached and again.cost_usd == 0.0


def test_logprobs_have_the_shape_the_projects_read():
    result = chat(LocalClient({"m/one": StubModel("one")}), logprobs=True, top_logprobs=2)
    probs = option_probs(result.logprobs[0]["top_logprobs"], {"A": ["A"], "B": ["B"]})
    assert probs["A"] > probs["B"]


def test_variant_aliases_do_not_share_cache_entries(tmp_path):
    base, tuned = StubModel("base"), StubModel("tuned")
    client = LocalClient({"q/m": base, "q/m+sc50": tuned}, cache_path=tmp_path / "c.jsonl")
    assert chat(client, model="q/m").text == "base:hi"
    assert chat(client, model="q/m+sc50").text == "tuned:hi"
