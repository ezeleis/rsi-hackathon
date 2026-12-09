import hashlib
import inspect
import math

import pytest

from rsi_kit.fake import FakeClient
from rsi_kit.openrouter import ChatResult, Client, OpenRouterClient

MESSAGES = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello"}]


def chat(client, messages=MESSAGES, **kw):
    fields = dict(model="vendor/any", max_tokens=20, project="p")
    fields.update(kw)
    return client.chat(messages, **fields)


def test_default_reply_is_fake_prefix_plus_hash_of_the_last_message():
    result = chat(FakeClient())
    assert result.text == "FAKE:" + hashlib.sha256(b"hello").hexdigest()[:12]


def test_default_reply_is_deterministic_and_depends_only_on_the_last_message():
    client = FakeClient()
    same = chat(client, [{"role": "user", "content": "hello"}], seed=3, model="other/model")
    different = chat(client, [{"role": "user", "content": "hello!"}])
    assert chat(client).text == same.text
    assert different.text != same.text


def test_result_is_free_uncached_and_names_the_model():
    result = chat(FakeClient(), model="vendor/m")
    assert isinstance(result, ChatResult)
    assert (result.cost_usd, result.cached, result.model) == (0.0, False, "vendor/m")
    assert result.logprobs is None
    assert result.finish_reason == "stop"
    assert isinstance(result.prompt_tokens, int) and isinstance(result.completion_tokens, int)


def test_max_tokens_is_required():
    client = FakeClient()
    with pytest.raises(TypeError, match="max_tokens"):
        client.chat(MESSAGES, model="vendor/any", project="p")
    assert client.calls == []


def test_unknown_keyword_is_rejected_like_the_real_client():
    with pytest.raises(TypeError):
        chat(FakeClient(), max_token=5)


def test_messages_is_the_only_positional_argument():
    with pytest.raises(TypeError):
        FakeClient().chat(MESSAGES, "vendor/any", 20, "p")


def test_signatures_match_the_real_client_and_the_protocol():
    for name in ("chat", "embed"):
        fake = inspect.signature(getattr(FakeClient, name))
        assert fake == inspect.signature(getattr(OpenRouterClient, name))
        assert fake == inspect.signature(getattr(Client, name))


def test_calls_records_messages_and_every_keyword_argument():
    client = FakeClient()
    chat(client)
    chat(
        client,
        temperature=0.7,
        seed=5,
        logprobs=True,
        top_logprobs=4,
        sample_index=2,
        run_id="run-1",
        extra={"reasoning": {"effort": "none"}},
    )
    assert client.calls == [
        {
            "messages": MESSAGES,
            "model": "vendor/any",
            "max_tokens": 20,
            "project": "p",
            "temperature": 0.0,
            "seed": None,
            "logprobs": False,
            "top_logprobs": None,
            "sample_index": 0,
            "run_id": None,
            "extra": None,
        },
        {
            "messages": MESSAGES,
            "model": "vendor/any",
            "max_tokens": 20,
            "project": "p",
            "temperature": 0.7,
            "seed": 5,
            "logprobs": True,
            "top_logprobs": 4,
            "sample_index": 2,
            "run_id": "run-1",
            "extra": {"reasoning": {"effort": "none"}},
        },
    ]


def test_responder_gets_messages_and_kwargs_and_its_string_becomes_the_text():
    seen = []

    def responder(messages, kwargs):
        seen.append((messages, kwargs))
        return f"{kwargs['model']}|{kwargs['seed']}|{messages[-1]['content']}"

    client = FakeClient(responder)
    result = chat(client, seed=9)
    assert result.text == "vendor/any|9|hello"
    assert result.cost_usd == 0.0 and result.cached is False
    ((messages, kwargs),) = seen
    assert messages == MESSAGES
    assert kwargs == {k: v for k, v in client.calls[0].items() if k != "messages"}


def test_responder_may_return_a_chat_result_to_script_logprobs():
    scripted = ChatResult(
        text="A",
        logprobs=[{"token": "A", "logprob": -0.2, "top_logprobs": [{"token": "A", "logprob": -0.2}]}],
        prompt_tokens=3,
        completion_tokens=1,
        cost_usd=0.0,
        cached=False,
        model="scripted/model",
        finish_reason="length",
    )
    assert chat(FakeClient(lambda messages, kwargs: scripted), logprobs=True) is scripted


def test_responder_returning_anything_else_is_a_type_error():
    with pytest.raises(TypeError, match="responder"):
        chat(FakeClient(lambda messages, kwargs: None))


def test_default_reply_handles_non_string_content_and_no_messages():
    client = FakeClient()
    parts = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    assert chat(client, parts).text.startswith("FAKE:")
    assert chat(client, parts).text == chat(client, parts).text
    assert chat(client, []).text == "FAKE:" + hashlib.sha256(b"").hexdigest()[:12]


def test_embed_returns_one_deterministic_unit_vector_per_text():
    client = FakeClient()
    vectors = client.embed(["alpha", "beta", "alpha"], model="vendor/embed", project="p")
    assert len(vectors) == 3
    assert all(len(v) == 8 and all(isinstance(x, float) for x in v) for v in vectors)
    for v in vectors:
        assert math.sqrt(sum(x * x for x in v)) == pytest.approx(1.0)
    assert vectors[0] == vectors[2]
    assert vectors[0] != vectors[1]
    assert FakeClient().embed(["alpha"], model="other", project="q") == [vectors[0]]


@pytest.mark.parametrize("dim", [1, 3, 100])
def test_embed_dim_sets_the_vector_length(dim):
    (vector,) = FakeClient(embed_dim=dim).embed(["alpha"], model="m", project="p")
    assert len(vector) == dim
    assert math.sqrt(sum(x * x for x in vector)) == pytest.approx(1.0)


def test_embed_calls_records_each_batch_of_texts():
    client = FakeClient()
    client.embed(["a", "b"], model="m", project="p", run_id="r")
    client.embed([], model="m", project="p")
    assert client.embed_calls == [["a", "b"], []]
    assert client.embed([], model="m", project="p") == []


def test_fake_never_touches_root_ledger_env_or_network(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("FakeClient must not touch this")

    monkeypatch.setenv("RSI_ROOT", str(tmp_path / "does-not-exist"))
    monkeypatch.setattr("rsi_kit.config.rsi_root", forbidden)
    monkeypatch.setattr("rsi_kit.config.load_env", forbidden)
    monkeypatch.setattr("rsi_kit.ledger.Ledger.record", forbidden)
    monkeypatch.setattr("rsi_kit.ledger.Ledger.check", forbidden)
    monkeypatch.setattr("httpx.Client.send", forbidden)
    client = FakeClient()
    chat(client)
    client.embed(["x"], model="m", project="p")
    assert list(tmp_path.iterdir()) == []
