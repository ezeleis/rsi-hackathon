import json
import pathlib

import httpx
import pytest

from rsi_kit import openrouter as openrouter_module
from rsi_kit.config import SpendPolicy
from rsi_kit.ledger import Ledger, SpendRefused
from rsi_kit.openrouter import ChatResult, Client, OpenRouterClient, OpenRouterError
from rsi_kit.prices import Price

FAKE_KEY = "sk-or-FAKE-KEY-do-not-leak-1234567890"
CHEAP = "vendor/cheap"
EMBED = "vendor/embed"
NAMED = "vendor/named-no-price"
PRICES = {CHEAP: Price(0.1, 0.4), EMBED: Price(0.02, 0.0)}
MESSAGES = [{"role": "user", "content": "hello there"}]  # 11 chars -> 4 estimated tokens


def make_policy(**overrides) -> SpendPolicy:
    base = dict(
        confirmed=True,
        phase=2,
        cap_total=100.0,
        cap_phase1_total=10.0,
        cap_phase1_per_project=2.0,
        project_caps={},
        ceiling_in=0.5,
        ceiling_out=1.5,
        named_models=(),
    )
    base.update(overrides)
    return SpendPolicy(**base)


def chat_body(content="hi back", cost=0.00012, prompt_tokens=7, completion_tokens=3, **choice):
    usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
    if cost is not None:
        usage["cost"] = cost
    return {
        "id": "gen-1",
        "model": CHEAP,
        "choices": [
            {"message": {"role": "assistant", "content": content}, "finish_reason": "stop", **choice}
        ],
        "usage": usage,
    }


class Harness:
    """A client wired to tmp_path with a scripted transport. ``responses`` are consumed in order;
    the last one repeats. Each is (status, json_body) or an Exception to raise."""

    def __init__(
        self, tmp_path, responses=None, prices=PRICES, env="default", cache_dir=None, **policy
    ):
        self.requests: list[httpx.Request] = []
        self.sleeps: list[float] = []
        self.responses = list(responses) if responses is not None else [(200, chat_body())]
        self.ledger = Ledger(tmp_path / "cost-ledger.jsonl", make_policy(**policy), prices)
        self.cache_dir = cache_dir if cache_dir is not None else tmp_path / "cache"
        if env == "default":
            env = {"OPENROUTER_API_KEY": FAKE_KEY}
        self.client = OpenRouterClient(
            ledger=self.ledger,
            env=env,
            cache_dir=self.cache_dir,
            transport=httpx.MockTransport(self._handle),
            sleep=self.sleeps.append,
        )

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        index = min(len(self.requests), len(self.responses)) - 1
        response = self.responses[index]
        if isinstance(response, Exception):
            raise response
        if isinstance(response, httpx.Response):
            return response
        status, body = response
        return httpx.Response(status, json=body)

    def chat(self, messages=MESSAGES, **kw):
        fields = dict(model=CHEAP, max_tokens=50, project="p")
        fields.update(kw)
        return self.client.chat(messages, **fields)

    def rows(self):
        path = self.ledger.path
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# --- the live path -----------------------------------------------------------------------


def test_chat_posts_to_openrouter_with_auth_and_attribution_headers(tmp_path):
    h = Harness(tmp_path)
    h.chat()
    (request,) = h.requests
    assert request.method == "POST"
    assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert request.headers["Authorization"] == f"Bearer {FAKE_KEY}"
    assert request.headers["HTTP-Referer"] == "http://localhost"
    assert request.headers["X-Title"] == "rsi-hackathon"


def test_chat_body_is_minimal_by_default(tmp_path):
    h = Harness(tmp_path)
    h.chat()
    assert json.loads(h.requests[0].content) == {
        "model": CHEAP,
        "messages": MESSAGES,
        "max_tokens": 50,
        "temperature": 0.0,
    }


def test_chat_returns_text_usage_and_cost(tmp_path):
    h = Harness(tmp_path)
    result = h.chat()
    assert result == ChatResult(
        text="hi back",
        logprobs=None,
        prompt_tokens=7,
        completion_tokens=3,
        cost_usd=0.00012,
        cached=False,
        model=CHEAP,
        finish_reason="stop",
    )


def test_usage_cost_is_recorded_in_ledger(tmp_path):
    h = Harness(tmp_path)
    h.chat(run_id="run-1")
    (row,) = h.rows()
    assert row["project"] == "p"
    assert row["model"] == CHEAP
    assert row["kind"] == "chat"
    assert row["run_id"] == "run-1"
    assert row["prompt_tokens"] == 7
    assert row["completion_tokens"] == 3
    assert row["cost_usd"] == 0.00012
    assert row["cached"] is False
    assert row["estimated"] is False
    assert h.ledger.total() == 0.00012


def test_attribution_headers_come_from_env(tmp_path):
    env = {
        "OPENROUTER_API_KEY": FAKE_KEY,
        "OPENROUTER_HTTP_REFERER": "https://example.org/x",
        "OPENROUTER_APP_TITLE": "my-app",
    }
    h = Harness(tmp_path, env=env)
    h.chat()
    assert h.requests[0].headers["HTTP-Referer"] == "https://example.org/x"
    assert h.requests[0].headers["X-Title"] == "my-app"


def test_optional_fields_are_sent_when_set_and_extra_is_merged_last(tmp_path):
    h = Harness(tmp_path)
    h.chat(
        temperature=0.7,
        seed=11,
        logprobs=True,
        top_logprobs=5,
        extra={"reasoning": {"effort": "none"}, "temperature": 0.2},
    )
    assert json.loads(h.requests[0].content) == {
        "model": CHEAP,
        "messages": MESSAGES,
        "max_tokens": 50,
        "temperature": 0.2,
        "seed": 11,
        "logprobs": True,
        "top_logprobs": 5,
        "reasoning": {"effort": "none"},
    }


def test_deprecated_usage_include_flag_is_never_sent(tmp_path):
    h = Harness(tmp_path)
    h.chat(logprobs=True, top_logprobs=3, seed=1)
    assert "usage" not in json.loads(h.requests[0].content)


def test_logprobs_content_is_returned_as_given(tmp_path):
    content = [
        {"token": "hi", "logprob": -0.1, "top_logprobs": [{"token": "hi", "logprob": -0.1}]},
        {"token": " back", "logprob": -0.5, "top_logprobs": [{"token": " back", "logprob": -0.5}]},
    ]
    h = Harness(tmp_path, [(200, chat_body(logprobs={"content": content}))])
    assert h.chat(logprobs=True, top_logprobs=1).logprobs == content


def test_logprobs_is_none_when_the_provider_returns_null(tmp_path):
    h = Harness(tmp_path, [(200, chat_body(logprobs=None))])
    assert h.chat(logprobs=True).logprobs is None


def test_max_tokens_is_required(tmp_path):
    h = Harness(tmp_path)
    with pytest.raises(TypeError, match="max_tokens"):
        h.client.chat(MESSAGES, model=CHEAP, project="p")
    assert h.requests == []


# --- the money guard ---------------------------------------------------------------------


def test_refused_in_phase_0_without_http_and_without_reading_env(tmp_path, monkeypatch):
    loads = []
    monkeypatch.setattr(openrouter_module, "load_env", lambda *a, **k: loads.append(1) or {})
    h = Harness(tmp_path, env=None, phase=0)
    with pytest.raises(SpendRefused, match=r"^phase 0: zero spend"):
        h.chat()
    assert h.requests == []
    assert loads == []
    assert h.rows() == []


def test_refused_when_policy_not_confirmed(tmp_path):
    h = Harness(tmp_path, confirmed=False)
    with pytest.raises(SpendRefused, match=r"^policy not confirmed"):
        h.chat()
    assert h.requests == []


def test_model_missing_from_price_snapshot_is_refused(tmp_path):
    h = Harness(tmp_path)
    with pytest.raises(SpendRefused, match=r"^unknown price"):
        h.chat(model="vendor/unlisted")
    assert h.requests == []


def test_estimate_assumes_all_of_max_tokens_and_a_third_of_a_token_per_char(tmp_path):
    # 11 chars -> ceil(11 / 3) = 4 prompt tokens; (4 * 0.1 + 50 * 0.4) / 1e6 USD.
    estimate = 20.4 / 1e6
    h = Harness(tmp_path, project_caps={"p": estimate * 0.999})
    with pytest.raises(SpendRefused, match=r"^project cap"):
        h.chat()
    assert h.requests == []
    h2 = Harness(tmp_path / "second", project_caps={"p": estimate * 1.001})
    h2.chat()
    assert len(h2.requests) == 1


def test_missing_key_raises_only_after_the_ledger_check(tmp_path):
    h = Harness(tmp_path, env={})
    with pytest.raises(OpenRouterError, match=r"^OPENROUTER_API_KEY is missing$"):
        h.chat()
    assert h.requests == []
    refused = Harness(tmp_path / "second", env={}, phase=0)
    with pytest.raises(SpendRefused):
        refused.chat()


def test_env_is_loaded_lazily_when_not_injected(tmp_path, monkeypatch):
    monkeypatch.setattr(openrouter_module, "load_env", lambda: {"OPENROUTER_API_KEY": FAKE_KEY})
    h = Harness(tmp_path, env=None)
    h.chat()
    assert h.requests[0].headers["Authorization"] == f"Bearer {FAKE_KEY}"


def test_named_model_without_price_is_allowed_and_real_cost_recorded(tmp_path):
    h = Harness(tmp_path, [(200, chat_body(cost=0.25))], named_models=(NAMED,))
    result = h.chat(model=NAMED)
    assert result.cost_usd == 0.25
    assert h.ledger.total() == 0.25
    assert h.rows()[0]["estimated"] is False


def test_overage_is_recorded_and_the_next_call_refused(tmp_path):
    h = Harness(tmp_path, [(200, chat_body(cost=1.2))], cap_total=1.0)
    h.chat()
    assert h.ledger.total() == 1.2
    with pytest.raises(SpendRefused, match=r"^total cap"):
        h.chat(sample_index=1)
    assert len(h.requests) == 1


def test_cost_is_computed_from_prices_and_marked_estimated_when_usage_has_no_cost(tmp_path):
    h = Harness(tmp_path, [(200, chat_body(cost=None, prompt_tokens=1000, completion_tokens=500))])
    result = h.chat()
    expected = (1000 * 0.1 + 500 * 0.4) / 1e6
    assert result.cost_usd == pytest.approx(expected)
    (row,) = h.rows()
    assert row["cost_usd"] == pytest.approx(expected)
    assert row["estimated"] is True


@pytest.mark.parametrize("bad_cost", [-1, "0.5", float("nan"), True, None])
def test_unusable_usage_cost_falls_back_to_the_estimate(tmp_path, bad_cost):
    body = chat_body(prompt_tokens=1000, completion_tokens=500)
    body["usage"]["cost"] = bad_cost
    h = Harness(tmp_path, [httpx.Response(200, content=json.dumps(body))])
    h.chat()
    (row,) = h.rows()
    assert row["cost_usd"] == pytest.approx((1000 * 0.1 + 500 * 0.4) / 1e6)
    assert row["estimated"] is True


def test_missing_usage_is_costed_at_the_worst_case_estimate(tmp_path):
    body = chat_body()
    del body["usage"]
    h = Harness(tmp_path, [(200, body)])
    result = h.chat()
    assert (result.prompt_tokens, result.completion_tokens) == (4, 50)
    (row,) = h.rows()
    assert row["cost_usd"] == pytest.approx((4 * 0.1 + 50 * 0.4) / 1e6)
    assert row["estimated"] is True


def test_named_model_with_neither_price_nor_usage_cost_is_recorded_as_estimated_zero(tmp_path):
    h = Harness(tmp_path, [(200, chat_body(cost=None))], named_models=(NAMED,))
    h.chat(model=NAMED)
    (row,) = h.rows()
    assert row["cost_usd"] == 0
    assert row["estimated"] is True


# --- failures ----------------------------------------------------------------------------


def test_429_then_200_retries_once_after_two_seconds(tmp_path):
    h = Harness(tmp_path, [(429, {"error": "slow down"}), (200, chat_body())])
    assert h.chat().text == "hi back"
    assert len(h.requests) == 2
    assert h.sleeps == [2]
    assert len(h.rows()) == 1


def test_5xx_is_retried_three_times_with_doubling_sleeps(tmp_path):
    h = Harness(tmp_path, [(500, {}), (502, {}), (503, {}), (200, chat_body())])
    assert h.chat().text == "hi back"
    assert len(h.requests) == 4
    assert h.sleeps == [2, 4, 8]


def test_retries_exhausted_raises_with_the_last_status(tmp_path):
    h = Harness(tmp_path, [(500, {}), (502, {}), (429, {}), (503, {"error": FAKE_KEY})])
    with pytest.raises(OpenRouterError) as info:
        h.chat()
    assert str(info.value) == "OpenRouter chat failed: 503"
    assert len(h.requests) == 4
    assert h.sleeps == [2, 4, 8]
    assert h.rows() == []


def test_401_raises_at_once_without_key_or_body_in_the_message(tmp_path):
    body = {"error": {"message": f"bad key {FAKE_KEY} SECRET-BODY-TEXT"}}
    h = Harness(tmp_path, [(401, body)])
    with pytest.raises(OpenRouterError) as info:
        h.chat()
    assert str(info.value) == "OpenRouter chat failed: 401"
    assert FAKE_KEY not in str(info.value)
    assert FAKE_KEY not in repr(info.value)
    assert "SECRET-BODY-TEXT" not in str(info.value)
    assert len(h.requests) == 1
    assert h.sleeps == []
    assert h.rows() == []


def test_network_error_is_wrapped_without_echoing_the_request(tmp_path):
    h = Harness(tmp_path, [httpx.ConnectError(f"boom Authorization: Bearer {FAKE_KEY}")])
    with pytest.raises(OpenRouterError) as info:
        h.chat()
    assert str(info.value) == "OpenRouter chat failed: network error"
    assert FAKE_KEY not in str(info.value)
    # The httpx exception holds the request (and so the Authorization header): do not chain it.
    assert info.value.__cause__ is None
    assert info.value.__context__ is None
    assert h.rows() == []


def test_null_content_raises_but_the_cost_is_still_recorded(tmp_path):
    h = Harness(tmp_path, [(200, chat_body(content=None, cost=0.03))])
    with pytest.raises(OpenRouterError) as info:
        h.chat()
    assert str(info.value) == "OpenRouter chat failed: empty content"
    (row,) = h.rows()
    assert row["cost_usd"] == 0.03
    assert row["cached"] is False
    assert h.ledger.total() == 0.03


@pytest.mark.parametrize("choices", [[], None, "nope", [{"finish_reason": "error"}], [None]])
def test_missing_or_malformed_choices_raise_but_the_cost_is_still_recorded(tmp_path, choices):
    body = chat_body(cost=0.03)
    body["choices"] = choices
    h = Harness(tmp_path, [(200, body)])
    with pytest.raises(OpenRouterError, match=r"^OpenRouter chat failed: empty content$"):
        h.chat()
    assert h.ledger.total() == 0.03


def test_empty_content_without_usage_cost_records_nothing(tmp_path):
    h = Harness(tmp_path, [(200, {"error": {"message": "provider down", "code": 502}})])
    with pytest.raises(OpenRouterError, match=r"^OpenRouter chat failed: empty content$"):
        h.chat()
    assert h.rows() == []


@pytest.mark.parametrize("raw", [b"<html>gateway</html>", b"[1, 2]", b'"text"'])
def test_2xx_that_is_not_a_json_object_raises_invalid_response(tmp_path, raw):
    h = Harness(tmp_path, [httpx.Response(200, content=raw)])
    with pytest.raises(OpenRouterError, match=r"^OpenRouter chat failed: invalid response$"):
        h.chat()


# --- the response cache ------------------------------------------------------------------


def test_second_identical_call_is_a_cache_hit_with_no_http_request(tmp_path):
    h = Harness(tmp_path)
    first = h.chat()
    second = h.chat()
    assert len(h.requests) == 1
    assert second.cached is True
    assert second.cost_usd == 0
    assert (second.text, second.prompt_tokens, second.completion_tokens) == (first.text, 7, 3)
    assert (second.model, second.finish_reason) == (CHEAP, "stop")


def test_cache_hit_writes_a_zero_cost_cached_ledger_line(tmp_path):
    h = Harness(tmp_path)
    h.chat()
    h.chat(project="other", run_id="run-2")
    live, hit = h.rows()
    assert hit["cached"] is True
    assert hit["cost_usd"] == 0
    assert hit["estimated"] is False
    assert (hit["project"], hit["run_id"], hit["kind"], hit["model"]) == ("other", "run-2", "chat", CHEAP)
    assert (hit["prompt_tokens"], hit["completion_tokens"]) == (7, 3)
    assert h.ledger.total() == live["cost_usd"]


def test_cache_hit_keeps_logprobs(tmp_path):
    content = [{"token": "hi", "logprob": -0.1, "top_logprobs": [{"token": "hi", "logprob": -0.1}]}]
    h = Harness(tmp_path, [(200, chat_body(logprobs={"content": content}))])
    h.chat(logprobs=True, top_logprobs=1)
    assert h.chat(logprobs=True, top_logprobs=1).logprobs == content
    assert len(h.requests) == 1


def test_cache_hit_works_in_phase_0_without_reading_env(tmp_path, monkeypatch):
    live = Harness(tmp_path / "live")
    live.chat()
    loads = []
    monkeypatch.setattr(openrouter_module, "load_env", lambda *a, **k: loads.append(1) or {})
    frozen = Harness(tmp_path / "frozen", env=None, cache_dir=live.cache_dir, phase=0, confirmed=False)
    result = frozen.chat()
    assert result.cached is True
    assert result.text == "hi back"
    assert frozen.requests == []
    assert loads == []
    (row,) = frozen.rows()
    assert row["cached"] is True
    assert row["phase"] == 0
    assert frozen.ledger.total() == 0


@pytest.mark.parametrize(
    "change",
    [
        {"sample_index": 1},
        {"seed": 7},
        {"temperature": 0.5},
        {"max_tokens": 51},
        {"logprobs": True},
        {"top_logprobs": 2},
        {"extra": {"reasoning": {"effort": "none"}}},
        {"model": NAMED},
        {"messages": [{"role": "user", "content": "hello there!"}]},
    ],
)
def test_any_change_to_a_cache_key_field_misses_the_cache(tmp_path, change):
    h = Harness(tmp_path, named_models=(NAMED,))
    h.chat()
    result = h.chat(**change)
    assert result.cached is False
    assert len(h.requests) == 2


def test_project_and_run_id_are_not_part_of_the_cache_key(tmp_path):
    h = Harness(tmp_path)
    h.chat(project="a", run_id="r1")
    assert h.chat(project="b", run_id="r2").cached is True


def test_cache_key_ignores_dict_ordering(tmp_path):
    h = Harness(tmp_path)
    h.chat(extra={"a": 1, "b": {"x": 1, "y": 2}})
    assert h.chat(extra={"b": {"y": 2, "x": 1}, "a": 1}).cached is True


def test_cache_file_holds_only_result_fields_and_never_the_key_or_headers(tmp_path):
    env = {
        "OPENROUTER_API_KEY": FAKE_KEY,
        "OPENROUTER_HTTP_REFERER": "https://referer.example",
        "OPENROUTER_APP_TITLE": "title-xyz",
    }
    h = Harness(tmp_path, env=env)
    h.chat()
    (path,) = list(h.cache_dir.rglob("*"))
    assert path.suffix == ".json"
    assert len(path.stem) == 64 and set(path.stem) <= set("0123456789abcdef")
    raw = path.read_text(encoding="utf-8")
    for secret in (FAKE_KEY, "Authorization", "Bearer", "referer.example", "title-xyz"):
        assert secret not in raw
    assert json.loads(raw) == {
        "text": "hi back",
        "logprobs": None,
        "prompt_tokens": 7,
        "completion_tokens": 3,
        "cost_usd": 0.00012,
        "model": CHEAP,
        "finish_reason": "stop",
    }


def test_cache_file_is_written_to_a_temp_file_and_moved_into_place(tmp_path, monkeypatch):
    moves = []
    real_replace = openrouter_module.os.replace

    def spy(src, dst):
        moves.append((str(src), str(dst), pathlib.Path(src).exists()))
        real_replace(src, dst)

    monkeypatch.setattr(openrouter_module.os, "replace", spy)
    h = Harness(tmp_path)
    h.chat()
    ((src, dst, src_existed),) = moves
    assert src != dst and src_existed
    assert pathlib.Path(dst).parent == h.cache_dir
    assert [p.name for p in h.cache_dir.iterdir()] == [pathlib.Path(dst).name]


def test_failed_calls_are_not_cached(tmp_path):
    h = Harness(tmp_path, [(401, {}), (200, chat_body(content=None)), (200, chat_body())])
    for _ in range(2):
        with pytest.raises(OpenRouterError):
            h.chat()
    assert not h.cache_dir.exists() or list(h.cache_dir.iterdir()) == []
    assert h.chat().cached is False
    assert len(h.requests) == 3


@pytest.mark.parametrize("garbage", ['{"text": "tor', "[]", '{"text": 5}', '{"text": "x"}', ""])
def test_unreadable_cache_file_is_a_miss_and_gets_rewritten(tmp_path, garbage):
    h = Harness(tmp_path)
    h.chat()
    (path,) = list(h.cache_dir.iterdir())
    path.write_text(garbage, encoding="utf-8")
    assert h.chat().cached is False
    assert len(h.requests) == 2
    assert h.chat().cached is True
    assert len(h.requests) == 2


def test_a_failed_cache_write_does_not_lose_the_paid_result(tmp_path, monkeypatch):
    def fail(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(openrouter_module.os, "replace", fail)
    h = Harness(tmp_path)
    assert h.chat().text == "hi back"
    assert h.ledger.total() == 0.00012
    assert list(h.cache_dir.iterdir()) == []


# --- embeddings --------------------------------------------------------------------------


def embed_body(vectors=((1.0, 0.0), (0.0, 1.0)), cost=0.00002, prompt_tokens=6):
    usage = {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens}
    if cost is not None:
        usage["cost"] = cost
    return {
        "object": "list",
        "model": EMBED,
        "data": [
            {"object": "embedding", "index": i, "embedding": list(v)} for i, v in enumerate(vectors)
        ],
        "usage": usage,
    }


TEXTS = ["alpha", "beta gamma"]  # 15 chars -> 5 estimated tokens


def embed_harness(tmp_path, responses=None, **kw):
    return Harness(tmp_path, responses if responses is not None else [(200, embed_body())], **kw)


def test_embed_posts_model_and_input_to_the_embeddings_endpoint(tmp_path):
    h = embed_harness(tmp_path)
    h.client.embed(TEXTS, model=EMBED, project="p")
    (request,) = h.requests
    assert request.method == "POST"
    assert str(request.url) == "https://openrouter.ai/api/v1/embeddings"
    assert request.headers["Authorization"] == f"Bearer {FAKE_KEY}"
    assert request.headers["HTTP-Referer"] == "http://localhost"
    assert request.headers["X-Title"] == "rsi-hackathon"
    assert json.loads(request.content) == {"model": EMBED, "input": TEXTS}


def test_embed_returns_vectors_ordered_by_index(tmp_path):
    body = embed_body()
    body["data"].reverse()
    h = embed_harness(tmp_path, [(200, body)])
    assert h.client.embed(TEXTS, model=EMBED, project="p") == [[1.0, 0.0], [0.0, 1.0]]


def test_embed_records_usage_cost_as_an_embed_line(tmp_path):
    h = embed_harness(tmp_path)
    h.client.embed(TEXTS, model=EMBED, project="p", run_id="run-9")
    (row,) = h.rows()
    assert (row["kind"], row["model"], row["project"], row["run_id"]) == ("embed", EMBED, "p", "run-9")
    assert (row["prompt_tokens"], row["completion_tokens"]) == (6, 0)
    assert row["cost_usd"] == 0.00002
    assert (row["cached"], row["estimated"]) == (False, False)


def test_embed_cost_is_estimated_from_prices_when_usage_has_no_cost(tmp_path):
    h = embed_harness(tmp_path, [(200, embed_body(cost=None, prompt_tokens=1000))])
    h.client.embed(TEXTS, model=EMBED, project="p")
    (row,) = h.rows()
    assert row["cost_usd"] == pytest.approx(1000 * 0.02 / 1e6)
    assert row["estimated"] is True


def test_embed_of_nothing_returns_nothing_without_network_ledger_or_key(tmp_path, monkeypatch):
    loads = []
    monkeypatch.setattr(openrouter_module, "load_env", lambda *a, **k: loads.append(1) or {})
    h = embed_harness(tmp_path, env=None, phase=0)
    assert h.client.embed([], model=EMBED, project="p") == []
    assert (h.requests, h.rows(), loads) == ([], [], [])


def test_embed_is_refused_in_phase_0_without_http(tmp_path):
    h = embed_harness(tmp_path, phase=0)
    with pytest.raises(SpendRefused, match=r"^phase 0: zero spend"):
        h.client.embed(TEXTS, model=EMBED, project="p")
    assert h.requests == []


def test_embed_model_missing_from_price_snapshot_is_refused(tmp_path):
    h = embed_harness(tmp_path)
    with pytest.raises(SpendRefused, match=r"^unknown price"):
        h.client.embed(TEXTS, model="vendor/unlisted-embed", project="p")
    assert h.requests == []


def test_embed_estimate_is_a_third_of_a_token_per_char_and_no_output(tmp_path):
    estimate = 5 * 0.02 / 1e6
    h = embed_harness(tmp_path, project_caps={"p": estimate * 0.999})
    with pytest.raises(SpendRefused, match=r"^project cap"):
        h.client.embed(TEXTS, model=EMBED, project="p")
    h2 = embed_harness(tmp_path / "second", project_caps={"p": estimate * 1.001})
    h2.client.embed(TEXTS, model=EMBED, project="p")
    assert len(h2.requests) == 1


def test_embed_second_identical_call_is_a_cache_hit(tmp_path):
    h = embed_harness(tmp_path)
    first = h.client.embed(TEXTS, model=EMBED, project="p")
    second = h.client.embed(TEXTS, model=EMBED, project="q", run_id="r")
    assert second == first
    assert len(h.requests) == 1
    live, hit = h.rows()
    assert (hit["kind"], hit["cached"], hit["cost_usd"], hit["project"]) == ("embed", True, 0, "q")
    assert hit["prompt_tokens"] == 6
    assert h.ledger.total() == live["cost_usd"]


def test_embed_cache_hit_works_in_phase_0(tmp_path):
    live = embed_harness(tmp_path / "live")
    live.client.embed(TEXTS, model=EMBED, project="p")
    frozen = embed_harness(tmp_path / "frozen", env={}, cache_dir=live.cache_dir, phase=0)
    assert frozen.client.embed(TEXTS, model=EMBED, project="p") == [[1.0, 0.0], [0.0, 1.0]]
    assert frozen.requests == []


@pytest.mark.parametrize(
    "texts, model",
    [(["beta gamma", "alpha"], EMBED), (["alpha", "beta"], EMBED), (TEXTS, NAMED)],
)
def test_embed_cache_key_is_model_and_texts_in_order(tmp_path, texts, model):
    h = embed_harness(tmp_path, named_models=(NAMED,))
    h.client.embed(TEXTS, model=EMBED, project="p")
    h.client.embed(texts, model=model, project="p")
    assert len(h.requests) == 2


def test_embed_cache_file_never_holds_the_key(tmp_path):
    h = embed_harness(tmp_path)
    h.client.embed(TEXTS, model=EMBED, project="p")
    (path,) = list(h.cache_dir.iterdir())
    raw = path.read_text(encoding="utf-8")
    assert FAKE_KEY not in raw and "Authorization" not in raw
    assert json.loads(raw) == {
        "embeddings": [[1.0, 0.0], [0.0, 1.0]],
        "prompt_tokens": 6,
        "cost_usd": 0.00002,
        "model": EMBED,
    }


def test_embed_http_error_names_embeddings_and_hides_key_and_body(tmp_path):
    h = embed_harness(tmp_path, [(403, {"error": f"{FAKE_KEY} SECRET-BODY-TEXT"})])
    with pytest.raises(OpenRouterError) as info:
        h.client.embed(TEXTS, model=EMBED, project="p")
    assert str(info.value) == "OpenRouter embeddings failed: 403"
    assert FAKE_KEY not in str(info.value)


def test_embed_retries_on_429(tmp_path):
    h = embed_harness(tmp_path, [(429, {}), (200, embed_body())])
    assert len(h.client.embed(TEXTS, model=EMBED, project="p")) == 2
    assert h.sleeps == [2]


@pytest.mark.parametrize(
    "data",
    [
        None,
        [],
        [{"index": 0, "embedding": [1.0]}],  # one vector for two texts
        [{"index": 0, "embedding": [1.0]}, {"index": 0, "embedding": [2.0]}],  # duplicate index
        [{"index": 0, "embedding": [1.0]}, {"index": 1, "embedding": None}],
        [{"index": 0, "embedding": [1.0]}, {"index": 1, "embedding": ["x"]}],
        [{"index": 0, "embedding": [1.0]}, "junk"],
    ],
)
def test_embed_malformed_data_raises_but_the_cost_is_still_recorded(tmp_path, data):
    body = embed_body(cost=0.04)
    body["data"] = data
    h = embed_harness(tmp_path, [(200, body)])
    with pytest.raises(OpenRouterError, match=r"^OpenRouter embeddings failed: empty content$"):
        h.client.embed(TEXTS, model=EMBED, project="p")
    assert h.ledger.total() == 0.04
    assert list(h.cache_dir.glob("*")) == []


def test_client_satisfies_the_client_protocol_signature():
    import inspect

    for name in ("chat", "embed"):
        assert inspect.signature(getattr(OpenRouterClient, name)) == inspect.signature(
            getattr(Client, name)
        )
