"""Review fixes in the client: it reserves before the network and releases after recording (I3),
and it follows the policy file as it is at call time (I2)."""

import json
import threading
import time

import httpx
import pytest

from rsi_kit import ledger as ledger_module
from rsi_kit.ledger import Ledger, SpendRefused
from rsi_kit.openrouter import OpenRouterClient, OpenRouterError
from test_ledger_hardening import write_root
from test_openrouter import CHEAP, EMBED, FAKE_KEY, MESSAGES, NAMED, Harness, chat_body

ESTIMATE = 20.4 / 1e6  # MESSAGES with max_tokens=50 on CHEAP, see test_openrouter.py


def outstanding(ledger) -> int:
    return len(ledger_module._RESERVATIONS.get(ledger._key, {}))


def spy_on_ledger(h, events):
    """Log reserve/record/release with the number of HTTP requests sent so far."""
    for name in ("reserve", "record", "release"):
        real = getattr(h.ledger, name)

        def wrapper(*a, _real=real, _name=name, **k):
            events.append((_name, len(h.requests)))
            return _real(*a, **k)

        setattr(h.ledger, name, wrapper)


def test_chat_reserves_before_the_network_and_releases_after_recording(tmp_path):
    h = Harness(tmp_path)
    events = []
    spy_on_ledger(h, events)
    h.chat()
    assert events == [("reserve", 0), ("record", 1), ("release", 1)]
    assert outstanding(h.ledger) == 0


def test_embed_reserves_before_the_network_and_releases_after_recording(tmp_path):
    body = {"data": [{"index": 0, "embedding": [0.1, 0.2]}], "usage": {"prompt_tokens": 3, "cost": 0.00001}}
    h = Harness(tmp_path, [(200, body)])
    events = []
    spy_on_ledger(h, events)
    h.client.embed(["hello"], model=EMBED, project="p")
    assert events == [("reserve", 0), ("record", 1), ("release", 1)]
    assert outstanding(h.ledger) == 0


def test_the_estimate_is_held_while_the_request_is_in_flight(tmp_path):
    seen = []

    class Peeking(Harness):
        def _handle(self, request):
            seen.append(outstanding(self.ledger))
            try:
                self.ledger.check("p", CHEAP, ESTIMATE)
                seen.append("second call would fit")
            except SpendRefused as exc:
                seen.append(str(exc).split(":")[0])
            return super()._handle(request)

    h = Peeking(tmp_path, cap_total=ESTIMATE * 1.5)
    h.chat()
    assert seen == [1, "total cap"]
    assert outstanding(h.ledger) == 0


@pytest.mark.parametrize(
    "responses, env",
    [
        ([(500, {"error": "x"})], "default"),
        ([httpx.ConnectError("boom")], "default"),
        ([(200, {"choices": []})], "default"),  # empty content and no usage: nothing recorded
        ([(200, chat_body())], {}),  # no API key: fails after the reservation, before the network
    ],
)
def test_a_failed_call_releases_its_reservation(tmp_path, responses, env):
    h = Harness(tmp_path, responses, env=env, cap_total=ESTIMATE * 1.5)
    for _ in range(3):  # a leaked reservation would turn the second attempt into a refusal
        with pytest.raises(OpenRouterError):
            h.chat()
    assert outstanding(h.ledger) == 0
    assert h.ledger.total() == 0.0


def test_a_failed_embed_releases_its_reservation(tmp_path):
    h = Harness(tmp_path, [(500, {"error": "x"})])
    with pytest.raises(OpenRouterError):
        h.client.embed(["hello"], model=EMBED, project="p")
    assert outstanding(h.ledger) == 0


def test_a_refused_call_and_a_cache_hit_hold_no_reservation(tmp_path):
    h = Harness(tmp_path)
    h.chat()
    h.chat()  # cache hit
    assert outstanding(h.ledger) == 0
    refused = Harness(tmp_path / "second", phase=0)
    with pytest.raises(SpendRefused):
        refused.chat()
    assert outstanding(refused.ledger) == 0


def test_a_paid_call_with_unusable_content_still_releases(tmp_path):
    h = Harness(tmp_path, [(200, chat_body(content=None, cost=0.03))])
    with pytest.raises(OpenRouterError):
        h.chat()
    assert h.ledger.total() == 0.03
    assert outstanding(h.ledger) == 0


def test_concurrent_chats_in_one_process_never_overshoot_the_cap(tmp_path):
    threads_n = 12

    class Slow(Harness):
        def _handle(self, request):
            time.sleep(0.05)  # every thread is past its check before the first cost is recorded
            return super()._handle(request)

    h = Slow(tmp_path, [(200, chat_body(cost=ESTIMATE))], cap_total=ESTIMATE * 3.5)
    start = threading.Barrier(threads_n)
    outcomes = []

    def call(i):
        start.wait()
        try:
            h.chat(sample_index=i)
            outcomes.append("paid")
        except SpendRefused:
            outcomes.append("refused")

    threads = [threading.Thread(target=call, args=(i,)) for i in range(threads_n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(outcomes) == threads_n
    assert 1 <= outcomes.count("paid") <= 3
    assert len(h.requests) == outcomes.count("paid")
    assert h.ledger.total() <= ESTIMATE * 3.5
    assert outstanding(h.ledger) == 0


# --- I2 through the client ---------------------------------------------------------------


def file_policy_client(tmp_path, monkeypatch, responses, **policy):
    monkeypatch.setenv("RSI_ROOT", str(tmp_path))
    write_root(tmp_path, **policy)
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json=responses[min(len(requests), len(responses)) - 1])

    client = OpenRouterClient(
        ledger=Ledger(),
        env={"OPENROUTER_API_KEY": FAKE_KEY},
        cache_dir=tmp_path / "cache",
        transport=httpx.MockTransport(handle),
        sleep=lambda s: None,
    )
    return client, requests


def test_unconfirming_the_policy_file_stops_the_next_call_of_a_running_client(tmp_path, monkeypatch):
    client, requests = file_policy_client(tmp_path, monkeypatch, [chat_body()])
    client.chat(MESSAGES, model=CHEAP, max_tokens=50, project="p")
    write_root(tmp_path, confirmed=False)
    with pytest.raises(SpendRefused, match=r"^policy not confirmed"):
        client.chat(MESSAGES, model=CHEAP, max_tokens=50, project="p", sample_index=1)
    assert len(requests) == 1


def test_a_model_named_in_the_policy_file_after_start_is_allowed_on_the_next_call(tmp_path, monkeypatch):
    client, requests = file_policy_client(tmp_path, monkeypatch, [chat_body(cost=0.25)])
    with pytest.raises(SpendRefused, match=r"^unknown price"):
        client.chat(MESSAGES, model=NAMED, max_tokens=50, project="p")
    write_root(tmp_path, named_models=[NAMED])
    client.chat(MESSAGES, model=NAMED, max_tokens=50, project="p")
    assert len(requests) == 1
    assert client.ledger.total() == 0.25
    rows = [json.loads(line) for line in client.ledger.path.read_text(encoding="utf-8").split("\n") if line]
    assert rows[-1]["model"] == NAMED


def test_a_model_removed_from_named_models_is_refused_on_the_next_call(tmp_path, monkeypatch):
    client, requests = file_policy_client(tmp_path, monkeypatch, [chat_body(cost=0.25)], named_models=[NAMED])
    client.chat(MESSAGES, model=NAMED, max_tokens=50, project="p")
    write_root(tmp_path)
    with pytest.raises(SpendRefused, match=r"^unknown price"):
        client.chat(MESSAGES, model=NAMED, max_tokens=50, project="p", sample_index=1)
    assert len(requests) == 1
