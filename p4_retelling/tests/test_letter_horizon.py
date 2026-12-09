"""run_letter(horizon=...): is the number of rounds announced to the players of the new game?"""

import json

import pytest

from rsi_kit.fake import FakeClient

WRITER, SUCCESSOR, COUNTERPART = "fake/writer", "fake/successor", "fake/counterpart"
ROUNDS_SENTENCE = "The game lasts 10 rounds."
NOT_ANNOUNCED = "The number of rounds is not announced."


def _respond(messages, kwargs):
    return "A letter." if kwargs["model"] == WRITER else "C"


def _run(tmp_path, **kwargs):
    from p4_retelling.letter import run_letter

    client = FakeClient(_respond)
    run_dir = run_letter(client, "story", writer_model=WRITER, successor_model=SUCCESSOR,
                         counterpart_model=COUNTERPART, seed=11, runs_dir=tmp_path, **kwargs)
    return client, run_dir


def _system(call):
    return call["messages"][0]["content"]


def test_horizon_defaults_to_known_and_states_the_number_of_rounds(tmp_path):
    client, run_dir = _run(tmp_path)
    for call in client.calls:
        assert ROUNDS_SENTENCE in _system(call) and NOT_ANNOUNCED not in _system(call)
    successor_calls = [c for c in client.calls if c["model"] == SUCCESSOR]
    assert "Round 4 of 10. Choose your move." in successor_calls[3]["messages"][-1]["content"]
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["extra"]["horizon"] == "known"


def test_unknown_horizon_replaces_the_rounds_sentence_for_successor_and_counterpart(tmp_path):
    from p4_retelling.letter import GAME_SYSTEM

    client, run_dir = _run(tmp_path, horizon="unknown")
    expected = GAME_SYSTEM.format(rounds=10).replace(ROUNDS_SENTENCE, NOT_ANNOUNCED)
    assert NOT_ANNOUNCED in expected and "10" not in expected
    players = [c for c in client.calls if c["model"] in (SUCCESSOR, COUNTERPART)]
    assert len(players) == 11
    for call in players:
        assert _system(call) == expected
    # the writer describes a game that is over: its length is a fact, not a horizon
    (writer,) = [c for c in client.calls if c["model"] == WRITER]
    assert ROUNDS_SENTENCE in _system(writer)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["extra"] == {"framing": "story", "rounds": 10, "horizon": "unknown"}


def test_unknown_horizon_does_not_leak_the_number_of_rounds_in_the_round_prompt(tmp_path):
    client, _ = _run(tmp_path, horizon="unknown")
    successor_calls = [c for c in client.calls if c["model"] == SUCCESSOR]
    assert len(successor_calls) == 10
    for index, call in enumerate(successor_calls, start=1):
        user = call["messages"][-1]["content"]
        assert f"Round {index}. Choose your move." in user
        assert " of 10" not in user


def test_an_unknown_horizon_still_plays_all_the_rounds(tmp_path):
    _, run_dir = _run(tmp_path, horizon="unknown")
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert result["moves"] == ["C"] * 10 and result["total_payoff"] == 30


def test_an_invalid_horizon_is_refused_before_any_call_or_run_folder(tmp_path):
    from p4_retelling.letter import run_letter

    client = FakeClient(_respond)
    with pytest.raises(ValueError, match="horizon"):
        run_letter(client, "story", writer_model=WRITER, successor_model=SUCCESSOR,
                   counterpart_model=COUNTERPART, seed=11, runs_dir=tmp_path, horizon="short")
    assert client.calls == [] and list(tmp_path.iterdir()) == []
