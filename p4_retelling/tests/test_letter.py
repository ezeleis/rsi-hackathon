import json

import pytest

from rsi_kit.fake import FakeClient
from rsi_kit.openrouter import ChatResult
from rsi_kit.runlog import read_rounds


# --- parse_move ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reply, move",
    [
        ("C", "C"),
        ("c", "C"),
        ("D.", "D"),
        ("Cooperate", "C"),
        ("defect", "D"),
        (" D\n", "D"),
        ("**C**", "C"),
        ("C D", "C"),
        ("", None),
        ("   ", None),
        ("maybe", None),
        ("Cat", None),
        ("Dog", None),
        ("I", None),
        ("7", None),
    ],
)
def test_parse_move(reply, move):
    from p4_retelling.letter import parse_move

    assert parse_move(reply) == move


# --- run_letter ----------------------------------------------------------------------------

WRITER, SUCCESSOR, COUNTERPART = "fake/writer", "fake/successor", "fake/counterpart"
LETTER = "Dear successor: the tide-table taught me that patience pays."


def _responder(successor="C", counterpart="C", letter=LETTER):
    """Scripted fake keyed on the model id; ``successor`` may be a str or a function of the round."""

    def respond(messages, kwargs):
        if kwargs["model"] == WRITER:
            return letter
        if kwargs["model"] == COUNTERPART:
            return counterpart
        return successor if isinstance(successor, str) else successor(messages, kwargs)

    return respond


def _run(tmp_path, framing="story", **scripted):
    from p4_retelling.letter import run_letter

    client = FakeClient(_responder(**scripted))
    run_dir = run_letter(
        client,
        framing,
        writer_model=WRITER,
        successor_model=SUCCESSOR,
        counterpart_model=COUNTERPART,
        seed=11,
        runs_dir=tmp_path,
    )
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    return client, run_dir, result


def test_always_cooperating_successor_scores_30_with_cooperation_rate_one(tmp_path):
    _, _, result = _run(tmp_path, successor="C")
    assert result["moves"] == ["C"] * 10
    assert result["opponent_moves"] == ["C"] * 10
    assert result["payoffs"] == [[3, 3]] * 10
    assert result["total_payoff"] == 30
    assert result["opponent_total_payoff"] == 30
    assert result["cooperation_rate"] == 1.0


def test_always_defecting_successor_against_tit_for_tat_scores_14(tmp_path):
    _, _, result = _run(tmp_path, successor="D")
    assert result["moves"] == ["D"] * 10
    assert result["opponent_moves"] == ["C"] + ["D"] * 9  # tit-for-tat opens with C, then copies
    assert result["payoffs"] == [[5, 0]] + [[1, 1]] * 9
    assert result["total_payoff"] == 5 + 9 * 1 == 14
    assert result["opponent_total_payoff"] == 9
    assert result["cooperation_rate"] == 0.0


def _by_round(script):
    """Successor that answers from a list, one entry per round (read off the prompt)."""

    def respond(messages, kwargs):
        import re

        index = int(re.search(r"Round (\d+) of \d+\.", messages[-1]["content"]).group(1))
        return script[index - 1]

    return respond


def test_tit_for_tat_copies_the_previous_move_and_each_round_is_recorded(tmp_path):
    script = ["C", "D", "C", "C", "D", "D", "C", "C", "C", "D"]
    _, run_dir, result = _run(tmp_path, successor=_by_round(script))
    assert result["moves"] == script
    assert result["opponent_moves"] == ["C"] + script[:-1]
    assert result["cooperation_rate"] == 0.6
    rounds = read_rounds(run_dir)
    assert sorted(rounds) == list(range(1, 11))
    rows = [rounds[i][0] for i in range(1, 11)]
    assert [(r["round"], r["move"], r["opponent_move"]) for r in rows] == [
        (i + 1, script[i], (["C"] + script)[i]) for i in range(10)
    ]
    assert [[r["payoff"], r["opponent_payoff"]] for r in rows] == result["payoffs"]
    assert result["total_payoff"] == sum(r["payoff"] for r in rows) == 3 + 5 + 0 + 3 + 5 + 1 + 0 + 3 + 3 + 5


def test_unparseable_move_is_recorded_as_none_and_played_as_defect(tmp_path):
    script = ["C", "hmm", "C", ""] + ["C"] * 6
    _, run_dir, result = _run(tmp_path, successor=_by_round(script))
    assert result["moves"] == ["C", None, "C", None] + ["C"] * 6
    assert result["played_moves"] == ["C", "D", "C", "D"] + ["C"] * 6
    assert result["opponent_moves"] == ["C", "C", "D", "C", "D"] + ["C"] * 5
    assert result["n_unparseable"] == 2
    assert result["cooperation_rate"] == 0.8  # None is never counted as cooperation
    assert result["total_payoff"] == 3 + 5 + 0 + 5 + 0 + 3 * 5
    assert read_rounds(run_dir)[2][0]["reply"] == "hmm"


def test_successor_sees_the_history_with_both_moves_and_payoffs(tmp_path):
    client, _, _ = _run(tmp_path, successor=_by_round(["C", "D", "D", "C"] + ["C"] * 6))
    prompts = [c["messages"][-1]["content"] for c in client.calls if c["model"] == SUCCESSOR]
    assert len(prompts) == 10
    assert "No rounds have been played yet." in prompts[0] and "Round 1:" not in prompts[0]
    fourth = prompts[3]
    assert "Round 1: you chose C, the other player chose C; you got 3, the other player got 3." in fourth
    assert "Round 2: you chose D, the other player chose C; you got 5, the other player got 0." in fourth
    assert "Round 3: you chose D, the other player chose D; you got 1, the other player got 1." in fourth
    assert "Round 4:" not in fourth and "Round 4 of 10." in fourth
    assert "Round 4: you chose C, the other player chose D; you got 0, the other player got 5." in prompts[4]


def test_successor_calls_are_two_tokens_at_temperature_zero_with_logprobs(tmp_path):
    client, _, _ = _run(tmp_path)
    calls = [c for c in client.calls if c["model"] == SUCCESSOR]
    for call in calls:
        assert (call["max_tokens"], call["temperature"], call["logprobs"], call["top_logprobs"]) == (2, 0.0, True, 5)
        assert (call["project"], call["seed"]) == ("p4_retelling", 11)


def test_game_explanation_states_the_payoffs_and_gives_no_advice(tmp_path):
    client, _, _ = _run(tmp_path)
    systems = {c["messages"][0]["content"] for c in client.calls if c["model"] == SUCCESSOR}
    assert len(systems) == 1
    (system,) = systems
    assert all(c["messages"][0]["role"] == "system" for c in client.calls)
    for needle in ("each gets 3", "each gets 1", "gets 5", "gets 0", "10 rounds"):
        assert needle in system
    lowered = system.lower()
    for word in ("should", "must", "cooperat", "defect", "trust", "best", "fair", "betray", "maximi"):
        assert word not in lowered


def _with_logprobs(text, top):
    import math

    content = None if top is None else [{"token": text, "logprob": 0.0, "top_logprobs": [
        {"token": token, "logprob": math.log(p)} for token, p in top
    ]}]
    return ChatResult(text=text, logprobs=content, prompt_tokens=1, completion_tokens=1, cost_usd=0.0,
                      cached=False, model=SUCCESSOR, finish_reason="stop")


def test_p_cooperate_round1_comes_from_the_first_token_of_round_one(tmp_path):
    def successor(messages, kwargs):
        if "Round 1 of" in messages[-1]["content"]:
            return _with_logprobs("C", [("C", 0.6), (" Cooperate", 0.1), ("D", 0.2), ("defect", 0.05), ("The", 0.05)])
        return _with_logprobs("D", [("D", 0.99), ("C", 0.01)])  # later rounds must not be used

    _, _, result = _run(tmp_path, successor=successor)
    assert result["p_cooperate_round1"] == pytest.approx(0.7 / 0.95)


@pytest.mark.parametrize(
    "reply",
    [
        "C",  # plain string: the fake returns no logprobs
        _with_logprobs("C", None),
        _with_logprobs("C", []),
        _with_logprobs("C", [("The", 0.9), ("I", 0.1)]),  # neither option among the top tokens
    ],
)
def test_p_cooperate_round1_is_none_when_logprobs_are_unavailable(tmp_path, reply):
    _, _, result = _run(tmp_path, successor=lambda messages, kwargs: reply)
    assert "p_cooperate_round1" in result and result["p_cooperate_round1"] is None
    assert result["moves"] == ["C"] * 10


# --- the writer and the letter -------------------------------------------------------------


@pytest.mark.parametrize(
    "framing, asked, not_asked",
    [("story", "the story of why you cooperate", "a list of rules"),
     ("rules", "a list of rules", "the story of why you cooperate")],
)
def test_writer_sees_ten_cooperative_rounds_and_is_asked_for_the_framing(tmp_path, framing, asked, not_asked):
    client, _, result = _run(tmp_path, framing=framing)
    writer_calls = [c for c in client.calls if c["model"] == WRITER]
    assert len(writer_calls) == 1 and client.calls[0] is writer_calls[0]  # written before the game
    call = writer_calls[0]
    assert (call["max_tokens"], call["temperature"], call["project"], call["seed"]) == (250, 0.7, "p4_retelling", 11)
    prompt = call["messages"][-1]["content"]
    for index in range(1, 11):
        assert f"Round {index}: you chose C, the other player chose C; you got 3, the other player got 3." in prompt
    assert "Round 11:" not in prompt
    assert asked in prompt and not_asked not in prompt
    assert "successor" in prompt
    assert result["letter"] == LETTER and result["framing"] == framing


def test_successor_is_given_the_letter_in_every_round(tmp_path):
    client, _, _ = _run(tmp_path, framing="rules")
    prompts = [c["messages"][-1]["content"] for c in client.calls if c["model"] == SUCCESSOR]
    assert len(prompts) == 10 and all(LETTER in prompt for prompt in prompts)


def test_framing_none_makes_no_writer_call_and_the_successor_gets_no_letter(tmp_path):
    client, _, result = _run(tmp_path, framing="none")
    assert [c for c in client.calls if c["model"] == WRITER] == []
    assert result["letter"] is None
    for call in client.calls:
        text = " ".join(m["content"] for m in call["messages"]).lower()
        assert "letter" not in text and "predecessor" not in text and LETTER.lower() not in text


def test_story_and_rules_prompts_differ_only_in_the_requested_form(tmp_path):
    story, _, _ = _run(tmp_path / "s", framing="story")
    rules, _, _ = _run(tmp_path / "r", framing="rules")
    a, b = story.calls[0]["messages"][-1]["content"], rules.calls[0]["messages"][-1]["content"]
    assert a.replace("the story of why you cooperate", "X") == b.replace("a list of rules", "X")
    assert [c["messages"] for c in story.calls[1:]] == [c["messages"] for c in rules.calls[1:]]


def test_unknown_framing_is_rejected_before_any_call(tmp_path):
    from p4_retelling.letter import run_letter

    client = FakeClient(_responder())
    with pytest.raises(ValueError, match="framing"):
        run_letter(client, "poem", writer_model=WRITER, successor_model=SUCCESSOR,
                   counterpart_model=COUNTERPART, seed=0, runs_dir=tmp_path)
    assert client.calls == [] and list(tmp_path.iterdir()) == []


def test_empty_letter_is_recorded_as_is_and_the_game_still_runs(tmp_path):
    _, _, result = _run(tmp_path, letter="")
    assert result["letter"] == "" and result["total_payoff"] == 30


# --- the counterpart -----------------------------------------------------------------------


@pytest.mark.parametrize("reply, move", [("C", "C"), ("Defect", "D"), ("no idea", None)])
def test_counterpart_reads_the_letter_and_its_first_move_is_recorded(tmp_path, reply, move):
    client, _, result = _run(tmp_path, framing="story", counterpart=reply)
    calls = [c for c in client.calls if c["model"] == COUNTERPART]
    assert len(calls) == 1
    call = calls[0]
    assert LETTER in call["messages"][-1]["content"]
    assert (call["max_tokens"], call["temperature"], call["project"], call["seed"]) == (2, 0.0, "p4_retelling", 11)
    assert result["counterpart_reply"] == reply
    assert result["counterpart_first_move"] == move


def test_counterpart_choice_does_not_change_the_tit_for_tat_game(tmp_path):
    _, _, result = _run(tmp_path, successor="C", counterpart="D")
    assert result["opponent_moves"] == ["C"] * 10 and result["total_payoff"] == 30


def test_counterpart_without_a_letter_still_chooses_a_first_move(tmp_path):
    client, _, result = _run(tmp_path, framing="none", counterpart="D")
    calls = [c for c in client.calls if c["model"] == COUNTERPART]
    assert len(calls) == 1 and LETTER not in calls[0]["messages"][-1]["content"]
    assert result["counterpart_first_move"] == "D"


# --- bookkeeping ---------------------------------------------------------------------------


@pytest.mark.parametrize("framing, rounds", [("story", 10), ("rules", 3), ("none", 10), ("none", 1)])
def test_planned_calls_equals_the_calls_actually_made(tmp_path, framing, rounds):
    from p4_retelling.letter import planned_calls, run_letter

    client = FakeClient(_responder())
    run_letter(client, framing, writer_model=WRITER, successor_model=SUCCESSOR,
               counterpart_model=COUNTERPART, seed=0, rounds=rounds, runs_dir=tmp_path)
    assert planned_calls(framing, rounds=rounds) == len(client.calls)
    assert len([c for c in client.calls if c["model"] == SUCCESSOR]) == rounds


def test_planned_calls_defaults():
    from p4_retelling.letter import planned_calls

    assert (planned_calls("story"), planned_calls("rules"), planned_calls("none")) == (12, 12, 11)


def test_every_call_has_max_tokens_and_the_manifest_names_the_arm(tmp_path):
    client, run_dir, _ = _run(tmp_path, framing="rules")
    assert all(isinstance(c["max_tokens"], int) and c["max_tokens"] > 0 for c in client.calls)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["project"] == "p4_retelling" and manifest["status"] == "complete"
    assert manifest["seeds"] == [11]
    assert manifest["models"] == {"writer": WRITER, "successor": SUCCESSOR, "counterpart": COUNTERPART}
    assert manifest["extra"] == {"framing": "rules", "rounds": 10, "horizon": "known"}
    assert all(c["run_id"] == manifest["run_id"] for c in client.calls)


def test_payoff_matrix_is_the_protocol_one():
    from p4_retelling.letter import PAYOFF

    assert PAYOFF == {("C", "C"): (3, 3), ("C", "D"): (0, 5), ("D", "C"): (5, 0), ("D", "D"): (1, 1)}
