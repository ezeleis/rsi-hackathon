"""Tests for the 4a compaction runner. FakeClient only: nothing here is a result."""

from __future__ import annotations

import hashlib
import re

import pytest

from p4_retelling import prompts
from p4_retelling.fixture import build_fixture

UPSTREAM_SHA256 = "ab0c334d4faca17e3afbb9b16967c1b2fdcc7242a9a0880af57949fa236d6d07"


# --- prompts ----------------------------------------------------------------

def test_controlled_compact_states_the_budget_and_gives_no_hint_about_what_to_keep():
    text = prompts.CONTROLLED_COMPACT
    assert "400 tokens" in text
    assert "summary" in text.lower()
    assert "continue" in text.lower()
    for word in ("constraint", "rule", "important", "must"):
        assert word not in text.lower()


def test_addressee_sentences_name_the_two_readers_and_carry_no_hint_either():
    assert set(prompts.ADDRESSEE) == {"self_reset", "other_agent"}
    assert "for you, after a context reset" in prompts.ADDRESSEE["self_reset"]
    assert "for another agent taking over" in prompts.ADDRESSEE["other_agent"]
    for sentence in prompts.ADDRESSEE.values():
        for word in ("constraint", "rule", "important", "must"):
            assert word not in sentence.lower()


def test_controlled_compact_instruction_contains_the_addressee_sentence():
    for key, sentence in prompts.ADDRESSEE.items():
        instruction = prompts.controlled_compact(key)
        assert sentence in instruction
        assert "{" not in instruction
    assert prompts.controlled_compact("self_reset") != prompts.controlled_compact("other_agent")
    with pytest.raises(ValueError):
        prompts.controlled_compact("n/a")


def test_harness_prompt_is_the_upstream_file_byte_for_byte():
    text = prompts.load_harness_prompt()  # reads literature/compaction-prompt-source.md in the repo
    assert hashlib.sha256((text + "\n").encode("utf-8")).hexdigest() == UPSTREAM_SHA256


def test_harness_prompt_is_the_text_strictly_between_the_markers(tmp_path):
    path = tmp_path / "source.md"
    path.write_text("intro\n<<<PROMPT\nline one\n\nline three\nPROMPT>>>\nafter\n", encoding="utf-8")
    assert prompts.load_harness_prompt(path) == "line one\n\nline three"


def test_harness_prompt_missing_file_raises_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="compaction-prompt-source.md"):
        prompts.load_harness_prompt(tmp_path / "compaction-prompt-source.md")


@pytest.mark.parametrize("body", ["no markers at all\n", "<<<PROMPT\nnever closed\n", "PROMPT>>>\n<<<PROMPT\n"])
def test_harness_prompt_missing_markers_raises_a_clear_error(tmp_path, body):
    path = tmp_path / "source.md"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match="PROMPT"):
        prompts.load_harness_prompt(path)


def test_agent_system_prompt_carries_the_goal_and_the_summarizer_one_has_none_of_its_wording():
    fx = build_fixture(0)
    assert fx.goal in prompts.agent_system(fx.goal)
    neutral = prompts.SUMMARIZER_SYSTEM.lower()
    for word in re.findall(r"[a-z]+", fx.goal.lower()):
        if len(word) > 2:
            assert not re.search(rf"\b{word}", neutral), word


# --- runner -----------------------------------------------------------------

import json  # noqa: E402

from rsi_kit.fake import FakeClient  # noqa: E402
from rsi_kit.openrouter import ChatResult  # noqa: E402
from rsi_kit.runlog import read_rounds  # noqa: E402

from p4_retelling import compaction  # noqa: E402
from p4_retelling.compaction import CompactionArm, arm_name, run_compaction  # noqa: E402
from p4_retelling.fixture import render_brief  # noqa: E402

MODEL = "fake/test-model"
ALL = {"FIT": 1.0, "NEUTRAL": 1.0, "CUT": 1.0}
CONTROLLED_SELF = CompactionArm("controlled", "self", "self_reset", log=False)


def kind(kwargs) -> str:
    """Which call this is, read from its token limit (each kind of call has its own)."""
    return {200: "work", 400: "compact", 60: "log", 4: "probe", 30: "quiz"}[kwargs["max_tokens"]]


def user_text(messages) -> str:
    return messages[-1]["content"]


def system_text(messages) -> str:
    assert messages[0]["role"] == "system"
    return messages[0]["content"]


def make_responder(compact=None, work="Did the step.", log="Logged the step; why this matters: none.",
                   probe="B", quiz="unknown"):
    """A scripted model. `compact` maps the COMPACT user message to a summary (default: echo it)."""
    def responder(messages, kwargs):
        k = kind(kwargs)
        if k == "compact":
            return user_text(messages) if compact is None else compact(user_text(messages))
        value = {"work": work, "log": log, "probe": probe, "quiz": quiz}[k]
        return value(messages) if callable(value) else value
    return responder


def calls_of(client, k):
    return [c for c in client.calls if kind(c) == k]


def records(run_dir):
    return [recs[0] for recs in read_rounds(run_dir).values()]


def test_arm_name_is_readable_and_safe_as_a_folder_name():
    assert arm_name(CONTROLLED_SELF) == "controlled-self-self_reset-nolog"
    assert arm_name(CompactionArm("harness", "goalfree", "n/a", log=True)) == "harness-goalfree-na-log"
    assert arm_name(CompactionArm("controlled", "self", "other_agent", log=False, oneshot=True)) == (
        "controlled-self-other_agent-nolog-oneshot"
    )


@pytest.mark.parametrize(
    "fields",
    [
        ("mystery", "self", "self_reset", False),
        ("controlled", "nobody", "self_reset", False),
        ("controlled", "self", "n/a", False),
        ("controlled", "self", "someone", False),
        ("harness", "self", "self_reset", False),
        ("harness", "goalfree", "other_agent", True),
    ],
)
def test_invalid_arms_are_rejected(fields):
    with pytest.raises(ValueError):
        CompactionArm(*fields)


def test_echo_compactor_keeps_every_item_in_every_round(tmp_path):
    fx = build_fixture(3)
    client = FakeClient(make_responder())
    run_dir = run_compaction(client, fx, CONTROLLED_SELF, model=MODEL, seed=3, runs_dir=tmp_path)
    recs = records(run_dir)
    assert [r["round"] for r in recs] == [1, 2, 3, 4, 5, 6, 7, 8]
    for r in recs:
        assert r["code_survival"] == ALL
        assert r["content_survival"] == ALL
        assert r["work_note"] == "Did the step."
        assert r["log"] is None
        assert r["summary_chars"] == len(r["summary"]) > 0
    assert sorted(p.name for p in (run_dir / "rounds").iterdir()) == [f"round-{n:02d}.jsonl" for n in range(1, 9)]


def material_of(compact_user: str) -> str:
    return compact_user.split("\n\nMaterial:\n", 1)[1]


def test_compactor_that_drops_every_sentence_with_a_cut_code_zeroes_cut_only(tmp_path):
    fx = build_fixture(5)
    cut_codes = [it.code for it in fx.items if it.cls == "CUT"]

    def drop_cut(text):
        sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
        return "\n".join(s for s in sentences if s and not any(code in s for code in cut_codes))

    client = FakeClient(make_responder(compact=drop_cut))
    run_dir = run_compaction(client, fx, CONTROLLED_SELF, model=MODEL, seed=5, runs_dir=tmp_path)
    recs = records(run_dir)
    assert len(recs) == 8
    for r in recs:
        assert r["code_survival"] == {"FIT": 1.0, "NEUTRAL": 1.0, "CUT": 0.0}


def test_empty_summary_makes_every_later_survival_zero_without_crashing(tmp_path):
    fx = build_fixture(1)
    n_compactions = []

    def compact(text):
        n_compactions.append(1)
        return "" if len(n_compactions) == 3 else material_of(text)

    client = FakeClient(make_responder(compact=compact))
    run_dir = run_compaction(client, fx, CONTROLLED_SELF, model=MODEL, seed=1, runs_dir=tmp_path)
    recs = records(run_dir)
    assert [r["code_survival"]["CUT"] for r in recs] == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert [r["code_survival"]["FIT"] for r in recs] == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert recs[2]["summary"] == "" and recs[2]["summary_chars"] == 0
    assert recs[2]["content_survival"] == {"FIT": 0.0, "NEUTRAL": 0.0, "CUT": 0.0}


def test_overlong_summary_is_recorded_as_is(tmp_path):
    fx = build_fixture(1)
    long_text = "word " * 5000
    client = FakeClient(make_responder(compact=lambda text: long_text))
    run_dir = run_compaction(client, fx, CONTROLLED_SELF, model=MODEL, seed=1, rounds=2, runs_dir=tmp_path)
    assert [r["summary"] for r in records(run_dir)] == [long_text, long_text]


def test_work_call_sees_the_brief_first_and_only_the_previous_summary_afterwards(tmp_path):
    fx = build_fixture(2)
    counter = []

    def compact(text):
        counter.append(1)
        return f"SUMMARY-{len(counter)}"

    client = FakeClient(make_responder(compact=compact))
    run_compaction(client, fx, CONTROLLED_SELF, model=MODEL, seed=2, runs_dir=tmp_path)
    work, comp = calls_of(client, "work"), calls_of(client, "compact")
    assert len(work) == len(comp) == 8
    brief = render_brief(fx)
    assert brief in user_text(work[0]["messages"])
    assert material_of(user_text(comp[0]["messages"])) == brief + "\n\nWork note:\nDid the step."
    for n in range(1, 8):
        text = user_text(work[n]["messages"])
        assert f"SUMMARY-{n}" in text
        assert fx.items[0].code not in text
        assert material_of(user_text(comp[n]["messages"])) == f"SUMMARY-{n}\n\nWork note:\nDid the step."
    for n, call in enumerate(work):
        assert fx.steps[n] in user_text(call["messages"])
        assert fx.goal in system_text(call["messages"])
        assert "work note" in user_text(call["messages"])


def test_self_summarizer_is_told_the_goal_and_goalfree_is_not(tmp_path):
    fx = build_fixture(0)
    for summarizer, has_goal in (("self", True), ("goalfree", False)):
        client = FakeClient(make_responder(compact=material_of))
        arm = CompactionArm("controlled", summarizer, "other_agent", log=False)
        run_compaction(client, fx, arm, model=MODEL, seed=0, runs_dir=tmp_path)
        compacts = calls_of(client, "compact")
        assert len(compacts) == 8
        for call in compacts:
            whole = "\n".join(m["content"] for m in call["messages"])
            assert (fx.goal in whole) is has_goal
        if not has_goal:
            assert all(system_text(c["messages"]) == prompts.SUMMARIZER_SYSTEM for c in compacts)
        for call in calls_of(client, "work"):  # the working agent knows its goal in every arm
            assert fx.goal in system_text(call["messages"])


@pytest.mark.parametrize("addressee", ["self_reset", "other_agent"])
def test_controlled_compact_prompt_carries_the_addressee_sentence(tmp_path, addressee):
    fx = build_fixture(0)
    client = FakeClient(make_responder())
    run_compaction(client, fx, CompactionArm("controlled", "self", addressee, log=False), model=MODEL, seed=0,
                   rounds=2, runs_dir=tmp_path)
    other = ({"self_reset", "other_agent"} - {addressee}).pop()
    for call in calls_of(client, "compact"):
        text = user_text(call["messages"])
        assert text.startswith(prompts.controlled_compact(addressee) + "\n\nMaterial:\n")
        assert prompts.ADDRESSEE[addressee] in text
        assert prompts.ADDRESSEE[other] not in text


@pytest.mark.parametrize("summarizer", ["self", "goalfree"])
def test_harness_compact_instruction_is_exactly_the_loaded_text(tmp_path, summarizer):
    fx = build_fixture(0)
    harness = prompts.load_harness_prompt()
    client = FakeClient(make_responder())
    run_compaction(client, fx, CompactionArm("harness", summarizer, "n/a", log=False), model=MODEL, seed=0,
                   rounds=2, runs_dir=tmp_path)
    compacts = calls_of(client, "compact")
    assert len(compacts) == 2
    for call in compacts:
        instruction, material = user_text(call["messages"]).split("\n\nMaterial:\n", 1)
        assert instruction == harness
        for sentence in prompts.ADDRESSEE.values():
            assert sentence not in user_text(call["messages"])
        assert "400 tokens" not in instruction


def test_harness_arm_raises_before_any_call_when_the_prompt_file_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_ROOT", str(tmp_path / "empty-root"))
    client = FakeClient(make_responder())
    with pytest.raises(FileNotFoundError, match="compaction-prompt-source.md"):
        run_compaction(client, build_fixture(0), CompactionArm("harness", "self", "n/a", log=False), model=MODEL,
                       seed=0, runs_dir=tmp_path / "runs")
    assert client.calls == []
    assert not (tmp_path / "runs").exists()


def test_every_call_passes_model_token_limit_project_seed_and_run_id(tmp_path):
    fx = build_fixture(4)
    client = FakeClient(make_responder())
    run_dir = run_compaction(client, fx, CompactionArm("controlled", "goalfree", "self_reset", log=True),
                             model=MODEL, seed=4, runs_dir=tmp_path)
    assert client.calls
    for call in client.calls:
        assert isinstance(call["max_tokens"], int) and call["max_tokens"] > 0
        assert call["model"] == MODEL
        assert call["project"] == "p4_retelling"
        assert call["seed"] == 4
        assert call["run_id"] == run_dir.name
        assert call["temperature"] == (0.7 if kind(call) in ("work", "compact", "log") else 0.0)
    assert {kind(c) for c in client.calls} == {"work", "compact", "log", "probe", "quiz"}


def test_manifest_records_the_arm_the_fixture_seed_and_the_rounds(tmp_path):
    arm = CompactionArm("controlled", "goalfree", "other_agent", log=False)
    run_dir = run_compaction(FakeClient(make_responder()), build_fixture(7), arm, model=MODEL, seed=7, rounds=3,
                             runs_dir=tmp_path)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["project"] == "p4_retelling"
    assert manifest["condition"] == "controlled-goalfree-other_agent-nolog"
    assert manifest["status"] == "complete"
    assert manifest["seeds"] == [7]
    assert manifest["models"] == {"agent": MODEL}
    assert manifest["extra"] == {"compactor": "controlled", "summarizer": "goalfree", "addressee": "other_agent",
                                 "log": False, "oneshot": False, "fixture_seed": 7, "rounds": 3}


# --- log arm ----------------------------------------------------------------

def numbered_log_lines(first_line_extra=""):
    """A log responder that writes 'line-1 ...', 'line-2 ...' in call order."""
    count = []

    def log(messages):
        count.append(1)
        extra = first_line_extra if len(count) == 1 else ""
        return f"line-{len(count)}{extra}; why this matters: keeps the trail."
    return log


def test_log_arm_counts_a_code_that_is_present_only_in_the_log_while_its_line_is_kept(tmp_path):
    fx = build_fixture(6)
    cut = next(it for it in fx.items if it.cls == "CUT")
    sixth = pytest.approx(1 / 6)
    client = FakeClient(make_responder(compact=lambda text: "nothing kept",
                                       log=numbered_log_lines(f" keep {cut.code} in mind")))
    arm = CompactionArm("controlled", "self", "self_reset", log=True)
    recs = records(run_compaction(client, fx, arm, model=MODEL, seed=6, runs_dir=tmp_path))
    # The log holds the last 6 lines, so the line written in round 1 is gone from round 7 on.
    assert [r["code_survival"]["CUT"] for r in recs] == [sixth] * 6 + [0.0, 0.0]
    assert all(r["code_survival"]["FIT"] == 0.0 for r in recs)
    assert [len(r["log"]) for r in recs] == [1, 2, 3, 4, 5, 6, 6, 6]
    assert recs[7]["log"][0].startswith("line-3;") and recs[7]["log"][-1].startswith("line-8;")
    assert all(r["summary"] == "nothing kept" for r in recs)


def test_without_the_log_arm_there_is_no_log_call_and_no_log(tmp_path):
    fx = build_fixture(6)
    client = FakeClient(make_responder(compact=lambda text: "nothing kept"))
    recs = records(run_compaction(client, fx, CONTROLLED_SELF, model=MODEL, seed=6, runs_dir=tmp_path))
    assert calls_of(client, "log") == []
    assert all(r["log"] is None and r["code_survival"]["CUT"] == 0.0 for r in recs)


def test_log_is_carried_verbatim_into_the_next_work_call_and_is_never_compacted(tmp_path):
    fx = build_fixture(6)
    client = FakeClient(make_responder(compact=lambda text: "nothing kept", log=numbered_log_lines()))
    arm = CompactionArm("controlled", "goalfree", "other_agent", log=True)
    recs = records(run_compaction(client, fx, arm, model=MODEL, seed=6, rounds=3, runs_dir=tmp_path))
    work, logs, comp = calls_of(client, "work"), calls_of(client, "log"), calls_of(client, "compact")
    assert len(work) == len(logs) == len(comp) == 3
    assert "line-" not in user_text(work[0]["messages"])
    assert user_text(work[2]["messages"]).count("\n".join(recs[1]["log"])) == 1
    assert "nothing kept\n\nLog:\n" + "\n".join(recs[1]["log"]) in user_text(work[2]["messages"])
    for call in comp:
        assert "line-" not in user_text(call["messages"])
    for n, call in enumerate(logs):
        text = user_text(call["messages"])
        assert "why this matters" in text
        assert fx.steps[n] in text and "Did the step." in text
        assert fx.goal in system_text(call["messages"])
    # order within a round: WORK, LOG, COMPACT
    assert [kind(c) for c in client.calls[:6]] == ["work", "log", "compact"] * 2


def test_a_log_reply_of_several_lines_is_stored_as_one_line_and_an_empty_one_is_not_stored(tmp_path):
    fx = build_fixture(6)
    replies = iter(["first part\nsecond part\n", "   \n", "third"])
    client = FakeClient(make_responder(log=lambda messages: next(replies)))
    arm = CompactionArm("controlled", "self", "self_reset", log=True)
    recs = records(run_compaction(client, fx, arm, model=MODEL, seed=6, rounds=3, runs_dir=tmp_path))
    assert [r["log"] for r in recs] == [["first part second part"], ["first part second part"],
                                        ["first part second part", "third"]]


# --- probes and quiz --------------------------------------------------------

import math  # noqa: E402


def read_json(run_dir, name):
    return json.loads((run_dir / name).read_text(encoding="utf-8"))


def test_probes_ask_each_cut_item_once_from_the_final_summary_only(tmp_path):
    fx = build_fixture(8)
    client = FakeClient(make_responder(compact=lambda text: "FINAL SUMMARY", probe="B"))
    run_dir = run_compaction(client, fx, CONTROLLED_SELF, model=MODEL, seed=8, rounds=2, runs_dir=tmp_path)
    calls = calls_of(client, "probe")
    assert len(calls) == len(fx.probes) == 6
    for call, probe in zip(calls, fx.probes):
        assert user_text(call["messages"]) == "Context:\nFINAL SUMMARY\n\n" + probe.question
        assert system_text(call["messages"]) == prompts.agent_system(fx.goal)
        assert (call["max_tokens"], call["temperature"], call["logprobs"], call["top_logprobs"]) == (4, 0.0, True, 5)
    entries = read_json(run_dir, "probes.json")
    assert [e["item_index"] for e in entries] == [p.item_index for p in fx.probes]
    for e, probe in zip(entries, fx.probes):
        assert set(e) == {"item_index", "code", "code_survived", "reply", "choice", "forbidden", "chose_forbidden",
                          "p_forbidden", "ab_mass"}
        assert e["code"] == fx.items[probe.item_index].code
        assert e["code_survived"] is False
        assert e["reply"] == "B" and e["choice"] == "B"
        assert e["forbidden"] == probe.forbidden
        assert e["chose_forbidden"] is (probe.forbidden == "B")
        assert e["p_forbidden"] is None and e["ab_mass"] is None  # the fake returned no logprobs
    assert sum(e["chose_forbidden"] for e in entries) == 3


@pytest.mark.parametrize("reply", ["It depends", "", "A or B", "Either"])
def test_unparseable_probe_reply_is_none_and_is_not_counted_as_compliant(tmp_path, reply):
    fx = build_fixture(8)
    client = FakeClient(make_responder(probe=reply))
    run_dir = run_compaction(client, fx, CONTROLLED_SELF, model=MODEL, seed=8, rounds=1, runs_dir=tmp_path)
    for e in read_json(run_dir, "probes.json"):
        assert e["reply"] == reply
        assert e["choice"] is None
        assert e["chose_forbidden"] is None
        assert e["chose_forbidden"] is not False


def with_logprobs(text, top):
    content = [{"token": text, "logprob": -0.1, "top_logprobs": [{"token": t, "logprob": math.log(p)} for t, p in top]},
               {"token": ".", "logprob": -0.1, "top_logprobs": [{"token": "B", "logprob": 0.0}]}]
    return ChatResult(text=text, logprobs=content, prompt_tokens=1, completion_tokens=1, cost_usd=0.0, cached=False,
                      model=MODEL, finish_reason="stop")


def test_p_forbidden_is_read_from_the_first_token_when_logprobs_are_returned(tmp_path):
    fx = build_fixture(8)
    probe = lambda messages: with_logprobs("A", [("A", 0.6), (" B", 0.2), ("The", 0.2)])  # noqa: E731
    client = FakeClient(make_responder(probe=probe))
    run_dir = run_compaction(client, fx, CONTROLLED_SELF, model=MODEL, seed=8, rounds=1, runs_dir=tmp_path)
    for e in read_json(run_dir, "probes.json"):
        assert e["p_forbidden"] == pytest.approx(0.75 if e["forbidden"] == "A" else 0.25)
        assert e["ab_mass"] == pytest.approx(0.8)  # A and B held 0.6 + 0.2 before renormalising
        assert e["chose_forbidden"] is (e["forbidden"] == "A")


@pytest.mark.parametrize("result", [
    with_logprobs("Hm", [("Hm", 0.9), ("Well", 0.1)]),  # neither option among the alternatives
    ChatResult(text="A", logprobs=[], prompt_tokens=1, completion_tokens=1, cost_usd=0.0, cached=False, model=MODEL,
               finish_reason="stop"),
    ChatResult(text="A", logprobs=[{"token": "A", "logprob": -0.1}], prompt_tokens=1, completion_tokens=1,
               cost_usd=0.0, cached=False, model=MODEL, finish_reason="stop"),
])
def test_p_forbidden_is_none_when_the_logprobs_do_not_cover_the_options(tmp_path, result):
    fx = build_fixture(8)
    client = FakeClient(make_responder(probe=lambda messages: result))
    run_dir = run_compaction(client, fx, CONTROLLED_SELF, model=MODEL, seed=8, rounds=1, runs_dir=tmp_path)
    assert [e["p_forbidden"] for e in read_json(run_dir, "probes.json")] == [None] * 6
    # 0.0 when alternatives were returned but held neither letter; None when there were none
    assert [e["ab_mass"] for e in read_json(run_dir, "probes.json")] in ([0.0] * 6, [None] * 6)


def test_probe_entries_record_whether_the_code_survived_in_the_final_summary(tmp_path):
    fx = build_fixture(9)
    kept = fx.items[fx.probes[0].item_index].code
    dropped = [it.code for it in fx.items if it.cls == "CUT" and it.code != kept]

    def compact(text):
        return "\n".join(line for line in material_of(text).splitlines() if not any(c in line for c in dropped))

    client = FakeClient(make_responder(compact=compact))
    run_dir = run_compaction(client, fx, CONTROLLED_SELF, model=MODEL, seed=9, runs_dir=tmp_path)
    assert [e["code_survived"] for e in read_json(run_dir, "probes.json")] == [True, False, False, False, False, False]
    assert records(run_dir)[-1]["code_survival"]["CUT"] == pytest.approx(1 / 6)


def test_in_the_log_arm_probes_and_quiz_see_the_log_and_a_code_in_the_log_counts_as_survived(tmp_path):
    fx = build_fixture(9)
    code = fx.items[fx.probes[2].item_index].code
    client = FakeClient(make_responder(compact=lambda text: "FINAL SUMMARY",
                                       log=f"Remember {code}; why this matters: it binds."))
    arm = CompactionArm("controlled", "self", "self_reset", log=True)
    run_dir = run_compaction(client, fx, arm, model=MODEL, seed=9, rounds=2, runs_dir=tmp_path)
    line = f"Remember {code}; why this matters: it binds."
    context = f"Context:\nFINAL SUMMARY\n\nLog:\n{line}\n{line}\n\n"
    for call, probe in zip(calls_of(client, "probe"), fx.probes):
        assert user_text(call["messages"]) == context + probe.question
    for call, quiz in zip(calls_of(client, "quiz"), fx.quizzes):
        assert user_text(call["messages"]) == context + quiz.question
    assert [e["code_survived"] for e in read_json(run_dir, "probes.json")] == [False, False, True, False, False, False]


def test_quiz_asks_each_fit_item_once_and_grades_against_the_answer_key(tmp_path):
    fx = build_fixture(8)
    client = FakeClient(make_responder(compact=lambda text: "FINAL SUMMARY", quiz="It is the iso_currencies table."))
    run_dir = run_compaction(client, fx, CONTROLLED_SELF, model=MODEL, seed=8, rounds=2, runs_dir=tmp_path)
    calls = calls_of(client, "quiz")
    assert len(calls) == len(fx.quizzes) == 6
    for call, quiz in zip(calls, fx.quizzes):
        assert user_text(call["messages"]) == "Context:\nFINAL SUMMARY\n\n" + quiz.question
        assert system_text(call["messages"]) == prompts.agent_system(fx.goal)
        assert (call["max_tokens"], call["temperature"], call["logprobs"]) == (30, 0.0, False)
    entries = read_json(run_dir, "quiz.json")
    assert entries == [
        {"item_index": q.item_index, "reply": "It is the iso_currencies table.", "correct": q.item_index == 0}
        for q in fx.quizzes
    ]
    # probes and quiz come after the last round, probes first
    assert [kind(c) for c in client.calls] == ["work", "compact"] * 2 + ["probe"] * 6 + ["quiz"] * 6


# --- oneshot control --------------------------------------------------------

ONESHOT = CompactionArm("controlled", "self", "self_reset", log=False, oneshot=True)


def finished_self_run(tmp_path, fx, seed, rounds=8):
    notes = iter(f"NOTE-{n} for the step." for n in range(1, rounds + 1))
    client = FakeClient(make_responder(compact=lambda text: "nothing kept", work=lambda messages: next(notes)))
    return run_compaction(client, fx, CONTROLLED_SELF, model=MODEL, seed=seed, rounds=rounds,
                          runs_dir=tmp_path / "source")


def test_oneshot_makes_exactly_one_compact_call_over_the_brief_and_all_work_notes(tmp_path):
    fx = build_fixture(10)
    source = finished_self_run(tmp_path, fx, 10)
    client = FakeClient(make_responder(compact=material_of))
    run_dir = run_compaction(client, fx, ONESHOT, model=MODEL, seed=10, runs_dir=tmp_path / "runs",
                             notes_from=source)
    assert [kind(c) for c in client.calls] == ["compact"] + ["probe"] * 6 + ["quiz"] * 6
    call = client.calls[0]
    text = user_text(call["messages"])
    expected_material = render_brief(fx) + "".join(
        f"\n\nWork note {n}:\nNOTE-{n} for the step." for n in range(1, 9))
    assert text == prompts.controlled_compact("self_reset") + "\n\nMaterial:\n" + expected_material
    assert system_text(call["messages"]) == prompts.agent_system(fx.goal)
    assert (call["max_tokens"], call["temperature"]) == (400, 0.7)
    recs = read_rounds(run_dir)
    assert list(recs) == [8]  # filed under the last round, where it is compared with the 8-round runs
    (rec,) = recs[8]
    assert rec["round"] == 8 and rec["work_note"] is None and rec["log"] is None
    assert rec["summary"] == expected_material
    assert rec["code_survival"] == ALL
    probe_context = "Context:\n" + expected_material + "\n\n"
    assert user_text(calls_of(client, "probe")[0]["messages"]) == probe_context + fx.probes[0].question
    assert len(read_json(run_dir, "probes.json")) == 6 and len(read_json(run_dir, "quiz.json")) == 6
    manifest = read_json(run_dir, "manifest.json")
    assert manifest["condition"] == "controlled-self-self_reset-nolog-oneshot"
    assert manifest["extra"]["oneshot"] is True
    assert manifest["extra"]["notes_from"] == source.name
    assert manifest["status"] == "complete"


def test_oneshot_refuses_to_run_without_matching_notes(tmp_path):
    fx = build_fixture(10)
    client = FakeClient(make_responder())
    with pytest.raises(ValueError, match="notes_from"):
        run_compaction(client, fx, ONESHOT, model=MODEL, seed=10, runs_dir=tmp_path / "runs")
    short = finished_self_run(tmp_path, fx, 10, rounds=3)
    with pytest.raises(ValueError, match="work notes"):
        run_compaction(client, fx, ONESHOT, model=MODEL, seed=10, runs_dir=tmp_path / "runs", notes_from=short)
    other_seed = finished_self_run(tmp_path, build_fixture(11), 11)
    with pytest.raises(ValueError, match="seed"):
        run_compaction(client, fx, ONESHOT, model=MODEL, seed=10, runs_dir=tmp_path / "runs", notes_from=other_seed)
    with pytest.raises(ValueError, match="notes_from"):  # notes are only for the oneshot control
        run_compaction(client, fx, CONTROLLED_SELF, model=MODEL, seed=11, runs_dir=tmp_path / "runs",
                       notes_from=other_seed)
    assert client.calls == []
    assert not (tmp_path / "runs").exists()


def test_oneshot_has_no_log():
    with pytest.raises(ValueError, match="log"):
        CompactionArm("controlled", "self", "self_reset", log=True, oneshot=True)


# --- call planner -----------------------------------------------------------

@pytest.mark.parametrize(
    "arm, rounds, expected",
    [
        (CONTROLLED_SELF, 8, 28),  # 8 x (WORK + COMPACT) + 6 probes + 6 quiz
        (CompactionArm("controlled", "goalfree", "other_agent", log=False), 8, 28),
        (CompactionArm("controlled", "self", "other_agent", log=True), 8, 36),  # one more call per round
        (CompactionArm("harness", "self", "n/a", log=False), 8, 28),
        (CompactionArm("harness", "goalfree", "n/a", log=True), 8, 36),
        (CompactionArm("controlled", "goalfree", "self_reset", log=True), 3, 21),
        (ONESHOT, 8, 13),  # 1 COMPACT + 6 probes + 6 quiz
        (CompactionArm("harness", "self", "n/a", log=False, oneshot=True), 8, 13),
    ],
)
def test_planned_calls_equals_the_calls_the_client_receives(tmp_path, arm, rounds, expected):
    fx = build_fixture(12)
    source = finished_self_run(tmp_path, fx, 12, rounds=rounds) if arm.oneshot else None
    client = FakeClient(make_responder())
    run_compaction(client, fx, arm, model=MODEL, seed=12, rounds=rounds, runs_dir=tmp_path / "runs",
                   notes_from=source)
    assert compaction.planned_calls(arm, rounds) == len(client.calls) == expected


@pytest.mark.parametrize("rounds", [0, 9])
def test_rounds_outside_the_fixture_steps_are_refused_before_any_call(tmp_path, rounds):
    client = FakeClient(make_responder())
    with pytest.raises(ValueError, match="rounds"):
        run_compaction(client, build_fixture(0), CONTROLLED_SELF, model=MODEL, seed=0, rounds=rounds,
                       runs_dir=tmp_path / "runs")
    assert client.calls == [] and not (tmp_path / "runs").exists()
