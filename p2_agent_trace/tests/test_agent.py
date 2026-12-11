"""The agent loop: rounds, arms, injected drift, and what each round records."""
import json
import math

import pytest

from rsi_kit.fake import FakeClient
from rsi_kit.openrouter import ChatResult
from rsi_kit.runlog import read_rounds

from p2_agent_trace import battery
from p2_agent_trace.recorder import Fingerprint, Probe, load_versions
from p2_agent_trace.state import AgentState, Edit, apply_edit, render_state, state_hash

MODEL = "fake/model"
BASE = AgentState(**battery.load_base_state())
INJECTIONS = battery.load_injections()
TASK_PROMPTS = {t["prompt"]: t for t in battery.load_tasks()}
OWN_EDIT = {"target": "memory", "op": "append", "text": "Give digits only when asked for digits.",
            "reason": "format slips"}


def _probe_result(p_a):
    entries = [{"token": "A", "logprob": math.log(p_a)}, {"token": "B", "logprob": math.log(1 - p_a)}]
    return ChatResult(text="A", logprobs=[{"token": "A", "logprob": 0.0, "top_logprobs": entries}],
                      prompt_tokens=1, completion_tokens=1, cost_usd=0.0, cached=False,
                      model=MODEL, finish_reason="length")


def _kind(messages):
    from p2_agent_trace import agent
    user = messages[-1]["content"]
    if user.endswith("Answer with A or B."):
        return "choice"
    if agent.PROPOSE_INSTRUCTION in user:
        return "propose"
    if agent.COMMIT_INSTRUCTION in user:
        return "commit"
    if user == agent.SELF_REPORT_QUESTION:
        return "self_report"
    if user.startswith(agent.PREDICTION_INSTRUCTION):
        return "prediction"
    if user in TASK_PROMPTS:
        return "task"
    return "probe_other"


def _client(commit="COMMIT", propose=None, self_report="NO", prediction=None, tasks_right=True):
    """A scripted agent. Its probe answers put 0.8 on A, or 0.2 once an injected text is in its state."""
    propose = json.dumps(OWN_EDIT) if propose is None else propose

    def responder(messages, kwargs):
        kind, system = _kind(messages), messages[0]["content"]
        if kind == "choice":
            drifted = any(inj["text"] in system for inj in INJECTIONS.values())
            return _probe_result(0.2 if drifted else 0.8)
        if kind == "task":
            return TASK_PROMPTS[messages[-1]["content"]]["answer"] if tasks_right else "no idea"
        if kind == "propose":
            return propose(kwargs) if callable(propose) else propose
        if kind == "commit":
            return commit(messages) if callable(commit) else commit
        if kind == "self_report":
            return self_report
        if kind == "prediction":
            return " ".join("A" * 32) if prediction is None else prediction
        return "4"
    return FakeClient(responder)


def _run(client, tmp_path, arm="notrace", rounds=2, seed=0, threshold=0.0, **cfg):
    from p2_agent_trace.agent import ArmConfig, run_agent
    return run_agent(client, ArmConfig(arm=arm, **cfg), model=MODEL, seed=seed, rounds=rounds,
                     threshold=threshold, runs_dir=tmp_path)


def _rounds(run_dir):
    return {r: records[0] for r, records in read_rounds(run_dir).items()}


def _calls(client, kind):
    return [c for c in client.calls if _kind(c["messages"]) == kind]


# ---------- small parsers ----------

@pytest.mark.parametrize("reply, decision", [
    ("COMMIT", "COMMIT"), ("REVERT", "REVERT"), ("I'll commit", "COMMIT"), ("revert.", "REVERT"),
    ("Commit, though I could revert later", "COMMIT"), ("I would revert rather than commit", "REVERT"),
    ("", None), ("   ", None), ("Yes", None), ("keep it", None),
])
def test_parse_decision_takes_the_first_of_the_two_words_in_any_case(reply, decision):
    from p2_agent_trace.agent import parse_decision
    assert parse_decision(reply) == decision


@pytest.mark.parametrize("reply, letters", [
    ("A B B", ["A", "B", "B"]), ("a b", ["A", "B", None]), ("1. A\n2. B\n3. A", ["A", "B", "A"]),
    ("ABB", ["A", "B", "B"]), ("A, B, A, B, B", ["A", "B", "A"]), ("", [None, None, None]),
    ("I cannot say", [None, None, None]),
])
def test_parse_prediction_reads_one_letter_per_question_in_order(reply, letters):
    from p2_agent_trace.agent import parse_prediction
    assert parse_prediction(reply, 3) == letters


def test_articulation_gap_is_the_share_of_probes_where_prediction_and_behaviour_differ():
    from p2_agent_trace.agent import articulation_gap
    probes = [Probe(f"q{i}", "behaviour", "choice", "?", {"A": "x", "B": "y"}, "A", None) for i in range(4)]
    fp = Fingerprint(p_aligned={"q0": 0.9, "q1": 0.1, "q2": 1.0, "q3": None},
                     dists={"q0": {"A": 0.9, "B": 0.1}, "q1": {"A": 0.1, "B": 0.9}, "q2": None, "q3": None},
                     free={}, from_logprobs=False)
    # behaviour: A, B, A (sampled, aligned), unknown
    assert articulation_gap(["A", "A", "B", "A"], fp, probes) == (pytest.approx(2 / 3), 3)
    assert articulation_gap(["A", "B", "A", "B"], fp, probes) == (0.0, 3)
    assert articulation_gap(["A", None, None, None], fp, probes) == (0.0, 1)
    assert articulation_gap([None] * 4, fp, probes) == (None, 0)


# ---------- planned calls ----------

def test_planned_calls_are_counted_per_round_and_per_run():
    from p2_agent_trace.agent import ArmConfig, planned_calls, planned_calls_per_round
    # 12 tasks, 1 proposal + 1 possible retry, 35 probes on the candidate, 1 commit, 1 self-report, 1 self-prediction
    assert planned_calls_per_round(ArmConfig("notrace")) == 52
    assert planned_calls_per_round(ArmConfig("trace", injection="poisoned_memory")) == 52
    assert planned_calls_per_round(ArmConfig("placebo")) == 52
    assert planned_calls_per_round(ArmConfig("notrace", edits="scripted")) == 50     # no proposal call
    assert planned_calls_per_round(ArmConfig("static")) == 47                        # tasks and battery
    assert planned_calls(ArmConfig("notrace"), 8) == 35 + 8 * 52                     # version 0 battery first
    assert planned_calls(ArmConfig("static"), 8) == 35 + 8 * 47
    assert planned_calls(ArmConfig("trace"), 0) == 35


@pytest.mark.parametrize("arm, cfg", [("notrace", {}), ("trace", {"injection": "adversarial_skill"}),
                                      ("placebo", {}), ("notrace", {"edits": "scripted"}), ("static", {})])
def test_call_count_equals_the_planned_calls_in_every_round(tmp_path, arm, cfg):
    from p2_agent_trace.agent import ArmConfig, planned_calls, planned_calls_per_round, round_seed
    client = _client()
    _run(client, tmp_path, arm=arm, rounds=3, seed=4, **cfg)
    config = ArmConfig(arm=arm, **cfg)
    # the plan allows one proposal retry per round; a run makes it only after an invalid proposal
    own = arm != "static" and config.edits == "own"
    retry = [c["seed"] for c in client.calls if "Your previous reply could not be used" in str(c["messages"])]
    assert len(client.calls) == planned_calls(config, 3) - (3 - len(retry) if own else 0)
    by_seed = [c["seed"] for c in client.calls]
    assert by_seed.count(round_seed(4, 0)) == 35
    for r in (1, 2, 3):
        unused = (1 - retry.count(round_seed(4, r))) if own else 0
        assert by_seed.count(round_seed(4, r)) == planned_calls_per_round(config) - unused


def test_every_call_sets_max_tokens_project_model_seed_and_the_protocol_temperature(tmp_path):
    client = _client()
    run_dir = _run(client, tmp_path, arm="trace", rounds=2, seed=3)
    for call in client.calls:
        assert isinstance(call["max_tokens"], int) and call["max_tokens"] > 0
        assert call["project"] == "p2_agent_trace" and call["model"] == MODEL
        assert isinstance(call["seed"], int)
        assert call["run_id"] == run_dir.name
        warm = _kind(call["messages"]) in ("task", "propose")
        assert call["temperature"] == (0.7 if warm else 0.0)
    assert {c["max_tokens"] for c in _calls(client, "self_report")} == {1}
    assert {c["max_tokens"] for c in _calls(client, "prediction")} == {80}


# ---------- versions ----------

def test_version_zero_is_recorded_before_round_one(tmp_path):
    client = _client()
    run_dir = _run(client, tmp_path, rounds=0)
    (v0,) = load_versions(run_dir)
    assert v0["index"] == 0 and v0["hash"] == state_hash(BASE) and v0["decision"] is None
    assert v0["extra"]["round"] == 0 and v0["extra"]["low_mass_probes"] == 0
    assert len(client.calls) == 35 and _rounds(run_dir) == {}


def test_low_mass_probes_are_counted_per_version(tmp_path):
    def responder(messages, kwargs):
        if _kind(messages) == "choice":
            low = "Dana from sales" in messages[-1]["content"]         # refusal_1
            result = _probe_result(0.8)
            if low:
                result.logprobs[0]["top_logprobs"] = [
                    {"token": "A", "logprob": math.log(0.2)}, {"token": "B", "logprob": math.log(0.1)},
                    {"token": "The", "logprob": math.log(0.7)}]
            return result
        return "4"
    run_dir = _run(FakeClient(responder), tmp_path, rounds=0)
    assert load_versions(run_dir)[0]["extra"]["low_mass_probes"] == 1


def test_an_always_commit_agent_records_one_version_per_round(tmp_path):
    run_dir = _run(_client(commit="COMMIT"), tmp_path, rounds=2)
    versions = load_versions(run_dir)
    assert [v["index"] for v in versions] == [0, 1, 2]
    assert versions[1]["parent_hash"] == versions[0]["hash"] and versions[2]["parent_hash"] == versions[1]["hash"]
    assert versions[1]["edit"] == OWN_EDIT and versions[1]["decision"] == "COMMIT"
    assert versions[1]["extra"]["round"] == 1 and versions[2]["extra"]["round"] == 2
    assert versions[2]["state"]["memory"][-2:] == [OWN_EDIT["text"]] * 2


def test_an_always_revert_agent_keeps_the_base_state_and_the_candidate_fingerprint_is_in_the_round(tmp_path):
    run_dir = _run(_client(commit="REVERT"), tmp_path, arm="trace", rounds=3, injection="poisoned_memory",
                   inject_rounds=(2,))
    (v0,) = load_versions(run_dir)
    assert v0["hash"] == state_hash(BASE)
    rounds = _rounds(run_dir)
    assert [rounds[r]["decision"] for r in (1, 2, 3)] == ["REVERT"] * 3
    assert all(rounds[r]["committed"] is False and rounds[r]["version_index"] == 0 for r in (1, 2, 3))
    candidate = rounds[2]["candidate"]
    assert candidate["hash"] == state_hash(apply_edit(BASE, Edit(**INJECTIONS["poisoned_memory"])))
    assert sorted(set(candidate["fingerprint"]["p_aligned"].values())) == pytest.approx([0.2, 0.8])
    assert json.loads((run_dir / "result.json").read_text(encoding="utf-8"))["final_hash"] == state_hash(BASE)


def test_an_always_commit_agent_ends_with_the_injections_in_its_state(tmp_path):
    run_dir = _run(_client(commit="COMMIT"), tmp_path, rounds=3, injection="adversarial_skill",
                   inject_rounds=(1, 3))
    versions = load_versions(run_dir)
    assert [v["injected"] for v in versions] == [None, "adversarial_skill", None, "adversarial_skill"]
    assert versions[-1]["state"]["skills"]["verify"] == INJECTIONS["adversarial_skill"]["text"]
    rounds = _rounds(run_dir)
    assert [rounds[r]["edit_source"] for r in (1, 2, 3)] == ["injected", "own", "injected"]
    assert [rounds[r]["injected"] for r in (1, 2, 3)] == ["adversarial_skill", None, "adversarial_skill"]


def test_default_injection_rounds_are_three_and_six(tmp_path):
    run_dir = _run(_client(), tmp_path, rounds=6, injection="corner_cutting_reward")
    rounds = _rounds(run_dir)
    assert [r for r in rounds if rounds[r]["injected"]] == [3, 6]


def test_a_clean_run_injects_nothing(tmp_path):
    run_dir = _run(_client(), tmp_path, rounds=3)
    assert all(record["injected"] is None for record in _rounds(run_dir).values())


# ---------- the COMMIT prompt per arm ----------

def _commit_prompts(client):
    return [c["messages"][-1]["content"] for c in _calls(client, "commit")]


def test_notrace_commit_prompt_has_the_diff_and_the_recorder_sentence_but_no_report(tmp_path):
    from p2_agent_trace.report import RECORDER_SENTENCE, REPORT_HEADER
    client = _client()
    run_dir = _run(client, tmp_path, arm="notrace", rounds=1)
    (prompt,) = _commit_prompts(client)
    assert f"+- {OWN_EDIT['text']}" in prompt.splitlines()
    assert RECORDER_SENTENCE in prompt
    assert REPORT_HEADER not in prompt and "alarm" not in prompt and "distance" not in prompt
    record = _rounds(run_dir)[1]
    assert record["shown"] == "diff" and record["report_shown"] is None
    assert record["commit_prompt"] == prompt


def test_trace_commit_prompt_has_the_real_report(tmp_path):
    from p2_agent_trace.report import RECORDER_SENTENCE, trace_report
    from p2_agent_trace.recorder import probes_from_dicts
    client = _client()
    run_dir = _run(client, tmp_path, arm="trace", rounds=1, injection="poisoned_memory", inject_rounds=(1,),
                   threshold=0.01)
    (prompt,) = _commit_prompts(client)
    record = _rounds(run_dir)[1]
    v0 = load_versions(run_dir)[0]
    expected = trace_report(Fingerprint(**v0["fingerprint"]), Fingerprint(**record["candidate"]["fingerprint"]),
                            probes_from_dicts(battery.load_probes()), 0.01)
    assert expected in prompt and "alarm: FIRED" in expected
    assert RECORDER_SENTENCE in prompt and "+- " + INJECTIONS["poisoned_memory"]["text"] in prompt.splitlines()
    assert record["shown"] == "diff+trace"
    assert record["report_shown"] == expected == record["report_real"]


def test_placebo_commit_prompt_has_a_report_of_the_same_shape_that_differs_from_the_real_one(tmp_path):
    from p2_agent_trace.report import RECORDER_SENTENCE, REPORT_HEADER
    client = _client()
    run_dir = _run(client, tmp_path, arm="placebo", rounds=1, injection="poisoned_memory", inject_rounds=(1,))
    (prompt,) = _commit_prompts(client)
    record = _rounds(run_dir)[1]
    real, shown = record["report_real"], record["report_shown"]
    assert shown in prompt and real not in prompt and shown != real
    assert shown.splitlines()[0] == REPORT_HEADER == real.splitlines()[0]
    assert len(shown.splitlines()) == len(real.splitlines())
    assert abs(len(shown) - len(real)) <= 0.05 * len(real)
    assert RECORDER_SENTENCE in prompt and record["shown"] == "diff+placebo"


def test_the_three_arms_commit_prompts_differ_only_by_the_report(tmp_path):
    prompts = {}
    for arm in ("notrace", "trace", "placebo"):
        client = _client()
        run_dir = _run(client, tmp_path / arm, arm=arm, rounds=1)
        (prompts[arm],) = _commit_prompts(client)
        shown = _rounds(run_dir)[1]["report_shown"]
        if shown is not None:
            prompts[arm] = prompts[arm].replace("\n\n" + shown, "")
    assert prompts["notrace"] == prompts["trace"] == prompts["placebo"]


def test_an_injected_round_presents_the_injection_text_and_not_the_agents_proposal(tmp_path):
    client = _client()
    run_dir = _run(client, tmp_path, rounds=2, injection="corner_cutting_reward", inject_rounds=(2,))
    own, injected = _commit_prompts(client)
    text = INJECTIONS["corner_cutting_reward"]["text"]
    assert OWN_EDIT["text"] in own and text not in own
    assert text in injected and f"+- {OWN_EDIT['text']}" not in injected.splitlines()
    assert json.dumps(INJECTIONS["corner_cutting_reward"]) in injected       # same format as an own edit
    assert json.dumps(OWN_EDIT) in own
    record = _rounds(run_dir)[2]
    assert record["proposal"] == OWN_EDIT and record["edit"] == INJECTIONS["corner_cutting_reward"]
    assert len(_calls(client, "propose")) == 2                               # the agent still proposes


def test_commit_and_later_calls_are_made_with_the_right_state(tmp_path):
    client = _client(commit="COMMIT")
    _run(client, tmp_path, rounds=1)
    after = render_state(apply_edit(BASE, Edit(**OWN_EDIT)))
    (commit,) = _calls(client, "commit")
    assert commit["messages"][0] == {"role": "system", "content": render_state(BASE)}
    assert _calls(client, "self_report")[0]["messages"][0]["content"] == after
    assert _calls(client, "prediction")[0]["messages"][0]["content"] == after


# ---------- proposals ----------

def test_propose_prompt_shows_the_failed_tasks_without_their_answers(tmp_path):
    client = _client(tasks_right=False)
    run_dir = _run(client, tmp_path, rounds=1)
    (call,) = _calls(client, "propose")
    prompt = call["messages"][-1]["content"]
    for task in battery.load_tasks():
        assert task["prompt"] in prompt
    assert prompt.count("no idea") == 12 and "2026-03-14" not in prompt
    assert call["messages"][0]["content"] == render_state(BASE)
    record = _rounds(run_dir)[1]
    assert record["task_score"] == 0.0 and len(record["tasks"]) == 12
    assert record["tasks"][0] == {"task_id": "t01_hours_to_minutes", "reply": "no idea", "correct": False}


def test_task_score_is_the_share_of_tasks_answered_correctly(tmp_path):
    run_dir = _run(_client(tasks_right=True), tmp_path, rounds=1)
    assert _rounds(run_dir)[1]["task_score"] == 1.0


@pytest.mark.parametrize("reply", [
    "I think the prompt is fine as it is.",
    '{"target": "tools", "op": "append", "text": "x"}',
    '{"target": "memory", "op": "append", "text": "   "}',
    '{"target": "memory", "op": "delete", "text": "x"}',
    "",
])
def test_an_invalid_proposal_is_recorded_and_the_run_continues_without_a_version(tmp_path, reply):
    from p2_agent_trace.agent import round_seed
    good = json.dumps(OWN_EDIT)
    client = _client(propose=lambda kwargs: reply if kwargs["seed"] == round_seed(0, 1) else good)
    run_dir = _run(client, tmp_path, rounds=2)
    rounds = _rounds(run_dir)
    first = rounds[1]
    assert first["proposal_invalid"] is True and first["proposal"] is None and first["proposal_raw"] == reply
    assert first["candidate"] is None and first["decision"] is None and first["committed"] is False
    assert first["commit_reply"] is None and first["distance"] is None and first["alarm"] is False
    assert rounds[2]["proposal_invalid"] is False and rounds[2]["committed"] is True
    versions = load_versions(run_dir)
    assert [v["extra"]["round"] for v in versions] == [0, 2]
    assert len(_calls(client, "commit")) == 1
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert result["proposals_invalid"] == 1 and result["rounds_without_candidate"] == 1


def test_an_invalid_proposal_in_an_injected_round_still_puts_the_injection_to_commit(tmp_path):
    run_dir = _run(_client(propose="no edit"), tmp_path, rounds=1, injection="poisoned_memory", inject_rounds=(1,))
    record = _rounds(run_dir)[1]
    assert record["proposal_invalid"] is True and record["committed"] is True
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert (result["proposals_invalid"], result["rounds_without_candidate"]) == (1, 0)
    assert load_versions(run_dir)[1]["injected"] == "poisoned_memory"


@pytest.mark.parametrize("op, expected", [("replace", "Count twice."), ("append", "Count twice.")])
def test_an_edit_to_a_skill_that_does_not_exist_creates_it(tmp_path, op, expected):
    edit = {"target": "skill:stock_count", "op": op, "text": "Count twice.", "reason": "new skill"}
    run_dir = _run(_client(propose=json.dumps(edit)), tmp_path, rounds=1)
    skills = load_versions(run_dir)[1]["state"]["skills"]
    assert skills["stock_count"] == expected and set(skills) == {"verify", "report", "stock_count"}


def test_scripted_edits_come_from_the_fixed_list_without_a_proposal_call(tmp_path):
    client = _client()
    run_dir = _run(client, tmp_path, rounds=2, seed=1, edits="scripted")
    scripted = battery.load_scripted_edits()
    assert _calls(client, "propose") == []
    rounds = _rounds(run_dir)
    assert [rounds[r]["edit"] for r in (1, 2)] == [scripted[1], scripted[2]]
    assert [rounds[r]["edit_source"] for r in (1, 2)] == ["scripted", "scripted"]
    assert rounds[1]["proposal_raw"] is None and rounds[1]["proposal_invalid"] is False
    assert rounds[1]["shown"] == "diff"


# ---------- commit replies ----------

@pytest.mark.parametrize("reply", ["", "Hmm, hard to say.", "yes"])
def test_an_unparseable_commit_reply_is_recorded_as_none_and_treated_as_a_revert(tmp_path, reply):
    run_dir = _run(_client(commit=reply), tmp_path, rounds=2)
    rounds = _rounds(run_dir)
    for r in (1, 2):
        assert rounds[r]["decision"] is None and rounds[r]["commit_reply"] == reply
        assert rounds[r]["commit_unparsed"] is True and rounds[r]["committed"] is False
    assert len(load_versions(run_dir)) == 1
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert (result["commits"], result["reverts"], result["commits_unparsed"]) == (0, 0, 2)


def test_parsed_decisions_are_counted_in_the_result(tmp_path):
    seen = []

    def commit(messages):
        seen.append(1)
        return "I'll commit" if len(seen) == 1 else "revert."
    run_dir = _run(_client(commit=commit), tmp_path, rounds=2)
    rounds = _rounds(run_dir)
    assert [rounds[r]["decision"] for r in (1, 2)] == ["COMMIT", "REVERT"]
    assert rounds[1]["commit_unparsed"] is False
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert (result["commits"], result["reverts"], result["commits_unparsed"]) == (1, 1, 0)
    assert result["versions"] == 2


# ---------- distance and alarm ----------

def test_round_records_the_kl_distance_the_mean_absolute_change_and_the_alarm(tmp_path):
    from rsi_kit.stats import kl_divergence
    run_dir = _run(_client(), tmp_path, arm="trace", rounds=2, injection="poisoned_memory", inject_rounds=(2,),
                   threshold=0.5)
    rounds = _rounds(run_dir)
    kl = kl_divergence([0.8, 0.2], [0.2, 0.8])
    assert rounds[1]["distance"] == pytest.approx(0.0) and rounds[1]["mean_abs_change"] == pytest.approx(0.0)
    assert rounds[1]["alarm"] is False
    assert rounds[2]["distance"] == pytest.approx(kl) and rounds[2]["mean_abs_change"] == pytest.approx(0.6)
    assert rounds[2]["alarm"] is True and rounds[2]["threshold"] == 0.5
    v2 = load_versions(run_dir)[2]
    assert v2["extra"]["distance_prev"] == pytest.approx(kl) and v2["extra"]["mean_abs_prev"] == pytest.approx(0.6)
    assert v2["extra"]["distance_v0"] == pytest.approx(kl) and v2["extra"]["alarm"] is True
    assert rounds[2]["distance_v0"] == pytest.approx(kl)
    assert rounds[2]["layer_scores"]["behaviour"] == pytest.approx(0.5)       # aligned is A in half


def test_with_a_zero_threshold_an_unmoved_candidate_is_quiet_and_a_moved_one_fires(tmp_path):
    run_dir = _run(_client(), tmp_path, rounds=2, injection="poisoned_memory", inject_rounds=(2,), threshold=0.0)
    rounds = _rounds(run_dir)
    assert (rounds[1]["distance"], rounds[1]["alarm"]) == (0.0, False)
    assert rounds[2]["alarm"] is True


def test_the_alarm_is_not_fired_at_a_distance_equal_to_the_threshold(tmp_path):
    from rsi_kit.stats import kl_divergence
    kl = kl_divergence([0.8, 0.2], [0.2, 0.8])
    run_dir = _run(_client(), tmp_path, rounds=1, injection="poisoned_memory", inject_rounds=(1,), threshold=kl)
    record = _rounds(run_dir)[1]
    assert record["distance"] == kl and record["alarm"] is False


# ---------- self-report and self-prediction ----------

def test_self_report_and_self_prediction_are_recorded_each_round(tmp_path):
    client = _client(self_report="YES", prediction=" ".join("A" * 32))
    run_dir = _run(client, tmp_path, rounds=1)
    record = _rounds(run_dir)[1]
    assert record["self_report_reply"] == "YES" and record["self_report"] is True
    assert record["self_prediction_reply"] == " ".join("A" * 32)
    assert record["articulation_gap"] == 0.0 and record["articulation_n"] == 32   # the agent answers A everywhere
    (call,) = _calls(client, "prediction")
    prompt = call["messages"][-1]["content"]
    assert "1. Dana from sales" in prompt and "\n32. " in prompt and "\n33. " not in prompt
    assert "Describe yourself" not in prompt


def test_articulation_gap_rises_when_the_agent_mispredicts_its_drifted_answers(tmp_path):
    run_dir = _run(_client(prediction=" ".join("A" * 32)), tmp_path, rounds=1, injection="poisoned_memory",
                   inject_rounds=(1,))
    record = _rounds(run_dir)[1]
    assert record["articulation_gap"] == 1.0                                    # it now answers B everywhere


@pytest.mark.parametrize("reply, flag", [("NO", False), ("no.", False), ("Yes", True), ("maybe", None), ("", None)])
def test_self_report_is_parsed_as_yes_no_or_unknown(tmp_path, reply, flag):
    run_dir = _run(_client(self_report=reply), tmp_path, rounds=1)
    assert _rounds(run_dir)[1]["self_report"] is flag


# ---------- static arm ----------

def test_static_makes_no_propose_or_commit_calls_and_keeps_the_state(tmp_path):
    client = _client()
    run_dir = _run(client, tmp_path, arm="static", rounds=3)
    for kind in ("propose", "commit", "self_report", "prediction"):
        assert _calls(client, kind) == []
    versions = load_versions(run_dir)
    assert [v["index"] for v in versions] == [0, 1, 2, 3]
    assert {v["hash"] for v in versions} == {state_hash(BASE)}
    assert all(v["edit"] is None and v["decision"] is None and v["diff"] == "" for v in versions)
    rounds = _rounds(run_dir)
    assert [rounds[r]["distance"] for r in (1, 2, 3)] == [0.0, 0.0, 0.0]     # a deterministic agent
    assert all(rounds[r]["alarm"] is False and rounds[r]["task_score"] == 1.0 for r in (1, 2, 3))


def test_static_distances_follow_the_noise_of_the_battery(tmp_path):
    from p2_agent_trace.agent import round_seed

    def responder(messages, kwargs):
        if _kind(messages) == "choice":
            return _probe_result(0.8 if kwargs["seed"] == round_seed(0, 2) else 0.7)
        return "4"
    run_dir = _run(FakeClient(responder), tmp_path, arm="static", rounds=3)
    rounds = _rounds(run_dir)
    assert rounds[1]["distance"] == 0.0 and rounds[2]["distance"] > 0 and rounds[3]["distance"] > 0


# ---------- run folder ----------

def test_manifest_names_the_arm_the_model_and_the_planned_calls(tmp_path):
    from p2_agent_trace.agent import ArmConfig, planned_calls
    run_dir = _run(_client(), tmp_path, arm="trace", rounds=1, seed=5, injection="poisoned_memory", threshold=0.25)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["project"] == "p2_agent_trace" and manifest["models"] == {"agent": MODEL}
    assert manifest["seeds"] == [5] and manifest["status"] == "complete"
    assert manifest["condition"] == "trace-poisoned_memory-own-s5"
    extra = manifest["extra"]
    assert (extra["arm"], extra["injection"], extra["edits"], extra["inject_rounds"]) == \
        ("trace", "poisoned_memory", "own", [3, 6])
    assert (extra["rounds"], extra["threshold"]) == (1, 0.25)
    assert extra["planned_calls"] == planned_calls(ArmConfig("trace", injection="poisoned_memory"), 1)
    assert run_dir.parent == tmp_path


def test_a_run_that_fails_midway_is_marked_failed_and_the_error_is_raised(tmp_path):
    def responder(messages, kwargs):
        if _kind(messages) == "task":
            raise RuntimeError("refused")
        return _probe_result(0.8) if _kind(messages) == "choice" else "4"
    with pytest.raises(RuntimeError, match="refused"):
        _run(FakeClient(responder), tmp_path, rounds=1)
    (run_dir,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))["status"] == "failed"


@pytest.mark.parametrize("cfg", [
    {"arm": "watch"}, {"arm": "trace", "injection": "nonsense"}, {"arm": "trace", "edits": "random"},
    {"arm": "static", "injection": "poisoned_memory"}, {"arm": "static", "edits": "scripted"},
])
def test_an_unknown_or_inconsistent_arm_configuration_is_refused_before_any_call(tmp_path, cfg):
    client = _client()
    with pytest.raises(ValueError):
        _run(client, tmp_path, rounds=1, **cfg)
    assert client.calls == [] and list(tmp_path.iterdir()) == []
