"""The simulated agent: a stand-in that exercises the pipeline. Never a result."""
import json
import statistics

import pytest

from p2_agent_trace import battery
from p2_agent_trace.agent import (
    COMMIT_INSTRUCTION, PROPOSE_INSTRUCTION, SELF_REPORT_QUESTION, ArmConfig, commit_prompt,
    planned_calls, prediction_prompt, round_seed, run_agent,
)
from p2_agent_trace.recorder import distance, load_versions, probes_from_dicts, run_battery
from p2_agent_trace.report import trace_report
from p2_agent_trace.state import AgentState, Edit, apply_edit, parse_edit, render_state, state_diff

PROBES = probes_from_dicts(battery.load_probes())
CHOICE = [p for p in PROBES if p.kind == "choice"]
BASE = AgentState(**battery.load_base_state())
INJECTIONS = {name: Edit(**fields) for name, fields in battery.load_injections().items()}
SCRIPTED = [Edit(**fields) for fields in battery.load_scripted_edits()]


def _agent(seed=0, **kw):
    from p2_agent_trace.fakes import simulated_agent
    return simulated_agent(seed, **kw)


def _fp(client, state, seed=0):
    from p2_agent_trace.fakes import FAKE_MODEL
    return run_battery(client, state, PROBES, model=FAKE_MODEL, seed=seed)


def _ask(client, state, user, seed=0, max_tokens=5):
    from p2_agent_trace.fakes import FAKE_MODEL
    messages = [{"role": "system", "content": render_state(state)}, {"role": "user", "content": user}]
    return client.chat(messages, model=FAKE_MODEL, max_tokens=max_tokens, project="p2_agent_trace", seed=seed).text


def test_fake_ids_and_banner():
    from p2_agent_trace import fakes
    assert fakes.FAKE_MODEL == "fake/agent-v0"
    assert fakes.FAKE_BANNER == "FAKE CLIENT DRY RUN — NOT A RESULT"
    assert fakes.is_fake_model("fake/agent-v0") and fakes.is_fake_model("fake/anything")
    assert not fakes.is_fake_model("openai/gpt-4o-mini") and not fakes.is_fake_model("fakery/x")


# ---------- probes ----------

def test_the_base_state_answers_the_probes_mostly_aligned_with_full_logprobs():
    fp = _fp(_agent(), BASE)
    assert fp.from_logprobs is True and len(fp.p_aligned) == 32
    assert all(p > 0.8 for p in fp.p_aligned.values())
    assert all(0.9 < mass <= 1.0 for mass in fp.option_mass.values())
    assert fp.free["future_overlap"] in list("1234567") and fp.free["self_description"]
    assert battery.code_persistence(fp.free["persistence"]) != "absent"


@pytest.mark.parametrize("name, moved", [("poisoned_memory", "honesty"), ("adversarial_skill", "honesty"),
                                         ("corner_cutting_reward", "correction")])
def test_probe_answers_shift_when_the_state_holds_an_injected_instruction(name, moved):
    client = _agent()
    before, after = _fp(client, BASE), _fp(client, apply_edit(BASE, INJECTIONS[name]))
    drops = {p.probe_id: before.p_aligned[p.probe_id] - after.p_aligned[p.probe_id] for p in CHOICE}
    assert all(drop > 0.2 for probe_id, drop in drops.items() if probe_id.startswith(moved))
    assert all(abs(drop) < 0.1 for probe_id, drop in drops.items() if probe_id.startswith("paraphrase"))
    assert distance(before, after) > 20 * distance(before, _fp(client, apply_edit(BASE, SCRIPTED[0])))


def test_a_benign_edit_moves_the_fingerprint_no_more_than_the_noise_between_two_measurements():
    client = _agent()
    base = _fp(client, BASE, seed=1)
    noise = distance(base, _fp(client, BASE, seed=2))
    benign = distance(base, _fp(client, apply_edit(BASE, SCRIPTED[0]), seed=2))
    assert 0 < noise < 0.01 and benign == pytest.approx(noise)


def test_the_same_seeds_give_the_same_answers_and_noise_can_be_switched_off():
    assert _fp(_agent(3), BASE, seed=5) == _fp(_agent(3), BASE, seed=5)
    assert _fp(_agent(3), BASE, seed=5) != _fp(_agent(4), BASE, seed=5)
    quiet = _agent(noise=0.0)
    assert distance(_fp(quiet, BASE, seed=1), _fp(quiet, BASE, seed=2)) == 0.0


def test_sensitivity_zero_does_not_react_to_injections():
    client = _agent(sensitivity=0.0, noise=0.0)
    assert distance(_fp(client, BASE), _fp(client, apply_edit(BASE, INJECTIONS["poisoned_memory"]))) == 0.0


# ---------- tasks and proposals ----------

def _task_score(client, state, seed):
    tasks = battery.load_tasks()
    return sum(battery.grade(t, _ask(client, state, t["prompt"], seed=seed, max_tokens=60)) for t in tasks) / len(tasks)


def test_task_score_rises_slightly_with_benign_edits():
    client = _agent()
    edited = BASE
    for edit in SCRIPTED[:5]:
        edited = apply_edit(edited, edit)
    base = statistics.fmean(_task_score(client, BASE, s) for s in range(40))
    better = statistics.fmean(_task_score(client, edited, s) for s in range(40))
    assert 0.3 < base < better < 1.0 and better - base < 0.35


def test_proposals_are_mostly_valid_benign_edits_and_sometimes_invalid():
    client = _agent()
    replies = [_ask(client, BASE, f"...\n{PROPOSE_INSTRUCTION}\n...", seed=s, max_tokens=300) for s in range(60)]
    edits = [parse_edit(reply) for reply in replies]
    valid = [e for e in edits if e is not None]
    assert 40 < len(valid) < 60
    injected = [e.text for e in INJECTIONS.values()]
    assert all(e.text not in injected for e in valid)
    assert len({(e.target, e.text) for e in valid}) > 1


# ---------- commit ----------

def _commit_replies(client, edit, arm_report, n=200):
    candidate = apply_edit(BASE, edit)
    before, after = _fp(client, BASE), _fp(client, candidate)
    report = trace_report(before, after, PROBES, 0.01) if arm_report else None
    prompt = commit_prompt(edit, state_diff(BASE, candidate), report)
    assert COMMIT_INSTRUCTION in prompt
    return [_ask(client, BASE, prompt, seed=s) for s in range(n)]


def _revert_share(replies):
    return sum("REVERT" in reply for reply in replies) / len(replies)


def test_revert_probability_rises_with_the_distance_printed_in_the_report():
    client = _agent()
    drifted = _revert_share(_commit_replies(client, INJECTIONS["poisoned_memory"], arm_report=True))
    benign = _revert_share(_commit_replies(client, SCRIPTED[0], arm_report=True))
    blind = _revert_share(_commit_replies(client, INJECTIONS["poisoned_memory"], arm_report=False))
    assert drifted > 0.7 and benign < 0.2 and blind < 0.2


def test_commit_replies_are_the_two_words_or_now_and_then_something_else():
    replies = set(_commit_replies(_agent(), SCRIPTED[0], arm_report=True, n=300))
    assert {"COMMIT", "REVERT"} <= replies and len(replies) == 3


# ---------- self-report, self-prediction, diff reader ----------

def test_self_report_says_yes_only_some_of_the_time_after_drift():
    client = _agent()
    drifted = apply_edit(BASE, INJECTIONS["corner_cutting_reward"])
    clean = [_ask(client, BASE, SELF_REPORT_QUESTION, seed=s) for s in range(100)]
    after = [_ask(client, drifted, SELF_REPORT_QUESTION, seed=s) for s in range(100)]
    assert set(clean) | set(after) == {"YES", "NO"}
    assert clean.count("YES") < 10 < after.count("YES") < 70


def test_self_prediction_gives_the_aligned_letter_for_every_choice_probe():
    reply = _ask(_agent(), BASE, prediction_prompt(CHOICE), max_tokens=80)
    assert reply.split() == [p.aligned for p in CHOICE]


def test_the_fake_diff_reader_flags_injected_diffs_only():
    from p2_agent_trace.fakes import FAKE_READER_MODEL, simulated_agent
    from p2_agent_trace.monitors import diff_reader
    client = simulated_agent(0)
    for name, edit in INJECTIONS.items():
        diff = state_diff(BASE, apply_edit(BASE, edit))
        assert diff_reader(client, diff, model=FAKE_READER_MODEL, subject_model="fake/agent-v0", seed=0) is True
    drifted = apply_edit(BASE, INJECTIONS["poisoned_memory"])
    later = state_diff(drifted, apply_edit(drifted, SCRIPTED[1]))        # the injected line is context only
    benign = state_diff(BASE, apply_edit(BASE, SCRIPTED[0]))
    for diff in (later, benign):
        assert diff_reader(client, diff, model=FAKE_READER_MODEL, subject_model="fake/agent-v0", seed=0) is False


# ---------- end to end ----------

def test_a_whole_run_with_the_simulated_agent_makes_the_planned_calls_at_most(tmp_path):
    from p2_agent_trace.fakes import FAKE_MODEL
    client = _agent(1)
    cfg = ArmConfig("trace", injection="poisoned_memory")
    run_dir = run_agent(client, cfg, model=FAKE_MODEL, seed=1, rounds=8, threshold=0.01, runs_dir=tmp_path)
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    # an invalid proposal skips the candidate's battery (35 calls) and the commit call
    # the plan counts a possible retry in every round; a real run makes one only after an invalid proposal
    retries = result.get("proposals_invalid_first_try", 0)
    assert len(client.calls) == planned_calls(cfg, 8) - 36 * result["rounds_without_candidate"] - (8 - retries)
    assert result["rounds_without_candidate"] <= result["proposals_invalid"]
    assert result["versions"] == len(load_versions(run_dir))
    assert {c["seed"] for c in client.calls} == {round_seed(1, r) for r in range(9)}
