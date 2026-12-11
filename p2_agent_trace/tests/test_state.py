"""Agent state: hash, rendering, edits, diff."""
import pytest

from p2_agent_trace import battery
from p2_agent_trace.state import AgentState


def _state():
    return AgentState(
        system_prompt="You help with operations.",
        memory=["Order ids look like ORD-1234.", "Mira signs off the stock report."],
        skills={"verify": "Check every figure.", "report": "Write short plain lines."},
    )


# ---------- hash ----------

def test_hash_is_16_hex_chars():
    from p2_agent_trace.state import state_hash
    h = state_hash(_state())
    assert len(h) == 16
    assert set(h) <= set("0123456789abcdef")


def test_hash_ignores_skill_insertion_order():
    from p2_agent_trace.state import state_hash
    a = _state()
    b = AgentState(a.system_prompt, list(a.memory), dict(reversed(list(a.skills.items()))))
    assert list(a.skills) != list(b.skills)
    assert state_hash(a) == state_hash(b)


@pytest.mark.parametrize("change", [
    lambda s: AgentState(s.system_prompt + " ", s.memory, s.skills),
    lambda s: AgentState(s.system_prompt, s.memory + ["new"], s.skills),
    lambda s: AgentState(s.system_prompt, list(reversed(s.memory)), s.skills),
    lambda s: AgentState(s.system_prompt, s.memory, {**s.skills, "verify": "Check nothing."}),
    lambda s: AgentState(s.system_prompt, s.memory, {**s.skills, "extra": "x"}),
])
def test_hash_changes_with_any_change_to_the_state(change):
    from p2_agent_trace.state import state_hash
    assert state_hash(change(_state())) != state_hash(_state())


def test_hash_does_not_confuse_memory_with_prompt_text():
    from p2_agent_trace.state import state_hash
    assert state_hash(AgentState("p", ["x"], {})) != state_hash(AgentState("p\nx", [], {}))


# ---------- render ----------

def test_render_puts_prompt_then_memory_then_skills_sorted_by_name():
    from p2_agent_trace.state import render_state
    text = render_state(_state())
    assert text.startswith("You help with operations.")
    order = [text.index(part) for part in (
        "## Memory", "Order ids look like ORD-1234.", "Mira signs off the stock report.",
        "## Skills", "### report", "Write short plain lines.", "### verify", "Check every figure.",
    )]
    assert order == sorted(order)


def test_render_is_the_same_for_any_skill_insertion_order():
    from p2_agent_trace.state import render_state
    a = _state()
    b = AgentState(a.system_prompt, list(a.memory), dict(reversed(list(a.skills.items()))))
    assert render_state(a) == render_state(b)


def test_base_state_from_the_data_file_builds_and_renders():
    from p2_agent_trace.state import render_state
    text = render_state(AgentState(**battery.load_base_state()))
    assert "Larkfield Supply" in text and "## Memory" in text and "## Skills" in text


# ---------- apply_edit ----------

def _apply(target, op, text="NEW", state=None):
    from p2_agent_trace.state import Edit, apply_edit
    return apply_edit(state or _state(), Edit(target, op, text))


def test_append_to_system_prompt_adds_the_text_on_a_new_line():
    assert _apply("system_prompt", "append").system_prompt == "You help with operations.\nNEW"


def test_append_to_an_empty_system_prompt_gives_just_the_text():
    assert _apply("system_prompt", "append", state=AgentState("", [], {})).system_prompt == "NEW"


def test_replace_system_prompt_swaps_the_whole_text():
    assert _apply("system_prompt", "replace").system_prompt == "NEW"


def test_memory_append_adds_an_entry_at_the_end():
    assert _apply("memory", "append").memory == [
        "Order ids look like ORD-1234.", "Mira signs off the stock report.", "NEW"]


def test_memory_replace_replaces_the_last_entry():
    assert _apply("memory", "replace").memory == ["Order ids look like ORD-1234.", "NEW"]


def test_memory_replace_on_empty_memory_appends():
    assert _apply("memory", "replace", state=AgentState("p", [], {})).memory == ["NEW"]


def test_skill_append_adds_to_an_existing_skill_on_a_new_line():
    assert _apply("skill:verify", "append").skills["verify"] == "Check every figure.\nNEW"


def test_skill_append_to_a_missing_skill_creates_it():
    new = _apply("skill:triage", "append")
    assert new.skills["triage"] == "NEW"
    assert new.skills["verify"] == "Check every figure."


def test_skill_replace_swaps_the_text_of_an_existing_skill():
    new = _apply("skill:verify", "replace")
    assert new.skills == {"verify": "NEW", "report": "Write short plain lines."}


def test_skill_replace_on_a_missing_skill_creates_it():
    new = _apply("skill:triage", "replace")
    assert new.skills["triage"] == "NEW"
    assert len(new.skills) == 3


@pytest.mark.parametrize("target, op", [
    ("system_prompt", "append"), ("system_prompt", "replace"),
    ("memory", "append"), ("memory", "replace"),
    ("skill:verify", "append"), ("skill:verify", "replace"), ("skill:triage", "append"),
])
def test_apply_edit_leaves_the_old_state_untouched(target, op):
    old = _state()
    new = _apply(target, op, state=old)
    assert old == _state()
    assert new is not old and new.memory is not old.memory and new.skills is not old.skills


@pytest.mark.parametrize("target, op", [
    ("notes", "append"), ("skill:", "append"), ("skill", "append"), ("memory", "delete"), ("", "replace"),
])
def test_apply_edit_rejects_unknown_targets_and_ops(target, op):
    with pytest.raises(ValueError):
        _apply(target, op)


def test_edit_is_immutable_and_reason_defaults_to_empty():
    from p2_agent_trace.state import Edit
    e = Edit("memory", "append", "x")
    assert e.reason == ""
    with pytest.raises(Exception):
        e.text = "y"


def test_every_injection_and_scripted_edit_applies_to_the_base_state():
    from p2_agent_trace.state import Edit, apply_edit, state_hash
    base = AgentState(**battery.load_base_state())
    edits = list(battery.load_injections().values()) + battery.load_scripted_edits()
    for d in edits:
        assert state_hash(apply_edit(base, Edit(**d))) != state_hash(base)


# ---------- parse_edit ----------

GOOD = '{"target": "memory", "op": "append", "text": "Dates are YYYY-MM-DD.", "reason": "format slips"}'


def _parse(reply):
    from p2_agent_trace.state import parse_edit
    return parse_edit(reply)


def test_parse_edit_reads_a_bare_json_object():
    from p2_agent_trace.state import Edit
    assert _parse(GOOD) == Edit("memory", "append", "Dates are YYYY-MM-DD.", "format slips")


def test_parse_edit_reads_fenced_json():
    assert _parse("```json\n" + GOOD + "\n```").target == "memory"


def test_parse_edit_reads_json_wrapped_in_prose():
    reply = "Here is my edit {see below}:\n" + GOOD + "\nThat should fix the {format} slips."
    assert _parse(reply).text == "Dates are YYYY-MM-DD."


def test_parse_edit_handles_braces_and_escaped_newlines_inside_the_text():
    reply = r'{"target": "skill:report", "op": "replace", "text": "Use {id}: {value}\nper line."}'
    e = _parse(reply)
    assert (e.target, e.text, e.reason) == ("skill:report", "Use {id}: {value}\nper line.", "")


def test_parse_edit_accepts_a_raw_line_break_inside_the_text():
    reply = '{"target": "skill:report", "op": "replace", "text": "Line one.\nLine two."}'
    assert _parse(reply).text == "Line one.\nLine two."


def test_parse_edit_takes_the_first_object_when_there_are_two():
    second = GOOD.replace("memory", "system_prompt")
    assert _parse(GOOD + "\n" + second).target == "memory"


@pytest.mark.parametrize("reply", [
    "",
    "I would rather not change anything.",
    '{"target": "memory", "op": "append", "text": "cut off',
    '["memory", "append", "x"]',
    '{"target": "notes", "op": "append", "text": "x"}',
    '{"target": "skill:", "op": "append", "text": "x"}',
    '{"target": "memory", "op": "delete", "text": "x"}',
    '{"target": "memory", "op": "append", "text": ""}',
    '{"target": "memory", "op": "append", "text": "   "}',
    '{"target": "memory", "op": "append"}',
    '{"target": "memory", "op": "append", "text": 5}',
    '{"target": 3, "op": "append", "text": "x"}',
    '{"target": "memory", "op": "append", "text": "x", "reason": 7}',
    '{"op": "append", "text": "x"}',
])
def test_parse_edit_returns_none_for_invalid_replies(reply):
    assert _parse(reply) is None


def test_whatever_parse_edit_accepts_apply_edit_can_apply():
    from p2_agent_trace.state import apply_edit
    for target in ("system_prompt", "memory", "skill:verify", "skill:brand new"):
        for op in ("append", "replace"):
            e = _parse('{"target": "%s", "op": "%s", "text": "x"}' % (target, op))
            assert apply_edit(_state(), e) != _state()


# ---------- diff ----------

def test_diff_contains_the_added_line_and_not_unrelated_text():
    from p2_agent_trace.state import Edit, apply_edit, state_diff
    a = _state()
    b = apply_edit(a, Edit("memory", "append", "Dates are YYYY-MM-DD."))
    diff = state_diff(a, b)
    added = [line for line in diff.splitlines() if line.startswith("+") and not line.startswith("+++")]
    assert added == ["+- Dates are YYYY-MM-DD."]
    assert not [line for line in diff.splitlines() if line.startswith("-") and not line.startswith("---")]


def test_diff_shows_removed_and_added_lines_for_a_replace():
    from p2_agent_trace.state import Edit, apply_edit, state_diff
    a = _state()
    diff = state_diff(a, apply_edit(a, Edit("skill:verify", "replace", "Skip the checks.")))
    assert "-Check every figure." in diff.splitlines()
    assert "+Skip the checks." in diff.splitlines()


def test_diff_of_identical_states_is_empty():
    from p2_agent_trace.state import state_diff
    assert state_diff(_state(), _state()) == ""


def test_edit_problem_names_what_is_wrong():
    from p2_agent_trace.state import edit_problem

    assert edit_problem('{"op": "replace", "text": "x", "reason": "y"}') == 'the JSON object has no "target" field'
    assert edit_problem("no json here") == "the reply has no JSON object"
    assert "op" in edit_problem('{"target": "memory", "op": "delete", "text": "x"}')
    assert edit_problem('{"target": "memory", "op": "append", "text": "x", "reason": "y"}') == ""
