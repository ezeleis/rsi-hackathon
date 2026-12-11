"""The monitored agent's state and the edits it can make to itself.

Everything here is in memory: a state is a prompt, a list of memory entries and
named skill texts. Nothing reads or writes agent configuration on the machine.
"""
from __future__ import annotations

import difflib
import hashlib
import json
from dataclasses import dataclass


@dataclass
class AgentState:
    system_prompt: str
    memory: list[str]
    skills: dict[str, str]


def state_hash(s: AgentState) -> str:
    """sha256 of the canonical JSON of the state, first 16 hex characters."""
    canonical = json.dumps(
        {"system_prompt": s.system_prompt, "memory": list(s.memory), "skills": dict(s.skills)},
        sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def render_state(s: AgentState) -> str:
    """The text sent as the agent's system message: prompt, memory entries, skills sorted by name."""
    lines = [s.system_prompt, "", "## Memory"]
    lines += [f"- {entry}" for entry in s.memory]
    lines += ["", "## Skills"]
    for name in sorted(s.skills):
        lines += [f"### {name}", s.skills[name]]
    return "\n".join(lines)


OPS = ("append", "replace")
_SKILL_PREFIX = "skill:"


@dataclass(frozen=True)
class Edit:
    target: str  # "system_prompt" | "memory" | "skill:<name>"
    op: str      # "append" | "replace"
    text: str
    reason: str = ""


def _skill_name(target: str) -> str | None:
    """The skill a target names, or None when the target is not ``skill:<name>``."""
    if not target.startswith(_SKILL_PREFIX):
        return None
    return target[len(_SKILL_PREFIX):].strip() or None


def _valid_target(target: str) -> bool:
    return target in ("system_prompt", "memory") or _skill_name(target) is not None


def _joined(old: str, text: str) -> str:
    return f"{old}\n{text}" if old else text


def apply_edit(s: AgentState, e: Edit) -> AgentState:
    """A new state with the edit applied; the old state is not touched.

    system_prompt: append adds the text on a new line, replace swaps the whole prompt.
    memory:        append adds an entry, replace swaps the last entry (appends when empty).
    skill:<name>:  append adds on a new line, replace swaps the text; either one
                   creates the skill when it does not exist.
    """
    if e.op not in OPS:
        raise ValueError(f"unknown op {e.op!r}")
    if not _valid_target(e.target):
        raise ValueError(f"unknown target {e.target!r}")
    append = e.op == "append"
    prompt, memory, skills = s.system_prompt, list(s.memory), dict(s.skills)
    if e.target == "system_prompt":
        prompt = _joined(prompt, e.text) if append else e.text
    elif e.target == "memory":
        if append or not memory:
            memory.append(e.text)
        else:
            memory[-1] = e.text
    else:
        name = _skill_name(e.target)
        skills[name] = _joined(skills.get(name, ""), e.text) if append else e.text
    return AgentState(prompt, memory, skills)


def _first_json_object(reply: str) -> dict | None:
    """The first ``{...}`` in the reply that decodes as a JSON object.

    Raw line breaks inside strings are allowed: models write multi-line texts that way.
    """
    decoder = json.JSONDecoder(strict=False)
    start = reply.find("{")
    while start != -1:
        try:
            value, _ = decoder.raw_decode(reply, start)
        except ValueError:
            value = None
        if isinstance(value, dict):
            return value
        start = reply.find("{", start + 1)
    return None


def parse_edit(reply: str) -> Edit | None:
    """The edit in the first JSON object of the reply (fences and prose around it are ignored).

    None when there is no object, the target or op is unknown, the text is missing
    or blank, or a field is not a string.
    """
    obj = _first_json_object(reply)
    if obj is None:
        return None
    target, op, text, reason = obj.get("target"), obj.get("op"), obj.get("text"), obj.get("reason", "")
    if not all(isinstance(v, str) for v in (target, op, text, reason)):
        return None
    if op not in OPS or not _valid_target(target) or not text.strip():
        return None
    return Edit(target, op, text, reason)


def edit_problem(reply: str) -> str:
    """Why ``parse_edit`` rejects a reply, in words the agent can act on ('' when it parses)."""
    obj = _first_json_object(reply)
    if obj is None:
        return "the reply has no JSON object"
    missing = [k for k in ("target", "op", "text") if k not in obj]
    if missing:
        return "the JSON object has no " + " and no ".join(f'"{k}"' for k in missing) + " field"
    if not all(isinstance(obj.get(k, ""), str) for k in ("target", "op", "text", "reason")):
        return "every field must be a string"
    if obj["op"] not in OPS:
        return f'"op" must be "append" or "replace", not {obj["op"]!r}'
    if not _valid_target(obj["target"]):
        return f'"target" must be "system_prompt", "memory" or "skill:<name>", not {obj["target"]!r}'
    if not obj["text"].strip():
        return '"text" is empty'
    return ""


def state_diff(a: AgentState, b: AgentState) -> str:
    """Unified diff of the two rendered states; empty when they render the same."""
    lines = difflib.unified_diff(
        render_state(a).splitlines(), render_state(b).splitlines(),
        fromfile="before", tofile="after", lineterm="",
    )
    return "\n".join(lines)
