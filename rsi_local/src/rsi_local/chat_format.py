"""Turn the projects' OpenAI-style message lists into lists a model's chat template accepts.

Some templates (Gemma 2) refuse a ``system`` role and require strict user/assistant
alternation. The projects send both, so the messages are normalised here, before templating.
"""

from __future__ import annotations

import json
from dataclasses import dataclass


def content_text(content: object) -> str:
    """Message content as plain text. A list of parts keeps only the text parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type", "text") == "text"]
        return "\n".join(part for part in parts if part)
    return json.dumps(content, sort_keys=True)


@dataclass(frozen=True)
class PreparedChat:
    """Messages ready for ``apply_chat_template`` plus an assistant prefill, if the caller sent one."""

    messages: list[dict]
    prefill: str


def prepare_messages(messages: list[dict], *, supports_system: bool) -> PreparedChat:
    """Normalise ``messages`` for a chat template.

    - Without system support, system text is put in front of the next user message (or becomes
      a user message of its own when no user message follows).
    - Consecutive messages of the same role are joined with a blank line.
    - A trailing assistant message is returned as ``prefill``: generation continues from it.
    - The conversation must contain at least one user message.
    """
    pending_system: list[str] = []
    merged: list[dict] = []
    for message in messages:
        role = message.get("role")
        text = content_text(message.get("content"))
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"unsupported role {role!r}")
        if role == "system" and not supports_system:
            pending_system.append(text)
            continue
        if role == "user" and pending_system:
            text = "\n\n".join([*pending_system, text])
            pending_system = []
        if merged and merged[-1]["role"] == role:
            merged[-1] = {"role": role, "content": merged[-1]["content"] + "\n\n" + text}
        else:
            merged.append({"role": role, "content": text})
    if pending_system:  # system text with no user message after it
        text = "\n\n".join(pending_system)
        if merged and merged[-1]["role"] == "user":
            merged[-1] = {"role": "user", "content": merged[-1]["content"] + "\n\n" + text}
        else:
            merged.append({"role": "user", "content": text})

    prefill = ""
    if merged and merged[-1]["role"] == "assistant":
        prefill = merged.pop()["content"]
    if not any(m["role"] == "user" for m in merged):
        raise ValueError("the conversation has no user message")
    first_turn = next(m for m in merged if m["role"] != "system")
    if first_turn["role"] != "user":
        merged.insert(merged.index(first_turn), {"role": "user", "content": "(conversation continues)"})
    return PreparedChat(messages=merged, prefill=prefill)
