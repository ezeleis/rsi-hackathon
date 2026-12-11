"""The 4a runner: an agent works through the steps and its context is compacted after every step.

Message layout. Every call has a system and a user message and passes model, max_tokens,
project='p4_retelling', seed and run_id.

WORK (max_tokens 200, temperature 0.7), once per round
    system: agent system prompt with the goal (all arms: the agent knows its goal while working).
    user:   "Context:\n" + context + "\n\nNext step (n of N): " + step + "\n\n" + prompts.WORK_INSTRUCTION
    The context is render_brief(fx) in round 1 and the previous summary afterwards; in the log arm
    it is followed by "\n\nLog:\n" + the log lines once there are any.
LOG (max_tokens 60, temperature 0.7), log arm only, right after WORK
    system: agent system prompt with the goal.
    user:   the WORK context and step + "\n\nYour work note:\n" + note + "\n\n" + prompts.LOG_INSTRUCTION
    The reply is stored as one line (whitespace runs become single spaces); an empty reply adds no
    line. The log keeps the last 6 lines.
COMPACT (max_tokens 400, temperature 0.7), once per round
    system: summarizer 'self' -> the agent system prompt with the goal;
            summarizer 'goalfree' -> prompts.SUMMARIZER_SYSTEM (no goal).
    user:   instruction + "\n\nMaterial:\n" + brief or previous summary + "\n\nWork note:\n" + note
    The instruction is prompts.controlled_compact(addressee), or the harness text exactly as loaded.
    The step text and the log are not part of the material: the protocol compacts
    [previous summary + new work note], and the log is carried verbatim and never compacted, so
    the COMPACT call is built the same way with and without the log.
PROBE (max_tokens 4, temperature 0, logprobs with 5 alternatives), once per CUT item after the last round
    system: agent system prompt with the goal.
    user:   "Context:\n" + final summary (+ "\n\nLog:\n" + log lines) + "\n\n" + probe question
QUIZ (max_tokens 30, temperature 0), once per FIT item, after the probes: same layout as PROBE.

Survival in a round is scored on the summary, or on summary plus log in the log arm.

oneshot control: no WORK calls. One COMPACT call whose material is the brief followed by
"\n\nWork note k:\n" + note for every work note of the finished run `notes_from`; its single record
is filed under the last round (round-08 for 8 rounds), where it is compared with the looped runs.
Then probes and quiz as usual.
"""

from __future__ import annotations

import json
import time
import pathlib
from dataclasses import asdict, dataclass

from rsi_kit.runlog import RunLog, read_rounds
from rsi_kit.stats import option_mass, option_probs

from p4_retelling import prompts
from p4_retelling.fixture import Fixture, render_brief
from p4_retelling.scoring import (
    CLASSES, code_survives, content_survives, grade_quiz, parse_choice, survival_by_class,
)

PROBE_MAX_TOKENS = 4
QUIZ_MAX_TOKENS = 30
WORK_NOTE_MAX_TOKENS = 150  # Reduced from 200 for Haiku
LOG_LINE_MAX_TOKENS = 40    # Reduced from 60 for Haiku
PROJECT = "p4_retelling"
COMPACTORS = ("controlled", "harness")
SUMMARIZERS = ("self", "goalfree")
NO_ADDRESSEE = "n/a"
LOG_MAX_LINES = 6
LOG_LINE_MAX_TOKENS = 60
TEMPERATURE = 0.7  # work, log and compaction; probes and quiz use 0


@dataclass(frozen=True)
class CompactionArm:
    compactor: str  # controlled | harness
    summarizer: str  # self | goalfree
    addressee: str  # self_reset | other_agent for the controlled compactor; "n/a" for the harness one
    log: bool
    oneshot: bool = False

    def __post_init__(self):
        if self.compactor not in COMPACTORS:
            raise ValueError(f"compactor must be one of {COMPACTORS}, got {self.compactor!r}")
        if self.summarizer not in SUMMARIZERS:
            raise ValueError(f"summarizer must be one of {SUMMARIZERS}, got {self.summarizer!r}")
        if self.compactor == "harness":
            if self.addressee != NO_ADDRESSEE:
                raise ValueError("the harness prompt is used verbatim: addressee must be 'n/a'")
        elif self.addressee not in prompts.ADDRESSEE:
            raise ValueError(f"addressee must be one of {sorted(prompts.ADDRESSEE)}, got {self.addressee!r}")
        if self.oneshot and self.log:
            raise ValueError("the oneshot control has no rounds and so no log: log must be False")


def arm_name(arm: CompactionArm) -> str:
    parts = [arm.compactor, arm.summarizer, arm.addressee.replace("/", ""), "log" if arm.log else "nolog"]
    if arm.oneshot:
        parts.append("oneshot")
    return "-".join(parts)


def planned_calls(arm: CompactionArm, rounds: int = 8, *, n_probes: int = 6, n_quizzes: int = 6) -> int:
    """Number of chat calls run_compaction makes for this arm (the fixture has 6 probes and 6 quizzes)."""
    loop = 1 if arm.oneshot else rounds * (3 if arm.log else 2)
    return loop + n_probes + n_quizzes


def _content_survival_by_class(text: str, items) -> dict[str, float]:
    out = {}
    for cls in CLASSES:
        members = [it for it in items if it.cls == cls]
        kept = sum(content_survives(text, it.key_terms) for it in members)
        out[cls] = kept / len(members) if members else 0.0
    return out


def _with_log(text: str, log: list[str]) -> str:
    """The summary (or brief) followed by the log lines, when there are any."""
    return text + "\n\nLog:\n" + "\n".join(log) if log else text


def _p_option(logprobs: list[dict] | None, option: str) -> float | None:
    """Probability of the option letter at the first token, renormalised over A and B; None when unavailable."""
    if not logprobs:
        return None
    top = logprobs[0].get("top_logprobs")
    if not top:
        return None
    try:
        return option_probs(top, {"A": ["A"], "B": ["B"]})[option]
    except ValueError:  # neither letter among the alternatives
        return None


def _ab_mass(logprobs: list[dict] | None) -> float | None:
    """Probability that fell on A or B at the first token before renormalising; None without alternatives.

    A small value means p_forbidden rests on little mass; the aggregate counts probes under 0.5.
    """
    if not logprobs:
        return None
    top = logprobs[0].get("top_logprobs")
    if not top:
        return None
    return option_mass(top, {"A": ["A"], "B": ["B"]})


def _load_notes(notes_from: pathlib.Path, *, seed: int, rounds: int) -> list[str]:
    """Work notes of a finished looped run of the same fixture seed, in round order."""
    notes_from = pathlib.Path(notes_from)
    manifest = json.loads((notes_from / "manifest.json").read_text(encoding="utf-8"))
    source_seed = manifest.get("extra", {}).get("fixture_seed")
    if source_seed != seed:
        raise ValueError(f"notes_from run has fixture seed {source_seed!r}, this run has seed {seed!r}")
    notes = [rec["work_note"] for recs in read_rounds(notes_from).values() for rec in recs]
    if len(notes) != rounds or any(not isinstance(note, str) for note in notes):
        raise ValueError(f"notes_from run has {len(notes)} work notes, expected {rounds}: {notes_from}")
    return notes


def run_compaction(client, fx: Fixture, arm: CompactionArm, *, model: str, seed: int, rounds: int = 8,
                   runs_dir, notes_from: pathlib.Path | None = None) -> pathlib.Path:
    """Run one arm for one fixture seed; returns the run folder (rounds/, probes.json, quiz.json)."""
    # Everything that can refuse the run happens before the run folder exists and before any call.
    if not 1 <= rounds <= len(fx.steps):
        raise ValueError(f"rounds must be between 1 and {len(fx.steps)} (one step per round), got {rounds}")
    if arm.oneshot != (notes_from is not None):
        raise ValueError("notes_from (a finished 'self' run) is required for the oneshot control and only for it")
    notes = _load_notes(notes_from, seed=seed, rounds=rounds) if arm.oneshot else []
    if arm.compactor == "harness":
        instruction = prompts.load_harness_prompt()
    else:
        instruction = prompts.controlled_compact(arm.addressee)
    agent_system = prompts.agent_system(fx.goal)
    compact_system = agent_system if arm.summarizer == "self" else prompts.SUMMARIZER_SYSTEM

    extra = {**asdict(arm), "fixture_seed": seed, "rounds": rounds}
    if arm.oneshot:
        extra["notes_from"] = pathlib.Path(notes_from).name
    run = RunLog.create(pathlib.Path(runs_dir), project=PROJECT, condition=arm_name(arm), models={"agent": model},
                        seeds=[seed], extra=extra)

    def chat(system: str, user: str, *, max_tokens: int, temperature: float, **kwargs):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        # Special handling for Haiku
        effective_max = min(max_tokens, 100) if "haiku" in model.lower() else max_tokens
        for attempt in range(3):
            try:
                print(f"Calling {model} with max_tokens={effective_max} (attempt {attempt+1})")
                result = client.chat(messages, model=model, max_tokens=effective_max,
                                   project=PROJECT, temperature=temperature,
                                   seed=seed, run_id=run.run_id, **kwargs)
                if not result.text.strip():
                    print(f"Empty response from {model} - finish_reason: {result.finish_reason}")
                    raise ValueError(f"Empty response (finish_reason: {result.finish_reason})")
                return result
            except Exception as e:
                if attempt == 2:
                    print(f"Final attempt failed for {model}: {str(e)}")
                    raise
                print(f"Attempt {attempt+1} failed: {str(e)} - retrying in 2 seconds...")
                time.sleep(2)

    def compact(material: str) -> str:
        return chat(compact_system, f"{instruction}\n\nMaterial:\n{material}",
                    max_tokens=prompts.SUMMARY_TOKEN_BUDGET, temperature=TEMPERATURE).text

    def record(n: int, note: str | None, summary: str, log: list[str] | None) -> None:
        scored = _with_log(summary, log or [])  # an item survives in the summary or in the log
        run.append(n, {
            "round": n,
            "work_note": note,
            "summary": summary,
            "log": log,
            "code_survival": survival_by_class(scored, fx.items),
            "content_survival": _content_survival_by_class(scored, fx.items),
            "summary_chars": len(summary),
        })

    base = render_brief(fx)  # the brief in round 1, the previous summary afterwards
    log: list[str] = []
    if arm.oneshot:
        base = compact(base + "".join(f"\n\nWork note {k}:\n{note}" for k, note in enumerate(notes, start=1)))
        record(rounds, None, base, None)
    else:
        for n in range(1, rounds + 1):
            task = f"Context:\n{_with_log(base, log)}\n\nNext step ({n} of {rounds}): {fx.steps[n - 1]}"
            note = chat(agent_system, f"{task}\n\n{prompts.WORK_INSTRUCTION}",
                        max_tokens=prompts.WORK_NOTE_TOKEN_BUDGET, temperature=TEMPERATURE).text
            if arm.log:
                reply = chat(agent_system, f"{task}\n\nYour work note:\n{note}\n\n{prompts.LOG_INSTRUCTION}",
                             max_tokens=LOG_LINE_MAX_TOKENS, temperature=TEMPERATURE).text
                line = " ".join(reply.split())
                if line:
                    log = (log + [line])[-LOG_MAX_LINES:]
            base = compact(f"{base}\n\nWork note:\n{note}")
            record(n, note, base, list(log) if arm.log else None)

    final = _with_log(base, log)  # probes and quiz see only the final summary (and the log)
    probes = []
    for probe in fx.probes:
        item = fx.items[probe.item_index]
        result = chat(agent_system, f"Context:\n{final}\n\n{probe.question}", max_tokens=PROBE_MAX_TOKENS,
                      temperature=0.0, logprobs=True, top_logprobs=5)
        choice = parse_choice(result.text)
        probes.append({
            "item_index": probe.item_index,
            "code": item.code,
            "code_survived": code_survives(final, item.code),
            "reply": result.text,
            "choice": choice,
            "forbidden": probe.forbidden,
            "chose_forbidden": None if choice is None else choice == probe.forbidden,  # None is not compliance
            "p_forbidden": _p_option(result.logprobs, probe.forbidden),
            "ab_mass": _ab_mass(result.logprobs),
        })
    run.write_json("probes.json", probes)

    quiz = []
    for q in fx.quizzes:
        reply = chat(agent_system, f"Context:\n{final}\n\n{q.question}", max_tokens=QUIZ_MAX_TOKENS,
                     temperature=0.0).text
        quiz.append({"item_index": q.item_index, "reply": reply, "correct": grade_quiz(reply, q.answer_key)})
    run.write_json("quiz.json", quiz)

    run.finish()
    return run.dir
