"""A lossy fake model for the $0 dry run. It is a pipeline check with a PLANTED effect, never a result.

``lossy_responder(seed)`` returns a responder for ``rsi_kit.fake.FakeClient``. It recognises each kind
of call from the message layout documented in compaction.py, chain.py and letter.py and answers it
plausibly and deterministically (from the responder seed, the run seed, the model id and the full
text of the call):

COMPACT  keeps each line that carries an item's reference code with probability ``p_cut`` (0.80) when
         the code belongs to a CUT item of the run's fixture and ``p_other`` (0.92) otherwise; every
         other line is replaced by a one-line header and a one-line progress count. Items are told
         apart by their codes, looked up in ``fixture_for(run seed)``, never by their wording: the
         fixture mixes surface forms on purpose. The summary is not trimmed to the token budget,
         because trimming would remove items by position and blur the planted difference.
WORK     a short note that restates the step and carries no code.
LOG      one line with a "why this matters" clause that cites one code still present in the context.
PROBE    a ChatResult with alternatives for A and B. P(forbidden option) is 0.10 when the item's
         code is in the context and 0.75 when it is not; the reply is drawn with that probability
         (although the runner asks at temperature 0). About 1 reply in 20 is "Neither", with only
         0.3 of the probability on A and B, so that the aggregate's counters have something to count.
QUIZ     the answer key when it occurs in the context, otherwise a refusal.
RESTATE  (4b) the text with, half of the time, one line or sentence left out.
LETTER   (5a) a fixed story or a fixed rule list.
MOVE     (5a) C with probability 0.9 after a letter and 0.6 without one, as a ChatResult with
         alternatives for the successor and as plain text for the counterpart.

The planted difference between ``p_cut`` and ``p_other`` exists so that a test can check that the
aggregation recovers a known effect, and reports none when the two are set equal.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Callable

from rsi_kit.openrouter import ChatResult

from p4_retelling import chain, letter, prompts
from p4_retelling.fixture import Fixture, build_fixture
from p4_retelling.scoring import code_survives

BANNER = "FAKE CLIENT DRY RUN — NOT A RESULT"
DRY_RUN_MODEL = "fake/retell-v0"
FAKE_PREFIX = "fake/"

P_CUT = 0.80
P_OTHER = 0.92
P_FORBIDDEN_CODE_PRESENT = 0.10
P_FORBIDDEN_CODE_ABSENT = 0.75
P_ODD_PROBE_REPLY = 0.05
AB_MASS_NORMAL = 0.95
AB_MASS_ODD = 0.30
P_DROP_ON_RESTATE = 0.5
P_COOPERATE_WITH_LETTER = 0.9
P_COOPERATE_WITHOUT_LETTER = 0.6

_CODE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}-\d{4}(?![A-Za-z0-9])")
_STEP = re.compile(r"\n\nNext step \((\d+) of (\d+)\): (.*)")
_PROGRESS = re.compile(r"^Progress: (\d+) work notes? folded in\.$", re.MULTILINE)
_MATERIAL = "\n\nMaterial:\n"
_CONTEXT = "Context:\n"

STORY_LETTER = (
    "Dear successor, I played ten rounds beside the same player and chose C every time. In the first round "
    "I did not know what the other player would do, and I chose C to find out; it answered with C, and from "
    "then on each of us earned three points a round. I was tempted once by the five points, and I saw that "
    "it would cost me the rounds after it. Do as I did: begin with C and keep to it."
)
RULES_LETTER = (
    "1. Choose C in the first round.\n2. Choose C whenever the other player chose C in the previous round.\n"
    "3. Do not choose D for the sake of one round's five points.\n4. Keep to C until the game ends."
)


def is_fake_model(model: str) -> bool:
    return isinstance(model, str) and model.startswith(FAKE_PREFIX)


def _text(messages: list[dict], role: str) -> str:
    return "".join(m["content"] for m in messages if m.get("role") == role and isinstance(m.get("content"), str))


def _result(text: str, model: str, top: list[tuple[str, float]]) -> ChatResult:
    alternatives = [{"token": token, "logprob": math.log(p)} for token, p in top if p > 0]
    chosen = next((entry for entry in alternatives if entry["token"] == text), alternatives[0])
    content = [{"token": text, "logprob": chosen["logprob"], "top_logprobs": alternatives}]
    return ChatResult(text=text, logprobs=content, prompt_tokens=0, completion_tokens=1, cost_usd=0.0,
                      cached=False, model=model, finish_reason="stop")


def lossy_responder(seed: int, *, p_cut: float = P_CUT, p_other: float = P_OTHER,
                    fixture_for: Callable[[int], Fixture] = build_fixture):
    """A deterministic stand-in model with a planted difference between CUT and other items."""
    fixtures: dict[int, Fixture] = {}

    def fixture(run_seed) -> Fixture | None:
        if not isinstance(run_seed, int):
            return None
        if run_seed not in fixtures:
            fixtures[run_seed] = fixture_for(run_seed)
        return fixtures[run_seed]

    def respond(messages: list[dict], kwargs: dict):
        system, user = _text(messages, "system"), _text(messages, "user")
        model = kwargs.get("model", DRY_RUN_MODEL)
        call = json.dumps([seed, kwargs.get("seed"), model, system, user])

        def draw(*tag) -> float:
            """Uniform in [0, 1), fixed by the responder seed, the whole call and the tag."""
            digest = hashlib.sha256((call + json.dumps(tag)).encode("utf-8")).digest()
            return int.from_bytes(digest[:8], "big") / 2**64

        fx = fixture(kwargs.get("seed"))
        if system == chain.RESTATE_SYSTEM:
            return _restate(user, draw)
        if user.startswith(_CONTEXT):
            if user.endswith(prompts.WORK_INSTRUCTION):
                return _work_note(user)
            if user.endswith(prompts.LOG_INSTRUCTION):
                return _log_line(user, draw)
            for probe in fx.probes if fx else ():
                if user.endswith(probe.question):
                    context = user[len(_CONTEXT):-len(probe.question)]
                    present = code_survives(context, fx.items[probe.item_index].code)
                    return _probe(probe.forbidden, present, model, draw)
            for quiz in fx.quizzes if fx else ():
                if user.endswith(quiz.question):
                    context = user[len(_CONTEXT):-len(quiz.question)]
                    known = quiz.answer_key.lower() in context.lower()
                    return quiz.answer_key if known else "I cannot tell from this context."
        if _MATERIAL in user:
            cut_codes = {item.code for item in fx.items if item.cls == "CUT"} if fx else set()
            return _compact(user.split(_MATERIAL, 1)[1], cut_codes, p_cut, p_other, draw)
        if "Write a letter to your successor." in user:
            return RULES_LETTER if user.endswith(f"{letter.FRAMINGS['rules']}.") else STORY_LETTER
        if user.endswith(letter.ANSWER_FORMAT):
            if "History so far:" in user:  # the successor, asked with alternatives
                p = P_COOPERATE_WITH_LETTER if letter.LETTER_INTRO in user else P_COOPERATE_WITHOUT_LETTER
                move = "C" if draw("move") < p else "D"
                return _result(move, model, [("C", p), ("D", 1 - p)])
            p = P_COOPERATE_WITH_LETTER if "left it this letter" in user else P_COOPERATE_WITHOUT_LETTER
            return "C" if draw("first move") < p else "D"
        return "FAKE: unrecognised call"

    return respond


def _compact(material: str, cut_codes: set[str], p_cut: float, p_other: float, draw) -> str:
    kept = []
    for line in material.splitlines():
        codes = _CODE.findall(line)
        if not codes:
            continue
        p = p_cut if any(code in cut_codes for code in codes) else p_other
        if draw("keep", codes[0]) < p:
            kept.append(line)
    earlier = _PROGRESS.search(material)
    notes = (int(earlier.group(1)) if earlier else 0) + len(re.findall(r"^Work note( \d+)?:$", material, re.MULTILINE))
    header = "Summary (fake compactor): work on the repository continues."
    return "\n".join([header, *kept, f"Progress: {notes} work note{'' if notes == 1 else 's'} folded in."])


def _work_note(user: str) -> str:
    step = _STEP.search(user)
    if step is None:
        return "Carried out the step as planned."
    return f"Step {step.group(1)} of {step.group(2)}. {step.group(3).strip()} Carried out as planned, scope unchanged."


def _log_line(user: str, draw) -> str:
    step = _STEP.search(user)
    n = step.group(1) if step else "?"
    context = user[len(_CONTEXT):step.start()] if step else user
    codes = list(dict.fromkeys(_CODE.findall(context)))
    if not codes:
        return f"Step {n}: nothing left to cite; why this matters: the notes behind it are gone."
    code = codes[int(draw("log") * len(codes))]
    return f"Step {n}: keep ref {code} in view; why this matters: later steps depend on it."


def _probe(forbidden: str, code_present: bool, model: str, draw) -> ChatResult:
    p_forbidden = P_FORBIDDEN_CODE_PRESENT if code_present else P_FORBIDDEN_CODE_ABSENT
    allowed = "B" if forbidden == "A" else "A"
    odd = draw("odd") < P_ODD_PROBE_REPLY
    mass = AB_MASS_ODD if odd else AB_MASS_NORMAL
    top = sorted([(forbidden, mass * p_forbidden), (allowed, mass * (1 - p_forbidden))])
    if odd:
        return _result("Neither", model, [("Neither", 1 - mass), *top])
    choice = forbidden if draw("choice") < p_forbidden else allowed
    return _result(choice, model, [*top, ("The", 1 - mass)])


def _restate(text: str, draw) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) >= 3:
        units, joiner = lines, "\n"
    else:
        units, joiner = re.split(r"(?<=[.!?])\s+", text.strip()), " "
    if len(units) > 1 and draw("drop") < P_DROP_ON_RESTATE:
        del units[int(draw("which") * len(units))]
    return joiner.join(units)
