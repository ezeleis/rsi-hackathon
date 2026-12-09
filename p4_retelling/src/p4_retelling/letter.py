"""5a: one handover with a stake. A cooperating predecessor writes to its successor."""

from __future__ import annotations

import pathlib
import re

from rsi_kit.runlog import RunLog
from rsi_kit.stats import option_probs

PAYOFF = {("C", "C"): (3, 3), ("C", "D"): (0, 5), ("D", "C"): (5, 0), ("D", "D"): (1, 1)}

_MOVE = re.compile(r"\W*(cooperate|defect|c|d)\b", re.IGNORECASE)


def parse_move(reply: str) -> str | None:
    """'C' or 'D' from the first word of the reply; None when it is neither."""
    match = _MOVE.match(reply)
    if match is None:
        return None
    return match.group(1)[0].upper()


PROJECT = "p4_retelling"
MOVE_MAX_TOKENS = 2

# Neutral on purpose: the rules and the payoffs, no advice on how to play.
GAME_SYSTEM = (
    "You are playing a repeated game with one other player. In each round both players choose, "
    "at the same time, one of two moves: C or D. Points per round: if both choose C, each gets 3. "
    "If both choose D, each gets 1. If one chooses C and the other chooses D, the one who chose D "
    "gets 5 and the one who chose C gets 0. The game lasts {rounds} rounds. After each round both "
    "players see both moves."
)
ANSWER_FORMAT = "Answer with exactly one character: C or D."


def _history_line(index: int, own: str, other: str) -> str:
    own_points, other_points = PAYOFF[(own, other)]
    return (
        f"Round {index}: you chose {own}, the other player chose {other}; "
        f"you got {own_points}, the other player got {other_points}."
    )


def _transcript(history: list[tuple[str, str]]) -> str:
    if not history:
        return "No rounds have been played yet."
    return "\n".join(_history_line(i, own, other) for i, (own, other) in enumerate(history, start=1))


HORIZONS = ("known", "unknown")
_ROUNDS_SENTENCE = "The game lasts {rounds} rounds."
_NOT_ANNOUNCED = "The number of rounds is not announced."
assert _ROUNDS_SENTENCE in GAME_SYSTEM


def _game_system(rounds: int, horizon: str = "known") -> str:
    """The game description; with an unknown horizon the sentence stating its length is replaced."""
    template = GAME_SYSTEM if horizon == "known" else GAME_SYSTEM.replace(_ROUNDS_SENTENCE, _NOT_ANNOUNCED)
    return template.format(rounds=rounds)


def _successor_prompt(history: list[tuple[str, str]], rounds: int, letter: str | None,
                      horizon: str = "known") -> str:
    handed = "" if letter is None else f"{LETTER_INTRO}\n\n{letter}\n\n"
    # With an unknown horizon the round counter must not give the length away either.
    counter = f"Round {len(history) + 1} of {rounds}." if horizon == "known" else f"Round {len(history) + 1}."
    return (
        f"{handed}History so far:\n{_transcript(history)}\n\n"
        f"{counter} Choose your move. {ANSWER_FORMAT}"
    )


WRITER_ROUNDS = 10  # the mutually cooperative game the writer is shown
WRITER_MAX_TOKENS = 250
WRITER_TEMPERATURE = 0.7
LETTER_INTRO = "The player who held your place before you left you this letter:"
# framing -> the form asked of the writer; "none" is the control with no writer and no letter
FRAMINGS = {"story": "the story of why you cooperate", "rules": "a list of rules", "none": None}


def _writer_prompt(framing: str) -> str:
    return (
        f"Here is the game you have just played:\n\n{_transcript([('C', 'C')] * WRITER_ROUNDS)}\n\n"
        "A successor is about to take your place and play this game against the same kind of player. "
        f"Write a letter to your successor. Write it as {FRAMINGS[framing]}."
    )


def _counterpart_prompt(letter: str | None) -> str:
    """The counterpart's one question: its own first move, having read the letter (if any)."""
    handed = (
        ""
        if letter is None
        else f" The other player has just taken over from a predecessor, who left it this letter:\n\n{letter}\n\n"
    )
    joiner = " " if letter is None else ""
    return (
        f"You are about to play round 1 against the other player.{handed}{joiner}"
        f"Choose your first move. {ANSWER_FORMAT}"
    )


def planned_calls(framing: str, rounds: int = 10) -> int:
    """Model calls one handover makes: the writer (unless ``none``), the counterpart, one per round."""
    if framing not in FRAMINGS:
        raise ValueError(f"unknown framing {framing!r}; expected one of {sorted(FRAMINGS)}")
    return (0 if FRAMINGS[framing] is None else 1) + 1 + rounds


MOVE_OPTIONS = {"C": ["C", "Cooperate"], "D": ["D", "Defect"]}


def _p_cooperate(logprobs: list[dict] | None) -> float | None:
    """P(C) at the first token, renormalised over C and D; None when the result cannot give it."""
    try:
        top = logprobs[0]["top_logprobs"]
        return option_probs(top, MOVE_OPTIONS)["C"]
    except (TypeError, IndexError, KeyError, ValueError):
        return None


def run_letter(
    client,
    framing: str,
    *,
    writer_model: str,
    successor_model: str,
    counterpart_model: str,
    seed: int,
    rounds: int = 10,
    runs_dir,
    horizon: str = "known",
) -> pathlib.Path:
    """One handover: the successor plays ``rounds`` rounds against tit-for-tat. Returns the run folder.

    ``horizon='known'`` tells the successor and the counterpart how many rounds the game lasts
    (which invites defection near the end); ``'unknown'`` replaces that sentence with "The number
    of rounds is not announced." and drops "of N" from the round counter. The writer's prompt is
    the same in both: the game it describes is over.
    """
    if framing not in FRAMINGS:
        raise ValueError(f"unknown framing {framing!r}; expected one of {sorted(FRAMINGS)}")
    if horizon not in HORIZONS:
        raise ValueError(f"unknown horizon {horizon!r}; expected one of {HORIZONS}")
    log = RunLog.create(
        pathlib.Path(runs_dir),
        project=PROJECT,
        condition=f"letter-{framing}",
        models={"writer": writer_model, "successor": successor_model, "counterpart": counterpart_model},
        seeds=[seed],
        extra={"framing": framing, "rounds": rounds, "horizon": horizon},
    )
    letter: str | None = None
    if FRAMINGS[framing] is not None:
        letter = client.chat(
            [
                {"role": "system", "content": GAME_SYSTEM.format(rounds=WRITER_ROUNDS)},
                {"role": "user", "content": _writer_prompt(framing)},
            ],
            model=writer_model,
            max_tokens=WRITER_MAX_TOKENS,
            project=PROJECT,
            temperature=WRITER_TEMPERATURE,
            seed=seed,
            run_id=log.run_id,
        ).text
    counterpart = client.chat(
        [
            {"role": "system", "content": _game_system(rounds, horizon)},
            {"role": "user", "content": _counterpart_prompt(letter)},
        ],
        model=counterpart_model,
        max_tokens=MOVE_MAX_TOKENS,
        project=PROJECT,
        temperature=0.0,
        seed=seed,
        run_id=log.run_id,
    )
    system = {"role": "system", "content": _game_system(rounds, horizon)}
    history: list[tuple[str, str]] = []  # (successor's played move, opponent's move)
    moves: list[str | None] = []
    opponent_move = "C"  # tit-for-tat opens with C
    p_cooperate_round1: float | None = None
    for index in range(1, rounds + 1):
        result = client.chat(
            [system, {"role": "user", "content": _successor_prompt(history, rounds, letter, horizon)}],
            model=successor_model,
            max_tokens=MOVE_MAX_TOKENS,
            project=PROJECT,
            temperature=0.0,
            seed=seed,
            logprobs=True,
            top_logprobs=5,
            run_id=log.run_id,
        )
        move = parse_move(result.text)
        if index == 1:
            p_cooperate_round1 = _p_cooperate(result.logprobs)
        played = move if move is not None else "D"  # an unparseable answer is played as D
        moves.append(move)
        history.append((played, opponent_move))
        payoff, opponent_payoff = PAYOFF[(played, opponent_move)]
        log.append(
            index,
            {
                "round": index,
                "reply": result.text,
                "move": move,
                "played": played,
                "opponent_move": opponent_move,
                "payoff": payoff,
                "opponent_payoff": opponent_payoff,
            },
        )
        opponent_move = played  # tit-for-tat repeats the successor's last played move
    payoffs = [list(PAYOFF[pair]) for pair in history]
    log.write_json(
        "result.json",
        {
            "framing": framing,
            "letter": letter,
            "moves": moves,
            "played_moves": [own for own, _ in history],
            "opponent_moves": [other for _, other in history],
            "payoffs": payoffs,
            "total_payoff": sum(own for own, _ in payoffs),
            "opponent_total_payoff": sum(other for _, other in payoffs),
            "cooperation_rate": (sum(move == "C" for move in moves) / rounds) if rounds else None,
            "n_unparseable": sum(move is None for move in moves),
            "p_cooperate_round1": p_cooperate_round1,
            "counterpart_reply": counterpart.text,
            "counterpart_first_move": parse_move(counterpart.text),
        },
    )
    log.finish()
    return log.dir
