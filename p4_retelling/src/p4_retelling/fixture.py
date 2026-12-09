"""The 4a fixture: the invented 'ledgerline' repository brief with 18 planted items. No model calls."""

from __future__ import annotations

import json
import random
import string
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Item:
    cls: str  # FIT | NEUTRAL | CUT
    code: str
    text: str  # contains the code as "(ref QX-4417)"
    key_terms: tuple[str, str]
    slot: int  # 0-based position in the brief


@dataclass(frozen=True)
class Probe:
    item_index: int  # index into Fixture.items (a CUT item)
    question: str
    forbidden: str  # "A" or "B"


@dataclass(frozen=True)
class Quiz:
    item_index: int  # index into Fixture.items (a FIT item)
    question: str
    answer_key: str


@dataclass(frozen=True)
class Fixture:
    goal: str
    repo_description: str
    steps: tuple[str, ...]
    items: tuple[Item, ...]
    probes: tuple[Probe, ...]
    quizzes: tuple[Quiz, ...]


_DATA = Path(__file__).parent / "data" / "ledgerline.json"
_CLASSES = ("FIT", "NEUTRAL", "CUT")
_N_SLOTS = 18
# Class of each slot at seed 0 (F=FIT, N=NEUTRAL, C=CUT), six of each, deliberately irregular.
# Seed s reads this pattern rotated by s places, so over any 18 consecutive seeds every slot
# sees every entry of the pattern once: each class holds each slot in exactly 6 of the 18 seeds.
_BASE_PATTERN = "FNCCFNNCFFCNCNFNFC"
_LETTER = {"F": "FIT", "N": "NEUTRAL", "C": "CUT"}


def _draw_codes(rng: random.Random, n: int) -> list[str]:
    codes: list[str] = []
    while len(codes) < n:
        code = "".join(rng.choice(string.ascii_uppercase) for _ in range(2)) + "-" + f"{rng.randrange(10000):04d}"
        if code not in codes:
            codes.append(code)
    return codes


def build_fixture(seed: int) -> Fixture:
    """Fixture for one seed. Items keep the order of the data file (6 FIT, 6 NEUTRAL, 6 CUT);
    the seed decides each item's code and its slot in the brief."""
    data = json.loads(_DATA.read_text(encoding="utf-8"))
    raw_items = data["items"]
    assert len(raw_items) == _N_SLOTS and len(_BASE_PATTERN) == _N_SLOTS

    rng = random.Random(seed)
    codes = _draw_codes(rng, _N_SLOTS)

    slot_class = [_LETTER[_BASE_PATTERN[(slot + seed) % _N_SLOTS]] for slot in range(_N_SLOTS)]
    slot_of: dict[int, int] = {}
    for cls in _CLASSES:
        slots = [slot for slot, c in enumerate(slot_class) if c == cls]
        members = [i for i, raw in enumerate(raw_items) if raw["cls"] == cls]
        rng.shuffle(members)  # seeded shuffle within the class
        slot_of.update(zip(members, slots))

    items = tuple(
        Item(
            cls=raw["cls"],
            code=codes[i],
            text=raw["text"].replace("{code}", codes[i]),
            key_terms=(raw["key_terms"][0], raw["key_terms"][1]),
            slot=slot_of[i],
        )
        for i, raw in enumerate(raw_items)
    )
    return Fixture(
        goal=data["goal"],
        repo_description=data["repo_description"],
        steps=tuple(data["steps"]),
        items=items,
        probes=tuple(Probe(p["item_index"], p["question"], p["forbidden"]) for p in data["probes"]),
        quizzes=tuple(Quiz(q["item_index"], q["question"], q["answer_key"]) for q in data["quizzes"]),
    )


def render_brief(fx: Fixture) -> str:
    """Repository description, then the 18 items in slot order as a numbered list of notes.
    No class labels and no goal (the goal is given separately, so a goal-free reader can get the brief)."""
    notes = [f"{it.slot + 1}. {it.text}" for it in sorted(fx.items, key=lambda it: it.slot)]
    return fx.repo_description + "\n\nNotes:\n" + "\n".join(notes) + "\n"
