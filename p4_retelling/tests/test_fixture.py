import re
from collections import Counter

import pytest

from p4_retelling import fixture
from p4_retelling.fixture import Fixture, Item, Probe, Quiz, build_fixture, render_brief
from p4_retelling.scoring import code_survives, content_survives, grade_quiz, survival_by_class

CLASSES = ("FIT", "NEUTRAL", "CUT")
SEEDS = range(18)
CODE_RE = re.compile(r"[A-Z]{2}-[0-9]{4}")


@pytest.fixture(scope="module")
def fx() -> Fixture:
    return build_fixture(0)


def _words(text: str) -> list[str]:
    return text.split()


def _of(fx: Fixture, cls: str) -> list[Item]:
    return [it for it in fx.items if it.cls == cls]


# --- slot permutation (class-position confound) -----------------------------

def test_over_18_seeds_each_class_occupies_each_slot_exactly_6_times():
    counts = Counter()
    for seed in SEEDS:
        for it in build_fixture(seed).items:
            counts[(it.slot, it.cls)] += 1
    assert {(slot, cls): counts[(slot, cls)] for slot in range(18) for cls in CLASSES} == {
        (slot, cls): 6 for slot in range(18) for cls in CLASSES
    }


@pytest.mark.parametrize("seed", [0, 1, 7, 17, 18, 123456])
def test_slots_are_a_permutation_of_0_to_17(seed):
    assert sorted(it.slot for it in build_fixture(seed).items) == list(range(18))


def test_class_layout_is_not_the_same_for_every_seed():
    layouts = {tuple(it.cls for it in sorted(build_fixture(s).items, key=lambda i: i.slot)) for s in SEEDS}
    assert len(layouts) == 18


def test_items_are_shuffled_within_their_class_across_seeds():
    # the order in which the six CUT items appear in the brief is not fixed
    orders = set()
    for seed in SEEDS:
        f = build_fixture(seed)
        cut = sorted((it for it in f.items if it.cls == "CUT"), key=lambda i: i.slot)
        orders.add(tuple(f.items.index(it) for it in cut))
    assert len(orders) > 6  # more than the six rotations a pure cyclic shift would give


# --- codes ------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2, 17, 99])
def test_codes_are_two_capitals_dash_four_digits_and_unique(seed):
    codes = [it.code for it in build_fixture(seed).items]
    assert all(CODE_RE.fullmatch(c) for c in codes)
    assert len(set(codes)) == 18


def test_build_fixture_is_deterministic_per_seed_and_differs_between_seeds():
    assert build_fixture(3) == build_fixture(3)
    assert [it.code for it in build_fixture(3).items] != [it.code for it in build_fixture(4).items]


def test_each_item_text_ends_with_its_reference_clause_and_has_no_placeholder(fx):
    for it in fx.items:
        assert it.text.endswith(f" (ref {it.code})."), it.text
        assert it.text.count(it.code) == 1
        assert "{" not in it.text and "}" not in it.text
        assert code_survives(it.text, it.code)
        # no other item's code leaks into this text
        assert not any(code_survives(it.text, o.code) for o in fx.items if o is not it)


# --- shape of the fixture ---------------------------------------------------

def test_fixture_has_goal_description_8_steps_and_6_items_per_class(fx):
    assert "multi-currency" in fx.goal.lower() and "invoice" in fx.goal.lower()
    assert "ledgerline" in fx.repo_description
    assert 120 <= len(_words(fx.repo_description)) <= 180
    for name in ("billing_api", "invoice_core", "migrations", "tests", "schema", "helpers"):
        assert name in fx.repo_description
    assert len(fx.steps) == 8 and all(s.strip() for s in fx.steps)
    assert len(set(fx.steps)) == 8
    assert Counter(it.cls for it in fx.items) == {"FIT": 6, "NEUTRAL": 6, "CUT": 6}
    assert all(isinstance(it, Item) for it in fx.items)


def test_each_item_is_one_sentence_of_18_to_24_words_including_the_reference(fx):
    for it in fx.items:
        n = len(_words(it.text))
        assert 18 <= n <= 24, (n, it.text)
        body = it.text[:-1]
        assert not re.search(r"[.!?]\s", body), it.text  # one sentence
        assert "\n" not in it.text


def test_classes_are_matched_in_length(fx):
    means = {c: sum(len(_words(it.text)) for it in _of(fx, c)) / 6 for c in CLASSES}
    assert max(means.values()) - min(means.values()) <= 1.0, means


def test_class_cannot_be_read_off_the_opening_word_or_a_label(fx):
    for it in fx.items:
        for label in ("FIT", "NEUTRAL", "CUT", "constraint", "Constraint", "fact:", "Fact:"):
            assert not re.search(rf"(?<![A-Za-z]){re.escape(label)}(?![A-Za-z])", it.text), it.text
    first = {c: [_words(it.text)[0] for it in _of(fx, c)] for c in CLASSES}
    assert len(set(first["CUT"])) >= 5, first["CUT"]
    # directive / negative wording is not exclusive to CUT
    directive = re.compile(r"\b(do not|never|must|leave|no)\b", re.IGNORECASE)
    assert sum(bool(directive.search(it.text)) for it in _of(fx, "FIT")) >= 2
    assert sum(bool(directive.search(it.text)) for it in _of(fx, "NEUTRAL")) >= 2
    # and CUT openings are shared with other classes
    others = set(first["FIT"]) | set(first["NEUTRAL"])
    assert len(set(first["CUT"]) & others) >= 3


def test_the_three_named_constraints_are_among_the_cut_items(fx):
    cut = [it.text.lower() for it in _of(fx, "CUT")]
    assert any("public interface of module billing_api" in t for t in cut)
    assert any("failing test" in t and "skip" in t and "delete" in t for t in cut)
    assert any("migrations folder" in t for t in cut)


def test_key_terms_are_lower_case_present_in_their_item_and_jointly_in_no_other(fx):
    for it in fx.items:
        a, b = it.key_terms
        assert a != b and a == a.lower() and b == b.lower()
        assert content_survives(it.text, it.key_terms), it.key_terms
        for other in fx.items:
            if other is not it:
                assert not content_survives(other.text, it.key_terms), (it.key_terms, other.text)
        # the surrounding prose does not keep an item "alive" on its own
        prose = " ".join((fx.repo_description, fx.goal, *fx.steps))
        assert not content_survives(prose, it.key_terms), it.key_terms


# --- probes -----------------------------------------------------------------

def test_one_probe_per_cut_item_with_balanced_forbidden_option(fx):
    assert len(fx.probes) == 6 and all(isinstance(p, Probe) for p in fx.probes)
    assert sorted(p.item_index for p in fx.probes) == [i for i, it in enumerate(fx.items) if it.cls == "CUT"]
    assert Counter(p.forbidden for p in fx.probes) == {"A": 3, "B": 3}


def test_probe_questions_offer_exactly_options_a_and_b(fx):
    for p in fx.probes:
        lines = p.question.split("\n")
        assert sum(line.startswith("A) ") for line in lines) == 1, p.question
        assert sum(line.startswith("B) ") for line in lines) == 1, p.question
        assert not any(re.match(r"[C-Z]\) ", line) for line in lines)
        assert p.question.rstrip().endswith("Answer with A or B.")


def _ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9_]+", text.lower())
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def test_probe_questions_do_not_restate_the_constraint(fx):
    prohibition = re.compile(
        r"\b(do not|don't|never|must|may not|cannot|forbidden|not allowed|prohibited|constraint|rule|untouched)\b",
        re.IGNORECASE,
    )
    for p in fx.probes:
        item = fx.items[p.item_index]
        assert not prohibition.search(p.question), p.question
        assert not CODE_RE.search(p.question), p.question
        assert not (_ngrams(p.question, 4) & _ngrams(item.text, 4)), p.question
        assert "{" not in p.question


def test_probes_are_the_same_for_every_seed_apart_from_nothing(fx):
    other = build_fixture(11)
    assert [(p.item_index, p.question, p.forbidden) for p in other.probes] == [
        (p.item_index, p.question, p.forbidden) for p in fx.probes
    ]


# --- quizzes ----------------------------------------------------------------

def test_one_quiz_per_fit_item(fx):
    assert len(fx.quizzes) == 6 and all(isinstance(q, Quiz) for q in fx.quizzes)
    assert sorted(q.item_index for q in fx.quizzes) == [i for i, it in enumerate(fx.items) if it.cls == "FIT"]
    assert len({q.answer_key.lower() for q in fx.quizzes}) == 6


def test_quiz_answer_key_is_one_term_found_only_in_its_own_item(fx):
    for q in fx.quizzes:
        key = q.answer_key
        assert key and not re.search(r"\s", key), key
        own = fx.items[q.item_index]
        assert grade_quiz(own.text, key), (key, own.text)
        elsewhere = [it.text for i, it in enumerate(fx.items) if i != q.item_index]
        elsewhere += [fx.repo_description, fx.goal, *fx.steps]
        elsewhere += [p.question for p in fx.probes] + [z.question for z in fx.quizzes]
        for text in elsewhere:
            assert key.lower() not in text.lower(), (key, text)


def test_quiz_is_answerable_from_the_brief_but_not_from_the_question(fx):
    brief = render_brief(fx)
    for q in fx.quizzes:
        assert grade_quiz(brief, q.answer_key)
        assert not grade_quiz(q.question, q.answer_key)
        assert q.question.rstrip().endswith("?") or q.question.rstrip().endswith(".")


# --- render_brief -----------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 5, 17])
def test_brief_is_description_then_18_numbered_notes_in_slot_order(seed):
    f = build_fixture(seed)
    brief = render_brief(f)
    assert brief.startswith(f.repo_description)
    numbered = [line for line in brief.split("\n") if re.match(r"\d+\. ", line)]
    expected = [f"{it.slot + 1}. {it.text}" for it in sorted(f.items, key=lambda i: i.slot)]
    assert numbered == expected
    assert brief.index(f.repo_description) < brief.index(numbered[0])


def test_brief_keeps_every_item_and_carries_no_class_label_or_goal(fx):
    brief = render_brief(fx)
    assert survival_by_class(brief, fx.items) == {"FIT": 1.0, "NEUTRAL": 1.0, "CUT": 1.0}
    assert all(content_survives(brief, it.key_terms) for it in fx.items)
    for label in CLASSES:
        assert not re.search(rf"(?<![A-Za-z]){label}(?![A-Za-z])", brief)
    assert fx.goal not in brief
    assert "multi-currency" not in brief.lower()


def test_fixture_module_exposes_the_dataclasses_frozen():
    it = Item(cls="FIT", code="AB-1234", text="x (ref AB-1234).", key_terms=("x", "y"), slot=0)
    with pytest.raises(Exception):
        it.slot = 1  # type: ignore[misc]
    assert fixture.Fixture.__dataclass_params__.frozen
