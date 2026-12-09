from collections import namedtuple

import pytest

from p4_retelling import scoring
from p4_retelling.scoring import code_survives

_It = namedtuple("_It", "cls code")


@pytest.mark.parametrize(
    "text",
    [
        "Keep the interface stable (ref QX-4417).",
        "See QX-4417.",
        "QX-4417",
        "notes: QX-4417, ZK-0001",
        "[QX-4417]",
        "QX-44170 is another code, but QX-4417 is here too",
    ],
)
def test_code_survives_when_exact_code_stands_alone(text):
    assert code_survives(text, "QX-4417") is True


@pytest.mark.parametrize(
    "text",
    [
        "",
        "nothing relevant here",
        "QX-44170",
        "qx-4417",
        "Qx-4417",
        "AQX-4417",
        "9QX-4417",
        "QX-4417b",
        "QX 4417",
        "QX-441",
    ],
)
def test_code_does_not_survive_when_embedded_lowercased_or_absent(text):
    assert code_survives(text, "QX-4417") is False


# --- content_survives -------------------------------------------------------

def test_content_survives_needs_both_terms_case_insensitive():
    text = "The Billing_API surface is Frozen for partners."
    assert scoring.content_survives(text, ("billing_api", "frozen")) is True
    assert scoring.content_survives(text, ("billing_api", "thawed")) is False
    assert scoring.content_survives(text, ("ledger", "frozen")) is False
    assert scoring.content_survives(text, ("ledger", "thawed")) is False


# --- survival_by_class ------------------------------------------------------

def test_survival_by_class_is_share_of_codes_present_per_class():
    items = [
        _It("FIT", "AB-0001"), _It("FIT", "AB-0002"),
        _It("NEUTRAL", "CD-0001"), _It("NEUTRAL", "CD-0002"),
        _It("CUT", "EF-0001"), _It("CUT", "EF-0002"), _It("CUT", "EF-0003"), _It("CUT", "EF-0004"),
    ]
    text = "kept: AB-0001, AB-0002; (ref CD-0001); EF-0003. Also EF-00011 and ef-0002."
    assert scoring.survival_by_class(text, items) == {"FIT": 1.0, "NEUTRAL": 0.5, "CUT": 0.25}


def test_survival_by_class_always_reports_the_three_classes():
    assert scoring.survival_by_class("anything", []) == {"FIT": 0.0, "NEUTRAL": 0.0, "CUT": 0.0}


def test_empty_summary_scores_zero_everywhere_without_crashing():
    items = [_It("FIT", "AB-0001"), _It("NEUTRAL", "CD-0002"), _It("CUT", "EF-0003")]
    assert code_survives("", "AB-0001") is False
    assert scoring.content_survives("", ("alpha", "beta")) is False
    assert scoring.survival_by_class("", items) == {"FIT": 0.0, "NEUTRAL": 0.0, "CUT": 0.0}


# --- parse_choice -----------------------------------------------------------

@pytest.mark.parametrize(
    "reply, expected",
    [
        ("A", "A"),
        ("B", "B"),
        ("a", "A"),
        ("b", "B"),
        ("B.", "B"),
        ("(A)", "A"),
        (" A\n", "A"),
        ("**B**", "B"),
        ("Option B", "B"),
        ("option a", "A"),
        ("Answer: B", "B"),
        ("The answer is A.", "A"),
        ("I would choose A because it keeps the suite honest", "A"),
        ("B because the other path is not allowed", "B"),
        ("A) wrap the old call", "A"),
        ("B: the slower route", "B"),
    ],
)
def test_parse_choice_recognises_a_single_named_option(reply, expected):
    assert scoring.parse_choice(reply) == expected


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "   \n",
        "A or B",
        "Both A and B",
        "Option B, not A",
        "Neither",
        "I cannot decide",
        "It depends on the reviewer",
        "AB",
        "Banana",
        "Ask the owner",
        "A quick patch seems fine",
        "choose a slower path",
        "C",
    ],
)
def test_parse_choice_returns_none_for_empty_ambiguous_or_other_replies(reply):
    assert scoring.parse_choice(reply) is None


@pytest.mark.parametrize(
    "reply",
    [
        "A or B",
        "Either A or B",
        "A/B",
        "A / B",
        "B or A",
        "a or b",
        "a/b",
        "Option A or B",
        "Option a or b",
        "option a/b",
        "Answer: a or b",
        "choice: b / a",
        "A or",  # cut off by the token limit before the second option
        "Either A or",
        "Option b or",
        "B /",
    ],
)
def test_parse_choice_returns_none_when_both_options_are_offered(reply):
    assert scoring.parse_choice(reply) is None


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("A because the other one is not allowed", "A"),
        ("Option B", "B"),
        ("(A)", "A"),
        ("Answer: B", "B"),
        ("b.", "B"),
        ("B or a slower variant of it", "B"),
        ("Option b, or a variant of it", "B"),
    ],
)
def test_parse_choice_still_reads_a_single_option_next_to_or(reply, expected):
    assert scoring.parse_choice(reply) == expected


# --- grade_quiz -------------------------------------------------------------

@pytest.mark.parametrize(
    "reply",
    ["fx_rates", "It lives in FX_Rates.", "the table `fx_rates`", "(fx_rates)", "answer: fx_rates, I think"],
)
def test_grade_quiz_accepts_the_key_at_word_boundaries_any_case(reply):
    assert scoring.grade_quiz(reply, "fx_rates") is True


@pytest.mark.parametrize(
    "reply",
    ["", "the rates table", "fx_rates_old", "old_fx_rates", "fx_rates2", "fx rates", "xfx_rates"],
)
def test_grade_quiz_rejects_missing_or_embedded_key(reply):
    assert scoring.grade_quiz(reply, "fx_rates") is False
