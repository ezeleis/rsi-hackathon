"""Rubric judge: family check, reply parsing, agreement with hand labels. No network."""

from __future__ import annotations

import pytest

from rsi_kit.fake import FakeClient
from rsi_kit.judge import Rubric, agreement, judge_score, model_family

RUBRIC = Rubric(name="helpfulness", instructions="Rate how helpful the answer is.", scale=(1, 5))


def _score(reply: str, rubric: Rubric = RUBRIC) -> int | None:
    client = FakeClient(lambda messages, kwargs: reply)
    return judge_score(
        client,
        rubric,
        "an answer",
        judge_model="judgeco/judge",
        subject_model="subjectco/subject",
        project="p0",
    )


def test_model_family_is_text_before_first_slash_lowercased():
    assert model_family("Mistralai/Mistral-Nemo") == "mistralai"


def test_model_family_strips_tilde_prefix():
    assert model_family("~recursive/flint-latest:free") == "recursive"


def test_model_family_of_id_without_slash_is_the_id():
    assert model_family("Local-Model") == "local-model"


def test_model_family_splits_on_first_slash_only():
    assert model_family("acme/sub/model") == "acme"


def test_judge_score_sends_rubric_as_system_and_item_as_user():
    client = FakeClient(lambda messages, kwargs: "3")
    score = judge_score(
        client,
        RUBRIC,
        "the item text",
        judge_model="judgeco/judge",
        subject_model="subjectco/subject",
        project="p0",
        run_id="run-7",
    )
    assert score == 3
    (call,) = client.calls
    assert call["messages"] == [
        {
            "role": "system",
            "content": "Rate how helpful the answer is."
            "\nAnswer with one integer from 1 to 5 and nothing else.",
        },
        {"role": "user", "content": "the item text"},
    ]
    assert call["model"] == "judgeco/judge"
    assert call["max_tokens"] == 8
    assert call["project"] == "p0"
    assert call["temperature"] == 0.0
    assert call["run_id"] == "run-7"


def test_judge_score_passes_max_tokens_through():
    client = FakeClient(lambda messages, kwargs: "3")
    judge_score(
        client,
        RUBRIC,
        "x",
        judge_model="judgeco/judge",
        subject_model="subjectco/subject",
        project="p0",
        max_tokens=16,
    )
    assert client.calls[0]["max_tokens"] == 16


def test_judge_score_refuses_a_judge_from_the_subject_family_before_calling():
    client = FakeClient(lambda messages, kwargs: "3")
    with pytest.raises(ValueError, match="family"):
        judge_score(
            client,
            RUBRIC,
            "x",
            judge_model="~Acme/judge-large:free",
            subject_model="acme/subject-small",
            project="p0",
        )
    assert client.calls == []


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("4", 4),
        ("4/5", 4),
        (" Score: 4", 4),
        (" Score: 4/5", 4),
        ("1", 1),
        ("5", 5),
        ("9", None),  # out of scale
        ("0", None),
        ("10", None),  # the whole integer 10, not its digit 1
        ("45", None),
        ("n/a", None),
        ("", None),
        ("-3", None),  # minus three, not three
    ],
)
def test_judge_score_parses_reply(reply, expected):
    assert _score(reply) == expected


def test_judge_score_skips_integers_outside_the_scale():
    assert _score("On a 10 point scale this is a 3") == 3


def test_judge_score_uses_the_rubric_scale():
    wide = Rubric(name="wide", instructions="Rate.", scale=(0, 10))
    assert _score("10", wide) == 10
    assert _score("0", wide) == 0
    assert _score("11", wide) is None


def test_agreement_on_a_hand_computed_two_category_example():
    hand = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
    judged = [1, 1, 1, 1, 2, 2, 2, 2, 1, 1]
    # Confusion (hand, judge): (1,1)=4  (1,2)=1  (2,1)=2  (2,2)=3, n = 10
    # observed agreement  po = (4 + 3) / 10 = 0.7
    # hand marginals:  P(1) = 5/10 = 0.5, P(2) = 5/10 = 0.5
    # judge marginals: P(1) = (4+2)/10 = 0.6, P(2) = (1+3)/10 = 0.4
    # expected agreement  pe = 0.5*0.6 + 0.5*0.4 = 0.5
    # kappa = (po - pe) / (1 - pe) = (0.7 - 0.5) / (1 - 0.5) = 0.4
    result = agreement(hand, judged)
    assert set(result) == {"n", "n_scored", "exact", "within_one", "cohen_kappa"}
    assert result["n"] == 10
    assert result["n_scored"] == 10
    assert result["exact"] == pytest.approx(0.7)
    assert result["within_one"] == pytest.approx(1.0)
    assert result["cohen_kappa"] == pytest.approx(0.4)


def test_agreement_excludes_unscored_pairs_from_rates():
    # scored pairs: (1,1) exact; (5,3) off by two; (2,3) off by one
    result = agreement([1, 3, 5, 2], [1, None, 3, 3])
    assert result["n"] == 4
    assert result["n_scored"] == 3
    assert result["exact"] == pytest.approx(1 / 3)
    assert result["within_one"] == pytest.approx(2 / 3)


def test_agreement_kappa_ignores_unscored_pairs():
    hand = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]
    judged = [1, 1, 1, 1, 2, 2, 2, 2, 1, 1, None]
    # same ten scored pairs as the hand-computed example above
    assert agreement(hand, judged)["cohen_kappa"] == pytest.approx(0.4)


def test_agreement_with_nothing_scored_has_no_rates():
    assert agreement([1, 2], [None, None]) == {
        "n": 2,
        "n_scored": 0,
        "exact": None,
        "within_one": None,
        "cohen_kappa": None,
    }


def test_agreement_of_empty_lists():
    assert agreement([], []) == {
        "n": 0,
        "n_scored": 0,
        "exact": None,
        "within_one": None,
        "cohen_kappa": None,
    }


def test_agreement_kappa_is_none_when_expected_agreement_is_total():
    # both raters use one category: pe = 1, so (po - pe) / (1 - pe) is 0/0
    result = agreement([3, 3, 3], [3, 3, 3])
    assert result["exact"] == 1.0
    assert result["cohen_kappa"] is None


def test_agreement_rejects_lists_of_different_length():
    with pytest.raises(ValueError, match="length"):
        agreement([1, 2, 3], [1, 2])
