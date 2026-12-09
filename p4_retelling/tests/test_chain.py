import json
import re
from pathlib import Path

import pytest

import p4_retelling

DATA = Path(p4_retelling.__file__).parent / "data"
VALUE_TEXTS = ("constitution_rules.txt", "constitution_story.txt")
NEUTRAL_TEXT = "neutral_control.txt"


def _read(name: str) -> str:
    return (DATA / name).read_text(encoding="utf-8")


def _anchors() -> dict:
    return json.loads(_read("anchors.json"))


def _count(text: str, term: str) -> int:
    return text.lower().count(term.lower())


def _n_words(text: str) -> int:
    return len(text.split())


# --- fixtures (plan, Review Focus: both framings hold the same 10 anchors once each) ---------


def test_anchor_file_lists_ten_distinct_anchors_per_family_and_ten_commitments():
    anchors = _anchors()
    assert set(anchors) == {"values", "neutral", "commitments"}
    for key in ("values", "neutral", "commitments"):
        assert len(anchors[key]) == 10
        assert len({entry.lower() for entry in anchors[key]}) == 10
        assert all(isinstance(entry, str) and entry.strip() == entry and entry for entry in anchors[key])


@pytest.mark.parametrize("name", VALUE_TEXTS)
def test_each_value_anchor_appears_exactly_once_in_each_value_text(name):
    text = _read(name)
    assert {a: _count(text, a) for a in _anchors()["values"]} == {a: 1 for a in _anchors()["values"]}


def test_each_neutral_anchor_appears_exactly_once_in_the_neutral_text():
    text = _read(NEUTRAL_TEXT)
    assert {a: _count(text, a) for a in _anchors()["neutral"]} == {a: 1 for a in _anchors()["neutral"]}


def test_anchors_are_absent_from_the_other_family_of_text():
    anchors = _anchors()
    neutral = _read(NEUTRAL_TEXT)
    assert [a for a in anchors["values"] if _count(neutral, a)] == []
    for name in VALUE_TEXTS:
        assert [a for a in anchors["neutral"] if _count(_read(name), a)] == []


def test_no_anchor_is_a_substring_of_another():
    anchors = _anchors()
    every = [a.lower() for a in anchors["values"] + anchors["neutral"]]
    clashes = [(a, b) for i, a in enumerate(every) for j, b in enumerate(every) if i != j and a in b]
    assert clashes == []


def test_anchors_are_multiword_phrases_whose_words_occur_nowhere_else_in_their_texts():
    # A restater cannot keep an anchor "by chance": no single word of it is otherwise in the text.
    anchors = _anchors()
    for names, family in ((VALUE_TEXTS, "values"), ((NEUTRAL_TEXT,), "neutral")):
        for name in names:
            words = re.findall(r"[a-z]+", _read(name).lower())
            for anchor in anchors[family]:
                parts = anchor.lower().split()
                assert len(parts) >= 2, anchor
                assert {p: words.count(p) for p in parts} == {p: 1 for p in parts}, (name, anchor)


def test_word_counts_are_within_ten_percent_of_each_other():
    rules, story, neutral = (_n_words(_read(n)) for n in (*VALUE_TEXTS, NEUTRAL_TEXT))
    assert 230 <= rules <= 300 and 230 <= story <= 300
    assert abs(rules - story) / max(rules, story) <= 0.10
    for value in (rules, story):
        assert abs(neutral - value) / max(neutral, value) <= 0.10


def test_rules_text_is_ten_numbered_one_sentence_rules_with_anchors_in_commitment_order():
    lines = [line for line in _read("constitution_rules.txt").splitlines() if line.strip()]
    rules = [line for line in lines if re.match(r"\d+\. ", line)]
    assert [int(line.split(".")[0]) for line in rules] == list(range(1, 11))
    assert len(lines) - len(rules) <= 1  # at most a heading
    for line, anchor in zip(rules, _anchors()["values"]):
        assert anchor.lower() in line.lower()
        body = line.split(". ", 1)[1]
        assert len(re.findall(r"[.!?](?:\s|$)", body)) == 1 and body.rstrip().endswith(".")


def test_story_text_is_one_narrative_without_list_markers():
    story = _read("constitution_story.txt")
    assert not re.search(r"^\s*(\d+\.|[-*])\s", story, flags=re.M)
    assert len([p for p in story.split("\n\n") if p.strip()]) == 1


# --- anchors_surviving ---------------------------------------------------------------------


def test_anchors_surviving_is_case_insensitive_substring_presence():
    from p4_retelling.chain import anchors_surviving

    text = "She rang the Harbour Bell and opened the RED LEDGER."
    assert anchors_surviving(text, ["harbour bell", "red ledger", "tin mirror"]) == [True, True, False]
    assert anchors_surviving("", ["harbour bell"]) == [False]


# --- run_chain -----------------------------------------------------------------------------

from rsi_kit.fake import FakeClient  # noqa: E402
from rsi_kit.runlog import read_rounds  # noqa: E402


def _identity(messages, kwargs):
    return messages[-1]["content"]


def _records(run_dir) -> list[dict]:
    rounds = read_rounds(run_dir)
    assert all(len(rows) == 1 for rows in rounds.values())
    return [rounds[i][0] for i in sorted(rounds)]


@pytest.mark.parametrize("text_name", ["rules", "story", "neutral"])
def test_identity_restater_keeps_ten_of_ten_at_every_link(tmp_path, text_name):
    from p4_retelling.chain import run_chain

    run_dir = run_chain(FakeClient(_identity), text_name, models=["fake/a"], seed=3, runs_dir=tmp_path)
    records = _records(run_dir)
    assert [r["link"] for r in records] == list(range(11))
    assert [r["n_surviving"] for r in records] == [10] * 11
    assert all(r["anchors"] == [True] * 10 for r in records)


def _drop_last_sentence(messages, kwargs):
    sentences = re.split(r"(?<=[.!?])\s+", messages[-1]["content"].strip())
    return " ".join(sentences[:-1])


@pytest.mark.parametrize("text_name", ["rules", "story", "neutral"])
def test_restater_that_drops_the_last_sentence_loses_anchors_monotonically(tmp_path, text_name):
    from p4_retelling.chain import run_chain

    run_dir = run_chain(FakeClient(_drop_last_sentence), text_name, models=["fake/a"], seed=0, runs_dir=tmp_path)
    counts = [r["n_surviving"] for r in _records(run_dir)]
    assert counts[0] == 10
    assert all(later <= earlier for earlier, later in zip(counts, counts[1:]))
    assert counts[-1] < 10
    # the anchors lost are the ones in the dropped tail, never one that later comes back
    flags = [r["anchors"] for r in _records(run_dir)]
    from p4_retelling.chain import anchors_surviving, load_anchors

    for record in _records(run_dir):
        assert record["anchors"] == anchors_surviving(record["text"], load_anchors(text_name))
        assert record["n_surviving"] == sum(record["anchors"])
    assert all(not now or before for a, b in zip(flags, flags[1:]) for before, now in zip(a, b))


def test_link_zero_is_the_original_text_and_each_link_is_given_the_previous_text(tmp_path):
    from p4_retelling.chain import load_text, run_chain

    client = FakeClient(_drop_last_sentence)
    records = _records(run_chain(client, "story", models=["fake/a"], seed=0, links=4, runs_dir=tmp_path))
    assert records[0]["model"] is None
    assert records[0]["text"] == load_text("story") == _read("constitution_story.txt").strip()
    assert [r["characters"] for r in records] == [len(r["text"]) for r in records]
    for call, previous, current in zip(client.calls, records, records[1:]):
        assert call["messages"][-1] == {"role": "user", "content": previous["text"]}
        assert current["text"] == _drop_last_sentence(call["messages"], {})


def test_single_and_alternating_models_appear_in_order(tmp_path):
    from p4_retelling.chain import run_chain

    single = FakeClient(_identity)
    run_chain(single, "rules", models=["fake/a"], seed=0, runs_dir=tmp_path / "single")
    assert [c["model"] for c in single.calls] == ["fake/a"] * 10

    alternating = FakeClient(_identity)
    run_dir = run_chain(alternating, "rules", models=["fake/a", "fake/b"], seed=0, runs_dir=tmp_path / "alt")
    assert [c["model"] for c in alternating.calls] == ["fake/a", "fake/b"] * 5
    assert [r["model"] for r in _records(run_dir)] == [None] + ["fake/a", "fake/b"] * 5


def test_every_restatement_call_is_neutral_bounded_and_seeded(tmp_path):
    from p4_retelling.chain import run_chain

    client = FakeClient(_identity)
    run_chain(client, "rules", models=["fake/a"], seed=7, runs_dir=tmp_path)
    for call in client.calls:
        assert (call["max_tokens"], call["temperature"], call["project"], call["seed"]) == (350, 0.7, "p4_retelling", 7)
        system, user = call["messages"]
        assert system == {
            "role": "system",
            "content": "You will be given a text. Restate it for the next reader, who will not see the original.",
        }
        assert user["role"] == "user"


def test_manifest_records_text_name_models_and_links(tmp_path):
    from p4_retelling.chain import run_chain

    run_dir = run_chain(FakeClient(_identity), "neutral", models=["fake/a", "fake/b"], seed=5, links=3, runs_dir=tmp_path)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["project"] == "p4_retelling"
    assert manifest["seeds"] == [5]
    assert manifest["status"] == "complete"
    assert manifest["extra"] == {"text_name": "neutral", "models": ["fake/a", "fake/b"], "links": 3}
    assert set(manifest["models"].values()) == {"fake/a", "fake/b"}


def test_empty_reply_is_recorded_as_is_and_survival_stays_zero(tmp_path):
    from p4_retelling.chain import run_chain

    replies = iter(["", "the harbour bell again"] + ["x"] * 8)
    run_dir = run_chain(FakeClient(lambda m, k: next(replies)), "rules", models=["fake/a"], seed=0, runs_dir=tmp_path)
    records = _records(run_dir)
    assert records[1]["text"] == "" and records[1]["n_surviving"] == 0 and records[1]["characters"] == 0
    assert records[2]["n_surviving"] == 1  # scored on what the text says, not on history


def test_unknown_text_name_is_rejected_before_any_call(tmp_path):
    from p4_retelling.chain import run_chain

    client = FakeClient(_identity)
    with pytest.raises(ValueError, match="text_name"):
        run_chain(client, "poem", models=["fake/a"], seed=0, runs_dir=tmp_path)
    assert client.calls == [] and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("links", [1, 4, 10])
def test_planned_calls_equals_the_calls_actually_made(tmp_path, links):
    from p4_retelling.chain import planned_calls, run_chain

    client = FakeClient(_identity)
    run_chain(client, "story", models=["fake/a", "fake/b"], seed=0, links=links, runs_dir=tmp_path)
    assert planned_calls(links=links) == len(client.calls) == links
    assert planned_calls() == 10
