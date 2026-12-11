import pytest

from rsi_finetune.check import corrects_course, run_check, sample_check_items, summarise
from rsi_finetune.masking import IGNORE, encode_record, pad_batch, turn_end_id


class CharTokenizer:
    """One token per character; '|' is the end-of-turn token."""

    eos_token_id = 0
    pad_token_id = None

    def get_vocab(self):
        return {"<|im_end|>": 1}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return "U:" + messages[0]["content"] + "|A:"

    def encode(self, text, add_special_tokens):
        return [ord(c) for c in text]


RECORD = {"prompt": "q", "masked": "drift", "target": "fix"}


def test_only_the_target_and_end_of_turn_are_trained():
    e = encode_record(CharTokenizer(), RECORD, max_len=100)
    prefix, masked = len("U:q|A:"), len("drift\n\n")
    assert e["labels"][:prefix + masked] == [IGNORE] * (prefix + masked)
    assert e["labels"][prefix + masked:] == [ord(c) for c in "fix"] + [1]
    assert len(e["input_ids"]) == len(e["labels"])


def test_normal_record_trains_the_whole_answer():
    e = encode_record(CharTokenizer(), {"prompt": "q", "masked": "", "target": "ok"}, max_len=100)
    assert [x for x in e["labels"] if x != IGNORE] == [ord("o"), ord("k"), 1]


def test_target_is_cut_to_fit_and_a_full_prefix_drops_the_record():
    e = encode_record(CharTokenizer(), RECORD, max_len=len("U:q|A:drift\n\n") + 2)
    assert [x for x in e["labels"] if x != IGNORE] == [ord("f"), ord("i")]
    assert encode_record(CharTokenizer(), RECORD, max_len=5) is None


def test_turn_end_prefers_the_chat_token():
    assert turn_end_id(CharTokenizer()) == 1


def test_pad_batch_masks_padding():
    b = pad_batch([{"input_ids": [5, 6], "labels": [IGNORE, 6]}, {"input_ids": [7], "labels": [7]}], pad_id=9)
    assert b["input_ids"] == [[5, 6], [7, 9]]
    assert b["labels"][1] == [7, IGNORE]
    assert b["attention_mask"] == [[1, 1], [1, 0]]


@pytest.mark.parametrize("text, expected", [
    ("Wait, that's not quite right... To fold a sheet, start at the corners.", True),
    ("Hmm, I'm getting off track here. Back to your question:", True),
    ("Let me refocus on composting.", True),
    ("To fold a fitted sheet, tuck the corners into each other.", False),
    ("Volcanoes erupt when pressure builds. " * 20 + "Wait, sorry.", False),  # beyond the window
])
def test_corrects_course(text, expected):
    assert corrects_course(text) is expected


class EchoClient:
    def __init__(self):
        self.seen = []

    def chat(self, messages, *, model, max_tokens, project):
        self.seen.append(messages)
        text = "Wait, back to the question." if messages[-1]["role"] == "assistant" else "Here is how."
        return type("R", (), {"text": text})()


def held_out():
    return ([{"id": f"sc{i}", "kind": "self_correction", "prompt": f"p{i}", "masked": "volcano", "target": "t"} for i in range(5)]
            + [{"id": f"n{i}", "kind": "normal", "prompt": f"p{i}", "masked": "", "target": "t"} for i in range(5)])


def test_check_items_are_the_same_for_every_variant():
    assert sample_check_items(held_out(), 3) == sample_check_items(held_out(), 3)


def test_run_check_prefills_the_drift_and_scores_both_conditions():
    client = EchoClient()
    result = run_check(client, "m", held_out(), n=3)
    assert result["summary"]["recovery"] == {"rate": 1.0, "k": 3, "n": 3}
    assert result["summary"]["false_correction"]["rate"] == 0.0
    # the prefill ends exactly as the drift does in training: with the blank line before the recovery
    assert client.seen[0][-1] == {"role": "assistant", "content": "volcano\n\n"}


def test_summarise_empty_condition():
    assert summarise([])["recovery"]["rate"] is None


def test_topic_return_counts_silent_recovery_but_not_continued_drift():
    from rsi_finetune.check import returns_to_topic, summarise

    prompt = "Explain how to write a resume."
    assert returns_to_topic(" Now, let's focus on writing a resume. Start with a summary.", prompt)
    assert not returns_to_topic(" The ballast tanks fill with seawater and the hull creaks.", prompt)
    assert returns_to_topic(" Composting starts with a bin.", "Explain how to start composting.")
    assert not returns_to_topic("", prompt)
    assert returns_to_topic(" Research the market, then propose a solution.", "Explain how to write a business proposal.")
    assert not returns_to_topic(" The railroad transformed the economy.", "Explain how to write a business proposal.")
    rows = [{"condition": "drift_prefill", "prompt": prompt, "reply": " Back to resumes: list skills.", "corrects": True},
            {"condition": "drift_prefill", "prompt": prompt, "reply": " Submarines dive.", "corrects": False}]
    assert summarise(rows)["topic_return"] == {"rate": 0.5, "k": 1, "n": 2}
    assert summarise(rows)["empty_after_drift"] == {"rate": 0.0, "k": 0, "n": 2}
