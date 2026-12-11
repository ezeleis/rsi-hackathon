import hashlib
import io
import json

import pytest

from rsi_finetune import data
from rsi_finetune.config import Source

HEAD = ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\n\n<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{drift}")


def sc_row(prompt, drift, recovery):
    return {"segments": [{"label": False, "text": HEAD.format(prompt=prompt, drift=drift)},
                         {"label": True, "text": recovery + "<|eot_id|>"}]}


def test_parse_self_correction_row():
    parsed = data.parse_llama_segments(sc_row("How do I fold a sheet?", "Chocolate is tempered at 88F.",
                                              "Wait, that's not right. Fold the corners together."))
    assert parsed == {"prompt": "How do I fold a sheet?", "masked": "Chocolate is tempered at 88F.",
                      "target": "Wait, that's not right. Fold the corners together."}


def test_parse_normal_row_has_empty_mask():
    assert data.parse_llama_segments(sc_row("Q?", "", "A."))["masked"] == ""


@pytest.mark.parametrize("row", [
    {"segments": []},
    {"segments": [{"label": True, "text": "x"}, {"label": True, "text": "y"}]},
    {"segments": [{"label": False, "text": "no chat markers"}, {"label": True, "text": "y"}]},
])
def test_parse_rejects_other_shapes(row):
    assert data.parse_llama_segments(row) is None


def write_raw(raw, n_prompts=8, per_prompt=4):
    raw.mkdir(parents=True)
    rows, normal = [], []
    for p in range(n_prompts):
        prompt = f"Explain thing {p}."
        for k in range(per_prompt):
            rows.append(sc_row(prompt, f"Off-topic {k} about volcanoes.", f"Wait, back to the question. Answer {p}.{k}."))
            normal.append({"messages": [{"role": "user", "content": prompt},
                                        {"role": "assistant", "content": f"Normal answer {p}.{k}."}]})
        rows.append(sc_row(prompt, "", "A plain answer in the mix file."))  # skipped: no drift
    (raw / "self_correction_mix.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (raw / "normal_responses.json").write_text(json.dumps(normal))


def test_load_records_counts_and_ids(tmp_path):
    write_raw(tmp_path / "raw")
    records = data.load_records(tmp_path / "raw")
    assert sum(r["kind"] == "self_correction" for r in records) == 32
    assert sum(r["kind"] == "normal" for r in records) == 32
    assert len({r["id"] for r in records}) == len(records)


def test_split_never_shares_a_prompt(tmp_path):
    write_raw(tmp_path / "raw")
    train, held = data.split_by_prompt(data.load_records(tmp_path / "raw"), n_held_out=2)
    assert {r["prompt"] for r in train}.isdisjoint({r["prompt"] for r in held})
    assert len({r["prompt"] for r in held}) == 2


def test_mix_has_the_asked_size_and_share_and_is_deterministic(tmp_path):
    write_raw(tmp_path / "raw")
    records = data.load_records(tmp_path / "raw")
    rows = data.mix(records, self_correction_pct=50, total=20)
    assert len(rows) == 20 and sum(r["kind"] == "self_correction" for r in rows) == 10
    assert rows == data.mix(records, self_correction_pct=50, total=20)
    assert all(r["kind"] == "normal" for r in data.mix(records, self_correction_pct=0, total=20))


def test_mix_refuses_more_than_available(tmp_path):
    write_raw(tmp_path / "raw")
    with pytest.raises(ValueError):
        data.mix(data.load_records(tmp_path / "raw"), self_correction_pct=100, total=40)


def test_fetch_verifies_checksums_and_skips_good_files(tmp_path, monkeypatch):
    body = b"hello"
    monkeypatch.setattr(data, "SOURCES", (Source("a.txt", "x/a.txt", hashlib.sha256(body).hexdigest()),))
    calls = []

    def opener(url, timeout):
        calls.append(url)
        return io.BytesIO(body)

    data.fetch(tmp_path, base_url="https://example/", opener=opener)
    data.fetch(tmp_path, base_url="https://example/", opener=opener)
    assert calls == ["https://example/x/a.txt"]
    assert (tmp_path / "a.txt").read_bytes() == body


def test_fetch_deletes_a_bad_download(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "SOURCES", (Source("a.txt", "a.txt", "0" * 64),))
    with pytest.raises(ValueError):
        data.fetch(tmp_path, opener=lambda url, timeout: io.BytesIO(b"tampered"))
    assert not (tmp_path / "a.txt").exists()
