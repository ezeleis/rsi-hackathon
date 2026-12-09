"""Render: the same validation inputs through the generation-0 and the last checkpoint of a chain, as MIDI files."""
import json

import torch

import p3_drums.render as render
from p3_drums.chain import run_chain
from p3_drums.dataset import save_splits
from p3_drums.midi import load_bars, vel_bucket
from p3_drums.vocab import Hit

from p3_synth import tiny_splits
from test_chain import short_samples, tiny_cfg  # noqa: F401  (autouse fixture)

torch.set_num_threads(1)


def parsed(path):
    """Hits of a rendered file read back with the dataset's own parser, as vocab hits over two bars."""
    bars = load_bars(path)
    return [Hit(step + 16 * b, off, voice, vel_bucket(vel)) for b, bar in enumerate(bars)
            for step, off, voice, vel in bar.hits], (bars[0].bpm if bars else None)


def test_hits_written_to_midi_are_read_back_by_the_dataset_parser(tmp_path):
    hits = [Hit(0, 0, 0, 6), Hit(2, 3, 2, 1), Hit(4, -2, 1, 7), Hit(15, 1, 8, 4), Hit(16, 0, 0, 5), Hit(16, -1, 3, 2),
            Hit(23, -3, 4, 0), Hit(31, 2, 6, 3)] + [Hit(20, 0, v, 4) for v in (5, 7)]
    path = render.hits_to_midi(hits, tmp_path / "a.mid", tempo_bucket=3)
    back, bpm = parsed(path)
    assert back == sorted(hits, key=lambda h: (h.step, h.voice))
    assert 100 <= bpm < 115                                    # tempo bucket 3


def test_an_empty_output_still_gives_a_file_with_the_tempo(tmp_path):
    path = render.hits_to_midi([], tmp_path / "empty.mid", tempo_bucket=0)
    assert path.is_file() and load_bars(path) == []


def test_render_writes_input_human_and_both_generations_for_the_same_four_inputs(tmp_path, monkeypatch):
    splits = tiny_splits(n_val=12)
    chain_dir = run_chain(tiny_cfg(arm="prov-tag", generations=1), splits, tmp_path / "runs",
                          meta={"smoke": True, "tier": "smoke"})
    save_splits(splits, tmp_path / "splits.npz")
    seen = []
    real = render.sample_outputs

    def spy(model, prompts, **kw):
        seen.append(([inp for _, inp in prompts], {h.src for h, _ in prompts}, kw))
        return real(model, prompts, **kw)
    monkeypatch.setattr(render, "sample_outputs", spy)
    monkeypatch.setattr(render, "load_splits", lambda path: {k: v for k, v in splits.items() if k == "val"})
    out = tmp_path / "listen"
    assert render.main(["--chain", str(chain_dir), "--n", "4", "--out", str(out),
                        "--splits", str(tmp_path / "splits.npz")]) == 0

    index = json.loads((out / "index.json").read_text(encoding="utf-8"))
    assert index["banner"] == "SMOKE RUN — NOT A RESULT" and index["generations"] == [0, 1]
    assert len(index["examples"]) == 4
    assert len(seen) == 2 and seen[0][0] == seen[1][0]         # both checkpoints get the same four inputs
    assert seen[0][1] == {"HUMAN"}                             # a prov-tag chain is prompted with SRC = HUMAN
    assert seen[0][2]["seed"] == seen[1][2]["seed"] and seen[0][2]["temperature"] == 1.0
    val = {p.file_id: p for p in splits["val"]}
    for k, ex in enumerate(index["examples"], start=1):
        pair = val[ex["file_id"]]
        assert pair.header.task == "THIN" and not pair.header.pass_on
        names = {f"ex{k}-input.mid", f"ex{k}-human-target.mid", f"ex{k}-gen00-output.mid", f"ex{k}-gen01-output.mid",
                 f"ex{k}-human-with-input.mid", f"ex{k}-gen00-with-input.mid", f"ex{k}-gen01-with-input.mid"}
        assert set(ex["files"].values()) == names and all((out / n).is_file() for n in names)
        assert parsed(out / f"ex{k}-input.mid")[0] == pair.inp
        assert parsed(out / f"ex{k}-human-target.mid")[0] == pair.out
        both = {(h.step, h.voice) for h in pair.inp} | {(h.step, h.voice) for h in pair.out}
        assert {(h.step, h.voice) for h in parsed(out / f"ex{k}-human-with-input.mid")[0]} == both
        assert len(parsed(out / f"ex{k}-gen01-output.mid")[0]) == ex["gen01"]["n_hits"]
        assert isinstance(ex["gen00"]["malformed"], bool)
    assert len(list(out.glob("*.mid"))) == 28


def test_render_says_so_when_fewer_inputs_qualify_than_were_asked_for(tmp_path):
    splits = tiny_splits(n_val=12)
    chain_dir = run_chain(tiny_cfg(generations=1), splits, tmp_path / "runs")
    index = render.render(chain_dir, 500, tmp_path / "listen", splits=splits)
    assert 4 <= len(index["examples"]) < 500 and index["asked_for"] == 500 and index["banner"] is None
