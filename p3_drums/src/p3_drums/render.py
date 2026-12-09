"""Render a chain for listening: the same validation THIN inputs through its generation-0 and last checkpoint.

    python -m p3_drums.render --chain <chain folder> --n 4 --out <dir> [--splits <file>] [--seed 0]

Per input: the player's part, the human target, and one sampled output of each checkpoint (temperature 1.0, the
same seed for both), each alone and together with the player's part. Only the validation split is read.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
from dataclasses import replace

import mido

from . import chain
from .dataset import load_splits
from .midi import STEPS_PER_BEAT, TEMPO_EDGES, pitch_to_voice, tempo_bucket, vel_bucket
from .sample import sample_outputs
from .sweep import chain_config
from .vocab import N_OFF, Hit

BANNER = "SMOKE RUN — NOT A RESULT"
TPB = 480
VOICE_PITCH = (36, 38, 42, 46, 43, 47, 50, 49, 51)          # one pitch per voice, from the dataset's own table
TEMPO_BPM = (60, 78, 92, 108, 122, 140, 165, 190)            # one tempo inside each TEMPO bucket
NOTE_TICKS = 30
assert all(pitch_to_voice(p) == v for v, p in enumerate(VOICE_PITCH))
assert all(tempo_bucket(b) == i for i, b in enumerate(TEMPO_BPM)) and len(TEMPO_BPM) == len(TEMPO_EDGES) + 1


def hits_to_midi(hits: list[Hit], path, tempo_bucket: int) -> pathlib.Path:
    """Write hits (steps 0..31 over two bars) as a format-0 MIDI file that ``midi.load_bars`` reads back.

    A hit sounds at (step + off / 7) sixteenths; velocity is the middle of its bucket. A hit before tick 0
    (step 0 with a negative offset) is moved to tick 0.
    """
    path = pathlib.Path(path)
    step_ticks = TPB // STEPS_PER_BEAT
    mid = mido.MidiFile(ticks_per_beat=TPB, type=0)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(TEMPO_BPM[tempo_bucket]), time=0))
    track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    events = []
    for h in hits:
        tick = max(0, round((h.step + h.off / N_OFF) * step_ticks))
        velocity = h.vel * 16 + 8
        assert vel_bucket(velocity) == h.vel
        events.append((tick, 1, VOICE_PITCH[h.voice], velocity))
        events.append((tick + NOTE_TICKS, 0, VOICE_PITCH[h.voice], 0))
    now = 0
    for tick, on, pitch, velocity in sorted(events):
        track.append(mido.Message("note_on" if on else "note_off", channel=9, note=pitch, velocity=velocity,
                                  time=tick - now))
        now = tick
    path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(path))
    return path


def _together(inp: list[Hit], out: list[Hit]) -> list[Hit]:
    """Player's part and added hits in one file; a (step, voice) that both have is written once (the player's)."""
    have = {(h.step, h.voice) for h in inp}
    return sorted(list(inp) + [h for h in out if (h.step, h.voice) not in have], key=lambda h: (h.step, h.voice))


def render(chain_dir, n: int, out_dir, *, splits: dict | None = None, splits_path=None, seed: int = 0) -> dict:
    chain_dir, out_dir = pathlib.Path(chain_dir), pathlib.Path(out_dir)
    manifest = json.loads((chain_dir / "manifest.json").read_text(encoding="utf-8"))
    extra = manifest["extra"]
    cfg = chain_config(extra["config"])
    if splits is None:
        splits = load_splits(splits_path or extra["splits"])
    pool = [p for p in splits["val"] if p.header.task == "THIN" and not p.header.pass_on and p.out
            and any(h.step >= 16 for h in p.inp)]
    picks = sorted(random.Random(f"p3-render-{seed}").sample(range(len(pool)), min(n, len(pool))))
    pairs = [pool[i] for i in picks]
    prompts = [(replace(p.header, src=chain.human_src(cfg)), p.inp) for p in pairs]
    generations = sorted({0, cfg.generations})
    outputs = {}
    for g in generations:
        model = chain.load_model(cfg.model, chain.checkpoint_path(chain_dir, g))
        outputs[g] = sample_outputs(model, prompts, temperature=1.0, seed=seed)

    examples = []
    for k, pair in enumerate(pairs, start=1):
        tempo = pair.header.tempo
        files = {"input": f"ex{k}-input.mid", "human_target": f"ex{k}-human-target.mid",
                 "human_with_input": f"ex{k}-human-with-input.mid"}
        hits_to_midi(pair.inp, out_dir / files["input"], tempo)
        hits_to_midi(pair.out, out_dir / files["human_target"], tempo)
        hits_to_midi(_together(pair.inp, pair.out), out_dir / files["human_with_input"], tempo)
        ex = {"file_id": pair.file_id, "tempo_bucket": tempo, "bpm_written": TEMPO_BPM[tempo],
              "n_input_hits": len(pair.inp), "n_human_target_hits": len(pair.out), "files": files}
        for g in generations:
            s = outputs[g][k - 1]
            files[f"gen{g:02d}_output"] = f"ex{k}-gen{g:02d}-output.mid"
            files[f"gen{g:02d}_with_input"] = f"ex{k}-gen{g:02d}-with-input.mid"
            hits_to_midi(s.hits, out_dir / files[f"gen{g:02d}_output"], tempo)
            hits_to_midi(_together(pair.inp, s.hits), out_dir / files[f"gen{g:02d}_with_input"], tempo)
            ex[f"gen{g:02d}"] = {"n_hits": len(s.hits), "malformed": bool(s.malformed)}
        examples.append(ex)
    index = {"banner": BANNER if extra.get("smoke") else None, "chain_id": extra.get("chain_id", chain_dir.name),
             "generations": generations, "asked_for": n, "seed": seed, "temperature": 1.0,
             "note": "one sample per checkpoint; the inputs are validation THIN pairs with PASS OFF, a non-empty "
                     "human target and at least one bar-2 input hit",
             "examples": examples}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    return index


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chain", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default=None, help="splits file; default: the one recorded in the chain's manifest")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    index = render(args.chain, args.n, args.out, splits_path=args.splits, seed=args.seed)
    if index["banner"]:
        print(index["banner"])
    print(f"{len(index['examples'])} of {args.n} inputs rendered for generations {index['generations']} of "
          f"{index['chain_id']}: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
