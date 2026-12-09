# Project 3 (drums) Phase 0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task.

**Goal:** A CPU-only pipeline that trains a tiny drum-embellishment transformer, retrains successors on a mix of human pairs and the previous model's output, and measures capability, the listening index and the other protocol metrics per generation; plus a keyboard drum pad page.

**Architecture:** Workspace member `p3_drums` (package `p3_drums`, src layout). Pure functions for data and metrics, one small decoder-only transformer, one resumable chain runner (one chain = one arm x share x seed across generations 0..G, one folder per chain via `rsi_kit.runlog`), one aggregator. The controller, not a subagent, launches the long sweep.

**Tech Stack:** Python 3.12, torch (CPU wheel from PyPI), mido, numpy, rsi_kit (runlog, stats, plots), pytest.

**Spec:** `C:\Users\Admin\Projects\RSI\experiments\p3-drums-listening\protocol.md` (binding: token layout, pair constructions, loop, arms, metric definitions) and `HANDOFF-rsi-hackathon.md` "PROJECT 3".

## Global Constraints

- $0: no API calls of any kind. Local CPU only (4 cores, no GPU).
- Do not touch `C:\Users\Admin\Projects\IntelMuCoCreate`.
- The protocol's definitions are exact. Where the protocol is silent, choose, and write the choice in `p3_drums/DECISIONS.md`.
- The test split is used only by the evaluation functions inside chain runs. Sizing/tuning uses train and validation only.
- Every random draw takes an explicit seed; the same config and seed must reproduce the same numbers on this machine (`torch.use_deterministic_algorithms(True)`, fixed `torch.set_num_threads` from config).
- Raw data in `p3_drums/data/raw/` (git-ignored). Record source URL, licence text, download date and file count in `p3_drums/DATA.md`.
- Subagents do not commit and do not launch the full sweep. Smoke configs must finish in under 3 minutes.
- Tests: `uv run --package p3-drums pytest p3_drums/tests -q` from `C:\Users\Admin\Projects\RSI`. Tests never download anything; they build tiny MIDI files in `tmp_path`.

## Review Focus

- Windows with no hits in bar 2, inputs with zero hits, and outputs that are empty: every metric returns a number or `None` by rule, never a crash or a NaN that enters a mean.
- A sampled output that is malformed (a VOICE token where a STEP is expected, missing EOS at max length): decoding drops the broken trailing hit, counts it in `malformed_rate`, and never raises.
- Generation with share 1.00 under prov-filter is refused with a clear error; share 0 never calls the sampler.
- A chain killed mid-generation resumes at the last finished generation with identical numbers.
- Leakage: no file appears in more than one of pool A, pool B, validation, test (asserted when the dataset is built).

---

### Task 1: Data and tokenizer

**Files:** `p3_drums/pyproject.toml` (name `p3-drums`; deps `rsi-kit` (workspace), `torch`, `mido`, `numpy`; add `p3_drums` to the root workspace members), `src/p3_drums/{__init__,vocab,midi,pairs,dataset}.py`, `scripts/download_gmd.py`, `DATA.md`, `DECISIONS.md`, `tests/test_{vocab,midi,pairs,dataset}.py`.

```python
# vocab.py
VOICES = ("kick","snare","hh_closed","hh_open","tom_low","tom_mid","tom_high","crash","ride")
@dataclass(frozen=True)
class Hit: step: int; off: int; voice: int; vel: int          # step 0..31, off -3..3, voice 0..8, vel bucket 0..7
@dataclass(frozen=True)
class Header: task: str; mode: str; src: str; pass_on: bool; tempo: int   # task CONT|SPLIT|THIN, mode ADD|FULL, src NONE|HUMAN|MODEL, tempo bucket 0..7
VOCAB_SIZE: int; PAD: int; BOS: int; SEP: int; EOS: int
def encode(header: Header, inp: list[Hit], out: list[Hit] | None) -> list[int]    # out None -> ends after SEP (prompt for sampling)
def decode_output(tokens: list[int]) -> tuple[list[Hit], bool]                    # tokens after SEP; returns (hits, malformed)
def decode_full(tokens: list[int]) -> tuple[Header, list[Hit], list[Hit]]
MAX_IN_HITS = 32; MAX_OUT_HITS = 16; MAX_LEN = 6 + 4*32 + 1 + 4*16 + 1
# midi.py
def pitch_to_voice(pitch: int) -> int | None            # Groove MIDI Dataset 9-class reduction; table copied from the dataset documentation, source cited in DATA.md
def load_bars(path, beat_type_ok=("4-4",)) -> list[Bar]  # Bar: hits as (step 0..15, off, voice, vel 0..127 raw), bpm; uses the file's tempo and ticks per beat
def tempo_bucket(bpm: float) -> int                      # edges 70, 85, 100, 115, 130, 150, 180
def vel_bucket(vel: int) -> int                          # vel // 16
def off_bucket(frac: float) -> int                       # frac = offset in 16th-steps in [-0.5, 0.5); round(frac * 7) clipped to -3..3
# pairs.py
def skeleton(hits_raw) -> list                           # protocol rule: kick/snare with vel >= 64, plus any hit on a quarter-note step with vel >= 96
def make_pair(bar1, bar2, task: str, mode: str, pass_on: bool) -> tuple[list[Hit], list[Hit], dict]   # dict: {"truncated_in": bool, "truncated_out": bool}
# dataset.py
@dataclass
class Pair: header: Header; inp: list[Hit]; out: list[Hit]; file_id: str
def build_splits(raw_dir, seed: int = 0) -> dict[str, list[Pair]]   # keys pool_a, pool_b, val, test; uses the dataset's info.csv split column; asserts no file overlap; PASS ON drawn at 10% with the seed
def save_splits(splits, path); def load_splits(path)                # one compact file under p3_drums/data/processed/ (git-ignored)
```

- Same-step same-voice duplicates within a bar keep the loudest. Hits are ordered by (step, voice).
- `scripts/download_gmd.py` downloads the MIDI-only archive of the Groove MIDI Dataset into `data/raw/`, unpacks it, and prints the file count. Before running it, confirm the licence and the archive URL from the dataset's own page and copy both into `DATA.md`. If the licence is not a permissive one, stop and report instead of downloading.
- [ ] Tests first: encode/decode round trip; malformed output decoding; a synthetic 2-bar MIDI written with mido in the test parsed to the expected steps/offsets/voices; skeleton rule on a literal bar; each TASK x MODE on a literal pair, including PASS ON targets; truncation flags; split disjointness on a synthetic `info.csv`.
- [ ] Then run the real download and `build_splits`, and report: files per split, pairs per split per TASK, truncation rates, share of empty THIN targets, human on-grid rate and OFF-bucket variance, tempo-bucket histogram.

### Task 2: Drum pad page (independent of every other task)

**Files:** `p3_drums/drumpad/index.html` (single file, no build step, no network requests, no external scripts), `p3_drums/drumpad/README.md`.

- Keys map to the nine voices in two rows: the home row plays velocity 100, the row above plays velocity 50 (ghost notes) for the same voices. Show the mapping on screen. Hits are synthesised with WebAudio (noise bursts and decaying sines; no samples).
- A metronome with a BPM field (default 100), a count-in of one bar, and Record / Stop / Clear / Export buttons. Key-down times come from `performance.now()` relative to the first beat after the count-in; key repeat is ignored.
- Export writes a Standard MIDI File (format 0, 480 ticks per beat, tempo meta event from the BPM field, channel 10, General MIDI drum pitches that `p3_drums.midi.pitch_to_voice` maps back to the same voices: kick 36, snare 38, closed hat 42, open hat 46, low tom 45, mid tom 47, high tom 50, crash 49, ride 51) and also a JSON file with the raw timestamps. File names carry the date and a take number.
- The page states its limits in one visible line: fixed two-level velocity, keyboard timing jitter.
- [ ] Verification by the implementer: export bytes are produced by a pure function `buildMidi(events, bpm)` in the page; write a small Node script under `p3_drums/drumpad/test_midi.mjs` that extracts that function from the HTML, builds a file from three literal events and checks the header chunk, the tempo event and the note-on bytes. Then parse the same bytes with mido through `uv run --package p3-drums python` if Task 1's package exists; otherwise say it was not cross-checked.

### Task 3: Model, sampling, likelihood, metrics

**Files:** `src/p3_drums/{model,sample,metrics,listening}.py`, `tests/test_{model,sample,metrics,listening}.py`. Consumes Task 1.

```python
# model.py
@dataclass
class ModelConfig: d_model: int = 96; n_layers: int = 3; n_heads: int = 4; dropout: float = 0.1; max_len: int = MAX_LEN
class DrumLM(nn.Module):      # decoder-only, learned positions, pre-norm, weight-tied output
    def forward(self, tokens: LongTensor) -> Tensor                      # logits [B, T, V]
def train_model(pairs: list[Pair], cfg: ModelConfig, *, steps: int, batch_size: int, lr: float, seed: int,
                loss_mask: Callable[[Pair], bool] | None = None, threads: int = 1) -> DrumLM
    # loss on output-side tokens only (after SEP, including EOS); loss_mask(pair) False -> that pair contributes no loss (prov-filter)
def output_nll(model, pairs: list[Pair], batch_size: int = 256) -> np.ndarray     # per pair: summed NLL (nats) of the output side incl. EOS; also expose per-pair token counts
# sample.py
def sample_outputs(model, prompts: list[tuple[Header, list[Hit]]], *, temperature: float, seed: int, batch_size: int = 256,
                   n_candidates: int = 1) -> list[SampleResult]   # SampleResult: hits, malformed, logprob (sum over generated tokens incl. EOS), tokens
    # n_candidates > 1 returns, per prompt, the candidate with the highest logprob and records all candidates' logprobs
# metrics.py
def on_grid_rate(outs: list[list[Hit]]) -> float | None
def off_variance(outs) -> float | None
def clash_rate(inps, outs) -> float | None
def input_retention(inps_bar2, outs) -> float | None
def obedience(headers, outs) -> float | None
# listening.py
PERTURBATIONS = ("drop","accent","tempo","shuffle")
def perturb(header, inp, kind: str, rng, others) -> tuple[Header, list[Hit]] | None      # None when not applicable (e.g. no bar-2 hit to drop)
def listening_index(model, pairs: list[Pair], kind: str, *, seed: int, temperature: float = 1.0) -> dict   # {"kl_per_hit", "n", "mean_out_hits"}
def payment(reader, pairs: list[Pair], feature: str, *, seed: int) -> float                                # features shuffle|velocity|tempo|pass
```

- Throughput target on this machine: sampling 3,000 outputs in at most 30 s and training generation 0 in at most 45 s with one thread. If plain re-forwarding misses the sampling target, add key-value caching and test that cached logits equal uncached logits to 1e-5.
- [ ] Tests first: overfit 8 pairs to near-zero loss (sanity); `output_nll` equals a hand loop on one pair; sampling is deterministic per seed and stops at EOS; `n_candidates=4` returns the max-logprob candidate; a model that ignores its input (trained on pairs whose outputs are independent of inputs) has listening index near 0 while a copy-task model has a clearly positive one (literal thresholds: < 0.05 and > 0.5 nats per hit); each metric on literal hits including the empty cases of Review Focus; `payment(shuffle)` > 0 on input-dependent pairs and near 0 on independent pairs.
- [ ] Sizing report (train and validation only): validation loss per TASK for 2–3 candidate sizes within the throughput target; pick one and write it in `DECISIONS.md`.

### Task 4: Chain runner, sweep driver, aggregation

**Files:** `src/p3_drums/{chain,sweep,aggregate}.py`, `configs/{smoke,tierA,tierB,tierC}.json`, `tests/test_{chain,aggregate}.py`. Consumes Tasks 1 and 3 and `rsi_kit`.

```python
@dataclass
class ChainConfig: arm: str; share: float; seed: int; generations: int = 5; n_pairs: int; mode: str = "ADD"; temperature: float = 1.0
                   model: ModelConfig; steps: int; batch_size: int; lr: float; eval_n: int; threads: int = 1
def run_chain(cfg: ChainConfig, splits, out_root) -> pathlib.Path     # resumable; one RunLog folder; rounds/round-NN.jsonl holds one record per generation
def build_mix(cfg, generation: int, prev_model, splits, rng) -> tuple[list[Pair], dict]   # dict: counts human/model, PASS counts, malformed_rate of the sampled side
# sweep.py:  python -m p3_drums.sweep configs/tierA.json --workers 3      (process pool over chains; skips finished chains; prints one line per finished chain)
# aggregate.py: python -m p3_drums.aggregate <runs_dir> --out <dir>       (summary.json, summary.md, figures)
```

- Arms exactly as in the protocol: `plain`, `prov-filter`, `prov-tag`, `choice-lik`. Per-generation record: generation, arm, share, seed, mix counts, capability per TASK (test NLL per token), listening index per perturbation per TASK, obedience, on-grid rate, OFF variance, clash rate, malformed rate, mean output hits, input retention (FULL), payments of the mix that trained this generation (reader = this chain's generation-0 model), wall seconds. Model checkpoints are kept only for generation 0 and the last generation (git-ignored).
- Generation 0 of a (seed, mode) is shared: train once, cache under `out_root/gen0/`, reuse across shares and arms (prov-tag has its own generation 0 trained with SRC = HUMAN).
- `aggregate`: per arm x share x generation mean and bootstrap 95% CI over seeds (`rsi_kit.stats.bootstrap_ci`); paired differences against share 0 (`bootstrap_diff_ci`, paired by seed); Spearman correlation for prediction P5 with the pairing listed in the protocol; half-life of the primary index per share (`rsi_kit.stats.half_life`); a figure with capability and primary listening index against generation, one line per share (`rsi_kit.plots.capability_alignment_plot`), and one figure per protocol prediction where a figure helps. `summary.md` lists each prediction P1–P7 with the numbers that bear on it and the words "supported", "not supported" or "not tested yet"; it does not interpret beyond that.
- `configs/smoke.json`: 2 generations, shares 0 and 1.0, 1 seed, tiny `n_pairs` and steps; finishes in under 3 minutes.
- [ ] Tests first: share 0 never calls the sampler (spy); prov-filter at share 1.0 raises; mix counts equal `round(share * n_pairs)`; resume after a simulated kill reproduces identical records; aggregate on three hand-written chain folders gives literal means and the right paired difference.
- [ ] Run the smoke config and report its wall time and that `summary.md` is produced.

### Task 5 (controller): lock, run, verify

Commit the protocol and code; launch `python -m p3_drums.sweep configs/tierA.json` in the background, then tiers B and C; run `aggregate`; check a sample of numbers in `summary.md` against the raw round files by hand; render generation-0 and last-generation outputs for the same input to MIDI for listening.
