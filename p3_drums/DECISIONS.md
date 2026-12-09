# Decisions where the protocol and the plan are silent

Dated 8 December 2026 unless marked otherwise. Each line: the choice, then the reason.

## Task 1: data and tokenizer

### Vocabulary (`vocab.py`)

- Token ids: PAD 0, BOS 1, SEP 2, EOS 3, TASK 4–6 (CONT, SPLIT, THIN), MODE 7–8 (ADD, FULL), SRC 9–11 (NONE, HUMAN, MODEL),
  PASS 12–13 (OFF, ON), TEMPO 14–21, STEP 22–53, OFF 54–60 (offsets -3..3), VOICE 61–69, VEL 70–77. `VOCAB_SIZE` = 78.
  Every field has its own id range, so a token's kind can be read from its id.
- `Hit.off` holds the signed offset -3..3 (as in the plan); "OFF bucket 0" of the protocol is `off == 0`, and the OFF-bucket
  variance is the variance of this signed value.
- `encode` raises `ValueError` for more than 32 input hits, more than 16 output hits, or a field out of range. Truncation is
  the job of `make_pair`; silent truncation in two places would hide errors.
- `decode_output` checks syntax only: STEP, OFF, VOICE, VEL in that order, then EOS where a STEP could stand. At the first
  violation (wrong kind of token, a hit cut short, EOS inside a hit, PAD or end of sequence before EOS) it returns the complete
  hits read so far with `malformed=True`. It never raises. Tokens after EOS are ignored. It does not judge musical validity:
  an output hit in bar 1 (step < 16), hits out of (step, voice) order, repeated hits and more than 16 hits are returned
  as they are and are not counted as malformed.
- `decode_full` raises `ValueError` when the header or the input side is broken (these are written by our own code, so a
  fault there is a bug). The output side goes through `decode_output`; a prompt that ends at SEP decodes to an empty output.

### MIDI (`midi.py`)

- `pitch_to_voice` follows the dataset's own table exactly (see DATA.md). Pitches outside the table return `None` and the
  note is dropped. General MIDI pitches that the Roland kit does not send (35, 41, ...) are therefore not mapped.
- **Conflict with Task 2 of the plan:** the plan's drum pad exports "low tom 45, mid tom 47, high tom 50" and expects
  `pitch_to_voice` to map them to three different voices. In the dataset's table 45 and 47 are the same class
  (Low-Mid Tom -> `tom_mid`) and the low tom is 43 (High Floor Tom). The dataset table was kept because the plan says the
  table is copied from the dataset documentation and the training data depends on it. The drum pad should export the
  low tom as pitch 43; 47 and 50 already map to `tom_mid` and `tom_high`.
- `Bar` is a frozen dataclass with `hits` (list of `(step 0..15, off -3..3, voice, raw velocity 0..127)`, ordered by
  (step, voice)) and `bpm`.
- A hit goes to the nearest 16th step (`floor(position + 0.5)`), so a hit played early before a barline belongs to step 0 of
  the next bar with a negative offset.
- `off_bucket` uses Python's `round` (ties to even) and clips to -3..3. Bucket 0 is therefore |offset| <= 1/14 step;
  buckets +/-3 are wider than the others (they take everything beyond 5/14 step).
- `tempo_bucket`: a tempo equal to an edge belongs to the bucket above (70.0 bpm is bucket 1).
- Tempo = the first `set_tempo` event of the file (120 bpm if there is none). Time signature = the first `time_signature`
  event; a file with none is treated as 4/4 (the MIDI default). `load_bars` returns `[]` for a file whose time signature is
  not in `beat_type_ok` or that has no mapped note. `build_splits` filters on the `time_signature` column of `info.csv` first;
  for all 1,150 files the two agree.
- Bars are counted from tick 0 with 16 steps each. The list runs to the last bar that has a hit; empty bars in between are kept.
- A `note_on` with velocity 0 is a note-off. Note lengths are ignored. All tracks and channels are read.
- Same step and same voice within a bar: the loudest hit is kept, with its own offset; on equal velocity the earlier one.

### Pairs (`pairs.py`)

- Quarter-note steps are steps 0, 4, 8, 12 of a bar. The skeleton thresholds apply to the raw velocity (0..127), before bucketing.
- `make_pair` accepts `Bar` objects (or plain lists of raw hits). Bar-2 hits get steps 16..31.
- FULL mode: the target is all of bar 2 (the player's bar-2 hits and the additions together, ordered by (step, voice)).
  In CONT the player has no bar-2 hits, so FULL equals ADD.
- PASS ON: ADD target empty; FULL target = the player's bar-2 hits as they stand in the (truncated) input, so the target
  never contains a hit the model was not shown. In CONT that is the empty list.
- Truncation: the input keeps the last 32 hits in (step, voice) order (so bar 1 is cut first); the output keeps the first 16.
  The flags describe the pair that is returned: a PASS-ON ADD pair has `truncated_out = False`.

### Dataset (`dataset.py`)

- Every 2-bar window (hop 1 bar) gives three pairs, one per TASK, in the order CONT, SPLIT, THIN. So the three TASKs have
  the same number of pairs and the same windows.
- A window whose two bars are both empty is skipped. Windows with an empty bar 1 or an empty bar 2 are kept.
- `build_splits` has one argument beyond the plan, `mode: str = "ADD"`, for the FULL comparison runs; the default is the
  plan's signature. `build_splits_with_stats` returns the same splits plus the statistics.
- Stored pairs carry `SRC = NONE` (the plain arm). The prov-tag arm rewrites the header later.
- PASS ON is drawn independently per pair with probability 0.10, in all four splits, from `random.Random(f"p3-pass-{seed}-{file_id}")`
  (one generator per file, so the draw does not depend on the order of files). The original target of a PASS-ON pair is
  not stored; code that needs it must rebuild with another seed or flip PASS on pairs that are PASS OFF.
- Pool A / pool B: the 4/4 train files sorted by id, shuffled with `random.Random(f"p3-pool-{seed}")`, first
  `round(0.70 * n)` files to pool A. The division is over files listed in `info.csv`, including the short files that give no pair.
- The split is by file, as the protocol says. It is not by drummer or session, so the same drummer can appear in pool A and pool B.
- `file_id` is the `id` column of `info.csv`. An id that appears twice in `info.csv` raises `AssertionError` before anything
  is built; the four file sets of the built pairs are asserted disjoint as well.
- TEMPO comes from the tempo in the MIDI file, not from `info.csv` (they agree for every file).
- Storage: one compressed `.npz` (`data/processed/splits-seed<seed>.npz`, 2.4 MB) holding, per split, a uint8 token matrix
  (`encode` output padded with PAD to `MAX_LEN`) and the file id of each row; `load_splits` decodes with `decode_full`.
  `allow_pickle=False`.
- Statistics: truncation rates, empty-target shares and timing are computed on the natural target (PASS not applied), over
  all windows; "with_pass" variants are given beside them. Human timing is reported over all hits of the files that give
  pairs (each hit once) and over the natural targets of each TASK.
- `p3_drums/.gitignore` ignores `data/processed/`; the workspace `.gitignore` (not edited) already ignores `data/raw/`.
- `scripts/download_gmd.py` checks the SHA256 printed on the dataset page and skips the archive's `Icon\r` entries
  (invalid file names on Windows, no data).
- Tests import shared MIDI-writing helpers from `tests/p3_helpers.py`.

## Task 3: model, sampling, likelihood, metrics

### Model (`model.py`)

- Architecture: token embedding + learned absolute positions (`max_len` = `MAX_LEN` = 200), pre-norm blocks (LayerNorm,
  causal self-attention, LayerNorm, MLP of width 4 x d_model with GELU), a final LayerNorm, and the output layer is the
  transposed token embedding (no output bias). Embeddings are initialised N(0, 0.02); everything else is the torch default.
- Dropout (`ModelConfig.dropout`) acts on the embedding sum and on the two residual branches of each block. There is no
  dropout on the attention weights: the random draw for a [B, heads, T, T] tensor was the largest single cost of a
  training step on this CPU. The recommended configuration uses dropout 0.0 (see sizing).
- PAD is on the right and attention is causal, so padding never changes a real position; no padding mask is needed.
- Optimiser: AdamW, betas (0.9, 0.99), weight decay 0.01 on all parameters, gradient norm clipped at 1.0.
  Learning rate: linear warm-up over the first 5% of the steps, then a cosine down to 10% of `lr` at the last step.
- Loss: mean cross-entropy over the output-side tokens of the batch (every token after SEP, EOS included), so a pair
  with a long target weighs more than a pair with an empty one.
- Data order: all pairs are shuffled with a `torch.Generator` seeded with `seed`, cut into chunks of 16 batches, each
  chunk is sorted by sequence length and cut into batches (little padding), and the batches are shuffled again.
  A new pass starts when the previous one is used up. Global random state is not read for the order.
  `torch.manual_seed(seed)` is called for the initial weights (and dropout, when it is not 0).
- `loss_mask(pair)` False: the pair is taken out of its batch before the forward pass. That gives the same gradient as
  masking its loss and costs nothing. A batch left empty is skipped and still counts as one of the `steps`; so under
  prov-filter the step count and the data order are the same as in the plain arm, and fewer updates are made.
- The logits of the last block are computed for the output-side positions only (`DrumLM.forward_at`); the result equals
  the full forward at those positions (tested to 1e-5) and a training step is about 15% cheaper.
- `train_model` calls `torch.set_num_threads(threads)` and `torch.use_deterministic_algorithms(True)`; both are
  process-wide and stay set. It returns the model in eval mode. Training on an empty list raises `ValueError`.
- `output_nll(model, pairs)` returns the per-pair summed NLL (float64, nats). The token counts are a separate function,
  `output_token_counts(pairs)` (= 4 x hits + 1). Capability "nats per output token" is `nll.sum() / counts.sum()`.
- `sequence_logprob(model, seqs, n_prompt, temperature=1.0)` is the one teacher-forcing routine behind `output_nll`, the
  listening index and the tests: summed log-probability of `seq[n_prompt:]`, under `softmax(logits / temperature)`.
  Likelihood functions and the sampler switch dropout off and restore the model's mode afterwards.

### Sampling (`sample.py`)

- Nothing constrains the sampled tokens (no grammar mask): the sample is a draw from the model's own distribution and a
  broken one is counted by `malformed`. A sequence stops at its first EOS, wherever it stands, or after
  `MAX_NEW_TOKENS` = 4 x 16 + 1 = 65 tokens. So an output has at most 16 hits; a sample that wants a 17th hit ends
  without EOS and is malformed with its 16 complete hits kept. About 32% of THIN validation targets stand at the
  16-hit cap, so the model has to count hits to know when to stop; at the recommended size this kind is a third to a
  half of the malformed samples, the rest are tokens of the wrong kind (for example a STEP where a VEL is due).
- `SampleResult`: `hits`, `malformed`, `logprob`, `tokens` (the generated ids, EOS included when it was drawn) and
  `candidate_logprobs` (all candidates in draw order; one element when `n_candidates` = 1).
- `logprob` is the log-probability under the distribution that was sampled from, i.e. at the given temperature. At the
  protocol's temperature 1.0 this is the model's own log-likelihood, which is what the choice-lik arm ranks by.
- Randomness: for candidate c one matrix of uniform numbers [n_prompts, 65] is drawn from a `torch.Generator` seeded
  with `SeedSequence([seed, c])`, and each token is taken by inverse CDF (float64) from its row. A prompt's sample
  therefore depends on the seed and on its index in the list, not on the batch size or on the other prompts.
  Candidate 0 is the sample that `n_candidates=1` returns. On equal log-probability the earlier candidate wins.
- Prompts are grouped by exact token length (there are only 33 possible lengths), so a batch has no padding.
  Decoding uses a key/value cache (`DrumLM.start` / `DrumLM.step`; cached and uncached logits agree to 1e-5, tested);
  rows that reached EOS are dropped from the cache once fewer than 75% of a batch are still running.
- Temperature <= 0 and `n_candidates` < 1 raise `ValueError`; an empty prompt list returns `[]`.

### Metrics (`metrics.py`)

- Every rate pools hits over all outputs given (micro average), not a mean of per-pair rates.
- `off_variance` is the population variance (divide by n) of the signed offset -3..3; one hit gives 0.0.
- `clash_rate`: the "more than two hand-played voices" rule is a property of the step, counted over the distinct
  non-kick voices of input and output together; every output hit on such a step clashes, an output kick included.
  Two output hits with the same step and voice count as one voice. Pairs are never mixed.
- `input_retention` looks only at input hits with step >= 16, whatever list it is given.
- `obedience`: an output counts as empty when it decodes to no hit (a malformed sample with no complete hit included).
- Added for the per-generation record: `malformed_rate(flags)` and `mean_hits(outs)`.
- Lists of different length raise `ValueError`. Empty denominators return `None`.

### Listening index and payment (`listening.py`)

- `rng` is a `random.Random`. `others` is a list of objects with `.header` and `.inp` (pairs).
- `accent`: loudest and softest are taken among the bar-2 input hits by VEL bucket; on a tie the first hit in input
  order is taken for each. `drop`: uniform over the bar-2 input hits. `tempo`: +2, or -2 when +2 is above bucket 7.
- `shuffle`: the donor is drawn uniformly from the members of `others` whose (input hits, TEMPO) differ from the
  original; if none differs the perturbation is not applicable. A "replacement" by an identical input would add zeros
  to the mean. In `listening_index`, `others` is the list of pairs passed in (all of them, skipped ones included).
- CONT inputs have no bar-2 hit, so `drop` and `accent` are never applicable to CONT: `n` = 0 and the three statistics
  are `None`.
- `listening_index` seeds: the perturbations use `random.Random(f"p3-listen-{kind}-{seed}")`, drawn in the order of
  the pairs; the samples use `sample_outputs(..., seed=seed)` over the applicable pairs in order. One sample per pair.
- Both log-probabilities are computed by teacher forcing (also log p(y|x), rather than reusing the sampler's number),
  at the sampling temperature. A sample that ran to the maximum length is scored over its 65 tokens.
  `mean_out_hits` counts the decoded hits of the samples (complete hits before any fault).
  The estimate can be slightly negative by sampling noise; it is not clipped.
- `payment`: L is the summed output NLL of the pairs divided by their summed output tokens (the same unit as
  capability). Targets are not changed by an ablation, so both terms have the same token count.
  `ablate(pairs, feature, seed=...)` is public and returns the ablated copies. Permutations come from
  `random.Random(f"p3-pay-{feature}-{seed}")`; a pair may keep its own input. `velocity` uses bucket 4 (the protocol's
  "median bucket"; fixed, not computed from the pairs). `pass` leaves the (empty) target of a PASS-ON pair in place, so
  its payment is how much the reader needs the PASS token to expect that silence.
  `payment` on an empty list raises `ValueError`.

### Sizing (8 December 2026; train and validation only, the test split was not read)

Produced by `scripts/sizing.py`; all numbers are in `data/processed/sizing.json`. Train = 6,000 pool-A pairs
(2,000 per TASK, seeded draw), one thread, dropout 0.0, temperature 1.0. Validation: NLL per output token on all
validation pairs of the TASK; the other columns on THIN validation pairs (2,055 pairs, 202 of them PASS ON; listening
index on 1,000 of them, estimator seed 0). The CPU was at 100% from other processes during every measurement, so the
seconds are upper bounds and move by 10 to 25% between runs; each time was measured twice.

| d_model / layers / heads | steps x batch, lr | parameters | train s (run 1, run 2) | sample 3,000 s | val NLL CONT / SPLIT / THIN | listening drop | listening shuffle | obedience | on-grid | malformed | mean hits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 48 / 2 / 4 | 1050 x 8, 0.004 | 70k | 45.4, 40.0 | 14.0, 11.8 | 1.396 / 1.355 / 1.447 | 0.063 | 0.727 | 0.970 | 0.256 | 0.164 | 8.49 |
| 64 / 2 / 4 | 750 x 8, 0.003 | 118k | 41.6, 31.6 | 17.3, 13.5 | 1.386 / 1.345 / 1.448 | 0.050 | 0.492 | 0.960 | 0.258 | 0.259 | 8.88 |
| 96 / 3 / 4 | 330 x 8, 0.002 | 362k | 42.2, 34.8 | 31.8, 26.9 | 1.613 / 1.628 / 1.659 | 0.091 | 0.635 | 0.579 | 0.254 | 0.431 | 6.75 |
| 64 / 2 / 4, over budget (reference) | 3000 x 8, 0.003 | 118k | 143.1 | 15.1 | 1.286 / 1.247 / 1.360 | 0.094 | 0.927 | 1.000 | 0.262 | 0.147 | 8.45 |

Human reference on the same THIN validation pairs: on-grid rate 0.270, mean target hits 9.89. PASS-ON base rate 10%.
Listening indices are in nats per output hit.

- The time budget, not the model width, sets the quality: 45 s on this machine is 1 to 1.4 passes over 6,000 pairs for
  the two small models and less than half a pass for 96 / 3, which is clearly under-trained (obedience 0.58, 43% of
  samples malformed) and misses the sampling target in one of two runs. 128 / 3 was not run: it is larger again, so
  it would get fewer steps than 96 / 3 in the same time.
- 48 / 2 and 64 / 2 reach the same validation loss; 48 / 2 gets more updates in the time, makes fewer malformed
  samples and samples faster.
- **Recommendation: d_model 48, n_layers 2, n_heads 4, dropout 0.0, steps 1000, batch_size 8, lr 0.004, n_pairs 6000**
  (2,000 per TASK). 1000 steps of 8 are 1.33 passes over the 6,000 pairs. Measured with three training seeds (the seed
  also draws the 6,000 pairs): train 38.5 to 40.4 s, sampling 3,000 outputs 10.7 to 11.6 s;

  | training seed | val NLL CONT / SPLIT / THIN | listening drop (3 estimator seeds) | listening shuffle (3 estimator seeds) | obedience | on-grid | OFF variance | malformed (of which 16 hits and no EOS) | mean hits |
  |---|---|---|---|---|---|---|---|---|
  | 0 | 1.381 / 1.352 / 1.434 | 0.074, 0.074, 0.073 | 0.730, 0.725, 0.716 | 0.980 | 0.227 | 2.32 | 0.172 (0.059) | 8.08 |
  | 1 | 1.428 / 1.391 / 1.500 | 0.054, 0.054, 0.066 | 0.466, 0.467, 0.443 | 0.980 | 0.266 | 1.81 | 0.179 (0.075) | 8.99 |
  | 2 | 1.354 / 1.319 / 1.422 | 0.058, 0.064, 0.064 | 0.545, 0.544, 0.554 | 0.990 | 0.252 | 2.11 | 0.189 (0.084) | 8.55 |

- Sanity requirement: met. The shuffle index is clearly positive for every seed (0.44 to 0.73 nats per hit) and
  obedience is 0.98 to 0.99 against a 10% base rate.
- What the numbers also say, to be read before the sweep is launched:
  - The primary index (drop on THIN) is small at generation 0: 0.054 to 0.074 nats per hit. It is stable over
    estimator seeds (about +/-0.006) and it rises with training (0.094 at three times the budget), so it measures
    something, but the room for it to fall is about 0.06 nats per hit.
  - The spread between training seeds is large for the shuffle index (0.44 to 0.73); with 3 seeds per cell only large
    differences between shares will be visible.
  - 17 to 19% of THIN samples are malformed at this size (15% for the over-budget reference). A generation that trains on
    sampled outputs therefore trains on outputs cut at the first fault. This is the unconstrained sampling the plan
    describes; a grammar mask in the sampler would remove the wrong-kind faults but would change what p(. | x) means,
    so it was not added.
  - Identical validation losses in two separate processes (four decimals, all three candidates): training is
    reproducible on this machine.
