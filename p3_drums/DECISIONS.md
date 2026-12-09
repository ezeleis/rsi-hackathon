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
