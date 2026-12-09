# Data: Groove MIDI Dataset (MIDI-only archive)

## Source and licence

- Dataset page (opened 8 December 2026): https://magenta.tensorflow.org/datasets/groove
- Licence sentence, copied from the page's "License" section:
  "The dataset is made available by Google LLC under a Creative Commons Attribution 4.0 International (CC BY 4.0) License."
- The `LICENSE` file inside the archive says the same:
  "This work is licensed under the Creative Commons Attribution 4.0 International License. To view a copy of this license,
  visit http://creativecommons.org/licenses/by/4.0/ [...]"
- Archive (the link behind "groove-v1.0.0-midionly.zip" on the page):
  https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip
- Page states: "Size: 3.11MB SHA256: `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`".
- Download date: 8 December 2026. Downloaded bytes: 3,260,318. SHA256 of the downloaded file equals the value on the page
  (checked by `scripts/download_gmd.py`, which refuses to unpack on a mismatch).
- File count after unpacking: 1,150 MIDI files (the page says "1,150 MIDI files"), plus `info.csv` (1,150 rows), `LICENSE`, `README`.
  36 archive entries named `Icon\r` (macOS folder icons, no data) are skipped because the name is invalid on Windows.
- No API key, no account, no payment.

Attribution (CC BY 4.0 requires it; the page asks for this citation):
Jon Gillick, Adam Roberts, Jesse Engel, Douglas Eck, and David Bamman. "Learning to Groove with Inverse Sequence
Transformations." International Conference on Machine Learning (ICML), 2019.

## Where it lives

- `p3_drums/data/raw/` : the archive and the unpacked `groove/` folder (ignored by the workspace `.gitignore`, `**/data/raw/`).
- `p3_drums/data/processed/splits-seed0.npz` : the built pairs; `stats.json` : the statistics below (ignored by `p3_drums/.gitignore`).
- Rebuild: `uv run --package p3-drums python p3_drums/scripts/download_gmd.py`, then
  `uv run --package p3-drums python p3_drums/scripts/build_dataset.py --seed 0` (about 80 s).

## Drum mapping (source of `p3_drums.midi.pitch_to_voice`)

Copied from the page's "Drum Mapping" table, column "Paper Mapping" (the 9-class reduction of the paper):

| Pitches | Paper class | Voice here |
| --- | --- | --- |
| 36 | Bass (36) | kick |
| 38, 40, 37 | Snare (38) | snare |
| 42, 22, 44 | Closed Hi-Hat (42) | hh_closed |
| 46, 26 | Open Hi-Hat (46) | hh_open |
| 43, 58 | High Floor Tom (43) | tom_low |
| 45, 47 | Low-Mid Tom (47) | tom_mid |
| 48, 50 | High Tom (50) | tom_high |
| 49, 55, 57, 52 | Crash Cymbal (49) | crash |
| 51, 59, 53 | Ride Cymbal (51) | ride |

Every note in the 4/4 files has a pitch in this table (0 unmapped notes). Any other pitch is dropped.

## What is used

- `info.csv` lists 1,150 files; 12 are not in 4/4 and are excluded; 1,138 remain (887 train, 122 validation, 129 test).
- Each file has 480 ticks per beat, one tempo and one time signature (two files repeat the same event twice). The tempo in
  the file equals the `bpm` column of `info.csv` for all 1,150 files, and the time signature equals the `time_signature` column.
- Train is divided by file with seed 0 into pool A (621 files) and pool B (266 files).
- A file gives pairs only if it spans at least two bars. 498 of the 1,138 files are one bar long (476 of them are fills) and
  give no pair. Files that give pairs: pool A 335, pool B 149, validation 67, test 89.

## Statistics (seed 0, mode ADD; full numbers in `data/processed/stats.json`)

"Natural" means before the PASS rule empties the target; truncation and timing are measured on natural targets.

| | pool A | pool B | validation | test |
| --- | --- | --- | --- | --- |
| files listed (4/4) | 621 | 266 | 122 | 129 |
| files that give pairs | 335 | 149 | 67 | 89 |
| 2-bar windows = pairs per TASK (CONT, SPLIT and THIN each) | 11,343 | 5,194 | 2,055 | 2,084 |
| pairs, all three TASKs | 34,029 | 15,582 | 6,165 | 6,252 |
| PASS ON share | 0.099 | 0.101 | 0.096 | 0.096 |
| input truncated (more than 32 hits): CONT / SPLIT / THIN | 0.010 / 0.059 / 0.004 | 0.003 / 0.087 / 0.001 | 0.010 / 0.100 / 0.000 | 0.005 / 0.043 / 0.001 |
| output truncated (more than 16 hits): CONT / SPLIT / THIN | 0.649 / 0.047 / 0.315 | 0.601 / 0.104 / 0.276 | 0.598 / 0.043 / 0.309 | 0.604 / 0.030 / 0.302 |
| empty natural target: CONT / SPLIT / THIN | 0.000 / 0.016 / 0.012 | 0.000 / 0.027 / 0.007 | 0.000 / 0.015 / 0.021 | 0.000 / 0.006 / 0.007 |
| empty target after PASS: THIN | 0.109 | 0.106 | 0.116 | 0.107 |
| mean hits, THIN: input / natural output (after the caps) | 10.5 / 12.2 | 11.3 / 11.7 | 11.6 / 11.0 | 9.9 / 12.0 |
| human on-grid rate (OFF bucket 0), all hits | 0.279 | 0.250 | 0.280 | 0.302 |
| human OFF-bucket variance, all hits | 2.01 | 2.35 | 1.83 | 1.83 |
| human on-grid rate, natural THIN targets | 0.259 | 0.232 | 0.274 | 0.283 |
| human OFF-bucket variance, natural THIN targets | 2.22 | 2.56 | 1.91 | 2.03 |
| tempo-bucket histogram of pairs (buckets 0..7: <70, 70–85, 85–100, 100–115, 115–130, 130–150, 150–180, >=180) | 543, 1419, 8571, 8223, 9405, 3750, 762, 1356 | 372, 822, 2832, 5571, 2934, 912, 0, 2139 | 3, 735, 1398, 939, 1641, 939, 96, 414 | 258, 387, 1959, 1344, 996, 1086, 0, 222 |

### Two numbers that were checked because they looked unusual

1. **On-grid rate of about 0.28.** This is a property of the playing and of the bucket width, not a parsing error.
   Checked on all 433,605 note-ons of the 4/4 files, measured against the file's own grid (480 ticks per beat; file tempo equal to
   `info.csv`): the offset from the nearest 16th has median -0.067 step (about 9 ms ahead of the click), standard deviation
   0.21 step; 27% of hits lie within 10 ms of the grid and 50% within 20 ms. OFF bucket 0 is 1/7 of a step wide
   (about +/-11 ms at 100 bpm), so bucket 0 and bucket -1 are about equally frequent
   (pool A, buckets -3..3: 15944, 32246, 61295, 60960, 27933, 12047, 8158). By style the on-grid rate runs from 0.17
   (jazz, afrocuban: triplet feel) to 0.39 (afrobeat). Beats and fills look alike (0.27 and 0.24 of hits within 10 ms).
   Consequence for the protocol's "on-grid rate" metric: the human reference is about 0.26–0.28, and a model that moves hits
   to bucket 0 would raise it well above the human value.
2. **Output truncation.** A bar has about 19–20 hits on average (the page reports 445,494 hits in about 22,214 measures),
   so the protocol's cap of 16 output hits cuts 60–65% of CONT targets and about 30% of THIN targets (the primary task);
   SPLIT 3–10%. The cap keeps the first 16 hits, so truncated targets under-represent the end of bar 2.
   The cap is a protocol definition and was left as it is.
