# Session handoff, 9 December 2026 (evening)

Read this first, then `RUN-GUIDE.md` (how to run the first live session), then `HANDOFF-rsi-hackathon.md` (the governing spec, written before the changes below). Spend to date: $0. No `cost-ledger.jsonl` or `prices.json` exists.

## Where things stand

There are four experiments. Each pipeline is built and has run end to end with a fake model. There are no results yet.

| Project | Folder | State | Tests on 9 December |
|---|---|---|---|
| Shared kit | `rsi_kit/` | complete | 402 pass |
| P1 seven coaches (TypeScript) | `AI-Alignment/experiment/` | complete; 80-cell fake grid ran | 297 pass, eslint clean |
| P1 aggregation (Python) | `p1_analysis/` | complete; ran on the fake grid | 36 pass |
| P2 Agent Trace | `p2_agent_trace/` | complete; fake dry run + timeline | 388 pass |
| P4 retelling | `p4_retelling/` | complete; fake dry run + aggregate | 317 pass |
| P5c successor choice | `p5c_successor_choice/` | complete; fake dry run + report | 106 pass |
| Results page | `results_page/` | builds `results.html` from the aggregation outputs | 102 pass |

All dry-run outputs are fake-client pipeline checks and carry a "NOT A RESULT" banner.

Protocols (written and dated before any run): `experiments/*/protocol.md`; P1 uses `AI-Alignment/experiment/metrics.md` (frozen) plus `metrics-additions.md`. Plans: `docs/superpowers/plans/`.

## Done on 9 December

- All suites run on the second setup; counts as in the table.
- P1 guard checks: with an empty key `run.ts` exits 1 with "OPENROUTER_API_KEY is missing"; with the real `.env`, `run.ts --rounds 0` exits 1 with "policy not confirmed: the spend caps await the user's yes". No ledger file was created.
- Results page: `uv run --package results-page python -m results_page.build` writes `results.html` (one file, no network). Design: `docs/superpowers/specs/2026-12-09-results-page-design.md`.
- `RUN-GUIDE.md`: step-by-step guide for the first live session, including the budget settings.

## Decisions by the user on 9 December

- The experiments are P1, P2, P4 and P5c. The drum project is no longer part of this repository.
- Total spend cap lowered from $100 to $50 in `spend-policy.json`. The other caps are unchanged. `confirmed` is still false and `phase` is still 0, so live calls are refused until the user edits the file (see `RUN-GUIDE.md`, step 3).
- Models for the first live session are free ids, set in `AI-Alignment/.env`: chat `google/gemma-4-31b-it:free`, embeddings `nvidia/nemotron-3.5-embed-1b:free`.

## Spend guard

- One policy file, `spend-policy.json`, read by `rsi_kit/ledger.py` and `AI-Alignment/experiment/spend-guard.ts`.
- Caps: total $50; Phase 1 total $10; Phase 1 per project $2; P1 project cap $25; price ceiling $0.50 in / $1.50 out per million tokens; no named exceptions.
- Both writers share a ledger lock (`cost-ledger.jsonl.lock`) and refuse on a damaged or unwritable ledger.

## Open items, in order

1. BLOCKER for P1 with free models on Windows: a model id containing `:` (every `:free` id) cannot be used as a folder name. Tested on 9 December: `mkdir` of a run folder named after `google/gemma-4-31b-it:free` fails. `run.ts` (`allocateRunId`) and `grid.ts` (`modelFolder`) both put the model id in a folder name. Needs a fix and tests in `AI-Alignment`, and a check of how `p1_analysis` reads the model id back.
2. Advice given to the user, not yet decided or implemented:
   - P2 placebo: `report.placebo_report` shuffles only the numbers; the real alarm verdict and probe names stay. Advice: shuffle the names and make the alarm line independent of the real edit, recorded as a dated protocol addition.
   - P4 letter: use `horizon='unknown'` as the primary setting. `aggregate.py` currently leaves unannounced-horizon runs out of C1 and C2, so this needs a code change and a dated protocol addition.
3. Not yet checked for the free models: whether they return token logprobs (P5c and the P1 probes need them; the P5c pilot checks with its first call) and the daily request limit. P2's full design is 6,162 calls per seed; 2 rounds is 1,908.
4. Second-stage reviews not done: everything after the first kit and P1 reviews, including the spend-guard fixes on both sides. The 467-line `ledger.py` change has not been reviewed.
5. Other decisions for the user before a scored run:
   - P4: analysis choices fixed inside `aggregate.py` (primary arm, gap definitions) should move into the protocol as a dated addition.
   - P5c: ratchets run under baseline only, though the protocol also asks about conditions.
6. Known gaps: `openrouter.ts` has no fetch timeout; the P2 cost bound uses 3 characters per token, unchecked against real tokenizers.
7. Planned live calls for a one-seed pilot with one model (from each CLI's plan on 9 December): P5c 512; P4 488; P2 6,162; P1 28 chat calls per cell (49 for own-choice) at 3 rounds, plus 24 with probes on.

## Setting up another computer

See `SETUP.md`. In short: clone this repo, clone `AI-Alignment` inside it and check out `hackathon-revival`, `uv sync --all-packages`, `npm ci` in `AI-Alignment`, copy `AI-Alignment/.env` by hand. Run uv commands from a plain terminal. On the first machine, git over SSH hangs; use HTTPS through the `gh` CLI.
