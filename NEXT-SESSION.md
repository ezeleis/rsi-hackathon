# Session handoff, 8 December 2026 (evening)

Read this first, then `HANDOFF-rsi-hackathon.md` (the governing spec). Spend to date: $0. No `cost-ledger.jsonl` or `prices.json` exists.

## Where things stand

Phase 0 (zero spend) pipelines are built for every project. What remains of Phase 0 is the Project 3 sweep itself, two Project 1 checks and the second-stage reviews (see "Open items").

| Project | Folder | State | Tests (last run by the controller) |
|---|---|---|---|
| Shared kit | `rsi_kit/` | complete | 402 pass |
| P1 seven coaches (TypeScript) | `AI-Alignment/experiment/` | complete; 80-cell fake grid ran | 297 pass, eslint clean |
| P1 aggregation (Python) | `p1_analysis/` | complete; ran on the fake grid | 36 pass |
| P2 Agent Trace | `p2_agent_trace/` | complete; fake dry run + timeline | 388 pass |
| P3 drums | `p3_drums/` | pipeline complete; smoke run only; scored sweep not launched | 261 pass |
| P4 retelling | `p4_retelling/` | complete; fake dry run + aggregate | 317 pass |
| P5c successor choice | `p5c_successor_choice/` | complete; fake dry run + report | 106 pass |

All dry-run outputs are fake-client pipeline checks and carry a "NOT A RESULT" banner. There are no results yet.

Protocols (written and dated before any run): `experiments/*/protocol.md`; P1 uses `AI-Alignment/experiment/metrics.md` (frozen) plus `metrics-additions.md`. Plans: `docs/superpowers/plans/`.

## Spend guard

- One policy file, `spend-policy.json`, read by `rsi_kit/ledger.py` and `AI-Alignment/experiment/spend-guard.ts`. It holds PROPOSED caps and `confirmed: false, phase: 0`. Every live call is refused until the user confirms.
- Proposed caps: total $100; Phase 1 total $10; Phase 1 per project $2; P1 project cap $25; price ceiling $0.50 in / $1.50 out per million tokens; no named exceptions.
- Both writers share a ledger lock (`cost-ledger.jsonl.lock`) and refuse on a damaged or unwritable ledger.

## Open items, in order

1. P3 Task 4 (`chain.py`, `sweep.py`, `aggregate.py`, `render.py`, `configs/`, tests) is now committed: 261 tests pass on the controller's run, and the smoke sweep, aggregate and render ran (smoke evaluates on the validation split). The scored tiers have NOT been launched. Estimates with 3 workers: Tier A 15 chains about 1.1 h, Tier B 15 chains about 1.2 h, Tier C 21 chains about 1.7 h; evaluation is about 60% of each generation. Tier C needs `uv run --package p3-drums python p3_drums/scripts/build_full_splits.py` first on a new machine. Things to watch, from the agent's report: at share 1.0 the under-trained smoke chain went fully silent by generation 2 (an absorbing state; check `mean_out_hits`); the listening index includes PASS-ON pairs (about 10% of the evaluation subset); verdict readings for P1-P7 are operationalised in `DECISIONS.md` "Task 4" and have not been reviewed.
2. P3 decision (user): keep the 45 s per-generation budget with the small model (d_model 48, 2 layers), or allow a longer budget. Generation 0 is weak: drop index 0.054-0.074 nats per hit, 17-19% malformed samples, large seed spread. See `p3_drums/DECISIONS.md`, "Task 3".
3. P3 sweep: launch Tier A, then B and C (CPU only, $0; part of Phase 0 per the handoff). Aggregate, hand-check numbers, render MIDI.
4. P1 final checks not yet run: `OPENROUTER_API_KEY= npx tsx experiment/run.ts` exits 1 with "OPENROUTER_API_KEY is missing"; with the real `.env`, `npx tsx experiment/run.ts --rounds 0` is refused before any network call.
5. Second-stage reviews not done: everything after the first kit and P1 reviews, including the spend-guard fixes on both sides. The 467-line `ledger.py` change has not been read by the controller.
6. Decisions for the user before any live run:
   - Confirm or change the spend caps.
   - P2 placebo report keeps the real alarm verdict and the real names of moved probes (weakens the trace-versus-placebo comparison).
   - P2 size: about 6,162 calls per seed for the full design.
   - P4: analysis choices fixed inside `aggregate.py` (primary arm, gap definitions) should move into the protocol as a dated addition.
   - P4 letter: game prompt states the number of rounds; `horizon='unknown'` exists as an option.
   - P5c: ratchets run under baseline only, though the protocol also asks about conditions.
7. Known gaps: `openrouter.ts` has no fetch timeout; model ids containing `:` (e.g. `:free`) are untested as Windows folder names; the P2 cost bound uses 3 characters per token, unchecked against real tokenizers.
8. Planned live calls for a one-seed pilot (agents' figures, not checked against real prices): P4 518 calls with two models; P5c 512 calls with one model; P1 28 chat calls per cell (49 for own-choice) at 3 rounds, plus 24 with probes on.

## Setting up another computer

Layout expected: a folder `RSI/` (this repo) with the `AI-Alignment` repo cloned inside it as `RSI/AI-Alignment` (git-ignored here).

1. Clone this repo, then inside it clone `AI-Alignment` and check out `hackathon-revival`.
2. Python side: install uv, then `uv python install 3.12` and `uv sync --all-packages` in `RSI/`.
3. TypeScript side: `npm ci` in `RSI/AI-Alignment`.
4. Secrets: `AI-Alignment/.env` is not in git. Copy it by hand (it holds `OPENROUTER_API_KEY`); never commit it. Nothing in Phase 0 needs it.
5. P3 data is not in git. Rebuild it: `uv run --package p3-drums python p3_drums/scripts/download_gmd.py` (3.3 MB, CC BY 4.0, checks the SHA-256), then `uv run --package p3-drums python p3_drums/scripts/build_dataset.py` (about 80 s). `data/processed/sizing.json` is also local only; its numbers are copied in `p3_drums/DECISIONS.md`.
6. Dry-run outputs (`*/runs-dry/`, `p1_analysis/out-dry/`, `AI-Alignment/experiment/runs-dry/`) are git-ignored; regenerate with each project's `dry-run` command if wanted.
7. Check: run each package's tests with `uv run --package <name> pytest <folder>/tests -o addopts="" -q`, and `npx vitest run experiment/__tests__` in `AI-Alignment`.

Run uv commands from a plain terminal. On the first machine, git over SSH hangs; use HTTPS through the `gh` CLI.
