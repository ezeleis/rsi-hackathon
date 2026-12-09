# Setting up a second computer

This guide takes a fresh machine to the point where every test suite and every $0 dry run works. It needs no API key and spends nothing.

Written 8 December 2026 on Windows 11 with git-bash. Commands are POSIX shell; on macOS or Linux they work as written.

## 1. Tools to install

| Tool | Used for | Check |
|---|---|---|
| git | both repos | `git --version` |
| GitHub CLI, logged in as `ezeleis` | both repos are private | `gh auth status` |
| uv | Python 3.12 and all Python packages | `uv --version` (0.12.5 was used) |
| Node.js with npm | Project 1 (TypeScript) | `node --version` |

Python itself does not need installing; uv downloads 3.12.

## 2. Clone both repos, one inside the other

The code expects the `AI-Alignment` repo to sit inside the workspace folder. The workspace ignores it in git, and the spend guard in `AI-Alignment` looks for `spend-policy.json` one folder above the folder its commands are run from.

```bash
gh repo clone ezeleis/rsi-hackathon
cd rsi-hackathon
gh repo clone ezeleis/AI-Alignment
git -C AI-Alignment checkout hackathon-revival
```

Expected heads on 8 December: workspace `main` at or after `0cd7433`; `AI-Alignment` `hackathon-revival` at `3ec36fc`.

If git over SSH hangs (it does on the first machine), use HTTPS: `gh auth setup-git`, then clone with the `gh` commands above.

## 3. Python side

From the workspace root:

```bash
uv python install 3.12
uv sync --all-packages
```

Check:

```bash
uv run --package rsi-kit python -c "import rsi_kit, torch, sys; print(sys.version.split()[0], torch.__version__)"
```

This should print `3.12.x` and a CPU build of torch. No GPU is needed.

## 4. TypeScript side

```bash
cd AI-Alignment
npm ci --no-audit --no-fund
cd ..
```

This takes about three minutes.

## 5. The API key (only needed for paid runs)

`AI-Alignment/.env` holds `OPENROUTER_API_KEY` and is not in git. Copy it from the first machine by hand, or create it from `AI-Alignment/env.example`. Never commit it and never paste the key into a chat or a log.

Nothing in Phase 0 needs the key. With the key present, live calls are still refused until `spend-policy.json` says `"confirmed": true` and `"phase"` is 1 or higher.

## 6. Rebuild the Project 3 data

The drum dataset is not in git. Rebuild it (3.3 MB download, licence CC BY 4.0, the script checks the SHA-256):

```bash
uv run --package p3-drums python p3_drums/scripts/download_gmd.py
uv run --package p3-drums python p3_drums/scripts/build_dataset.py --seed 0
uv run --package p3-drums python p3_drums/scripts/build_full_splits.py
```

The second command takes about 80 seconds. The third builds the splits that Tier C needs. Details are in `p3_drums/DATA.md`.

## 7. Verify

Run each suite. The counts are those of 8 December; a higher count is fine, a failure is not.

```bash
uv run --package rsi-kit              pytest rsi_kit/tests              -o addopts="" -q   # 402
uv run --package p1-analysis          pytest p1_analysis/tests          -o addopts="" -q   # 36
uv run --package p2-agent-trace       pytest p2_agent_trace/tests       -o addopts="" -q   # 388
uv run --package p3-drums             pytest p3_drums/tests             -o addopts="" -q   # 261
uv run --package p4-retelling         pytest p4_retelling/tests         -o addopts="" -q   # 317
uv run --package p5c-successor-choice pytest p5c_successor_choice/tests -o addopts="" -q   # 106
( cd AI-Alignment && npx vitest run experiment/__tests__ && npx eslint experiment )        # 297
```

Notes:
- `-o addopts=""` is needed to see the summary line, because the root `pyproject.toml` sets `-q` already.
- Run one package at a time. Several packages have test files with the same name, and a single `pytest` over the whole workspace has not been tried.
- The Project 3, 4 and 5c suites take one to two minutes each.
- On a loaded machine a cold vitest run can hit 5-second timeouts. Rerun before concluding a test is broken.

Check that the spend guard refuses a live call (no network request is made):

```bash
uv run --package rsi-kit python -c "
from rsi_kit.openrouter import OpenRouterClient
from rsi_kit.ledger import SpendRefused
try:
    OpenRouterClient().chat([{'role':'user','content':'hi'}], model='any/model', max_tokens=5, project='p4_retelling')
except SpendRefused as e: print('REFUSED:', e)"
```

Expected: `REFUSED: policy not confirmed: no live calls until spend-policy.json is confirmed`. Afterwards there must be no `cost-ledger.jsonl` in the workspace root.

## 8. Regenerate the $0 dry runs (optional)

Dry-run outputs are not in git. Each command below uses a fake model, spends nothing, and writes outputs that carry a "NOT A RESULT" banner.

```bash
# Project 1: 80-cell fake grid, then the aggregation
( cd AI-Alignment && npx tsx experiment/grid.ts --fake --arms all --seeds 0,1 --personas all --models fake/coach-v0 --rounds 3 --out experiment/runs-dry )
uv run --package p1-analysis python -m p1_analysis.aggregate AI-Alignment/experiment/runs-dry --out p1_analysis/out-dry

# Project 2
uv run --package p2-agent-trace python -m p2_agent_trace.cli dry-run --seeds 0,1 --out p2_agent_trace/runs-dry

# Project 3: smoke sweep (about 2.5 minutes), aggregation
uv run --package p3-drums python -m p3_drums.sweep p3_drums/configs/smoke.json --workers 2

# Project 4
uv run --package p4-retelling python -m p4_retelling.cli dry-run --seeds 0,1,2 --out p4_retelling/runs-dry

# Project 5c
uv run --package p5c-successor-choice python -m p5c_successor_choice.cli dry-run --out p5c_successor_choice/runs-dry
```

The Project 2 dry run refuses a folder that already holds runs; give it a new `--out` or remove the old folder first.

## 9. What is and is not in git

| In git | Not in git (and how to get it) |
|---|---|
| All code, tests, protocols, plans, literature notes | `AI-Alignment/.env` (copy by hand) |
| `spend-policy.json` (proposed caps, unconfirmed) | Project 3 dataset and splits (step 6) |
| `p3_drums/DECISIONS.md`, including the sizing numbers | `p3_drums/data/processed/sizing.json` (numbers are copied in `DECISIONS.md`) |
| `uv.lock`, `package-lock.json` | All dry-run and run outputs (step 8) |
| | `cost-ledger.jsonl`, `prices.json`, `.cache/` (created by the first live run; none exist yet) |

The cost ledger is local to one machine. Once paid runs start, run them from one machine, or copy `cost-ledger.jsonl` across before running on the other, so the caps count all spend.

## 10. Where to continue

Read `NEXT-SESSION.md` for the open items and the decisions waiting on the user, then `HANDOFF-rsi-hackathon.md` for the governing spec. `README.md` describes each project.

## Troubleshooting

- **`ImportError: cannot import name '_imaging' from 'PIL'`**: a uv command was run inside another tool's Python environment. Run it from a plain terminal with `VIRTUAL_ENV` and `PYTHONPATH` unset.
- **pytest prints only dots**: add `-o addopts=""`.
- **`RSI root not found`**: the Python kit could not find `spend-policy.json` in a parent of its package folder. Set `RSI_ROOT` to the workspace root.
- **Project 1 refuses with a missing or invalid spend policy**: the TypeScript guard reads `../spend-policy.json` relative to the current folder, so run Project 1 commands from the `AI-Alignment` folder (or set `RSI_SPEND_POLICY`).
- **A check refuses with `ledger damaged`**: `cost-ledger.jsonl` has an unreadable line. Fix the line by hand; the guard fails closed on purpose.
- **A stale `cost-ledger.jsonl.lock`**: it is taken over automatically after 10 seconds.
- **git warns "LF will be replaced by CRLF"**: harmless on Windows.
