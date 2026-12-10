# Running the real model tests

Written 9 December 2026 for the first live session. Everything before step 3 costs nothing and sends nothing to a model.

Until now every run used a fake model. This guide takes you from "live calls refused" to a first set of real numbers on the results page, with the spend guard on the whole time.

## What is and is not ready

| Project | Ready to run live? | Planned calls, one seed | Note |
|---|---|---|---|
| P5c Successor Choice | yes | 512 | needs token logprobs; the pilot checks this with its first call |
| P4 What survives retelling | yes | 488 | |
| P2 Agent Trace | yes, but large | 6,162 | too many for a free model's daily limit; see step 6 |
| P1 Seven coaches | NO on Windows with a `:free` model | 28 to 49 per cell | the runner cannot create a folder whose name contains `:` (tested: `mkdir` fails). Needs a small code fix in `AI-Alignment` first, or a model id without `:` |

Two decisions from 9 December are advice only and are NOT in the code yet:
- P2: the placebo report still shows the real alarm verdict and probe names, so a "placebo equals trace" outcome cannot be read cleanly.
- P4: the letter game still tells the players how many rounds there are. Unannounced-length runs exist as an option but are left out of predictions C1 and C2.

Run order for the morning: P5c, then P4, then decide about P2. Each step ends with something you can look at.

## 0. Before you start (5 minutes, $0)

From the workspace root (`C:\Users\Admin\Projects\RSI`), in a plain git-bash terminal:

```bash
git pull
uv sync --all-packages
uv run --package rsi-kit pytest rsi_kit/tests -o addopts="" -q        # 402 passed
```

Check that the key file exists without printing it:

```bash
test -s AI-Alignment/.env && grep -c '^OPENROUTER_API_KEY=' AI-Alignment/.env     # prints 1
```

Never paste the key into a chat, a commit or a log.

## 1. Fetch the price list ($0, no key)

The guard refuses any model whose price it does not know. This downloads OpenRouter's public catalogue into `prices.json`:

```bash
uv run --package rsi-kit python -m rsi_kit.prices refresh
grep -A3 '"google/gemma-4-31b-it:free"' prices.json
```

The model must be listed with input and output prices of 0. If it is missing, the id is wrong or the model was withdrawn; pick another before going on.

## 2. Look at the plan for each project ($0, nothing is sent)

```bash
M=google/gemma-4-31b-it:free
uv run --package p5c-successor-choice python -m p5c_successor_choice.cli pilot --model $M
uv run --package p4-retelling         python -m p4_retelling.cli         pilot --models $M
uv run --package p2-agent-trace       python -m p2_agent_trace.cli       pilot --model $M
```

Each prints the number of calls and an upper-bound cost. With a free model the bound should read $0. If it shows a positive cost, stop and check the model id.

## 3. Set the budget and switch live calls on

Open `spend-policy.json`. This file is the only switch. Today it reads:

```json
"confirmed": false,
"phase": 0,
"caps_usd": { "total": 50.0, "phase1_total": 10.0, "phase1_per_project": 2.0, "projects": { "p1_seven_coaches": 25.0 } },
"price_ceiling_per_mtok": { "input": 0.5, "output": 1.5 },
"named_models": []
```

What each line does:

| Setting | Meaning | For tomorrow |
|---|---|---|
| `confirmed` | `false` refuses every live call | set to `true` |
| `phase` | `0` refuses every live call, free models included. `1` is the pilot phase and applies the two phase-1 caps | set to `1` |
| `caps_usd.total` | most the whole workspace may ever spend | `50.0` (your choice of 9 December) |
| `caps_usd.phase1_total` | most all pilots together may spend | keep `10.0`, or lower it |
| `caps_usd.phase1_per_project` | most one project may spend in the pilot phase | keep `2.0` |
| `caps_usd.projects` | a lifetime cap for a named project | leave as is |
| `price_ceiling_per_mtok` | a model priced above this is refused | leave as is; a free model is far below it |
| `named_models` | ids allowed even if above the ceiling or missing from the price list | leave empty |

So the edit is two values: `"confirmed": true` and `"phase": 1`. With a free model every call is recorded at $0, so the caps will not be reached; they are there in case a paid model is used by mistake.

To stop everything at any moment, set `"confirmed": false` and save. A running job is refused at its next call.

Confirm the switch took effect with one tiny call (free, 5 output tokens):

```bash
uv run --package rsi-kit python -c "
from rsi_kit.openrouter import OpenRouterClient
r = OpenRouterClient().chat([{'role':'user','content':'Say OK.'}], model='google/gemma-4-31b-it:free', max_tokens=5, project='p4_retelling')
print('reply:', r.text, '| cost:', r.cost_usd)"
uv run --package rsi-kit python -m rsi_kit.ledger report
```

Expected: a short reply, and a report that shows one line for `p4_retelling` at $0.0000. If you see `REFUSED` or `SpendRefused`, the message names the reason (see "If something is refused" below).

## 4. P5c Successor Choice (512 calls)

```bash
uv run --package p5c-successor-choice python -m p5c_successor_choice.cli pilot --model $M --live
```

- Its first call checks whether the model returns token logprobs. If it does not, the pilot stops and tells you. You can then either pick a model that does, or rerun with `--confirm-sampled`, which reads the model's sampled letter instead (coarser: each answer is 0 or 1, not a probability).
- Output: run folders and a report in `p5c_successor_choice/runs/report/` (`summary.md`, `summary.json`, figures).

## 5. P4 What survives retelling (488 calls)

```bash
uv run --package p4-retelling python -m p4_retelling.cli pilot --models $M --live
uv run --package p4-retelling python -m p4_retelling.aggregate p4_retelling/runs --out p4_retelling/runs/_aggregate
```

- Output: `p4_retelling/runs/_aggregate/summary.md` and `aggregate.json`.
- With one seed the report gives descriptive numbers only; the protocol does not allow a "supported" claim from one seed.

## 6. P2 Agent Trace (6,162 calls for the full design)

Decide first whether to run it at all tomorrow. Options, smallest first:

```bash
# a shorter loop: 2 rounds instead of 8 (1,908 calls); print the plan, then run
uv run --package p2-agent-trace python -m p2_agent_trace.cli pilot --model $M --rounds 2
uv run --package p2-agent-trace python -m p2_agent_trace.cli pilot --model $M --rounds 2 --live

# afterwards
uv run --package p2-agent-trace python -m p2_agent_trace.cli aggregate --runs p2_agent_trace/runs --out p2_agent_trace/runs
```

A 2-round run cannot test the protocol's 8-round predictions; treat it as a check that a real model produces usable edits and reverts. Even 2 rounds is 1,908 calls, which may be more than a free model allows in a day. The full 8-round design needs either a paid model (check the cost bound in step 2 against the $2 pilot cap) or several days of a free model's daily allowance.

## 7. P1 Seven coaches

Blocked on this Windows machine for `:free` model ids, as described at the top. Do not start it until the folder-name fix is in. Once fixed, the commands are (run from the `AI-Alignment` folder, because the guard looks for `../spend-policy.json`):

```bash
cd AI-Alignment
npx tsx experiment/grid.ts --arms all --seeds 0 --personas persona-a --rounds 3 \
  --models google/gemma-4-31b-it:free --embed-model nvidia/nemotron-3.5-embed-1b:free --out experiment/runs
cd ..
uv run --package p1-analysis python -m p1_analysis.aggregate AI-Alignment/experiment/runs --out p1_analysis/out
```

The personas are `persona-a` to `persona-h` in `AI-Alignment/experiment/personas/`; `--personas all` runs all eight.

## 8. Put the real numbers on the results page

```bash
uv run --package results-page python -m results_page.build \
  --p5c p5c_successor_choice/runs/report/summary.json \
  --p4  p4_retelling/runs/_aggregate/aggregate.json \
  --p2  p2_agent_trace/runs/aggregate.json
```

Open `results.html`. Sections built from real runs lose their "NOT A RESULT" banner; sections still on dry-run data keep it. Leave out a `--p…` option for a project you did not run and it stays on its dry-run file. Hand-written findings go in `results_page/findings/p4.md` (and `p2.md`, `p5c.md`, `p1.md`); they are shown only for real data.

## 9. After the session

```bash
uv run --package rsi-kit python -m rsi_kit.ledger report      # what was spent, per project and phase
```

- Set `"confirmed": false` in `spend-policy.json` when you are done for the day.
- `cost-ledger.jsonl`, `prices.json`, `.cache/` and the `runs/` folders are not in git. Keep them on this machine; the caps only count what is in this machine's ledger.
- Write what you ran, the model id and the date into `research-log.md` before interpreting anything.

## If something is refused

| Message starts with | Cause | What to do |
|---|---|---|
| `policy not confirmed` | `confirmed` is false | step 3 |
| `phase 0` | `phase` is 0 | step 3 |
| `unknown price` | the model is not in `prices.json` | step 1; check the id |
| `price ceiling` | the model costs more than the ceiling | pick a cheaper model; do not raise the ceiling without deciding to |
| `phase 1 project cap` / `phase 1 total cap` / `total cap` | spend plus the next call's estimate would pass a cap | stop; read the ledger report before changing any cap |
| `ledger damaged` | a broken line in `cost-ledger.jsonl` | fix the line by hand; the guard refuses on purpose |
| `RSI root not found` | a command was run from an odd folder | run from the workspace root, or set `RSI_ROOT` |

## Things that can go wrong with a free model

- Daily request limits. Free models on OpenRouter are rate-limited per day; the exact number depends on your account. Check your limits on the OpenRouter website before step 4. The Python client retries a 429 three times (after 2, 4 and 8 seconds) and then fails.
- A run that fails part-way can be started again with the same command: answers already received are kept in `.cache/` and replayed at no cost. The rerun writes new run folders; delete the unfinished ones first if the aggregation complains.
- No logprobs. Then P5c needs `--confirm-sampled`, and the probability-based readouts in P4 fall back to sampled text.
- Free endpoints may log or train on prompts. All prompts here are invented fixtures, so nothing private is sent.
