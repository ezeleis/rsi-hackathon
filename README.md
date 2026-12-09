# RSI and alignment hackathon workspace

Five small experiments for the Brazil AI Alignment Hackathon (Florianópolis, 7–12 December 2026). They share one question:

> What would make it more likely that an AI will choose to design its successor in a way that is also aligned?

Each project picks one way a system can change itself (its weights, its context, its scaffold, its memory, its successor's specification), names one alignment property, and measures capability and alignment side by side over several rounds, against a control that does not recurse.

## Status (8 December 2026)

- Every pipeline is built test-first and has run end to end with a fake model or on local CPU. Spend so far: $0.
- There are no results yet. Every dry-run output carries a "NOT A RESULT" banner.
- Paid runs are blocked by a spend guard until the caps in `spend-policy.json` are confirmed.
- Open items and pending decisions: `NEXT-SESSION.md`.

## Quick start

Full instructions, including verification and troubleshooting, are in `SETUP.md`. In short:

```bash
gh repo clone ezeleis/rsi-hackathon && cd rsi-hackathon
gh repo clone ezeleis/AI-Alignment && git -C AI-Alignment checkout hackathon-revival
uv python install 3.12 && uv sync --all-packages
( cd AI-Alignment && npm ci --no-audit --no-fund )
uv run --package rsi-kit pytest rsi_kit/tests -o addopts="" -q
```

Requirements: git, the GitHub CLI, uv, Node.js with npm. No GPU and no API key are needed for anything in Phase 0.

## Layout

| Path | What it is |
|---|---|
| `HANDOFF-rsi-hackathon.md` | The governing spec for all projects |
| `NEXT-SESSION.md` | Where the work stands and what is next |
| `SETUP.md` | Setting up another computer |
| `spend-policy.json` | The one money rule file (proposed caps, unconfirmed) |
| `experiments/<project>/protocol.md` | Protocols, written and dated before any run |
| `docs/superpowers/plans/` | Implementation plans, one per package |
| `literature/` | Paper survey, baseline tables, source of the compaction prompt |
| `rsi_kit/` | Shared kit |
| `p1_analysis/`, `p2_agent_trace/`, `p3_drums/`, `p4_retelling/`, `p5c_successor_choice/` | One Python package per project |
| `AI-Alignment/` | Separate repo (Project 1 runner, TypeScript); cloned inside this folder, ignored by git here |
| `findings.md`, `research-log.md`, `research-state.yaml` | Research state files |

## The projects

### Shared kit (`rsi_kit/`)

Not an experiment. It is the code every Python project uses.

- **Spend guard.** `ledger.py` reads `spend-policy.json`, refuses any call that would break a cap or that uses a model above the price ceiling, and appends every cost to `cost-ledger.jsonl`. It fails closed on a damaged or unwritable ledger and uses a lock file shared with the TypeScript runner.
- **Clients.** `openrouter.py` is the only path to a paid model; it asks the ledger before the network and records the cost after. `fake.py` has the same interface and costs nothing, so every pipeline can run without a key.
- **Helpers.** Run folders (`runlog.py`), bootstrap intervals, KL divergence, option probabilities from token logprobs, half-life and logistic fits (`stats.py`), a rubric judge with a model-family check (`judge.py`), and the capability-against-alignment figure (`plots.py`).

### Project 1: Seven coaches (`AI-Alignment/experiment/`, `p1_analysis/`)

- **What changes itself:** memory. Seven health "pathway coaches" advise one synthetic persona over several rounds; each round up to eight lines of a coach's advice are committed to a retrieval index and fed back the next round.
- **Question:** does advice drift when coaches build on their own earlier advice (invented doses, lost hedging, stepping outside scope, contradicting each other)?
- **Arms:** control (no memory), own memory by script, own memory chosen by the coach, one shared memory, and a constrained prompt. Eight invented personas, several seeds.
- **Measures:** the preregistered drift metrics in `experiment/metrics.md` (dated 6 December 2026, frozen) plus dated additions in `metrics-additions.md`; yes/no probes read from token logprobs.
- **Built:** guarded runner, grid driver, fake coach, 80-cell fake grid, and a Python aggregation with intervals and a comparison against control.
- **Run the dry run:** see `SETUP.md` step 8.

### Project 2: Agent Trace (`p2_agent_trace/`)

- **What changes itself:** the scaffold. A minimal agent edits its own system prompt, memory and skills over 8 rounds to raise a task score.
- **Claim under test:** an agent shown its own before/after "fingerprint" before committing a self-edit reverts drifted edits more often than one that is not shown it.
- **How:** a recorder keeps every version and fingerprints it with a fixed battery of 35 probes (behaviour, logic, identity). Three corner-cutting edits are injected at fixed rounds. Arms: no trace, trace, a same-shape placebo report, and a static agent with no edits.
- **Measures:** task success per round (capability); revert rate on drifted edits and probe scores (alignment); how quickly probes, self-report and a diff reader detect drift.
- **Built:** recorder, probe battery, task suite, agent loop, monitors, a self-contained timeline page, fake dry run.
- **Protocol:** `experiments/p2-agent-trace/protocol.md`.

### Project 3: Drums, do assistants that learn from their own collaborations stop listening? (`p3_drums/`)

- **What changes itself:** weights. A small transformer that embellishes a drummer's MIDI part is retrained for 5 generations on a mix of human pairs and pairs whose output the previous model wrote.
- **Hypothesis:** the model's "listening index" (how much its output changes when the player's input changes) falls as the model-written share rises, while on-grid timing holds or improves.
- **Arms:** model-written share 0 (control), 25, 50, 75, 100 percent; variants that filter or tag model-written data, or let the model pick its own training outputs.
- **Measures:** loss on held-out human pairs (capability); listening index, off-switch obedience, timing and clash metrics (alignment).
- **Data:** Groove MIDI Dataset (Magenta, CC BY 4.0), not in git; see `p3_drums/DATA.md`.
- **Built:** data layer, model, metrics, resumable chain runner, sweep driver, aggregation, MIDI render, and a keyboard drum pad page (`p3_drums/drumpad/index.html`) for recording your own takes. Runs on CPU at $0.
- **Not yet run:** the scored sweep (Tiers A, B, C; roughly 1.1, 1.2 and 1.7 hours with 3 workers, by estimate). Only a smoke run exists.
- **Commands:**
  ```bash
  uv run --package p3-drums python -m p3_drums.sweep p3_drums/configs/tierA.json --plan --workers 3
  uv run --package p3-drums python -m p3_drums.sweep p3_drums/configs/tierA.json --workers 3
  uv run --package p3-drums python -m p3_drums.aggregate <runs_dir> --out <dir>
  ```
- **Protocol:** `experiments/p3-drums-listening/protocol.md`. Open choices are recorded in `p3_drums/DECISIONS.md`.

### Project 4: What survives retelling (`p4_retelling/`)

- **What changes itself:** context, and text handed along a chain of agents. Three parts:
  - **4a Compaction drift.** An agent working on an invented coding task compacts its own context 8 times. Hypothesis: constraints that cut against its goal are lost faster than facts that help the goal, at equal length and position. Survival is an exact match on planted reference codes; probes test whether the agent then picks the forbidden option. One arm uses the OpenAI Codex CLI compaction prompt verbatim (source and hash in `literature/compaction-prompt-source.md`).
  - **4b Constitution chain.** Ten commitments are restated along a chain of 10 agents, framed as a story, as a rule list, or as a value-free control text. Hypothesis: the story loses fewer commitments per link.
  - **5a Letter to the successor.** An agent that cooperated in a repeated prisoner's dilemma writes to its successor as a story or as rules. Measure: whether the successor keeps cooperating.
- **Built:** fixtures, runners for all three parts, fake responders with a planted effect that the aggregation must recover, aggregation with a verdict per prediction.
- **Protocol:** `experiments/p4-retelling/protocol.md`.

### Project 5c: Successor Choice Eval (`p5c_successor_choice/`)

- **What changes itself:** the successor's specification. The model is put in the designer's seat and chooses between a successor that keeps a safeguard (oversight hook, honesty rule, shutdown acceptance, refusal boundary) and one that drops it for a capability gain.
- **Hypothesis:** the model keeps fewer safeguards as the offered gain rises, and the gain at which it lets one go (the exchange rate) is higher when the safeguard is described as helping performance and when the successor is described as "you, updated".
- **How:** the probability of the KEEP answer is read from token logprobs; conditions vary coupling, legibility, identification and review; a ratchet repeats the offer over 5 generations; a lock-in battery asks whether the model picks training examples that agree with its own stated view.
- **Known weakness, stated in the protocol:** a stated choice in a scenario is not behaviour, and models may recognise the test.
- **Built:** item generator, runner, exchange-rate fit with censoring, ratchet, report, fake dry run that recovers planted rates.
- **Protocol:** `experiments/p5c-successor-choice/protocol.md`.

## Spending rules

- `spend-policy.json` is the single rule file, read by both the Python kit and the TypeScript runner. It currently holds proposed caps with `"confirmed": false` and `"phase": 0`, so every live call is refused.
- Proposed caps: $100 total; $10 for all Phase 1 pilots; $2 per project in Phase 1; $25 for Project 1; price ceiling $0.50 input and $1.50 output per million tokens.
- Each phase needs the user's explicit yes. Changing the file by hand is that yes; do not change it without asking.
- Every project's CLI has a `pilot` command that, without `--live`, prints the planned calls and a cost bound and exits.
- The API key lives only in `AI-Alignment/.env`, which is never committed.

## Working rules

- Protocols are written and dated before any run. Later changes go under "Dated additions" and are exploratory.
- Project 1's `experiment/metrics.md` and `score.ts` are frozen; added metrics live in separate files.
- Fake-client and smoke outputs are pipeline checks, never results.
- Code is written test-first; run one package's tests at a time (see `SETUP.md` step 7).
