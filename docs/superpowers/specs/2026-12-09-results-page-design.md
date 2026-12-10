# Results one-pager: design

Date: 9 December 2026. Approved by the user in conversation on 9 December 2026.

## Intent

One HTML page that shows what every experiment in this workspace tested and what it found, with interactive charts and a plain-language reading per project, so that a reader who has not seen the repo can follow it. Today only fake-model dry-run outputs exist, so the page must make it impossible to mistake a pipeline check for a result.

## Goals

- One self-contained file, `results.html` in the workspace root: no network, no CDN, opens by double-click.
- One command rebuilds it from the aggregation outputs on disk, so real runs replace dry-run numbers without editing the page.
- Per project (P1, P2, P4, P5c): what changes itself, the question, the arms, a capability-against-alignment chart, the main comparison with its interval, a verdict per prediction where the aggregation gives one, and a plain-language reading.
- Wherever a project's data is fake, a "NOT A RESULT" banner on that section and on the page head, taken from the `banner` and `fake` fields of the aggregation output.
- A short header that states the shared question, the spend to date, and which sections hold real data.

## Non-goals

- No server, no build step for the reader, no dashboard that reads run folders live.
- No new analysis: the page shows what each project's aggregation already computes.
- The drum project is not an experiment any more (user decision, 9 December) and does not appear on the page.

## Anti-goals

- Fake numbers presented as findings, in charts or in prose.
- Findings text that is not backed by a number on the page.

## Constraints

- Inputs, all git-ignored and possibly absent: `p1_analysis/out-dry/summary.json`, `p2_agent_trace/runs-dry/aggregate.json`, `p4_retelling/runs-dry/_aggregate/aggregate.json`, `p5c_successor_choice/runs-dry/report/summary.json`. A missing input gives a "no data yet" section, not an error.
- The input folder per project is an argument, so real-run folders can be pointed at later.
- Python 3.12, uv workspace, tests with pytest, written test-first like the rest of the repo.

## Approaches

1. A generator script that embeds the data and draws charts in the browser (chosen). The page updates by rerunning one command, charts can show values on hover, and the fake/real banner follows the data.
2. A hand-written page with the existing PNG figures pasted in. Fast, but it goes stale after the first real run and the figures are not interactive.
3. A local web app that reads the run folders. More than a hackathon page needs, and it cannot be handed over as one file.

## Decided

- Generator in Python; charts drawn in the browser from embedded JSON with hand-written SVG code (no chart library to download).
- Plain-language text has two layers: sentences generated from the numbers (rates, intervals, verdicts), and an optional hand-written findings file per project (`report/findings/<project>.md`) that is shown only when that project's data is real.

## Left to the builder

- Package name and layout, chart types per metric, visual design, exact wording of generated sentences.
