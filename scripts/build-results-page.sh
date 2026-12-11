#!/usr/bin/env bash
# Build results.html from every real aggregation output found under the runs folders.
#
#   bash scripts/build-results-page.sh              build without the network
#   bash scripts/build-results-page.sh --credit     also read the OpenRouter balance
#
# One input per model folder:
#   p5c_successor_choice/runs/<model>/report/summary.json
#   p4_retelling/runs/<model>/_aggregate/aggregate.json
#   p2_agent_trace/runs/<model>/aggregate.json
# A project with no such file keeps the page's default (its dry-run output, or "no data yet").
# Extra arguments are passed on to results_page.build. No model is called.

cd "$(dirname "$0")/.." || exit 1
shopt -s nullglob

P5C=(p5c_successor_choice/runs/*/report/summary.json)
P4=(p4_retelling/runs/*/_aggregate/aggregate.json)
P2=(p2_agent_trace/runs/*/aggregate.json)

ARGS=()
if [ "${#P5C[@]}" -gt 0 ]; then ARGS+=(--p5c "${P5C[@]}"); fi
if [ "${#P4[@]}" -gt 0 ]; then ARGS+=(--p4 "${P4[@]}"); fi
if [ "${#P2[@]}" -gt 0 ]; then ARGS+=(--p2 "${P2[@]}"); fi

echo "inputs found: ${#P5C[@]} for P5c, ${#P4[@]} for P4, ${#P2[@]} for P2"
# Get OpenRouter credit if --credit flag was passed
if [[ " $* " =~ " --credit " ]]; then
  # Try to get credit but continue if it fails
  if CREDIT=$(uv run --package rsi-kit python -c "from rsi_kit.openrouter import OpenRouterClient; print(OpenRouterClient()._headers().get('X-OpenRouter-Credit', 'unknown'))" 2>/dev/null); then
    ARGS+=(--credit "$CREDIT")
  else
    echo "Could not get OpenRouter credit balance"
  fi
fi

uv run --package results-page python -m results_page.build ${ARGS[@]+"${ARGS[@]}"} "$@"
