#!/usr/bin/env bash
# Run the P4 pilot live for several models, one model at a time, each in its own folder under
# p4_retelling/runs/, and aggregate each folder into <folder>/_aggregate.
#
#   bash scripts/run-p4-models.sh                      the three default models
#   bash scripts/run-p4-models.sh <model id> [...]     the models given
#
# The spend ledger decides whether any call may be made. A model that fails is reported and the
# next one is started. Running the script again replays answers already received from the cache.
set -u

cd "$(dirname "$0")/.." || exit 1

if [ "$#" -gt 0 ]; then
  MODELS=("$@")
else
  MODELS=(anthropic/claude-haiku-5.5 openai/gpt-4o-mini google/gemma-4-31b-it)
fi

FAILED=0
for M in "${MODELS[@]}"; do
  OUT="p4_retelling/runs/$(printf '%s' "$M" | tr '/:' '__')"
  echo "== $M -> $OUT"
  if uv run --package p4-retelling python -m p4_retelling.cli pilot --models "$M" --out "$OUT" --live; then
    if ! uv run --package p4-retelling python -m p4_retelling.aggregate "$OUT" --out "$OUT/_aggregate"; then
      echo "!! aggregation failed for $M"
      FAILED=1
    fi
  else
    echo "!! pilot failed for $M; not aggregated"
    FAILED=1
  fi
done
exit "$FAILED"
