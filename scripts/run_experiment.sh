#!/usr/bin/env bash
# Run the fine-tuning x RSI experiment from a terminal (no notebook).
#
#   scripts/run_experiment.sh [profile] [command] [extra cli options, e.g. --only ft_sc50]
#     profile: smoke (default) | pilot | full        -- sizes in rsi_finetune/src/rsi_finetune/config.py
#     command: all (default) | data | variants | report
#
# Resumable: run the same line again after an interruption.
# Outputs go to $RSI_FT_OUT, else /kaggle/working/rsi_ft_out on Kaggle, else ./outputs.
set -euo pipefail

PROFILE="${1:-smoke}"
COMMAND="${2:-all}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ "${SKIP_INSTALL:-0}" != "1" ]]; then
  python -m pip install -q -r "$ROOT/requirements-kaggle.txt"
fi
python "$ROOT/scripts/fix_kaggle_env.py"   # old torchao breaks peft's LoRA (Kaggle ships 0.10)

SRC=""
for pkg in rsi_kit rsi_local rsi_finetune p2_agent_trace p4_retelling p5c_successor_choice; do
  SRC="$SRC:$ROOT/$pkg/src"
done
export PYTHONPATH="${SRC#:}${PYTHONPATH:+:$PYTHONPATH}"
export RSI_ROOT="$ROOT"
export TOKENIZERS_PARALLELISM=false

cd "$ROOT"
python -m rsi_finetune.cli "$COMMAND" --profile "$PROFILE" "${@:3}"
