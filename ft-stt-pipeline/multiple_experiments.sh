#!/usr/bin/env bash
# Runs every experiment on every model, one training after another.
#
#   bash multiple_experiments.sh                              every model in configs/models/
#   bash multiple_experiments.sh whisper-tiny whisper-base    only these models, in this order
#
# A run that is already trained is left out, so the script can be started again after a break.
# At the end the page results/index.html is made.

set -u
cd "$(dirname "$0")" || exit 1
if [ $# -gt 0 ]; then models=("$@"); else models=($(basename -s .yaml configs/models/*.yaml)); fi

for model in "${models[@]}"; do
  if [ ! -f "configs/models/$model.yaml" ]; then
    echo "No model file configs/models/$model.yaml: $model is left out"
    continue
  fi
  # training is run for each of training configuration in .yaml files
  for cfg in configs/base.yaml configs/experiments/core/*.yaml configs/experiments/"$model"/*.yaml; do
    [ -f "$cfg" ] || continue

    # The name of the run and the status of its record, e.g. "data-v1/whisper-tiny__01_6_epochs finished"
    state=$(python run_record.py --model "$model" --config "$cfg") || continue
    read -r run status <<< "$state"
    [ "$status" = finished ] && continue  # trained already: train.py --overwrite trains it again

    out="runs/$run"  # where train.py puts the checkpoints of this run; the log goes next to them
    mkdir -p "$out"
    echo "$(date +%H:%M)  $run"

    if python train.py --model "$model" --config "$cfg" > "$out/train.log" 2>&1
    then echo "       finished"
    else
      # The record says how the run ended: "stopped" after kill, "failed" (with the error) after an error.
      read -r _ status <<< "$(python run_record.py --model "$model" --config "$cfg")"
      if [ "$status" = stopped ]; then echo "       stopped: see $out/train.log"
      else echo "       FAILED: see $out/train.log"
      fi
    fi

  done
done

python summarize_runs.py
