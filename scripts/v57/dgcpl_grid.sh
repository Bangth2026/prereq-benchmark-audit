#!/usr/bin/env bash
# v57: small DGCPL hyperparameter check on concept-disjoint validation folds (Supplementary Section S16).
# Grid: (lr, dropout) in {(1e-4, 0.5) released, (3e-4, 0.5), (1e-4, 0.2)}; seed 42; University Course;
# folds data/sensitivity/concept-disjoint-validation. Two runs in parallel, one thread each (CPU).
# Usage: AUDIT=<repo> DGCPL_DIR=<DGCPL clone> OUT=<dir> dgcpl_grid.sh
set -u; mkdir -p "$OUT"
jobs=()
for ds in University_Course; do for k in 0 1 2 3 4; do
  for cfg in "1e-4 0.5" "3e-4 0.5" "1e-4 0.2"; do set -- $cfg
    jobs+=("$ds $k $1 $2"); done; done; done
printf '%s\n' "${jobs[@]}" | xargs -P 2 -L 1 bash -c '
  ds=$0; k=$1; lr=$2; dr=$3; f="$OUT/${ds}_k${k}_lr${lr}_do${dr}.csv"
  [ -s "$f" ] && exit 0
  [ -n "${SKIP:-}" ] && echo "$SKIP" | grep -q "${ds}_k${k}_lr${lr}_do${dr}" && exit 0
  LR=$lr DROPOUT=$dr NT=1 python3 -u "$AUDIT/scripts/v57/dgcpl_run_hp.py" "$ds" "$AUDIT/data/sensitivity/concept-disjoint-validation/$ds/fold$k" 42 "$f" 2>/dev/null | grep RESULT >> "$OUT/runs.jsonl"'
