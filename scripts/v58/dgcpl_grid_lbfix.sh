#!/usr/bin/env bash
# v58: DGCPL learning-rate/dropout grid on the corrected LectureBank labels (E1) with concept-disjoint validation.
# Grid: (lr, dropout) in {(1e-4, 0.5) released, (3e-4, 0.5), (1e-4, 0.2)} x seeds {42, 1, 2} x 5 folds = 45 CPU runs.
# Usage: AUDIT=<repo> DGCPL_DIR=<DGCPL clone at 8bfa55ac> OUT=<dir> dgcpl_grid_lbfix.sh
set -u; mkdir -p "$OUT"
for s in 42 1 2; do for k in 0 1 2 3 4; do for cfg in "1e-4 0.5" "3e-4 0.5" "1e-4 0.2"; do echo "$k $cfg $s"; done; done; done |
xargs -P 2 -L 1 bash -c '
  k=$0; lr=$1; dr=$2; s=$3; f="$OUT/LectureBank_k${k}_lr${lr}_do${dr}_s${s}.csv"
  [ -s "$f" ] && exit 0
  LR=$lr DROPOUT=$dr NT=1 python3 -u "$AUDIT/scripts/v57/dgcpl_run_hp.py" LectureBank "$AUDIT/data/sensitivity/concept-disjoint-validation-lbfix/LectureBank/fold$k" $s "$f" 2>/dev/null | grep RESULT >> "$OUT/runs.jsonl"'
