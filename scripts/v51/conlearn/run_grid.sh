#!/bin/bash
# ConLearn audit grid (exploratory, v51): 2 datasets x 4 modes x 3 seeds, then the two baselines on modes M2 and M3.
# usage: bash run_grid.sh CONLEARN_DIR OUT_DIR [PARALLEL]
C=$1; O=$2; P=${3:-4}; H=$(cd "$(dirname "$0")" && pwd); mkdir -p "$O/logs"
for ds in DSA ML; do for m in M0 M1 M2 M3; do for s in 2021 1 2; do echo "$ds $m $s"; done; done; done | \
  xargs -P "$P" -n 3 sh -c 'python3 -u '"$H"'/conlearn_audit.py --code '"$C"' --dataset $0 --mode $1 --seed $2 --out '"$O"'/conlearn_results.jsonl > '"$O"'/logs/$0_$1_$2.log 2>&1'
for ds in DSA ML; do for m in M2 M3; do for s in 2021 1 2; do
  python3 "$H/conlearn_baselines.py" --code "$C" --dataset $ds --mode $m --seed $s | grep BASE | sed 's/^BASE //' >> "$O/conlearn_baselines.jsonl"; done; done; done
echo done
