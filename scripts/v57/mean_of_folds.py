#!/usr/bin/env python3
"""v57 (JASIST revision): mean-of-fold AUC columns added to Tables 4 and 5, read from results/v48/eval_v48.json
(no recomputation of scores). Writes results/v57/mean_of_folds.json."""
import os, json
R = os.environ.get("AUDIT_WORK", "."); E = json.load(open(f"{R}/results/v48/eval_v48.json")); out = {}
for ds in ("University_Course", "LectureBank", "MOOC"):
    e = E[ds]; auth = e["authors_split_mean_seed_auc"]; o = {}
    for st in ("ge1", "both", "ge1_once"):
        best = e[st]["minus_best"]["best"]
        o[st] = {"DGCPL_pooled": e[st]["DGCPL"]["auc"], "DGCPL_mean_of_folds": e[st]["DGCPL"]["per_fold_mean"],
                 "drop_mean_of_folds": auth - e[st]["DGCPL"]["per_fold_mean"], "best_baseline": best,
                 "best_mean_of_folds": e[st][best]["per_fold_mean"],
                 "DGCPL_minus_best_mean_of_folds": e[st]["DGCPL"]["per_fold_mean"] - e[st][best]["per_fold_mean"]}
    out[ds] = o
json.dump(out, open(f"{R}/results/v57/mean_of_folds.json", "w"), indent=1)
for ds, o in out.items():
    for st, v in o.items():
        print(ds, st, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()})
