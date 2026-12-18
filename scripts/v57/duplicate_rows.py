#!/usr/bin/env python3
"""v57 (JASIST revision): why Table 1 counts 2,014 / 1,202 / 2,006 labelled rows but the concept folds 1,892 /
1,145 / 1,884 distinct pairs. The DGCPL pair files repeat some rows exactly (same ordered pair, same label); the
fold builder (v48_build_folds.py, pairaudit.member_folds) keeps one copy. Also counts the test rows of the published
split that repeat a training or validation row exactly. Needs ./DGCPL. Writes results/v57/duplicate_rows.json."""
import os, json, pandas as pd
R = os.environ.get("AUDIT_WORK", "."); out = {}
for ds in ("University_Course", "LectureBank", "MOOC"):
    p = {s: pd.read_csv(f"{R}/DGCPL/data/{ds}/{s}.csv") for s in ("train", "val", "test")}
    A = pd.concat(p.values()); k = ["start_concept", "end_concept", "result"]
    tr, va = set(map(tuple, p["train"][k].values)), set(map(tuple, p["val"][k].values))
    te = [tuple(r) for r in p["test"][k].values]
    out[ds] = {"rows": len(A), "distinct_rows": len(A.drop_duplicates()), "distinct_pairs": len(A[k[:2]].drop_duplicates()),
               "duplicate_rows": int(A.duplicated().sum()), "duplicate_positive_rows": int(A[A.duplicated()].result.sum()),
               "pairs_with_both_labels": int((A.groupby(k[:2]).result.nunique() > 1).sum()),
               "test_rows": len(te), "test_rows_in_train": sum(r in tr for r in te), "test_rows_in_val": sum(r in va for r in te),
               "test_rows_in_train_or_val": sum((r in tr) or (r in va) for r in te)}
os.makedirs(f"{R}/results/v57", exist_ok=True); json.dump(out, open(f"{R}/results/v57/duplicate_rows.json", "w"), indent=1)
print(json.dumps(out, indent=1))
