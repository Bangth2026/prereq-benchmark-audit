#!/usr/bin/env python3
"""v58: concept-disjoint validation for the corrected LectureBank folds (E1), built as in
scripts/v48/v48_build_folds.py variant C: validation = all training/validation pairs that touch a group of
validation concepts (1/8 of the non-withheld concepts, seed 200 + fold); test files unchanged.
Writes data/sensitivity/concept-disjoint-validation-lbfix/LectureBank/fold{k}/{train,val,test}.csv."""
import os, numpy as np, pandas as pd
R = os.environ.get("AUDIT_WORK", "."); SRC = f"{R}/data/lecturebank-corrected-folds/LectureBank"
OUT = f"{R}/data/sensitivity/concept-disjoint-validation-lbfix/LectureBank"
for k in range(5):
    rest = pd.concat([pd.read_csv(f"{SRC}/fold{k}/{s}.csv") for s in ("train", "val")], ignore_index=True)
    te = pd.read_csv(f"{SRC}/fold{k}/test.csv")
    seen = np.array(sorted(set(rest.start_concept) | set(rest.end_concept)))
    vc = set(np.random.default_rng(200 + k).choice(seen, max(1, len(seen) // 8), replace=False))
    m = rest.start_concept.isin(vc) | rest.end_concept.isin(vc)
    d = f"{OUT}/fold{k}"; os.makedirs(d, exist_ok=True)
    rest[~m].to_csv(f"{d}/train.csv", index=False); rest[m].to_csv(f"{d}/val.csv", index=False); te.to_csv(f"{d}/test.csv", index=False)
    print(k, "train", int((~m).sum()), "val", int(m.sum()), "val concepts", len(vc), "test", len(te), "val pos", int(rest[m].result.sum()))
