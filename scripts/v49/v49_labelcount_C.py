#!/usr/bin/env python3
"""v49 (R6): sensitivity of the label-count model (Section 4.1) to the regularisation C on the published DGCPL splits.
The paper uses C = 1 on the published splits and C = 0.5 (as for all baselines) on the concept folds."""
import os, sys, json, pandas as pd
R = os.path.abspath(os.environ.get("AUDIT_WORK", ".")); sys.path.insert(0, os.environ.get("PAIRAUDIT", R))
from pairaudit.core import label_count_auc
out = {}
for ds in ("University_Course", "LectureBank", "MOOC"):
    r = lambda s: pd.read_csv(f"{R}/DGCPL/data/{ds}/{s}.csv").rename(columns={"start_concept": "a", "end_concept": "b", "result": "y"})
    out[ds] = {str(c): label_count_auc(r("train"), r("test"), C=c) for c in (0.1, 0.5, 1.0, 10.0)}
    print(ds, {k: round(v, 3) for k, v in out[ds].items()})
json.dump(out, open(f"{R}/results/v49/labelcount_C.json", "w"), indent=1)
