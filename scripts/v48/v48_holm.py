#!/usr/bin/env python3
"""v48: bootstrap p-values with Holm correction for the 12 DGCPL contrasts of Tables 4-5
(drop from the authors' split; DGCPL minus BERT-directional), >=1-unseen and both-unseen, three benchmarks."""
import os, sys, json, glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.environ.get("PAIRAUDIT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from pairaudit import two_way_bootstrap, bootstrap_p
R = os.environ.get("AUDIT_WORK", "."); AUTH = json.load(open(f"{R}/results/v46/dgcpl_multiseed_auc.json")); rows = []
for ds in ("University_Course", "LectureBank", "MOOC"):
    D = pd.concat([pd.read_csv(f).assign(fold=int(f[-5])) for f in sorted(glob.glob(f"{R}/results/v46/pred_{ds}_v45k*.csv"))]).rename(columns={"p": "DGCPL"})
    B = pd.read_csv(f"{R}/results/v48/baselines_released.csv"); B = B[B.benchmark == ds]
    M = D.merge(B, on=["c1", "c2", "y", "fold"]).rename(columns={"c1": "a", "c2": "b"})
    ref = float(np.mean([v for k, v in AUTH.items() if k.startswith(ds + "_auth")]))
    for part, sub in (("ge1", M), ("both", M[M.setting == "both_unseen"])):
        sub = sub.reset_index(drop=True); bs = two_way_bootstrap(sub, ["DGCPL", "bert_dir"])
        rows.append(dict(benchmark=ds, set=part, contrast="drop", est=ref - roc_auc_score(sub.y, sub.DGCPL), p=bootstrap_p(ref - bs["DGCPL"])))
        rows.append(dict(benchmark=ds, set=part, contrast="DGCPL-BERTdir", est=roc_auc_score(sub.y, sub.DGCPL) - roc_auc_score(sub.y, sub.bert_dir), p=bootstrap_p(bs["DGCPL"] - bs["bert_dir"])))
T = pd.DataFrame(rows).sort_values("p").reset_index(drop=True); m = len(T)
T["p_holm"] = np.minimum(1, np.maximum.accumulate([(m - i) * p for i, p in enumerate(T.p)]))
print(T.round(4).to_string()); T.to_csv(f"{R}/results/v48/holm_v48.csv", index=False)
