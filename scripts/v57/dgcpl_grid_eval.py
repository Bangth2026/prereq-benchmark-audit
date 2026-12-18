#!/usr/bin/env python3
"""v57 (JASIST revision, exploratory): evaluate the small DGCPL hyperparameter check (Supplementary Section S16).

Folds: data/sensitivity/concept-disjoint-validation/University_Course (validation = all pairs touching one eighth
of the training concepts, so selection happens on concepts the model has not seen). DGCPL: seed 42, grid
(lr, dropout) in {(1e-4, 0.5) released, (3e-4, 0.5), (1e-4, 0.2)}; per fold the configuration with the best
validation AUC is selected. Same budget for the fixed comparator: the BERT-directional regression with
C in {0.1, 0.5, 2}, selected per fold on the same validation pairs and refitted on training + validation pairs.
Reports pooled and mean-of-fold test AUC on >=1-unseen and both-unseen rows for: DGCPL released configuration,
DGCPL selected configuration, BERT-dir C = 0.5 (as in the paper), BERT-dir selected C; differences with
two-way concept-bootstrap intervals (2,000 replicates, seed 0).
Usage: AUDIT_WORK=<repo with DGCPL/> GRID=<dir with *_k*_lr*_do*.csv and runs.jsonl> dgcpl_grid_eval.py
Writes results/v57/dgcpl_grid.json and copies the run log to results/v57/dgcpl_grid_runs.jsonl.
"""
import os, sys, json, glob, shutil, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

R = os.environ.get("AUDIT_WORK", "."); G = os.environ["GRID"]; sys.path.insert(0, R)
from pairaudit import two_way_bootstrap
ds = "University_Course"; FD = f"{R}/data/sensitivity/concept-disjoint-validation/{ds}"
runs = [json.loads(l[7:]) for l in open(f"{G}/runs.jsonl") if l.startswith("RESULT")]
shutil.copy(f"{G}/runs.jsonl", f"{R}/results/v57/dgcpl_grid_runs.jsonl")
cfg = lambda r: (r["lr"], r["dropout"]); REL = (1e-4, 0.5)
E = pd.read_csv(f"{R}/DGCPL/data/{ds}/bert_embeddings.csv")
Bz = PCA(n_components=64, random_state=0).fit_transform(np.stack(E["bert_embedding"].apply(lambda x: np.fromstring(x, sep=",")).values))
dirf = lambda P: np.hstack([Bz[P[:, 0]], Bz[P[:, 1]], Bz[P[:, 0]] - Bz[P[:, 1]], Bz[P[:, 0]] * Bz[P[:, 1]]])
P2 = lambda d: d[["start_concept", "end_concept"]].to_numpy()
rows, sel = [], {}
for k in range(5):
    rk = [r for r in runs if r["split"].endswith(f"fold{k}")]
    best = max(rk, key=lambda r: r["val_auc"]); rel = [r for r in rk if cfg(r) == REL][0]
    lr_s = lambda r: f"{r['lr']:.0e}".replace("e-0", "e-")
    rd = lambda r: pd.read_csv(f"{G}/{ds}_k{k}_lr{lr_s(r)}_do{r['dropout']}.csv")
    tr, va, te = (pd.read_csv(f"{FD}/fold{k}/{s}.csv") for s in ("train", "val", "test"))
    vauc = {}
    for C in (0.1, 0.5, 2.0):
        m = LogisticRegression(C=C, max_iter=5000).fit(dirf(P2(tr)), tr.result)
        vauc[C] = roc_auc_score(va.result, m.predict_proba(dirf(P2(va)))[:, 1])
    Cb = max(vauc, key=vauc.get); trva = pd.concat([tr, va])
    fit = lambda C: LogisticRegression(C=C, max_iter=5000).fit(dirf(P2(trva)), trva.result).predict_proba(dirf(P2(te)))[:, 1]
    o = te.rename(columns={"start_concept": "a", "end_concept": "b", "result": "y"}).copy(); o["fold"] = k
    o["dgcpl_released"] = rd(rel).p.to_numpy(); o["dgcpl_selected"] = rd(best).p.to_numpy()
    assert (rd(rel).y.to_numpy() == o.y.to_numpy()).all()
    o["bert_dir_c05"] = fit(0.5); o["bert_dir_selected"] = fit(Cb); rows.append(o)
    sel[k] = {"dgcpl_selected": list(cfg(best)), "dgcpl_val_auc": {f"{r['lr']}/{r['dropout']}": r["val_auc"] for r in rk},
              "dgcpl_test_auc_per_config": {f"{r['lr']}/{r['dropout']}": r["test_auc"] for r in rk},
              "bert_dir_selected_C": Cb, "bert_dir_val_auc": vauc}
M = pd.concat(rows, ignore_index=True); cols = ["dgcpl_released", "dgcpl_selected", "bert_dir_c05", "bert_dir_selected"]
out = {"selection": sel, "n_runs": len(runs)}
for name, sub in (("ge1", M), ("both", M[M.setting == "both_unseen"])):
    sub = sub.reset_index(drop=True); bs = two_way_bootstrap(sub, cols, B=2000, seed=0); e = {"rows": len(sub)}
    for c in cols:
        pf = [roc_auc_score(g.y, g[c]) for _, g in sub.groupby("fold") if g.y.nunique() == 2]
        e[c] = {"auc": float(roc_auc_score(sub.y, sub[c])), "ci95": [float(np.quantile(bs[c], q)) for q in (.025, .975)], "mean_of_folds": float(np.mean(pf))}
    for a, b in (("dgcpl_selected", "dgcpl_released"), ("dgcpl_selected", "bert_dir_selected"), ("dgcpl_released", "bert_dir_c05")):
        d = bs[a] - bs[b]
        e[f"{a}_minus_{b}"] = {"diff": e[a]["auc"] - e[b]["auc"], "ci95": [float(np.quantile(d, q)) for q in (.025, .975)]}
    out[name] = e
json.dump(out, open(f"{R}/results/v57/dgcpl_grid.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "selection"}, indent=1)); print(json.dumps(sel, indent=1))
