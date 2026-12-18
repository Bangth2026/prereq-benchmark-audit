#!/usr/bin/env python3
"""v58 (exploratory): evaluate the DGCPL hyperparameter grid on the corrected LectureBank labels (E1).

Folds: data/sensitivity/concept-disjoint-validation-lbfix/LectureBank (validation = all pairs touching one eighth of
the training concepts; test files = those of data/lecturebank-corrected-folds). DGCPL: grid (lr, dropout) in
{(1e-4, 0.5) released, (3e-4, 0.5), (1e-4, 0.2)} x seeds {42, 1, 2}. Per fold the configuration with the highest
validation AUC averaged over the three seeds is selected; test probabilities are averaged over the seeds.
Same budget for the BERT-directional regression: C in {0.1, 0.5, 2} selected per fold on the same validation pairs,
refitted on training + validation pairs. The registered zero-shot scorer (results/v47/llm_lbfix_scores.json) needs
no training. Pooled AUC on >=1-unseen and both-unseen rows with two-way concept-bootstrap intervals (2,000
replicates, seed 0); for both-unseen rows also the mean of fold AUCs with a fold-level t interval (4 df).
Usage: AUDIT_WORK=<repo> DGCPL_DIR=<DGCPL clone> GRID=<dir> dgcpl_grid_lbfix_eval.py
Writes results/v58/dgcpl_grid_lbfix.json and results/v58/dgcpl_grid_lbfix_runs.jsonl."""
import os, sys, json, shutil, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from scipy.stats import t as tdist
R = os.environ.get("AUDIT_WORK", "."); G = os.environ["GRID"]; DG = os.environ.get("DGCPL_DIR", f"{R}/DGCPL"); sys.path.insert(0, R)
from pairaudit import two_way_bootstrap
os.makedirs(f"{R}/results/v58", exist_ok=True)
FD = f"{R}/data/sensitivity/concept-disjoint-validation-lbfix/LectureBank"
runs = [json.loads(l[7:]) for l in open(f"{G}/runs.jsonl") if l.startswith("RESULT")]
shutil.copy(f"{G}/runs.jsonl", f"{R}/results/v58/dgcpl_grid_lbfix_runs.jsonl")
CFG = [(1e-4, 0.5), (3e-4, 0.5), (1e-4, 0.2)]; REL = CFG[0]; SEEDS = (42, 1, 2)
lr_s = lambda lr: f"{lr:.0e}".replace("e-0", "e-")
E = pd.read_csv(f"{DG}/data/LectureBank/bert_embeddings.csv")
Bz = PCA(n_components=64, random_state=0).fit_transform(np.stack(E["bert_embedding"].apply(lambda x: np.fromstring(x, sep=",")).values))
dirf = lambda P: np.hstack([Bz[P[:, 0]], Bz[P[:, 1]], Bz[P[:, 0]] - Bz[P[:, 1]], Bz[P[:, 0]] * Bz[P[:, 1]]])
P2 = lambda d: d[["start_concept", "end_concept"]].to_numpy()
L = json.load(open(f"{R}/results/v47/llm_lbfix_scores.json")); llm = {(a, b): s / L["scale"] for a, b, s in L["scores"]}
rows, sel = [], {}
for k in range(5):
    rk = [r for r in runs if r["split"].endswith(f"fold{k}")]
    va_mean = {c: np.mean([r["val_auc"] for r in rk if (r["lr"], r["dropout"]) == c]) for c in CFG}
    n_runs = {c: sum((r["lr"], r["dropout"]) == c for r in rk) for c in CFG}
    assert all(n == 3 for n in n_runs.values()), (k, n_runs)
    best = max(CFG, key=lambda c: va_mean[c])
    tr, va, te = (pd.read_csv(f"{FD}/fold{k}/{s}.csv") for s in ("train", "val", "test"))
    def prob(c):
        P = [pd.read_csv(f"{G}/LectureBank_k{k}_lr{lr_s(c[0])}_do{c[1]}_s{s}.csv") for s in SEEDS]
        for p in P: assert (p.y.to_numpy() == te.result.to_numpy()).all()
        return np.mean([p.p.to_numpy() for p in P], axis=0)
    vauc = {}
    for C in (0.1, 0.5, 2.0):
        m = LogisticRegression(C=C, max_iter=5000).fit(dirf(P2(tr)), tr.result)
        vauc[C] = roc_auc_score(va.result, m.predict_proba(dirf(P2(va)))[:, 1])
    Cb = max(vauc, key=vauc.get); trva = pd.concat([tr, va])
    fit = lambda C: LogisticRegression(C=C, max_iter=5000).fit(dirf(P2(trva)), trva.result).predict_proba(dirf(P2(te)))[:, 1]
    o = te.rename(columns={"start_concept": "a", "end_concept": "b", "result": "y"}).copy(); o["fold"] = k
    o["dgcpl_released"] = prob(REL); o["dgcpl_selected"] = prob(best)
    o["bert_dir_c05"] = fit(0.5); o["bert_dir_selected"] = fit(Cb)
    o["llm"] = [llm[(a, b)] for a, b in zip(o.a, o.b)]; rows.append(o)
    sel[k] = {"dgcpl_selected": list(best), "dgcpl_mean_val_auc": {f"{c[0]}/{c[1]}": round(float(v), 4) for c, v in va_mean.items()},
              "dgcpl_test_auc_per_run": {f"{r['lr']}/{r['dropout']}/s{r['seed']}": r["test_auc"] for r in rk},
              "bert_dir_selected_C": Cb, "bert_dir_val_auc": {str(c): round(float(v), 4) for c, v in vauc.items()}}
M = pd.concat(rows, ignore_index=True); cols = ["dgcpl_released", "dgcpl_selected", "bert_dir_c05", "bert_dir_selected", "llm"]
PAIRS = (("dgcpl_selected", "dgcpl_released"), ("llm", "dgcpl_selected"), ("bert_dir_selected", "dgcpl_selected"), ("llm", "dgcpl_released"))
out = {"selection": sel, "n_runs": len(runs)}
for name, sub in (("ge1", M), ("both", M[M.setting == "both_unseen"])):
    sub = sub.reset_index(drop=True); bs = two_way_bootstrap(sub, cols, B=2000, seed=0); e = {"rows": len(sub)}
    pf = {c: np.array([roc_auc_score(g.y, g[c]) for _, g in sub.groupby("fold")]) for c in cols}
    for c in cols:
        e[c] = {"auc": float(roc_auc_score(sub.y, sub[c])), "ci95": [float(np.quantile(bs[c], q)) for q in (.025, .975)], "mean_of_folds": float(pf[c].mean())}
    for a, b in PAIRS:
        d = np.array(bs[a]) - np.array(bs[b]); fd = pf[a] - pf[b]; h = tdist.ppf(.975, len(fd) - 1) * fd.std(ddof=1) / np.sqrt(len(fd))
        e[f"{a}_minus_{b}"] = {"diff": e[a]["auc"] - e[b]["auc"], "ci95": [float(np.quantile(d, q)) for q in (.025, .975)],
                               "fold_mean": float(fd.mean()), "fold_t95": [float(fd.mean() - h), float(fd.mean() + h)]}
    out[name] = e
json.dump(out, open(f"{R}/results/v58/dgcpl_grid_lbfix.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "selection"}, indent=1)); print(json.dumps(sel, indent=1))
