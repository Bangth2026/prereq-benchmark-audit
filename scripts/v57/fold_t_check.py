#!/usr/bin/env python3
"""v57 (JASIST revision): the both-unseen contrasts of the paper re-expressed with a fold-level t interval.

The coverage simulation (bootstrap_coverage.py) finds the two-way concept bootstrap conservative and the fold-level
t interval (mean of five per-fold AUCs or AUC differences, +/- t(4) * SD / sqrt(5)) close to nominal on the
both-unseen pair structures. Both-unseen pairs of different folds share no concept, so the five per-fold values
are independent given the concepts. This script recomputes every both-unseen contrast of Tables 4-7 that way.
Writes results/v57/fold_t_check.json.
"""
import os, json, glob, numpy as np, pandas as pd
from scipy.stats import t as tdist
from sklearn.metrics import roc_auc_score

R = os.environ.get("AUDIT_WORK", "."); OUT = f"{R}/results/v57"; os.makedirs(OUT, exist_ok=True)
DS = ("University_Course", "LectureBank", "MOOC")
AUTH = json.load(open(f"{R}/results/v46/dgcpl_multiseed_auc.json"))
BASE = ["label_counts", "bert_dir", "bert_sym", "minilm_dir", "minilm_sym"]


def ft(v):
    v = np.asarray(v, float); h = tdist.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return {"mean": float(v.mean()), "ci95": [float(v.mean() - h), float(v.mean() + h)], "per_fold": [round(float(x), 4) for x in v]}


def per_fold(M, a, b=None):
    out = []
    for k, g in M.groupby("fold"):
        if g.y.nunique() < 2:
            continue
        x = roc_auc_score(g.y, g[a]); out.append(x - roc_auc_score(g.y, g[b]) if b else x)
    return out


res = {}
L = json.load(open(f"{R}/results/v47/llm_scores.json"))
for ds in DS:
    D = pd.concat([pd.read_csv(f).assign(fold=int(f[-5])) for f in sorted(glob.glob(f"{R}/results/v46/pred_{ds}_v45k*.csv"))]).rename(columns={"p": "DGCPL"})
    Bf = pd.read_csv(f"{R}/results/v48/baselines_released.csv"); Bf = Bf[Bf.benchmark == ds]
    M = D.merge(Bf, on=["c1", "c2", "y", "fold"])
    S = pd.DataFrame(L["scores"][ds], columns=["c1", "c2", "llm"]); S["llm"] /= L["scale"]
    M = M.merge(S, on=["c1", "c2"], how="left"); assert M.llm.notna().all()
    Mb = M[M.setting == "both_unseen"]
    auth = float(np.mean([v for k, v in AUTH.items() if k.startswith(ds + "_auth")]))
    best = max(BASE, key=lambda c: roc_auc_score(Mb.y, Mb[c]))
    res[ds] = {"n_pairs": len(Mb), "best_baseline": best,
               "DGCPL": ft(per_fold(Mb, "DGCPL")),
               "drop": ft([auth - x for x in per_fold(Mb, "DGCPL")]),
               "DGCPL_minus_best": ft(per_fold(Mb, "DGCPL", best)),
               "DGCPL_minus_bert_dir": ft(per_fold(Mb, "DGCPL", "bert_dir")),
               "llm_minus_bert_dir": ft(per_fold(Mb, "llm", "bert_dir")),
               "llm_minus_DGCPL": ft(per_fold(Mb, "llm", "DGCPL"))}
# E1: corrected LectureBank labels
P = {}
for f in glob.glob(f"{R}/results/v48/dgcpl_cpu_lbfix/lbfix_k*_s*.csv"):
    P.setdefault(int(f.split("_k")[1].split("_")[0]), []).append(pd.read_csv(f))
D = pd.concat([L_[0][["c1", "c2", "y"]].assign(DGCPL=np.mean([x.p.to_numpy() for x in L_], 0), fold=k) for k, L_ in sorted(P.items())])
B = pd.read_csv(f"{R}/results/v48/baselines_lbfix.csv").drop(columns=["benchmark"])
S = json.load(open(f"{R}/results/v47/llm_lbfix_scores.json")); Ls = pd.DataFrame(S["scores"], columns=["c1", "c2", "llm"]); Ls["llm"] /= S["scale"]
M = D.merge(B, on=["c1", "c2", "y", "fold"]).merge(Ls, on=["c1", "c2"]); Mb = M[M.setting == "both_unseen"]
res["E1_LectureBank_corrected"] = {"n_pairs": len(Mb), "llm_minus_DGCPL": ft(per_fold(Mb, "llm", "DGCPL")),
                                   "llm_minus_bert_dir": ft(per_fold(Mb, "llm", "bert_dir")),
                                   "minilm_dir_minus_DGCPL": ft(per_fold(Mb, "minilm_dir", "DGCPL"))}
json.dump(res, open(f"{OUT}/fold_t_check.json", "w"), indent=1)
for k, v in res.items():
    print(k, {a: (round(b["mean"], 3), [round(x, 3) for x in b["ci95"]]) for a, b in v.items() if isinstance(b, dict)})
