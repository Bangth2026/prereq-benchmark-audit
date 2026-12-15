#!/usr/bin/env python3
"""v48: DGCPL on the corrected LectureBank labels, by test setting (CPU reruns of dgcpl_run.py; seeds averaged).
Two-way concept bootstrap (2,000 replicates); differences to the LLM, MiniLM-directional and BERT-directional."""
import os, sys, glob, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.environ.get("PAIRAUDIT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from pairaudit import two_way_bootstrap
R = os.environ.get("AUDIT_WORK", ".")
P = {}
for f in glob.glob(os.path.join(os.environ.get("DGCPL_LBFIX_DIR", f"{R}/results/v48/dgcpl_cpu_lbfix"), "lbfix_k*_s*.csv")):
    k = int(f.split("_k")[1].split("_")[0]); s = int(f.split("_s")[-1][:-4]); P.setdefault(k, []).append(pd.read_csv(f))
D = []
for k, L in sorted(P.items()):
    d = L[0][["c1", "c2", "y"]].copy(); d["DGCPL"] = np.mean([x.p.to_numpy() for x in L], axis=0); d["fold"] = k; d["n_seeds"] = len(L); D.append(d)
D = pd.concat(D)
B = pd.read_csv(f"{R}/results/v48/baselines_lbfix.csv").drop(columns=["benchmark"])
S = json.load(open(f"{R}/results/v47/llm_lbfix_scores.json")); L = pd.DataFrame(S["scores"], columns=["c1", "c2", "llm"]); L["llm"] /= S["scale"]
M = D.merge(B, on=["c1", "c2", "y", "fold"]).merge(L, on=["c1", "c2"]); assert len(M) == len(D), (len(M), len(D))
M = M.rename(columns={"c1": "a", "c2": "b"}); out = {"seeds_per_fold": {int(k): len(v) for k, v in P.items()}}
cols = ["DGCPL", "llm", "minilm_dir", "bert_dir", "label_counts"]
for name, sub in (("exactly1", M[M.setting == "one_unseen"]), ("both", M[M.setting == "both_unseen"]), ("ge1", M)):
    sub = sub.reset_index(drop=True); bs = two_way_bootstrap(sub, cols); e = {"n": len(sub)}
    for c in cols:
        e[c] = {"auc": float(roc_auc_score(sub.y, sub[c])), "ci95": [float(np.quantile(bs[c], .025)), float(np.quantile(bs[c], .975))]}
    for c in ("llm", "minilm_dir", "bert_dir"):
        d = bs["DGCPL"] - bs[c]; e[f"DGCPL_minus_{c}"] = {"diff": e["DGCPL"]["auc"] - e[c]["auc"], "ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))]}
    out[name] = e
    print(name, e["n"], " ".join(f"{c} {e[c]['auc']:.3f} [{e[c]['ci95'][0]:.3f}, {e[c]['ci95'][1]:.3f}]" for c in cols))
    print("   ", " ".join(f"-{c} {e['DGCPL_minus_'+c]['diff']:+.3f} [{e['DGCPL_minus_'+c]['ci95'][0]:.3f}, {e['DGCPL_minus_'+c]['ci95'][1]:.3f}]" for c in ("llm", "minilm_dir", "bert_dir")))
json.dump(out, open(f"{R}/results/v48/lbfix_dgcpl_eval.json", "w"), indent=1)
