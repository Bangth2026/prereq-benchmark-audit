#!/usr/bin/env python3
"""v48 (exploratory): DGCPL minus each CPU robustness scorer on both-unseen pairs of the corrected LectureBank labels."""
import os, sys, glob, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.environ.get("PAIRAUDIT", "/home/claude/prereq-benchmark-audit"))
from pairaudit import two_way_bootstrap
R = os.environ.get("AUDIT_WORK", "."); Dd = os.environ.get("LLM_DIR", f"{R}/results/v48/llm_cpu")
P = {}
for f in glob.glob(os.path.join(os.environ.get("DGCPL_LBFIX_DIR", f"{R}/results/v48/dgcpl_cpu_lbfix"), "lbfix_k*_s*.csv")):
    k = int(f.split("_k")[1].split("_")[0]); P.setdefault(k, []).append(pd.read_csv(f))
D = []
for k, L in sorted(P.items()):
    d = L[0][["c1", "c2", "y"]].copy(); d["DGCPL"] = np.mean([x.p.to_numpy() for x in L], axis=0); D.append(d)
D = pd.concat(D).rename(columns={"c1": "a", "c2": "b"})
S = pd.read_csv(f"{Dd}/pair_sets.csv"); S = S[S.set == "lbfix_both"][["a", "b"]]
M = D.merge(S, on=["a", "b"])
V = {}
FILES = os.environ.get("LLM_FILES", "out_qwen_p0.jsonl,out_qwen_p1.jsonl,out_qwen_p2.jsonl,out_olmo_p0.jsonl").split(",")  # explicit: see v48_llm_cpu_eval.py
for fn in FILES:
    for l in open(f"{Dd}/{fn}"):
        x = json.loads(l)
        if x["ds"] == "LectureBank": V.setdefault(f"{x['model']}_{x['variant']}", {})[(x["a"], x["b"])] = x["p"]
cols = ["DGCPL"]
for v, s in sorted(V.items()):
    vals = [s.get((a, b)) for a, b in zip(M.a, M.b)]
    if None in vals: continue
    M[v] = vals; cols.append(v)
bs = two_way_bootstrap(M.reset_index(drop=True), cols); out = {"n": len(M)}
for c in cols[1:]:
    d = bs[c] - bs["DGCPL"]
    out[c] = {"auc": float(roc_auc_score(M.y, M[c])), "minus_DGCPL": float(roc_auc_score(M.y, M[c]) - roc_auc_score(M.y, M.DGCPL)),
              "ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))]}
    print(c, "%.3f  minus DGCPL %+.3f [%.3f, %.3f]" % (out[c]["auc"], out[c]["minus_DGCPL"], *out[c]["ci95"]))
print("DGCPL", "%.3f" % roc_auc_score(M.y, M.DGCPL), "n", len(M))
json.dump(out, open(f"{R}/results/v48/llm_cpu_vs_dgcpl.json", "w"), indent=1)
