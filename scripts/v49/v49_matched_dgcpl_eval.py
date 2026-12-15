#!/usr/bin/env python3
"""v49 (exploratory): DGCPL on the negative-matched corrected LectureBank labels (Section 5.8), by test setting.
Runs: scripts/v48/dgcpl_run.py on data/lecturebank-corrected-matched-folds/LectureBank/fold{0-4}, seeds 42, 1, 2 (CPU),
outputs in results/v49/dgcpl_cpu_lbfix_matched/matched_k{k}_s{seed}.csv. Seeds are averaged per fold (as in Table 8).
Compares with the baselines on the same folds (results/v48/baselines_lbfix_matched.csv) and, on both-unseen pairs, with the
CPU zero-shot variants (results/v48/llm_cpu/out_*.jsonl). Two-way concept bootstrap, 2,000 replicates."""
import os, sys, glob, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R = os.path.abspath(os.environ.get("AUDIT_WORK", ".")); sys.path.insert(0, os.environ.get("PAIRAUDIT", R))
from pairaudit import two_way_bootstrap
RD = os.environ.get("RUN_DIR", f"{R}/results/v49/dgcpl_cpu_lbfix_matched")
P, per = {}, []
for f in sorted(glob.glob(f"{RD}/matched_k*_s*.csv")):
    k = int(f.split("_k")[1].split("_")[0]); d = pd.read_csv(f); P.setdefault(k, []).append(d); per.append((k, roc_auc_score(d.drop_duplicates(["c1", "c2", "y"]).y, d.drop_duplicates(["c1", "c2", "y"]).p)))
D = []
for k, L in sorted(P.items()):
    d = L[0][["c1", "c2", "y"]].copy(); d["DGCPL"] = np.mean([x.p.to_numpy() for x in L], axis=0); d["fold"] = k; D.append(d)
D = pd.concat(D)
n_raw = len(D); D = D.drop_duplicates(["c1", "c2", "y", "fold"]).reset_index(drop=True)  # 6 test rows (4 pairs) occur twice: a reversed positive also drawn as an E1 negative; scored once
B = pd.read_csv(f"{R}/results/v48/baselines_lbfix_matched.csv").drop(columns=["benchmark"]).drop_duplicates(["c1", "c2", "y", "fold"])  # the matched test files hold 6 duplicated negative rows; keep row alignment with DGCPL
M = D.merge(B, on=["c1", "c2", "y", "fold"]); assert len(M) == len(D), (len(M), len(D))
V = {}
for f in glob.glob(f"{R}/results/v48/llm_cpu/out_*.jsonl"):
    for l in open(f):
        x = json.loads(l)
        if x["ds"] == "LectureBank": V.setdefault(f"{x['model']}_{x['variant']}", {})[(x["a"], x["b"])] = x["p"]
M = M.rename(columns={"c1": "a", "c2": "b"})
out = {"test_rows_before_dedup": n_raw, "test_rows": len(D), "seeds_per_fold": {int(k): len(v) for k, v in P.items()}, "fold_mean_of_per_run_auc": float(np.mean([a for _, a in per]))}
base = ["DGCPL", "minilm_dir", "bert_dir", "minilm_sym", "bert_sym", "label_counts"]
for name, sub in (("exactly1", M[M.setting == "one_unseen"]), ("both", M[M.setting == "both_unseen"]), ("ge1", M)):
    sub = sub.reset_index(drop=True); cols = list(base)
    if name == "both":
        for v, s in sorted(V.items()):
            vals = [s.get((a, b)) for a, b in zip(sub.a, sub.b)]
            if None not in vals and v != "qwen_p0_raw": sub[v] = vals; cols.append(v)
    bs = two_way_bootstrap(sub, cols); e = {"n": len(sub)}
    for c in cols:
        e[c] = {"auc": float(roc_auc_score(sub.y, sub[c])), "ci95": [float(np.quantile(bs[c], .025)), float(np.quantile(bs[c], .975))]}
    for c in cols[1:]:
        d = bs[c] - bs["DGCPL"]; e[f"{c}_minus_DGCPL"] = {"diff": e[c]["auc"] - e["DGCPL"]["auc"], "ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))]}
    out[name] = e
    print(name, e["n"], " | ".join(f"{c} {e[c]['auc']:.3f} [{e[c]['ci95'][0]:.3f}, {e[c]['ci95'][1]:.3f}]" for c in cols))
    print("   minus DGCPL:", " | ".join(f"{c} {e[c+'_minus_DGCPL']['diff']:+.3f} [{e[c+'_minus_DGCPL']['ci95'][0]:+.3f}, {e[c+'_minus_DGCPL']['ci95'][1]:+.3f}]" for c in cols[1:]))
print("per-run AUC (all rows), mean over runs:", round(out["fold_mean_of_per_run_auc"], 3), "runs:", len(per))
os.makedirs(f"{R}/results/v49", exist_ok=True); json.dump(out, open(f"{R}/results/v49/lbfix_matched_dgcpl_eval.json", "w"), indent=1)
