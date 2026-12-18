#!/usr/bin/env python3
"""v57 (JASIST revision, exploratory): analysis E1 restricted to the positives that the DGCPL release drew from.

The DGCPL LectureBank positives come from LectureBank 2.0 split/train_edges_positive_0.txt read with the wrong
index base (Supplementary Table S6b). E1 rebuilt positives from all ten split files, read correctly. This script
keeps, in every fold, the E1 positives that are in train_edges_positive_0.txt read correctly (identifiers + 1 =
topic-list numbers; duplicate and variant topic names allowed, as in dgcpl_source_file_check.py) and all E1
negatives, and re-evaluates the existing E1 scores (no model is refitted; models were trained on all E1 labels),
in the style of v49_e1_traced.py. Two-way concept bootstrap, 2,000 replicates, seed 0.
Needs ./LectureBank and ./DGCPL under EXT. Writes results/v57/e1_train0_subset.json."""
import os, re, sys, glob, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R = os.path.abspath(os.environ.get("AUDIT_WORK", ".")); X = os.environ.get("EXT", R); sys.path.insert(0, R)
from pairaudit import two_way_bootstrap
B = f"{X}/LectureBank/LB-Paper/LectureBank2/data/"
t = pd.read_csv(B + "322topics_final.tsv", sep="|", header=None, names=["id", "n"], keep_default_na=False)
norm = lambda x: re.sub(r"[^a-z0-9]", "", x.lower()); ids = {}
for i, n in zip(t.id, t.n):
    ids.setdefault(norm(n), []).append(int(i))
nm = pd.read_csv(f"{X}/DGCPL/data/LectureBank/concepts_index.csv", header=None, keep_default_na=False)
cid = {int(k): ids[norm(v)] for k, v in zip(nm[0], nm[1])}
E0 = {(a + 1, b + 1) for a, b in (map(int, l.strip().split(",")) for l in open(B + "split/train_edges_positive_0.txt") if l.strip())}
in0 = lambda a, b: any((x, y) in E0 for x in cid[a] for y in cid[b])
P = {}
for f in glob.glob(f"{R}/results/v48/dgcpl_cpu_lbfix/lbfix_k*_s*.csv"):
    P.setdefault(int(f.split("_k")[1].split("_")[0]), []).append(pd.read_csv(f))
D = pd.concat([L[0][["c1", "c2", "y"]].assign(DGCPL=np.mean([x.p.to_numpy() for x in L], 0), fold=k) for k, L in sorted(P.items())])
Bs = pd.read_csv(f"{R}/results/v48/baselines_lbfix.csv").drop(columns=["benchmark"])
S = json.load(open(f"{R}/results/v47/llm_lbfix_scores.json")); Lm = pd.DataFrame(S["scores"], columns=["c1", "c2", "llm"]); Lm["llm"] /= S["scale"]
M = D.merge(Bs, on=["c1", "c2", "y", "fold"]).merge(Lm, on=["c1", "c2"]); assert len(M) == len(D)
M["in_train0"] = [bool(y == 1 and in0(a, b)) for a, b, y in zip(M.c1, M.c2, M.y)]
M = M.rename(columns={"c1": "a", "c2": "b"})
pos_all = M[M.y == 1][["a", "b"]].drop_duplicates(); pos0 = M[M.in_train0][["a", "b"]].drop_duplicates()
out = {"e1_positive_pairs": len(pos_all), "positives_in_train_edges_positive_0": len(pos0)}
cols = ["llm", "DGCPL", "minilm_dir", "bert_dir", "label_counts"]
for setting, lab in (("one_unseen", "exactly1"), ("both_unseen", "both")):
    sub = M[(M.setting == setting) & ((M.y == 0) | M.in_train0)].reset_index(drop=True); bs = two_way_bootstrap(sub, cols, B=2000, seed=0)
    e = {"n_pos": int(sub.y.sum()), "n_neg": int((sub.y == 0).sum())}
    for c in cols:
        e[c] = {"auc": float(roc_auc_score(sub.y, sub[c])), "ci95": [float(np.quantile(bs[c], q)) for q in (.025, .975)]}
    for c in ("DGCPL", "minilm_dir", "bert_dir"):
        d = bs["llm"] - bs[c]; e[f"llm_minus_{c}"] = {"diff": e["llm"]["auc"] - e[c]["auc"], "ci95": [float(np.quantile(d, q)) for q in (.025, .975)]}
    out[lab] = e
json.dump(out, open(f"{R}/results/v57/e1_train0_subset.json", "w"), indent=1)
print(json.dumps(out, indent=1))
