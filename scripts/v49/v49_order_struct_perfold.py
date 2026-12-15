#!/usr/bin/env python3
"""v49: order-structure scorer of Section 5.9 with per-fold AUCs (Table 11, fold means) and pooled AUCs (Table S8).
Same scorer, folds and seeds as v49_order_struct.py and v49_course_sets.py. Under concept-group folds every test pair of a
fold has all four indicators at zero, so each fold receives one constant score (distinct_scores_per_fold = 1) and its AUC is
exactly 0.5; the pooled AUC then only reflects the different constants of the five fold models (Forman and Scholz, 2010).
Needs EXT_DATA (local clones of AL-CPL-dataset and RefD-dataset)."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R = os.environ.get("AUDIT_WORK", ".")
from v49_order_rules import load
import networkx as nx
from sklearn.linear_model import LogisticRegression
def scorer(P, y, tr, te):
    lab = {P[i]: y[i] for i in tr}; H = nx.DiGraph(); H.add_edges_from(p for p, v in lab.items() if v == 1)
    desc = {u: nx.descendants(H, u) for u in H}
    path = lambda u, v: u in desc and v in desc[u]
    path_wo = lambda u, v: u in H and any(m != v and (v in desc[m]) for m in H.successors(u))
    def f(a, b, own):
        rp = lab.get((b, a)); return [rp == 1, rp == 0, path_wo(a, b) if own else path(a, b), path(b, a)]
    Xtr = np.array([f(*P[i], True) for i in tr], float); Xte = np.array([f(*P[i], False) for i in te], float)
    return LogisticRegression(C=0.5, max_iter=2000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]

from sklearn.metrics import roc_auc_score
out = {}
for name, (P, y) in load().items():
    y = np.array(y); n = len(P); res = {}
    und = sorted({tuple(sorted(p)) for p in P}); r = np.random.default_rng(0).permutation(len(und)); fu = {und[j]: i % 5 for i, j in enumerate(r)}
    splits = {"ungrouped": np.random.default_rng(0).permutation(n) % 5, "grouped": np.array([fu[tuple(sorted(p))] for p in P])}
    for sp, fo in splits.items():
        s = np.zeros(n); per = []
        for k in range(5):
            tr, te = np.flatnonzero(fo != k), np.flatnonzero(fo == k); s[te] = scorer(P, y, tr, te)
            per.append(roc_auc_score(y[te], s[te]))
        res[sp] = {"pooled": roc_auc_score(y, s), "fold_mean": float(np.mean(per)), "folds": [round(v,4) for v in per]}
    C = sorted({c for p in P for c in p}); g = dict(zip(C, np.random.default_rng(100).permutation(len(C)) % 5))
    ga = np.array([g[a] for a, b in P]); gb = np.array([g[b] for a, b in P]); s = np.full(n, np.nan); per = []; nuniq = []
    for k in range(5):
        te = np.flatnonzero((ga == k) | (gb == k)); tr = np.flatnonzero(~((ga == k) | (gb == k))); s[te] = scorer(P, y, tr, te)
        per.append(roc_auc_score(y[te], s[te])); nuniq.append(len(np.unique(np.round(s[te], 12))))
    res["concept"] = {"pooled": roc_auc_score(y, s), "fold_mean": float(np.mean(per)), "folds": [round(v,4) for v in per], "distinct_scores_per_fold": nuniq}
    out[name] = res; print(name, json.dumps({k:{kk:(round(vv,3) if isinstance(vv,float) else vv) for kk,vv in v.items()} for k,v in res.items()}), flush=True)
os.makedirs(os.path.join(R, "results", "v49"), exist_ok=True); json.dump(out, open(os.path.join(R, "results", "v49", "order_struct_perfold.json"), "w"), indent=1)
