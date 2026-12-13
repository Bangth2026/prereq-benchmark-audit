#!/usr/bin/env python3
"""v49 (exploratory): a semantics-free 'order-structure' scorer under two random pair splits.
Features of a pair (a,b), from training labels only: reverse (b,a) is a training positive; reverse is a training negative;
a path a->...->b of training positives exists (for a training pair, a path that does not use the edge (a,b) itself);
a path b->...->a exists. L2 logistic regression, C = 0.5. Splits: 5 random folds over ordered pairs ('ungrouped':
(a,b) and (b,a) may fall in different folds) and over unordered pairs ('grouped')."""
import os, json, sys, numpy as np, networkx as nx
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from v49_order_rules import load

def scorer(P, y, tr, te):
    lab = {P[i]: y[i] for i in tr}; H = nx.DiGraph(); H.add_edges_from(p for p, v in lab.items() if v == 1)
    desc = {u: nx.descendants(H, u) for u in H}
    path = lambda u, v: u in desc and v in desc[u]
    path_wo = lambda u, v: u in H and any(m != v and (v in desc[m]) for m in H.successors(u))
    def f(a, b, own):
        rp = lab.get((b, a)); return [rp == 1, rp == 0, path_wo(a, b) if own else path(a, b), path(b, a)]
    Xtr = np.array([f(*P[i], True) for i in tr], float); Xte = np.array([f(*P[i], False) for i in te], float)
    return LogisticRegression(C=0.5, max_iter=2000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]

out = {}
for name, (P, y) in load().items():
    y = np.array(y); n = len(P); res = {}
    und = sorted({tuple(sorted(p)) for p in P}); r = np.random.default_rng(0).permutation(len(und)); fu = {und[j]: i % 5 for i, j in enumerate(r)}
    for sp, fo in {"ungrouped": np.random.default_rng(0).permutation(n) % 5, "grouped": np.array([fu[tuple(sorted(p))] for p in P])}.items():
        s = np.zeros(n)
        for k in range(5):
            tr, te = np.flatnonzero(fo != k), np.flatnonzero(fo == k); s[te] = scorer(P, y, tr, te)
        res[sp] = float(roc_auc_score(y, s))
    out[name] = res; print(name, {k: round(v, 3) for k, v in res.items()}, flush=True)
json.dump(out, open("/home/claude/bench/results/v48/v49_order_struct.json", "w"), indent=1)
