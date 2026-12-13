#!/usr/bin/env python3
"""v49 (exploratory): Course CS and MATH (RefD; Liang et al. 2015) through the Supplementary S3 pipeline, and the
order-structure scorer under concept-group 5-fold (seed 100) for all six AL-CPL/Course sets."""
import os, json, sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v49_order_rules import load
from v49_order_struct import scorer
import importlib.util
spec = importlib.util.spec_from_file_location("ns", "/home/claude/bench/scripts/v48_nine_sets.py")
src = open(spec.origin).read(); src = src[:src.index("enc = SentenceTransformer")]; ns = {}; exec(src, ns)
from sentence_transformers import SentenceTransformer
enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu"); clean = ns["clean"]; boot = ns["boot"]; lc = ns["lc_feats"]
res = {}
for name, (P, y) in load().items():
    y = np.array(y); C = sorted({c for p in P for c in p}); e = {"concepts": len(C), "pairs": len(P), "positives": int(y.sum())}
    g = dict(zip(C, np.random.default_rng(100).permutation(len(C)) % 5)); ga = np.array([g[a] for a, b in P]); gb = np.array([g[b] for a, b in P])
    s = np.full(len(P), np.nan)
    for k in range(5):
        te = np.flatnonzero((ga == k) | (gb == k)); tr = np.flatnonzero(~((ga == k) | (gb == k))); s[te] = scorer(P, y, tr, te)
    m = ~np.isnan(s); e["order_struct_concept_ge1"] = float(roc_auc_score(y[m], s[m]))
    if name.startswith("Course"):
        Z = PCA(n_components=min(64, len(C) - 1), random_state=0).fit_transform(enc.encode([clean(c) for c in C], normalize_embeddings=True)); E = dict(zip(C, Z))
        X = np.array([np.r_[E[a], E[b], E[a] - E[b], E[a] * E[b]] for a, b in P])
        und = sorted({tuple(sorted(p)) for p in P}); r = np.random.default_rng(0).permutation(len(und)); fu = {und[j]: i % 5 for i, j in enumerate(r)}
        fo = np.array([fu[tuple(sorted(p))] for p in P]); sl = np.zeros(len(P)); sm = np.zeros(len(P))
        for k in range(5):
            tr, te = fo != k, fo == k; F = lc([P[i] for i in np.flatnonzero(tr)], y[tr])
            sl[te] = LogisticRegression(C=0.5, max_iter=5000).fit(F([P[i] for i in np.flatnonzero(tr)]), y[tr]).predict_proba(F([P[i] for i in np.flatnonzero(te)]))[:, 1]
            sm[te] = LogisticRegression(C=0.5, max_iter=5000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        rows = []
        for k in range(5):
            te = (ga == k) | (gb == k); tr = ~te
            sc = LogisticRegression(C=0.5, max_iter=5000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            for i, v in zip(np.flatnonzero(te), sc): rows.append((P[i][0], P[i][1], y[i], v, (ga[i] == k) and (gb[i] == k)))
        R = pd.DataFrame(rows, columns=["c1", "c2", "y", "s", "both"])
        e.update({"label_counts_pair_split": float(roc_auc_score(y, sl)), "minilm_dir_pair_split": float(roc_auc_score(y, sm)),
                  "minilm_dir_concept_ge1": float(roc_auc_score(R.y, R.s)), "ci_ge1": boot(R.c1.tolist(), R.c2.tolist(), R.y.to_numpy(), R.s.to_numpy())})
        e["drop_pair_to_concept_ge1"] = e["minilm_dir_pair_split"] - e["minilm_dir_concept_ge1"]
    res[name] = e; print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items()}, flush=True)
json.dump(res, open("/home/claude/bench/results/v48/v49_course_sets.json", "w"), indent=1)
