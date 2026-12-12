#!/usr/bin/env python3
"""v48: the five inductive baselines of Section 4.4 on a set of concept folds.

Each baseline is an L2 logistic regression (C = 0.5, fixed in advance, not tuned) fitted on the fold's
training + validation pairs. Embeddings: released DGCPL BERT vectors and all-MiniLM-L6-v2 vectors of the names,
each reduced to 64 dimensions by PCA fitted on all concept names of the benchmark (no labels).
Usage: v48_baselines.py FOLD_ROOT OUT_CSV [benchmarks...]
"""
import os
import sys, glob, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA

ROOT = os.environ.get("AUDIT_WORK", ".")
root, out = sys.argv[1], sys.argv[2]
DS = sys.argv[3:] or ["University_Course", "LectureBank", "MOOC"]
_st = None


def minilm(names):
    global _st
    if _st is None:
        from sentence_transformers import SentenceTransformer
        _st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    return _st.encode(names, normalize_embeddings=True, batch_size=64)


def label_count_features(P, y):
    pre, post, deg = {}, {}, {}
    for (a, b), t in zip(P, y):
        deg[a] = deg.get(a, 0) + 1; deg[b] = deg.get(b, 0) + 1
        if t == 1:
            pre[a] = pre.get(a, 0) + 1; post[b] = post.get(b, 0) + 1
    def f(c):
        p, q, d = pre.get(c, 0), post.get(c, 0), deg.get(c, 0)
        return (p - q) / (p + q + 1), (p + q) / (d + 1)
    def F(Q):
        R = []
        for a, b in Q:
            ra, sa = f(a); rb, sb = f(b); R.append([ra, sa, rb, sb, ra - rb, sa - sb])
        return np.array(R)
    return F


rows = []
for ds in DS:
    E = pd.read_csv(f"{ROOT}/DGCPL/data/{ds}/bert_embeddings.csv")
    Bz = PCA(n_components=64, random_state=0).fit_transform(np.stack(E["bert_embedding"].apply(lambda x: np.fromstring(x, sep=",")).values))
    names = pd.read_csv(f"{ROOT}/DGCPL/data/{ds}/concepts_index.csv", header=None, keep_default_na=False)[1].astype(str).str.replace("_", " ").tolist()
    Mz = PCA(n_components=64, random_state=0).fit_transform(minilm(names))
    sym = lambda Z, P: np.hstack([np.abs(Z[P[:, 0]] - Z[P[:, 1]]), Z[P[:, 0]] * Z[P[:, 1]]])
    dirf = lambda Z, P: np.hstack([Z[P[:, 0]], Z[P[:, 1]], Z[P[:, 0]] - Z[P[:, 1]], Z[P[:, 0]] * Z[P[:, 1]]])
    for fd in sorted(glob.glob(f"{root}/{ds}/fold*")):
        k = int(fd[-1])
        tr = pd.concat([pd.read_csv(f"{fd}/train.csv"), pd.read_csv(f"{fd}/val.csv")])
        te = pd.read_csv(f"{fd}/test.csv")
        Ptr = tr[["start_concept", "end_concept"]].to_numpy(); y = tr.result.to_numpy(); Pte = te[["start_concept", "end_concept"]].to_numpy()
        N = label_count_features(Ptr, y)
        o = te.rename(columns={"start_concept": "c1", "end_concept": "c2", "result": "y"}).copy(); o["fold"] = k; o["benchmark"] = ds
        for nm, (A, T) in {"label_counts": (N(Ptr), N(Pte)), "bert_dir": (dirf(Bz, Ptr), dirf(Bz, Pte)), "bert_sym": (sym(Bz, Ptr), sym(Bz, Pte)),
                           "minilm_dir": (dirf(Mz, Ptr), dirf(Mz, Pte)), "minilm_sym": (sym(Mz, Ptr), sym(Mz, Pte))}.items():
            o[nm] = LogisticRegression(max_iter=5000, C=0.5).fit(A, y).predict_proba(T)[:, 1]
        rows.append(o)
pd.concat(rows).to_csv(out, index=False); print("wrote", out, len(pd.concat(rows)))
