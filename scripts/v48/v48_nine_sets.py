#!/usr/bin/env python3
"""v48 (exploratory; recomputes the v43 extension for the supplementary table).
Label sets: AL-CPL (4 domains), LectureBank NLP (1.0 annotation), LectureBankCD BIO and CV, University Course (PREREQ).
For each: label-count LR and directional MiniLM LR under a random pair split (5 folds grouped by unordered pair), and the
directional MiniLM LR under concept-group 5-fold (test = pairs with >=1 withheld concept; also both-withheld),
with 95% two-way concept-bootstrap intervals (1,000 replicates). LR: C = 0.5; MiniLM vectors reduced to 64 dims by PCA.
"""
import glob, os, csv, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sentence_transformers import SentenceTransformer

B = os.environ.get("AUDIT_WORK", ".")
clean = lambda s: str(s).replace("_", " ").replace("(", "").replace(")", "").strip()


def load():
    D = {}
    for f in sorted(glob.glob(f"{B}/AL-CPL-dataset/data/*.pairs")):
        P = [tuple(l.strip().split(",")[:2]) for l in open(f, encoding="utf-8", errors="ignore") if l.strip()]
        Q = {tuple(l.strip().split(",")[:2]) for l in open(f.replace(".pairs", ".preqs"), encoding="utf-8", errors="ignore") if l.strip()}
        P = sorted(set(P) | Q); D["AL-CPL " + os.path.basename(f)[:-6].replace("_", " ")] = (P, [int(p in Q) for p in P])
    names = {int(r[0]): r[1] for r in csv.reader(open(f"{B}/LectureBank/LB-Paper/208topics.csv", encoding="utf-8", errors="ignore")) if r and r[0].strip().isdigit()}
    a = pd.read_csv(f"{B}/LectureBank/LB-Paper/prerequisite_annotation.csv", header=None); a = a[a[0].isin(names) & a[1].isin(names)]
    D["LectureBank NLP (1.0)"] = (list(zip(a[0].map(names), a[1].map(names))), list(a[2].astype(int)))
    for dom in ("BIO", "CV"):
        t = pd.read_csv(f"{B}/LectureBank/LB-Paper/LectureBankCD/data/{dom}.topics.tsv", sep="\t", header=None); nm = dict(zip(t[0], t[1]))
        a = pd.read_csv(f"{B}/LectureBank/LB-Paper/LectureBankCD/data/{dom}.annotation.csv", header=None); a = a[a[0].isin(nm) & a[1].isin(nm)]
        D[f"LectureBankCD {dom}"] = (list(zip(a[0].map(nm), a[1].map(nm))), list(a[2].astype(int)))
    rows = {}
    for f in glob.glob(f"{B}/PREREQ-IAAI-19/datasets/University Course Dataset/train_test_5fold/*_0.txt"):
        for l in open(f, encoding="utf-8", errors="ignore"):
            p = l.strip().split("\t") if "\t" in l else l.strip().split(",")
            if len(p) == 3 and p[2].strip() in ("0", "1"):
                rows[(p[0], p[1])] = int(p[2])
    D["University Course (PREREQ)"] = (list(rows), list(rows.values()))
    return D


def lc_feats(Ptr, ytr):
    pre, post, deg = {}, {}, {}
    for (a, b), t in zip(Ptr, ytr):
        deg[a] = deg.get(a, 0) + 1; deg[b] = deg.get(b, 0) + 1
        if t: pre[a] = pre.get(a, 0) + 1; post[b] = post.get(b, 0) + 1
    f = lambda c: ((pre.get(c, 0) - post.get(c, 0)) / (pre.get(c, 0) + post.get(c, 0) + 1), (pre.get(c, 0) + post.get(c, 0)) / (deg.get(c, 0) + 1))
    return lambda Q: np.array([[*f(a), *f(b), f(a)[0] - f(b)[0], f(a)[1] - f(b)[1]] for a, b in Q])


def boot(c1, c2, y, s, B_=1000, seed=0):
    C = sorted(set(c1) | set(c2)); ci = {c: i for i, c in enumerate(C)}; ia = np.array([ci[x] for x in c1]); ib = np.array([ci[x] for x in c2])
    rng = np.random.default_rng(seed); out = []
    for _ in range(B_):
        w = np.bincount(rng.integers(0, len(C), len(C)), minlength=len(C)); idx = np.repeat(np.arange(len(y)), w[ia] * w[ib])
        if len(set(y[idx])) == 2: out.append(roc_auc_score(y[idx], s[idx]))
    return [float(np.quantile(out, .025)), float(np.quantile(out, .975))]


enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu"); res = {}
for name, (P, y) in load().items():
    y = np.array(y); C = sorted({c for p in P for c in p})
    Z = PCA(n_components=min(64, len(C) - 1), random_state=0).fit_transform(enc.encode([clean(c) for c in C], normalize_embeddings=True)); E = dict(zip(C, Z))
    X = np.array([np.r_[E[a], E[b], E[a] - E[b], E[a] * E[b]] for a, b in P])
    und = sorted({tuple(sorted(p)) for p in P}); r = np.random.default_rng(0).permutation(len(und)); fu = {und[j]: i % 5 for i, j in enumerate(r)}
    fo = np.array([fu[tuple(sorted(p))] for p in P]); sl = np.zeros(len(P)); sm = np.zeros(len(P))
    for k in range(5):
        tr, te = fo != k, fo == k; F = lc_feats([P[i] for i in np.flatnonzero(tr)], y[tr])
        sl[te] = LogisticRegression(C=0.5, max_iter=5000).fit(F([P[i] for i in np.flatnonzero(tr)]), y[tr]).predict_proba(F([P[i] for i in np.flatnonzero(te)]))[:, 1]
        sm[te] = LogisticRegression(C=0.5, max_iter=5000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    g = dict(zip(C, np.random.default_rng(100).permutation(len(C)) % 5)); rows = []
    for k in range(5):
        ga = np.array([g[a] for a, b in P]); gb = np.array([g[b] for a, b in P]); te = (ga == k) | (gb == k); tr = ~te
        if len(set(y[tr])) < 2: continue
        s = LogisticRegression(C=0.5, max_iter=5000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        for i, v in zip(np.flatnonzero(te), s): rows.append((P[i][0], P[i][1], y[i], v, (ga[i] == k) and (gb[i] == k)))
    R = pd.DataFrame(rows, columns=["c1", "c2", "y", "s", "both"]); Rb = R[R.both]
    e = {"concepts": len(C), "pairs": len(P), "positives": int(y.sum()),
         "label_counts_pair_split": float(roc_auc_score(y, sl)), "minilm_dir_pair_split": float(roc_auc_score(y, sm)),
         "minilm_dir_concept_ge1": float(roc_auc_score(R.y, R.s)), "ci_ge1": boot(R.c1.tolist(), R.c2.tolist(), R.y.to_numpy(), R.s.to_numpy()),
         "n_both": len(Rb), "minilm_dir_concept_both": float(roc_auc_score(Rb.y, Rb.s)) if Rb.y.nunique() == 2 else None}
    e["drop_pair_to_concept_ge1"] = e["minilm_dir_pair_split"] - e["minilm_dir_concept_ge1"]
    res[name] = e; print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items()}), flush=True)
json.dump(res, open(f"{B}/results/v48/nine_sets.json", "w"), indent=1)
