#!/usr/bin/env python3
"""v49 (exploratory): structural leakage from order properties in AL-CPL and Course (RefD).
For each label set: share of positives (a,b) whose reverse (b,a) is a labelled negative; share of positives implied by
transitivity of other positives; AUC of three label-free-at-test rules under a random 5-fold pair split
(folds grouped by unordered pair, as in Section 5.6): R-rev (score 0 if the reverse is a training positive, else 0.5),
R-trans (score 1 if a training-positive path a->...->b exists, else 0.5), and their combination."""
import os, glob, json, numpy as np, networkx as nx
from sklearn.metrics import roc_auc_score
B = os.environ.get("EXT_DATA", "/home/claude/ext")  # local clones of harrylclc/AL-CPL-dataset and harrylclc/RefD-dataset

def load():
    D = {}
    for f in sorted(glob.glob(f"{B}/AL-CPL-dataset/data/*.pairs")):
        P = [tuple(l.strip().split(",")[:2]) for l in open(f, encoding="utf-8", errors="ignore") if l.strip()]
        Q = {tuple(l.strip().split(",")[:2]) for l in open(f.replace(".pairs", ".preqs"), encoding="utf-8", errors="ignore") if l.strip()}
        P = sorted(set(P) | Q); D["AL-CPL " + os.path.basename(f)[:-6].replace("_", " ")] = (P, [int(p in Q) for p in P])
    for dom in ("CS", "MATH"):
        pos = [tuple(l.rstrip("\n").split("\t")[:2]) for l in open(f"{B}/RefD-dataset/Course/{dom}.edges", encoding="utf-8") if "\t" in l]
        neg = [tuple(l.rstrip("\n").split("\t")[:2]) for l in open(f"{B}/RefD-dataset/Course/{dom}.edges_neg", encoding="utf-8") if "\t" in l]
        d = {p: 1 for p in pos}; [d.setdefault(p, 0) for p in neg]
        D[f"Course {dom} (RefD)"] = (list(d), list(d.values()))
    return D


def main():
    out = {}
    for name, (P, y) in load().items():
        y = np.array(y); L = dict(zip(P, y)); pos = {p for p, t in L.items() if t == 1}
        rev_neg = np.mean([L.get((b, a)) == 0 for a, b in pos])
        G = nx.DiGraph(); G.add_edges_from(pos)
        implied = np.mean([nx.has_path(G.copy().__class__(list(set(G.edges()) - {(a, b)})), a, b) if False else
                           any(nx.has_path(G, m, b) for m in G.successors(a) if m != b) for a, b in pos])
        und = sorted({tuple(sorted(p)) for p in P}); r = np.random.default_rng(0).permutation(len(und)); fu = {und[j]: i % 5 for i, j in enumerate(r)}
        fo = np.array([fu[tuple(sorted(p))] for p in P]); s_rev = np.full(len(P), .5); s_tr = np.full(len(P), .5)
        for k in range(5):
            trpos = {P[i] for i in np.flatnonzero(fo != k) if y[i] == 1}; H = nx.DiGraph(); H.add_edges_from(trpos)
            for i in np.flatnonzero(fo == k):
                a, b = P[i]
                if (b, a) in trpos: s_rev[i] = 0
                if a in H and b in H and nx.has_path(H, a, b): s_tr[i] = 1
        comb = np.where(s_tr == 1, 1, s_rev)
        e = {"pairs": len(P), "positives": int(y.sum()), "share_pos_with_reverse_negative": float(rev_neg),
             "share_pos_implied_by_transitivity": float(implied),
             "auc_reverse_rule": float(roc_auc_score(y, s_rev)), "auc_transitivity_rule": float(roc_auc_score(y, s_tr)),
             "auc_combined": float(roc_auc_score(y, comb)),
             "coverage_reverse": float(np.mean(s_rev != .5)), "coverage_transitivity": float(np.mean(s_tr != .5))}
        out[name] = e; print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in e.items()})
    json.dump(out, open("/home/claude/bench/results/v48/v49_order_rules.json", "w"), indent=1)
    

if __name__ == "__main__":
    main()
