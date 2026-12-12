#!/usr/bin/env python3
"""v48 (revision): fold files for the GPU sensitivity runs.

A  lbfix   : concept-group folds on the corrected LectureBank labels (as v47_lbfix_baselines.py; E1 folds).
B  fixed   : CPL-CD folds rebuilt without the split-script index error (no training pair dropped);
             validation = random 1/9 of the remaining pairs (the released 1:8 ratio), random_state = fold.
C  cval    : same test sets as B; validation = all training pairs that touch a second, disjoint group of
             validation concepts (1/8 of the non-withheld concepts, seed 200 + fold), so model selection
             also happens on concepts the model has not seen.
Concept groups: numpy default_rng(100) permutation mod 5 over the concepts of the DGCPL pair files (as CPL-CD).
"""
import os, json, numpy as np, pandas as pd

ROOT = os.environ.get("AUDIT_WORK", "."); OUT = f"{ROOT}/release/v48_folds"
DS = ("University_Course", "LectureBank", "MOOC")


def groups(pairs):
    C = np.array(sorted(set(pairs.start_concept) | set(pairs.end_concept)))
    return dict(zip(C, np.random.default_rng(100).permutation(len(C)) % 5))


def write(d, tr, va, te):
    os.makedirs(d, exist_ok=True)
    for n, x in (("train", tr), ("val", va), ("test", te)):
        x.to_csv(f"{d}/{n}.csv", index=False)


stats = []
for ds in DS:
    dg = pd.concat([pd.read_csv(f"{ROOT}/DGCPL/data/{ds}/{s}.csv") for s in ("train", "val", "test")])
    dg = dg.drop_duplicates().reset_index(drop=True)
    g = groups(dg)
    for k in range(5):
        a, b = dg.start_concept.map(g), dg.end_concept.map(g)
        te = dg[(a == k) | (b == k)].copy()
        te["setting"] = np.where((a[te.index] == k) & (b[te.index] == k), "both_unseen", "one_unseen")
        rest = dg[(a != k) & (b != k)].reset_index(drop=True)
        # B: pair-level validation, nothing dropped
        va = rest.sample(frac=1 / 9, random_state=k); tr = rest.drop(va.index)
        write(f"{OUT}/fixed/{ds}/fold{k}", tr, va, te)
        # C: concept-disjoint validation
        seen = np.array(sorted(c for c in g if g[c] != k and (c in set(rest.start_concept) | set(rest.end_concept))))
        vc = set(np.random.default_rng(200 + k).choice(seen, max(1, len(seen) // 8), replace=False))
        m = rest.start_concept.isin(vc) | rest.end_concept.isin(vc)
        write(f"{OUT}/cval/{ds}/fold{k}", rest[~m], rest[m], te)
        rel = pd.concat([pd.read_csv(f"{ROOT}/release/cpl-cd-splits/{ds}/fold{k}/{s}.csv") for s in ("train", "val")])
        stats.append(dict(benchmark=ds, fold=k, released_trainval=len(rel), fixed_trainval=len(rest),
                          dropped_in_release=len(rest) - len(rel), test=len(te),
                          cval_train=int((~m).sum()), cval_val=int(m.sum()), cval_val_concepts=len(vc)))
# A: corrected LectureBank labels
allp = pd.read_csv(f"{ROOT}/results/v47/LectureBank_fixed_pairs.csv")
g = groups(allp)
for k in range(5):
    a, b = allp.start_concept.map(g), allp.end_concept.map(g)
    te = allp[(a == k) | (b == k)].copy()
    te["setting"] = np.where((te.start_concept.map(g) == k) & (te.end_concept.map(g) == k), "both_unseen", "one_unseen")
    tr = allp[(a != k) & (b != k)].reset_index(drop=True)
    va = tr.sample(frac=0.1, random_state=k); trn = tr.drop(va.index)
    write(f"{OUT}/lbfix/LectureBank/fold{k}", trn, va, te)
S = pd.DataFrame(stats); S.to_csv(f"{OUT}/fold_stats_v48.csv", index=False); print(S.to_string())
