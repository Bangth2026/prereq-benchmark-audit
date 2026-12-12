#!/usr/bin/env python3
"""v48 (exploratory): corrected LectureBank labels with the negative mix of the DGCPL files.
Positives: the 915 E1 positives. Negatives: one half reversed E1 positives (pairs whose reverse is not itself positive,
sampled with seed 100), the other half drawn from the E1 negatives (seed 100). Same concept groups and fold protocol as E1.
Writes release/v48_folds/lbfix_matched/... and results/v48/lbfix_matched_pairs.csv."""
import os, numpy as np, pandas as pd
R = os.environ.get("AUDIT_WORK", "."); fx = pd.read_csv(f"{R}/results/v47/LectureBank_fixed_pairs.csv")
pos = [(a, b) for a, b, y in fx.itertuples(index=False) if y == 1]; P = set(pos)
negs = [(a, b) for a, b, y in fx.itertuples(index=False) if y == 0]
cand = sorted({(b, a) for a, b in pos if (b, a) not in P}); rng = np.random.default_rng(100)
h = len(pos) // 2; rev = [cand[i] for i in rng.choice(len(cand), min(h, len(cand)), replace=False)]
rest = [negs[i] for i in np.random.default_rng(100).choice(len(negs), len(pos) - len(rev), replace=False)]
df = pd.DataFrame(sorted(pos) + rev + rest, columns=["start_concept", "end_concept"]); df["result"] = [1] * len(pos) + [0] * (len(rev) + len(rest))
df["neg_type"] = ["pos"] * len(pos) + ["reversed"] * len(rev) + ["unrelated"] * len(rest)
df.to_csv(f"{R}/results/v48/lbfix_matched_pairs.csv", index=False)
C = np.array(sorted(set(fx.start_concept) | set(fx.end_concept))); g = dict(zip(C, np.random.default_rng(100).permutation(len(C)) % 5))
for k in range(5):
    a, b = df.start_concept.map(g), df.end_concept.map(g)
    te = df[(a == k) | (b == k)].copy(); te["setting"] = np.where((a[te.index] == k) & (b[te.index] == k), "both_unseen", "one_unseen")
    tr = df[(a != k) & (b != k)].reset_index(drop=True); va = tr.sample(frac=0.1, random_state=k); trn = tr.drop(va.index)
    d = f"{R}/release/v48_folds/lbfix_matched/LectureBank/fold{k}"; os.makedirs(d, exist_ok=True)
    cols = ["start_concept", "end_concept", "result"]
    trn[cols].to_csv(f"{d}/train.csv", index=False); va[cols].to_csv(f"{d}/val.csv", index=False); te[cols + ["setting"]].to_csv(f"{d}/test.csv", index=False)
print("positives", len(pos), "reversed negatives", len(rev), "other negatives", len(rest), "candidates", len(cand))
