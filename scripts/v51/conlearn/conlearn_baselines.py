#!/usr/bin/env python3
"""Simple baselines on exactly the splits and evaluation instances of conlearn_audit.py modes M2 and M3:
BERT-dir: logistic regression (C = 0.5) on [e(a), e(b), e(a)-e(b), e(a)*e(b)] of ConLearn's released concept
embeddings (PCA 64); label counts: the label-count model of the main paper (Section 4.2) on the training positives.
Training negatives: the reverse and one random non-prerequisite pair per training positive (as in the evaluation)."""
import sys, os, json, random, argparse, numpy as np, torch
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
ap = argparse.ArgumentParser(); ap.add_argument('--code', required=True); ap.add_argument('--dataset', default='DSA')
ap.add_argument('--mode', default='M2'); ap.add_argument('--seed', type=int, default=2021); a = ap.parse_args()
os.chdir(a.code); sys.path.insert(0, a.code); import utils as U
con2id, id2con, pre_dict, pre_rev, pre_list = U.construct_input(a.dataset)
E_ = torch.load(f'fine_tuning/{a.dataset}_model/{a.dataset}_bert_embeddings.pt', map_location='cpu', weights_only=False).numpy()
Z = PCA(64, random_state=0).fit_transform(E_)
r1, r2 = 0.6, 0.7
split = {'train': [], 'test': []}
for c in pre_dict:
    L = pre_dict[c]; n = len(L); split['train'] += [[c, x] for x in L[:int(r1 * n)]]; split['test'] += [[c, x] for x in L[int(r2 * n):]]
if a.mode == 'M3':
    C = sorted(id2con); rng = random.Random(100); rng.shuffle(C); held = set(C[:len(C) // 5])
    allp = [[c, x] for c in pre_dict for x in pre_dict[c]]
    seen = [p for p in allp if p[0] not in held and p[1] not in held]; random.Random(a.seed).shuffle(seen)
    split = {'train': seen[len(seen) // 10:], 'test': [p for p in allp if p[0] in held or p[1] in held]}
allc = sorted(id2con)
def inst(P, rng):
    X, y = [], []
    for s, t in P:
        X += [[s, t], [t, s]]; y += [1, 0]
        while True:
            r = rng.choice(allc)
            if r != s and r not in pre_dict[s] and s not in pre_dict.get(r, []): break
        X.append([s, r]); y.append(0)
    return np.array(X), np.array(y)
Xtr, ytr = inst(split['train'], random.Random(a.seed)); Xte, yte = inst(split['test'], random.Random(7))
f = lambda X: np.hstack([Z[X[:, 0]], Z[X[:, 1]], Z[X[:, 0]] - Z[X[:, 1]], Z[X[:, 0]] * Z[X[:, 1]]])
p_bert = LogisticRegression(C=0.5, max_iter=4000).fit(f(Xtr), ytr).predict_proba(f(Xte))[:, 1]
pre_n = {c: 0 for c in allc}; post_n = {c: 0 for c in allc}; deg = {c: 0 for c in allc}
for (s, t), yy in zip(Xtr, ytr):
    deg[s] += 1; deg[t] += 1
    if yy: post_n[s] += 1; pre_n[t] += 1      # ConLearn pair (c, x): x is a prerequisite of c
r = lambda c: (pre_n[c] - post_n[c]) / (pre_n[c] + post_n[c] + 1); s_ = lambda c: (pre_n[c] + post_n[c]) / (deg[c] + 1)
g = lambda X: np.array([[r(a_), s_(a_), r(b_), s_(b_), r(a_) - r(b_)] for a_, b_ in X])
p_lc = LogisticRegression(C=0.5, max_iter=4000).fit(g(Xtr), ytr).predict_proba(g(Xte))[:, 1]
out = {'dataset': a.dataset, 'mode': a.mode, 'seed': a.seed, 'bert_dir_auc': roc_auc_score(yte, p_bert), 'label_count_auc': roc_auc_score(yte, p_lc), 'n': len(yte)}
print('BASE', json.dumps(out))
