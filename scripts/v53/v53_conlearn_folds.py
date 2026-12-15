#!/usr/bin/env python3
"""v53 (exploratory): released ConLearn code (commit 5574fad) under concept-group five-fold evaluation on its two
released MOOC sets, with the two baselines of conlearn_baselines.py scored on the same rows (Supplementary S13).
Concepts are permuted with seed 100 and cut into five groups; in fold k every positive that touches a group-k concept
is a test positive (scored with its reverse and one random non-prerequisite pair as negatives, rng seed 7 + k), and a
tenth of the remaining positives is the validation set. Training follows conlearn_audit.py mode M3 (released
defaults; the second concept indexed correctly; graph from training positives at evaluation). Writes one CSV of
test-row predictions per fold.
usage: python v53_conlearn_folds.py --code CONLEARN_DIR --dataset DSA --fold 0 [--seed 2021] --out DIR"""
import sys, os, json, random, argparse, numpy as np, torch, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
ap = argparse.ArgumentParser(); ap.add_argument('--code', required=True); ap.add_argument('--dataset', default='DSA')
ap.add_argument('--fold', type=int, required=True); ap.add_argument('--seed', type=int, default=2021); ap.add_argument('--epochs', type=int, default=100)
ap.add_argument('--patience', type=int, default=60); ap.add_argument('--out', required=True)
a = ap.parse_args(); out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True); os.chdir(a.code); sys.path.insert(0, a.code)
torch.set_num_threads(max(1, os.cpu_count() // 2))
import model as M, train as T, utils as U
_load = torch.load
M.torch.load = lambda p, map_location=None, **k: _load(p.replace('/data/sunhao/code/ConLearn/', ''), map_location='cpu', weights_only=False)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
con2id, id2con, pre_dict, pre_rev, pre_list = U.construct_input(a.dataset)
class O: pass
o = O(); o.hidden_size, o.bert_size, o.glove_size, o.usebert, o.useglove, o.updatebert, o.updateglove = 128, 768, 300, True, False, True, False
o.step, o.n_head, o.dropout_p, o.dataset, o.device = 2, 4, 0.5, a.dataset, 'cpu'
C = sorted(id2con); rng = random.Random(100); rng.shuffle(C); grp = {c: i % 5 for i, c in enumerate(C)}
allp = [[c, x] for c in pre_dict for x in pre_dict[c]]
held = {c for c in C if grp[c] == a.fold}
seen = [p for p in allp if p[0] not in held and p[1] not in held]; random.Random(a.seed).shuffle(seen); nv = len(seen) // 10
split = {'train': seen[nv:], 'validate': seen[:nv], 'test': [p for p in allp if p[0] in held or p[1] in held]}
def batches(P, bs=512):
    P = list(P); random.shuffle(P)
    for i in range(0, len(P), bs):
        b = torch.tensor(P[i:i + bs]).T; yield (b[0], b[1])
def build(gpairs, inst, y):
    node = np.array(sorted({c for p in inst + gpairs for c in p})); pos = {c: i for i, c in enumerate(node)}
    u = np.zeros((len(node), len(node)))
    for s, t in gpairs: u[pos[s]][pos[t]] = 1
    si = u.sum(0); si[si == 0] = 1; so = u.sum(1); so[so == 0] = 1
    A = np.concatenate([u / si, (u.T / so)]).T
    return torch.FloatTensor(A), torch.LongTensor(node), torch.tensor([pos[p[0]] for p in inst]), torch.tensor([pos[p[1]] for p in inst]), torch.tensor(y, dtype=torch.float)
def graph(batch):
    pos = [[batch[0][i].item(), batch[1][i].item()] for i in range(batch[0].shape[0])]
    thr = len(pos) * 0.5; g = [p for i, p in enumerate(pos) if i < thr]; lab = [p for i, p in enumerate(pos) if i >= thr]
    lab = lab + lab[:int(0.5 * len(lab))]; y = [1] * len(lab)
    inst, y = T.generate_negative_samples(id2con, pre_dict, pre_rev, lab, y)
    return build(g, inst, y)
def instances(P, r):
    X, y = [], []
    for s, t in P:
        X += [[s, t], [t, s]]; y += [1, 0]
        while True:
            q = r.choice(C)
            if q != s and q not in pre_dict[s] and s not in pre_dict.get(q, []): break
        X.append([s, q]); y.append(0)
    return X, y
Xv, yv = instances(split['validate'], random.Random(7)); Xte, yte = instances(split['test'], random.Random(7 + a.fold))
def score(model, X, y):
    model.eval()
    with torch.no_grad():
        A, items, i1, i2, _ = build(split['train'], X, y); return model(items, A, i1, i2)[:, 0].numpy()
model = M.Con_learn(o, len(id2con))
opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=1e-2)
crit = torch.nn.BCELoss(); best, best_state, wait = -1, None, 0
from sklearn.metrics import f1_score
for ep in range(a.epochs):
    model.train()
    for b in batches(split['train']):
        A, items, i1, i2, y = graph(b); opt.zero_grad(); loss = crit(model(items, A, i1, i2).squeeze(1), y); loss.backward(); opt.step()
    v = f1_score(yv, score(model, Xv, yv) > 0.5)
    if v > best: best, best_state, wait = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
    else:
        wait += 1
        if wait >= a.patience: break
model.load_state_dict(best_state); p_cl = score(model, Xte, yte)
# baselines on the same rows
E_ = torch.load(f'fine_tuning/{a.dataset}_model/{a.dataset}_bert_embeddings.pt', map_location='cpu', weights_only=False).numpy()
Z = PCA(64, random_state=0).fit_transform(E_)
Xtr, ytr = instances(split['train'], random.Random(a.seed)); Xtr, ytr, Xt = np.array(Xtr), np.array(ytr), np.array(Xte)
f = lambda X: np.hstack([Z[X[:, 0]], Z[X[:, 1]], Z[X[:, 0]] - Z[X[:, 1]], Z[X[:, 0]] * Z[X[:, 1]]])
p_bd = LogisticRegression(C=0.5, max_iter=4000).fit(f(Xtr), ytr).predict_proba(f(Xt))[:, 1]
pre_n = {c: 0 for c in C}; post_n = {c: 0 for c in C}; deg = {c: 0 for c in C}
for (s, t), yy in zip(Xtr, ytr):
    deg[s] += 1; deg[t] += 1
    if yy: post_n[s] += 1; pre_n[t] += 1
r_ = lambda c: (pre_n[c] - post_n[c]) / (pre_n[c] + post_n[c] + 1); s_ = lambda c: (pre_n[c] + post_n[c]) / (deg[c] + 1)
g_ = lambda X: np.array([[r_(u), s_(u), r_(w), s_(w), r_(u) - r_(w)] for u, w in X])
p_lc = LogisticRegression(C=0.5, max_iter=4000).fit(g_(Xtr), ytr).predict_proba(g_(Xt))[:, 1]
D = pd.DataFrame({'dataset': a.dataset, 'fold': a.fold, 'seed': a.seed, 'a': Xt[:, 0], 'b': Xt[:, 1], 'y': yte,
                  'unseen': [int(u in held) + int(w in held) for u, w in Xt], 'conlearn': p_cl, 'bert_dir': p_bd, 'label_count': p_lc})
D.to_csv(f'{out}/pred_{a.dataset}_fold{a.fold}_seed{a.seed}.csv', index=False)
print('RESULT', json.dumps({'dataset': a.dataset, 'fold': a.fold, 'seed': a.seed, 'epochs_run': ep + 1, 'best_val_f1': best,
      'n_train': len(split['train']), 'n_test_rows': len(D), 'auc': {c: roc_auc_score(D.y, D[c]) for c in ('conlearn', 'bert_dir', 'label_count')}}), flush=True)
