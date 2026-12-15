#!/usr/bin/env python3
"""Exploratory audit of the released ConLearn code (github.com/sunhaonlp/ConLearn, commit 5574fad) on its two
released datasets (DSA, ML). The released modules are imported unchanged; this harness only supplies the paths, the
CPU device and four evaluation modes:
  M0 released : released split (by position in each concept's prerequisite list), released construct_graph for training
                and evaluation (graph from half of each batch's positives; second pair index taken from the first concept)
  M1 index fix: as M0, but the second concept of a pair is indexed correctly (train and test)
  M2 no test labels in input: as M1 for training; at evaluation the graph is built from training positives only, and every
                test positive is scored against its reverse and one random non-prerequisite pair
  M3 concept-disjoint: as M2, with a fifth of the concepts withheld from training (seeded); test = positives touching them
Metrics: F1 at 0.5 (the paper's metric) and AUC, on the evaluation instances of each mode."""
import sys, os, json, random, argparse, numpy as np, torch
from sklearn.metrics import roc_auc_score, f1_score
ap = argparse.ArgumentParser(); ap.add_argument('--code', required=True); ap.add_argument('--dataset', default='DSA')
ap.add_argument('--mode', default='M0'); ap.add_argument('--seed', type=int, default=2021); ap.add_argument('--epochs', type=int, default=100)
ap.add_argument('--patience', type=int, default=60); ap.add_argument('--out', default='results.jsonl')
a = ap.parse_args(); os.chdir(a.code); sys.path.insert(0, a.code)
import model as M, train as T, utils as U
_load = torch.load
M.torch.load = lambda p, map_location=None, **k: _load(p.replace('/data/sunhao/code/ConLearn/', ''), map_location='cpu', weights_only=False)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
con2id, id2con, pre_dict, pre_rev, pre_list = U.construct_input(a.dataset)
class O: pass
o = O(); o.hidden_size, o.bert_size, o.glove_size, o.usebert, o.useglove, o.updatebert, o.updateglove = 128, 768, 300, True, False, True, False
o.step, o.n_head, o.dropout_p, o.dataset, o.device = 2, 4, 0.5, a.dataset, 'cpu'
ratio_train, ratio_test = (0.8, 0.9) if a.dataset == 'LectureBank' else (0.6, 0.7)
# released split (dataset.py), reproduced on lists so that the modes share it
split = {'train': [], 'validate': [], 'test': []}
for c in pre_dict:
    L = pre_dict[c]; n = len(L)
    split['train'] += [[c, x] for x in L[:int(ratio_train * n)]]
    split['validate'] += [[c, x] for x in L[int(ratio_train * n):int(ratio_test * n)]]
    split['test'] += [[c, x] for x in L[int(ratio_test * n):]]
if a.mode == 'M3':
    C = sorted(id2con); rng = random.Random(100); rng.shuffle(C); held = set(C[:len(C) // 5])
    allp = [[c, x] for c in pre_dict for x in pre_dict[c]]
    seen = [p for p in allp if p[0] not in held and p[1] not in held]; random.Random(a.seed).shuffle(seen)
    nv = len(seen) // 10
    split = {'train': seen[nv:], 'validate': seen[:nv], 'test': [p for p in allp if p[0] in held or p[1] in held]}
fix = a.mode != 'M0'
def batches(P, bs=512, shuffle=True):
    P = list(P);
    if shuffle: random.shuffle(P)
    for i in range(0, len(P), bs):
        b = torch.tensor(P[i:i + bs]).T; yield (b[0], b[1])
# re-implement construct_graph with the index fixed, otherwise identical to train.py lines 28-80
def graph(batch, fixed):
    pos = [[batch[0][i].item(), batch[1][i].item()] for i in range(batch[0].shape[0])]
    thr = len(pos) * 0.5; g = [p for i, p in enumerate(pos) if i < thr]; lab = [p for i, p in enumerate(pos) if i >= thr]
    lab = lab + lab[:int(0.5 * len(lab))]; y = [1] * len(lab)
    inst, y = T.generate_negative_samples(id2con, pre_dict, pre_rev, lab, y)
    return build(g, inst, y, fixed)
def build(gpairs, inst, y, fixed):
    node = np.array(sorted({c for p in inst + gpairs for c in p})); pos = {c: i for i, c in enumerate(node)}
    u = np.zeros((len(node), len(node)))
    for s, t in gpairs: u[pos[s]][pos[t]] = 1
    si = u.sum(0); si[si == 0] = 1; so = u.sum(1); so[so == 0] = 1
    A = np.concatenate([u / si, (u.T / so)]).T
    i1 = [pos[p[0]] for p in inst]; i2 = [pos[p[1] if fixed else p[0]] for p in inst]
    return torch.FloatTensor(A), torch.LongTensor(node), torch.tensor(i1), torch.tensor(i2), torch.tensor(y, dtype=torch.float)
def eval_instances(P, rng):
    inst, y = [], []
    allc = sorted(id2con)
    for s, t in P:
        inst += [[s, t], [t, s]]; y += [1, 0]
        while True:
            r = rng.choice(allc)
            if r != s and r not in pre_dict[s] and s not in pre_dict.get(r, []): break
        inst.append([s, r]); y.append(0)
    return inst, y
def evaluate(model, P, final=False):
    model.eval(); ys, ps = [], []
    with torch.no_grad():
        if a.mode in ('M0', 'M1'):
            for b in batches(P, shuffle=True):
                A, items, i1, i2, y = T.construct_graph(b, 'cpu', pre_dict, pre_rev, id2con) if a.mode == 'M0' else graph(b, fixed=True)
                ps += model(items, A, i1, i2)[:, 0].tolist(); ys += y.tolist()
        else:
            inst, y = eval_instances(P, random.Random(7))
            A, items, i1, i2, yy = build(split['train'], inst, y, True)
            ps = model(items, A, i1, i2)[:, 0].tolist(); ys = y
    ys, ps = np.array(ys), np.array(ps)
    return {'f1': float(f1_score(ys, ps > 0.5)), 'auc': float(roc_auc_score(ys, ps)), 'n': int(len(ys)), 'pos': int(ys.sum())}
model = M.Con_learn(o, len(id2con))
opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=1e-2)
crit = torch.nn.BCELoss(); best, best_state, wait = -1, None, 0
for ep in range(a.epochs):
    model.train()
    for b in batches(split['train']):
        A, items, i1, i2, y = T.construct_graph(b, 'cpu', pre_dict, pre_rev, id2con) if a.mode == 'M0' else graph(b, fixed=True)
        opt.zero_grad(); loss = crit(model(items, A, i1, i2).squeeze(1), y); loss.backward(); opt.step()
    v = evaluate(model, split['validate'])['f1']
    if v > best: best, best_state, wait = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
    else:
        wait += 1
        if wait >= a.patience: break
model.load_state_dict(best_state); r = evaluate(model, split['test'], final=True)
r.update(dataset=a.dataset, mode=a.mode, seed=a.seed, epochs_run=ep + 1, best_val_f1=best, n_train=len(split['train']), n_test_pos=len(split['test']))
print('RESULT', json.dumps(r), flush=True); open(a.out, 'a').write(json.dumps(r) + '\n')
