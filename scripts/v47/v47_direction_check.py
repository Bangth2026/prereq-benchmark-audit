# v47 exploratory (added after the registered results): does each scorer read direction or only relatedness?
# On concept-fold test rows, split negatives into reversed positives (b, a) and other negatives.
# Direction AUC: positives vs their reversed pairs; relatedness AUC: positives vs other negatives.
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
B = '/home/claude/bench'
S = json.load(open(f'{B}/results/v47/llm_scores.json')); T = json.load(open(f'{B}/results/v47/llm_lbfix_scores.json'))
cols = ['llm', 'bert_dir', 'minilm_dir', 'bert_sym', 'minilm_sym']

def load(ds):
    if ds == 'LectureBank_fixed':
        D = pd.read_csv(f'{B}/results/v47/lbfix_baselines.csv'); L = pd.DataFrame(T['scores'], columns=['c1', 'c2', 'llm']); sc = T['scale']
    else:
        D = pd.read_csv(f'{B}/results/v45/baselines_{ds}.csv'); L = pd.DataFrame(S['scores'][ds], columns=['c1', 'c2', 'llm']); sc = S['scale']
    D = D.rename(columns={'start_concept': 'c1', 'end_concept': 'c2', 'result': 'y'}); L['llm'] /= sc
    D = D.merge(L, on=['c1', 'c2'], how='left'); assert D.llm.notna().all()
    D = D.drop_duplicates(['c1', 'c2', 'fold'])
    pos = set(zip(D.c1[D.y == 1], D.c2[D.y == 1]))
    D['kind'] = np.where(D.y == 1, 'pos', np.where([(b, a) in pos for a, b in zip(D.c1, D.c2)], 'rev', 'other'))
    return D

def boot(sub, col, Bn=2000, seed=0):
    rng = np.random.default_rng(seed); C = np.array(sorted(set(sub.c1) | set(sub.c2))); ci = {c: i for i, c in enumerate(C)}
    ia = sub.c1.map(ci).to_numpy(); ib = sub.c2.map(ci).to_numpy(); y = sub.y.to_numpy(); s = sub[col].to_numpy(); out = []
    for _ in range(Bn):
        w = np.bincount(rng.integers(0, len(C), len(C)), minlength=len(C)); idx = np.repeat(np.arange(len(sub)), w[ia] * w[ib])
        if len(set(y[idx])) == 2: out.append(roc_auc_score(y[idx], s[idx]))
    return [float(np.quantile(out, .025)), float(np.quantile(out, .975))]

res = {}
for ds in ('University_Course', 'MOOC', 'LectureBank_fixed'):
    D = load(ds); r = {'n_pos': int((D.kind == 'pos').sum()), 'n_rev': int((D.kind == 'rev').sum()), 'n_other': int((D.kind == 'other').sum())}
    for task, sub in (('direction', D[D.kind != 'other']), ('relatedness', D[D.kind != 'rev'])):
        for c in cols:
            r[f'{task}|{c}'] = [float(roc_auc_score(sub.y, sub[c]))] + (boot(sub, c) if c in ('llm', 'bert_dir', 'minilm_dir') else [])
    res[ds] = r
    print(ds, {k: (v if isinstance(v, int) else [round(x, 3) for x in v]) for k, v in r.items()})
json.dump(res, open(f'{B}/results/v47/direction_check.json', 'w'), indent=1)
