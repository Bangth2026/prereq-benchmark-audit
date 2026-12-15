#!/usr/bin/env python3
"""v53 (exploratory): evaluate the ConLearn concept-group five-fold runs (v53_conlearn_folds.py) for Supplementary
Table S17. For each dataset, probabilities are averaged over the three training seeds per test row; AUC is computed
within each fold and averaged over folds (as in main-text Table 9), on all test rows (>=1 unseen) and on rows with
both concepts withheld. Intervals: two-way concept bootstrap, 2,000 replicates; one multinomial weight per concept is
shared by the five folds of a replicate, and differences are taken replicate by replicate.
usage (repository root): python scripts/v53/v53_conlearn_folds_eval.py"""
import glob, json, os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R = os.environ.get('AUDIT_WORK', '.'); D = f'{R}/results/v53/conlearn_folds'
S = ['conlearn', 'bert_dir', 'label_count']; B = 2000; res = {}
P = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{D}/pred_*.csv'))])
for ds, g in P.groupby('dataset'):
    assert sorted(g.seed.unique()) == [1, 2, 2021] and sorted(g.fold.unique()) == [0, 1, 2, 3, 4]
    G = g.groupby(['fold', 'a', 'b', 'y', 'unseen'], as_index=False)[S].mean()
    seeds_auc = {str(s): {c: float(np.mean([roc_auc_score(h.y, h[c]) for _, h in gs.groupby('fold')])) for c in S} for s, gs in g.groupby('seed')}
    for sub, H in (('ge1', G), ('both', G[G.unseen == 2])):
        folds = [h.reset_index(drop=True) for _, h in H.groupby('fold')]
        pt = {c: float(np.mean([roc_auc_score(h.y, h[c]) for h in folds])) for c in S}
        M = np.array(sorted(set(H.a) | set(H.b))); idx = {m: i for i, m in enumerate(M)}; rng = np.random.default_rng(0)
        rep = {c: [] for c in S}
        for _ in range(B):
            w = np.bincount(rng.integers(0, len(M), len(M)), minlength=len(M)); vals = {c: [] for c in S}; ok = True
            for h in folds:
                rows = np.repeat(np.arange(len(h)), w[h.a.map(idx)] * w[h.b.map(idx)])
                if len(set(h.y.to_numpy()[rows])) < 2: ok = False; break
                for c in S: vals[c].append(roc_auc_score(h.y.to_numpy()[rows], h[c].to_numpy()[rows]))
            if ok:
                for c in S: rep[c].append(np.mean(vals[c]))
        rep = {c: np.array(v) for c, v in rep.items()}; q = lambda x: [float(np.quantile(x, .025)), float(np.quantile(x, .975))]
        r = {'rows': int(len(H)), 'pairs_pos': int(H.y.sum()), 'replicates': int(len(rep['conlearn']))}
        for c in S: r[c] = pt[c]; r[c + '_ci'] = q(rep[c])
        for c in ('bert_dir', 'label_count'):
            r['conlearn_minus_' + c] = pt['conlearn'] - pt[c]; r['conlearn_minus_' + c + '_ci'] = q(rep['conlearn'] - rep[c])
        res[f'{ds}|{sub}'] = r
        print(ds, sub, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if not k.endswith('_ci')}, [round(x, 3) for x in r['conlearn_minus_bert_dir_ci']])
    res[f'{ds}|per_seed_fold_mean_ge1'] = seeds_auc
json.dump(res, open(f'{R}/results/v53/conlearn_folds_eval.json', 'w'), indent=1)
