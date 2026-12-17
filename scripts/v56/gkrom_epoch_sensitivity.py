# v56: sensitivity of the registered GKROM analyses G1/G2 (osf.io/zrhn6) to training length.
# Re-uses the rows written by scripts/v50/gkrom/gkrom_eval_v50.py (results/v55/gkrom/gkrom_eval_rows.csv) and the
# same two-way concept bootstrap (2,000 resamples, seed 0). Only folds 2 and 3 ran the full 500 epochs.
import json, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
ROWS = sys.argv[1] if len(sys.argv) > 1 else 'results/v55/gkrom/gkrom_eval_rows.csv'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'results/v56/gkrom/gkrom_epoch_sensitivity.json'
REPORTED = 0.9417
EPOCHS = {0: 478, 1: 468, 2: 500, 3: 500, 4: 313}   # epochs run (fold 4: epochs 0-312)

def boot(df, cols, B=2000, seed=0):   # identical to gkrom_eval_v50.py
    rng = np.random.default_rng(seed); Cs = np.array(sorted(set(df.c1) | set(df.c2))); ci = {c: i for i, c in enumerate(Cs)}
    ia = df.c1.map(ci).to_numpy(); ib = df.c2.map(ci).to_numpy(); y = df.y.to_numpy(); out = {c: [] for c in cols}
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(Cs), len(Cs)), minlength=len(Cs)); idx = np.repeat(np.arange(len(df)), w[ia] * w[ib])
        if len(set(y[idx])) < 2: continue
        for c in cols: out[c].append(roc_auc_score(y[idx], df[c].to_numpy()[idx]))
    return {c: np.array(v) for c, v in out.items()}
q = lambda a: [float(np.quantile(a, .025)), float(np.quantile(a, .975))]

D = pd.read_csv(ROWS); D = D[D.both]
res = {'epochs_run': EPOCHS, 'reported_auc': REPORTED, 'per_fold': {}, 'subsets': {}}
for k, s in D.groupby('fold'):
    res['per_fold'][int(k)] = {'n': len(s), 'gkrom': roc_auc_score(s.y, s.gkrom), 'minilm_dir': roc_auc_score(s.y, s.minilm_dir),
                               'diff': roc_auc_score(s.y, s.gkrom) - roc_auc_score(s.y, s.minilm_dir)}
for name, folds in (('all_five', [0, 1, 2, 3, 4]), ('full_500_epochs', [2, 3]), ('at_least_468_epochs', [0, 1, 2, 3])):
    sub = D[D.fold.isin(folds)]; b = boot(sub, ['gkrom', 'minilm_dir'])
    a, m = roc_auc_score(sub.y, sub.gkrom), roc_auc_score(sub.y, sub.minilm_dir)
    r = {'folds': folds, 'n': len(sub), 'gkrom': a, 'gkrom_ci': q(b['gkrom']), 'minilm_dir': m, 'minilm_ci': q(b['minilm_dir']),
         'drop': REPORTED - a, 'drop_ci': q(REPORTED - b['gkrom']), 'diff': a - m, 'diff_ci': q(b['gkrom'] - b['minilm_dir'])}
    r['G1'] = bool(r['drop'] >= 0.05 and r['drop_ci'][0] > 0); r['G2'] = bool(r['diff_ci'][0] <= 0 <= r['diff_ci'][1])
    res['subsets'][name] = r
    print(name, {k: (round(v, 3) if isinstance(v, float) else ([round(x, 3) for x in v] if isinstance(v, list) and v and isinstance(v[0], float) else v)) for k, v in r.items()})
for k, v in res['per_fold'].items(): print('fold', k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})
json.dump(res, open(OUT, 'w'), indent=1)
