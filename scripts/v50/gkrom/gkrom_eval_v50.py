# v50: registered GKROM analyses G1/G2 (osf.io/zrhn6) on all folds that have predictions. Same computation as
# scripts/v47/v47_gkrom_eval.py; paths come from the environment instead of the original absolute paths.
import os
import sys, glob, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer
G = os.environ.get('GKROM_DIR', 'gkrom'); P = os.environ.get('PRED_DIRS', 'prior:v50_out').split(':'); R = os.environ.get('OUT_DIR', 'v50_out'); DG = os.environ.get('DGCPL_MOOC', 'prior')
REPORTED = 0.9417   # GKROM (Zhang et al., 2025b), MOOC, authors' split
# concept groups exactly as in gkrom_kaggle.py
names = pd.read_csv(f'{G}/data/preprocess_data/MOOC/concepts_index.csv', header=None)
dg = pd.concat([pd.read_csv(f'{DG}/{x}.csv') for x in ('train', 'val', 'test')])
C = np.array(sorted(set(dg.start_concept) | set(dg.end_concept))); grp = dict(zip(C, np.random.default_rng(100).permutation(len(C)) % 5))
rest = sorted(set(names[0]) - set(C)); grp.update(dict(zip(rest, np.random.default_rng(101).permutation(len(rest)) % 5)))
enc = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
M = PCA(n_components=64, random_state=0).fit_transform(enc.encode(names[1].astype(str).str.replace('_', ' ').tolist(), normalize_embeddings=True))
dirf = lambda P: np.hstack([M[P[:, 0]], M[P[:, 1]], M[P[:, 0]] - M[P[:, 1]], M[P[:, 0]] * M[P[:, 1]]])
rows = []
files = {int(os.path.basename(f).split('fold')[-1][0]): f for d in P for f in glob.glob(f'{d}/pred_fold*.csv')}
folds = sorted(files)
for k in folds:
    d = f'{G}/v45_folds/k{k}'
    tr = pd.concat([pd.read_csv(f'{d}/depend_on_c_data_{s}.csv') for s in ('train', 'val')])
    te = pd.read_csv(files[k]); te.columns = ['c1', 'c2', 'y', 'gkrom']
    te['minilm_dir'] = LogisticRegression(max_iter=4000, C=0.5).fit(dirf(tr.iloc[:, :2].to_numpy()), tr.iloc[:, 2]).predict_proba(dirf(te[['c1', 'c2']].to_numpy()))[:, 1]
    te['fold'] = k; te['both'] = [(grp[a] == k) and (grp[b] == k) for a, b in zip(te.c1, te.c2)]
    rows.append(te)
os.makedirs(R, exist_ok=True); D = pd.concat(rows); D.to_csv(f'{R}/gkrom_eval_rows.csv', index=False)

def boot(df, cols, B=2000, seed=0):
    rng = np.random.default_rng(seed); Cs = np.array(sorted(set(df.c1) | set(df.c2))); ci = {c: i for i, c in enumerate(Cs)}
    ia = df.c1.map(ci).to_numpy(); ib = df.c2.map(ci).to_numpy(); y = df.y.to_numpy(); out = {c: [] for c in cols}
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(Cs), len(Cs)), minlength=len(Cs)); idx = np.repeat(np.arange(len(df)), w[ia] * w[ib])
        if len(set(y[idx])) < 2: continue
        for c in cols: out[c].append(roc_auc_score(y[idx], df[c].to_numpy()[idx]))
    return {c: np.array(v) for c, v in out.items()}
q = lambda a: [float(np.quantile(a, .025)), float(np.quantile(a, .975))]
res = {'folds': folds, 'reported_auc': REPORTED}
for part, sub in (('all', D), ('one', D[~D.both]), ('both', D[D.both])):
    b = boot(sub, ['gkrom', 'minilm_dir'])
    a, m = roc_auc_score(sub.y, sub.gkrom), roc_auc_score(sub.y, sub.minilm_dir)
    res[part] = {'n': len(sub), 'gkrom': a, 'gkrom_ci': q(b['gkrom']), 'minilm_dir': m, 'minilm_ci': q(b['minilm_dir']),
                 'drop': REPORTED - a, 'drop_ci': q(REPORTED - b['gkrom']), 'diff': a - m, 'diff_ci': q(b['gkrom'] - b['minilm_dir'])}
    print(part, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[part].items()}))
r = res['both']
res['G1'] = bool(r['drop'] >= 0.05 and r['drop_ci'][0] > 0)
res['G2'] = bool(r['diff_ci'][0] <= 0 <= r['diff_ci'][1])
print('G1 holds:', res['G1'], '| G2 holds:', res['G2'])
json.dump(res, open(f'{R}/gkrom_eval.json', 'w'), indent=1)
