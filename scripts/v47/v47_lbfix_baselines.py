# E1 (exploratory, OSF zrhn6 Update 1): concept-group folds on corrected LectureBank labels + simple baselines
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/bench'); from v43_lib import node_r
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer
ds = 'LectureBank'; allp = pd.read_csv('LBfix/LectureBank_fixed_pairs.csv')
C = np.array(sorted(set(allp.start_concept) | set(allp.end_concept))); grp = dict(zip(C, np.random.default_rng(100).permutation(len(C)) % 5))
E = pd.read_csv(f'DGCPL/data/{ds}/bert_embeddings.csv'); B = PCA(n_components=64, random_state=0).fit_transform(np.stack(E['bert_embedding'].apply(lambda x: np.fromstring(x, sep=',')).values))
names = pd.read_csv(f'DGCPL/data/{ds}/concepts_index.csv', header=None, keep_default_na=False)[1].astype(str).str.replace('_', ' ').tolist()
M = PCA(n_components=64, random_state=0).fit_transform(SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').encode(names, normalize_embeddings=True))
rows = []
for k in range(5):
    a = allp.start_concept.map(grp); b = allp.end_concept.map(grp)
    te = allp[(a == k) | (b == k)].copy(); tr = allp[(a != k) & (b != k)].reset_index(drop=True)
    va = tr.sample(frac=0.1, random_state=k); trn = tr.drop(va.index)
    d = f'LBfix/folds/fold{k}'; os.makedirs(d, exist_ok=True)
    te['setting'] = np.where((te.start_concept.map(grp) == k) & (te.end_concept.map(grp) == k), 'both_unseen', 'one_unseen')
    trn.to_csv(f'{d}/train.csv', index=False); va.to_csv(f'{d}/val.csv', index=False); te.to_csv(f'{d}/test.csv', index=False)
    Ptr = tr.iloc[:, :2].to_numpy(); ytr = tr.result.to_numpy(); Pte = te.iloc[:, :2].to_numpy()
    r = node_r([tuple(p) for p in Ptr], ytr)
    N = lambda P: np.array([r(x) + r(y) + [r(x)[0] - r(y)[0]] for x, y in P])
    sym = lambda Z, P: np.hstack([np.abs(Z[P[:, 0]] - Z[P[:, 1]]), Z[P[:, 0]] * Z[P[:, 1]]])
    dirf = lambda Z, P: np.hstack([Z[P[:, 0]], Z[P[:, 1]], Z[P[:, 0]] - Z[P[:, 1]], Z[P[:, 0]] * Z[P[:, 1]]])
    out = te.copy(); out['fold'] = k
    for nm, (A, T) in {'node_only': (N(Ptr), N(Pte)), 'bert_sym': (sym(B, Ptr), sym(B, Pte)), 'bert_dir': (dirf(B, Ptr), dirf(B, Pte)),
                       'minilm_sym': (sym(M, Ptr), sym(M, Pte)), 'minilm_dir': (dirf(M, Ptr), dirf(M, Pte))}.items():
        out[nm] = LogisticRegression(max_iter=4000, C=0.5).fit(A, ytr).predict_proba(T)[:, 1]
    rows.append(out); print('fold', k, 'train', len(trn), 'val', len(va), 'test', len(te), dict(te.setting.value_counts()), flush=True)
pd.concat(rows).to_csv('results/v47/lbfix_baselines.csv', index=False)
