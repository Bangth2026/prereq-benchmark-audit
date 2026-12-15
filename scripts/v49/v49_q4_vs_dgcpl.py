# Run from the repository root (python scripts/v49/v49_q4_vs_dgcpl.py). Q4_K_M registered-prompt scores vs DGCPL on LectureBank both-unseen pairs.
import sys, glob, json, numpy as np, pandas as pd
sys.path.insert(0, '.')
from pairaudit import two_way_bootstrap
from sklearn.metrics import roc_auc_score
Q = {}
for l in open('results/v48/llm_cpu/out_qwen_p0.jsonl'):
    x = json.loads(l)
    if x['ds'] == 'LectureBank': Q[(x['a'], x['b'])] = x['p']
def load(gp):
    P = {}
    for f in glob.glob(gp):
        k = int(f.split('_k')[1].split('_')[0]); P.setdefault(k, []).append(pd.read_csv(f))
    return pd.concat([L[0][['c1', 'c2', 'y']].assign(DGCPL=np.mean([x.p.to_numpy() for x in L], axis=0), fold=k) for k, L in sorted(P.items())])
out = {}
for name, gp, base in [('matched', 'results/v49/dgcpl_cpu_lbfix_matched/matched_k*_s*.csv', 'results/v48/baselines_lbfix_matched.csv'),
                       ('corrected', 'results/v48/dgcpl_cpu_lbfix/lbfix_k*_s*.csv', 'results/v48/baselines_lbfix.csv')]:
    D = load(gp).drop_duplicates(['c1', 'c2', 'y', 'fold'])
    B = pd.read_csv(base).drop(columns=['benchmark']).drop_duplicates(['c1', 'c2', 'y', 'fold'])
    s = D.merge(B, on=['c1', 'c2', 'y', 'fold']); s = s[s.setting == 'both_unseen'].reset_index(drop=True).rename(columns={'c1': 'a', 'c2': 'b'})
    s['q4'] = [Q.get((a, b)) for a, b in zip(s.a, s.b)]
    bs = two_way_bootstrap(s, ['DGCPL', 'q4']); d = np.array(bs['q4']) - np.array(bs['DGCPL'])
    out[name] = {'n': len(s), 'missing': int(s.q4.isna().sum()), 'auc': roc_auc_score(s.y, s.q4), 'auc_ci95': [float(np.quantile(bs['q4'], .025)), float(np.quantile(bs['q4'], .975))],
                 'dgcpl': roc_auc_score(s.y, s.DGCPL), 'diff': roc_auc_score(s.y, s.q4) - roc_auc_score(s.y, s.DGCPL), 'ci95': [float(np.quantile(d, .025)), float(np.quantile(d, .975))]}
print(json.dumps(out, indent=1))
json.dump(out, open('results/v49/q4_registered_vs_dgcpl.json', 'w'), indent=1)
