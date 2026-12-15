#!/usr/bin/env python3
"""v51 (exploratory): score both-unseen pairs by OLMo-2 pretraining-corpus statistics and compare with the language
models (Supplementary Section S12, Table S14). Needs results/v51/cooc_counts.csv from v51_corpus_counts.py.
usage (repository root, AUDIT_WORK set): python scripts/v51/v51_corpus_check.py"""
import os, sys, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
R = os.environ.get('AUDIT_WORK', '.'); sys.path.insert(0, R); from pairaudit import two_way_bootstrap
D = pd.read_csv(f'{R}/results/v51/cooc_counts.csv')
D['logab'] = np.log1p(D.n_ab); D['pmi'] = np.log((D.n_ab + 1) / ((D.n_a + 1) * (D.n_b + 1))); D['la'] = np.log1p(D.n_a); D['lb'] = np.log1p(D.n_b)
S = {}
for f, v in [('out_qwen_p0', 'qwen_q4'), ('out_olmo_p0', 'olmo')]:
    for l in open(f'{R}/results/v48/llm_cpu/{f}.jsonl'):
        d = json.loads(l); S[(v, d['ds'], d['a'], d['b'])] = d['p']
dsn = lambda d: 'LectureBank' if d == 'LectureBank_fixed' else d
for v in ('qwen_q4', 'olmo'): D[v] = [S[(v, dsn(r.dataset), r.a, r.b)] for r in D.itertuples()]
q = lambda x: [float(np.quantile(x, .025)), float(np.quantile(x, .975))]; res = {}
for key in ['University_Course|both', 'MOOC|both', 'LectureBank|both', 'LectureBank_fixed|lbfix_both']:
    ds, st = key.split('|'); g = D[(D.dataset == ds) & (D.set == st)].reset_index(drop=True)
    g['cooc'] = cross_val_predict(LogisticRegression(max_iter=2000), g[['logab', 'pmi', 'la', 'lb']], g.y,
                                  cv=StratifiedKFold(5, shuffle=True, random_state=0), method='predict_proba')[:, 1]
    bs = two_way_bootstrap(g, ['cooc', 'olmo', 'qwen_q4'], B=2000)
    r = {'n': len(g), 'zero_cooc': float((g.n_ab == 0).mean()), 'count_auc': roc_auc_score(g.y, g.logab)}
    for c in ('cooc', 'olmo', 'qwen_q4'): r[c] = roc_auc_score(g.y, g[c])
    r['cooc_ci'] = q(bs['cooc']); r['olmo_minus_cooc'] = r['olmo'] - r['cooc']; r['olmo_minus_cooc_ci'] = q(bs['olmo'] - bs['cooc'])
    r['qwen_minus_cooc'] = r['qwen_q4'] - r['cooc']; r['qwen_minus_cooc_ci'] = q(bs['qwen_q4'] - bs['cooc']); res[key] = r
    print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
json.dump(res, open(f'{R}/results/v51/contamination_eval.json', 'w'), indent=1)
