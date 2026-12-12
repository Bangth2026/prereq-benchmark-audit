# E1 evaluation (exploratory, OSF zrhn6 Update 1): pooled AUC, two-way concept bootstrap (2000, rng 0), differences vs bert_dir
import json, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
src = open('/home/claude/bench/v46_eval.py').read().split('for ds in ("LectureBank"')[0]
exec(src[src.index('def boot'):])
M = pd.read_csv('results/v47/lbfix_baselines.csv').rename(columns={'start_concept': 'c1', 'end_concept': 'c2', 'result': 'y'})
cols = ['node_only', 'bert_sym', 'bert_dir', 'minilm_sym', 'minilm_dir']
if len(sys.argv) > 1:
    S = json.load(open(sys.argv[1])); L = pd.DataFrame(S['scores'], columns=['c1', 'c2', 'llm']); L['llm'] /= S['scale']
    M = M.merge(L, on=['c1', 'c2'], how='left'); assert M.llm.notna().all(); cols = ['llm'] + cols
res = {}
for part, sub in (('one', M[M.setting == 'one_unseen']), ('both', M[M.setting == 'both_unseen'])):
    bs = boot(sub, cols); res[part] = {'n': len(sub)}
    for c in cols:
        a = roc_auc_score(sub.y, sub[c]); d = np.array(bs[c]) - np.array(bs['bert_dir'])
        res[part][c] = {'auc': a, 'ci': [float(np.quantile(bs[c], .025)), float(np.quantile(bs[c], .975))],
                        'diff_vs_bert_dir': a - roc_auc_score(sub.y, sub.bert_dir), 'ci_diff': [float(np.quantile(d, .025)), float(np.quantile(d, .975))]}
        print(part, len(sub), c, 'AUC %.3f [%.3f, %.3f]' % (a, *res[part][c]['ci']), 'vs bert_dir %+.3f [%.3f, %.3f]' % (res[part][c]['diff_vs_bert_dir'], *res[part][c]['ci_diff']))
json.dump(res, open('results/v47/lbfix_eval.json', 'w'), indent=1)
