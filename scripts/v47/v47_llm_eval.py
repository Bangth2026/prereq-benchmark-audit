# v47: LLM zero-shot scorer, analysis as registered at osf.io/zrhn6 (L1, L2 + secondary one_unseen comparison)
import json, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
exec(open('v46_eval.py').read().split('for ds in ("LectureBank"')[0])
S = json.load(open(sys.argv[1]))
res = {'model': S['model']}
for ds in ("University_Course", "LectureBank", "MOOC"):
    L = pd.DataFrame(S['scores'][ds], columns=['c1', 'c2', 'llm']); L['llm'] /= S['scale']
    Bf = pd.read_csv(f"results/v45/baselines_{ds}.csv").rename(columns={"start_concept": "c1", "end_concept": "c2", "result": "y"})
    M = Bf.merge(L, on=['c1', 'c2'], how='left'); assert M.llm.notna().all() and len(M) == len(Bf)
    g = groups(ds); M['both'] = [(g[a] == f) and (g[b] == f) for a, b, f in zip(M.c1, M.c2, M.fold)]
    for part, sub in (("one", M[~M.both]), ("both", M[M.both])):
        bs = boot(sub, ["llm", "bert_dir"])
        a, c = roc_auc_score(sub.y, sub.llm), roc_auc_score(sub.y, sub.bert_dir)
        d = np.array(bs['llm']) - np.array(bs['bert_dir'])
        res[f"{ds}|{part}"] = {'n': len(sub), 'auc_llm': a, 'ci_llm': [float(np.quantile(bs['llm'], .025)), float(np.quantile(bs['llm'], .975))],
                               'auc_bert_dir': c, 'diff': a - c, 'ci_diff': [float(np.quantile(d, .025)), float(np.quantile(d, .975))], 'se_diff': float(d.std())}
        print(ds, part, len(sub), 'LLM %.3f [%.3f, %.3f]' % (a, *res[f"{ds}|{part}"]['ci_llm']), 'BERTdir %.3f' % c, 'diff %.3f [%.3f, %.3f]' % (a - c, *res[f"{ds}|{part}"]['ci_diff']))
    res[f"{ds}|L2"] = abs(res[f"{ds}|one"]['auc_llm'] - res[f"{ds}|both"]['auc_llm'])
for part in ("one", "both"):
    v = [res[f"{d}|{part}"] for d in ("University_Course", "LectureBank", "MOOC")]
    m = float(np.mean([x['diff'] for x in v])); s = float(np.sqrt(sum(x['se_diff'] ** 2 for x in v)) / 3)
    res[f"avg|{part}"] = [m, m - 1.96 * s, m + 1.96 * s]; print('avg', part, '%.3f [%.3f, %.3f]' % tuple(res[f"avg|{part}"]))
lo, hi = res['avg|both'][1:]
res['L1'] = 'difference' if (lo > 0 or hi < 0) else 'no difference claimed'
res['L2'] = all(res[f"{d}|L2"] < 0.05 for d in ("University_Course", "LectureBank", "MOOC"))
print('L1:', res['L1'], '| L2 holds:', res['L2'], {d: round(res[f"{d}|L2"], 3) for d in ("University_Course", "LectureBank", "MOOC")})
json.dump(res, open('results/v47/llm_eval.json', 'w'), indent=1)
