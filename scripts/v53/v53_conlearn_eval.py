#!/usr/bin/env python3
"""v53 (exploratory): summarise the ConLearn audit grid (scripts/v51/conlearn/, Kaggle CPU run of 15 December 2026,
notebook notebooks/v51_conlearn_grid.ipynb) for Supplementary Section S13 and Table S16.
Reads results/v53/conlearn_results.jsonl and conlearn_baselines.jsonl (copied from the notebook log); writes
results/v53/conlearn_eval.json. Means and standard deviations are over the three training seeds (2021, 1, 2);
the concept split of M3 is fixed (seed 100). Differences to the baselines are paired by seed."""
import json, os, numpy as np
R = os.environ.get('AUDIT_WORK', '.'); D = f'{R}/results/v53'
res = [json.loads(l) for l in open(f'{D}/conlearn_results.jsonl')]; base = [json.loads(l) for l in open(f'{D}/conlearn_baselines.jsonl')]
out = {}
for ds in ('DSA', 'ML'):
    for m in ('M0', 'M1', 'M2', 'M3'):
        g = sorted([r for r in res if r['dataset'] == ds and r['mode'] == m], key=lambda r: r['seed']); assert len(g) == 3
        o = {'seeds': [r['seed'] for r in g], 'n_eval': g[0]['n'], 'pos_eval': g[0]['pos'], 'pos_share': g[0]['pos'] / g[0]['n'],
             'n_train_pairs': g[0]['n_train'], 'auc': [r['auc'] for r in g], 'f1': [r['f1'] for r in g]}
        o['auc_mean'], o['auc_sd'] = float(np.mean(o['auc'])), float(np.std(o['auc'], ddof=1))
        o['f1_mean'], o['f1_sd'] = float(np.mean(o['f1'])), float(np.std(o['f1'], ddof=1))
        b = sorted([r for r in base if r['dataset'] == ds and r['mode'] == m], key=lambda r: r['seed'])
        if b:
            assert [r['seed'] for r in b] == o['seeds'] and b[0]['n'] == o['n_eval']
            for k in ('bert_dir_auc', 'label_count_auc'):
                v = [r[k] for r in b]; o[k + '_mean'], o[k + '_sd'] = float(np.mean(v)), float(np.std(v, ddof=1))
            d = np.array(o['auc']) - np.array([r['bert_dir_auc'] for r in b])
            o['conlearn_minus_bert_dir'] = [float(x) for x in d]; o['conlearn_minus_bert_dir_mean'] = float(d.mean())
        out[f'{ds}|{m}'] = o
        print(ds, m, {k: round(v, 3) for k, v in o.items() if k.endswith(('mean', 'sd', 'share'))})
json.dump(out, open(f'{D}/conlearn_eval.json', 'w'), indent=1)
