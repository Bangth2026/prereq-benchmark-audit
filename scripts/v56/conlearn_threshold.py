# v56: why ConLearn's F1 at threshold 0.5 is low on ML when concepts are withheld (Supplementary Section S13).
# Reads the concept-group five-fold predictions (results/v53/conlearn_folds/) and reports, per dataset, the share
# of rows scored >= 0.5, recall, F1 at 0.5 and the median score of test positives.
import glob, json, sys, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
OUT = sys.argv[1] if len(sys.argv) > 1 else 'results/v56/conlearn_threshold.json'
res = {}
for ds in ('DSA', 'ML'):
    D = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(f'results/v53/conlearn_folds/pred_{ds}_*.csv')))
    p = D.conlearn >= 0.5
    res[ds] = {'rows_all_seeds': len(D), 'positive_share': float(D.y.mean()), 'predicted_positive_share': float(p.mean()),
               'recall_at_0.5': float(p[D.y == 1].mean()), 'f1_at_0.5': float(f1_score(D.y, p)),
               'median_score_positives': float(D.conlearn[D.y == 1].median()), 'median_score_negatives': float(D.conlearn[D.y == 0].median()),
               'auc_pooled': float(roc_auc_score(D.y, D.conlearn))}
    print(ds, {k: round(v, 3) for k, v in res[ds].items()})
json.dump(res, open(OUT, 'w'), indent=1)
