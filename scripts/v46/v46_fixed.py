# DGCPL minus a fixed comparator (BERT directional: same BERT name embeddings DGCPL uses), concept bootstrap
import glob, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
exec(open('v46_eval.py').read().split('for ds in ("LectureBank"')[0])
res = {}
for ds in ("University_Course", "LectureBank", "MOOC"):
    preds = sorted(glob.glob(f"results/v46/pred_{ds}_v45k*.csv"))
    D = pd.concat([pd.read_csv(f).assign(fold=int(f[-5])) for f in preds]).rename(columns={"p": "DGCPL"})
    Bf = pd.read_csv(f"results/v45/baselines_{ds}.csv").rename(columns={"start_concept": "c1", "end_concept": "c2", "result": "y"})
    M = D.merge(Bf, on=["c1", "c2", "y", "fold"]); g = groups(ds)
    M["both"] = [(g[a] == f) and (g[b] == f) for a, b, f in zip(M.c1, M.c2, M.fold)]
    for part, sub in (("one", M), ("both", M[M.both])):
        bs = boot(sub, ["DGCPL", "bert_dir", "minilm_dir"])
        for c in ("bert_dir", "minilm_dir"):
            d = np.array(bs["DGCPL"]) - np.array(bs[c]); pt = roc_auc_score(sub.y, sub.DGCPL) - roc_auc_score(sub.y, sub[c])
            res[f"{ds}|{part}|{c}"] = [pt, float(np.quantile(d, .025)), float(np.quantile(d, .975)), float(d.std())]
            print(ds, part, c, "%.3f [%.3f, %.3f]" % tuple(res[f"{ds}|{part}|{c}"][:3]))
for part in ("one", "both"):
    for c in ("bert_dir", "minilm_dir"):
        v = [res[f"{d}|{part}|{c}"] for d in ("University_Course", "LectureBank", "MOOC")]
        m = np.mean([x[0] for x in v]); s = np.sqrt(sum(x[3] ** 2 for x in v)) / 3
        res[f"avg|{part}|{c}"] = [m, m - 1.96 * s, m + 1.96 * s]; print("avg", part, c, "%.3f [%.3f, %.3f]" % (m, m - 1.96 * s, m + 1.96 * s))
json.dump(res, open("results/v46/fixed_comparator.json", "w"), indent=1)
