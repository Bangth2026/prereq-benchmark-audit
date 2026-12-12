#!/usr/bin/env python3
"""Release 33.0.0 (docs/v45_analysis_plan.md). Pooled concept-fold AUC for DGCPL and simple baselines, concept-bootstrap
intervals, decision rules Q1-Q3."""
import glob, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

v44 = json.load(open("/home/claude/bench/results/v44_eval.json"))
GRP_SEED = 100
out = {}
R6 = json.load(open("/home/claude/bench/results/v46/dgcpl_multiseed_auc.json")); MS = {d: float(np.mean([v for k, v in R6.items() if k.startswith(d + "_auth")])) for d in ("LectureBank", "MOOC", "University_Course")}


def groups(ds):
    dg = pd.concat([pd.read_csv(f"/home/claude/bench/DGCPL/data/{ds}/{s}.csv") for s in ("train", "val", "test")])
    C = np.array(sorted(set(dg.start_concept) | set(dg.end_concept)))
    return dict(zip(C, np.random.default_rng(GRP_SEED).permutation(len(C)) % 5))


def boot(df, cols, B=2000, seed=0):
    rng = np.random.default_rng(seed); C = np.array(sorted(set(df.c1) | set(df.c2))); ci = {c: i for i, c in enumerate(C)}
    ia = df.c1.map(ci).to_numpy(); ib = df.c2.map(ci).to_numpy(); y = df.y.to_numpy()
    res = {c: [] for c in cols}; diffs = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(C), len(C)), minlength=len(C)); wt = w[ia] * w[ib]
        idx = np.repeat(np.arange(len(df)), wt)
        if len(set(y[idx])) < 2:
            continue
        for c in cols:
            res[c].append(roc_auc_score(y[idx], df[c].to_numpy()[idx]))
    return res


for ds in ("LectureBank", "MOOC", "University_Course"):
    preds = sorted(glob.glob(f"/home/claude/bench/results/v46/pred_{ds}_v45k*.csv"))
    if len(preds) < 5:
        print(ds, "folds done:", len(preds)); continue
    D = pd.concat([pd.read_csv(f).assign(fold=int(f[-5])) for f in preds]).rename(columns={"p": "DGCPL"})
    Bf = pd.read_csv(f"/home/claude/bench/results/v45/baselines_{ds}.csv").rename(columns={"start_concept": "c1", "end_concept": "c2", "result": "y"})
    M = D.merge(Bf, on=["c1", "c2", "y", "fold"], how="inner")
    g = groups(ds); M["both"] = [(g[a] == f) and (g[b] == f) for a, b, f in zip(M.c1, M.c2, M.fold)]
    cols = ["DGCPL", "node_only", "bert_sym", "bert_dir", "minilm_sym", "minilm_dir"]
    r = {"n_one": len(M), "n_both": int(M.both.sum())}
    for part, sub in (("one", M), ("both", M[M.both])):
        bs = boot(sub, cols)
        r[part] = {c: {"auc": float(roc_auc_score(sub.y, sub[c])), "ci": [float(np.quantile(bs[c], .025)), float(np.quantile(bs[c], .975))]} for c in cols}
        best = max(cols[1:], key=lambda c: r[part][c]["auc"])
        d = np.array(bs["DGCPL"]) - np.array(bs[best])
        r[part]["DGCPL_minus_best_simple"] = {"best": best, "diff": r[part]["DGCPL"]["auc"] - r[part][best]["auc"], "ci": [float(np.quantile(d, .025)), float(np.quantile(d, .975))]}
        ref = MS[ds]; dd = ref - np.array(bs["DGCPL"])
        r[part]["drop_from_authors_split"] = {"ref": ref, "drop": ref - r[part]["DGCPL"]["auc"], "ci": [float(np.quantile(dd, .025)), float(np.quantile(dd, .975))]}
    q1 = r["both"]["drop_from_authors_split"]; r["Q1"] = bool(q1["ci"][0] > 0 and (q1["ci"][1] - q1["ci"][0]) < 0.15)
    q2 = r["both"]["DGCPL_minus_best_simple"]; r["Q2"] = bool(q2["ci"][0] <= 0)
    out[ds] = r
    f = lambda x: f"{x['auc']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]"
    print(f"\n{ds}: n_one {r['n_one']}, n_both {r['n_both']}")
    for part in ("one", "both"):
        print(" ", part, " | ".join(f"{c} {f(r[part][c])}" for c in cols))
        print("    drop from authors' split", {k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v]) for k, v in r[part]["drop_from_authors_split"].items()},
              "| DGCPL - best simple", r[part]["DGCPL_minus_best_simple"]["best"], round(r[part]["DGCPL_minus_best_simple"]["diff"], 3), [round(x, 3) for x in r[part]["DGCPL_minus_best_simple"]["ci"]])
    print("  Q1", r["Q1"], "Q2", r["Q2"])
if len(out) == 3:
    out["Q3"] = sum(out[d]["Q2"] for d in ("LectureBank", "MOOC", "University_Course")) >= 2
    print("Q3", out["Q3"])
json.dump(out, open("/home/claude/bench/results/v46/eval.json", "w"), indent=1)
