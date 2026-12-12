#!/usr/bin/env python3
"""v48 revision analyses on existing predictions (no new training).

For DGCPL (released CPL-CD folds, five-seed probability average) and the five baselines (recomputed, v48_baselines.py):
  * test sets: >=1 unseen (all test rows; a one-unseen pair is a test row in two folds), exactly one unseen,
    both unseen, and >=1 unseen with each pair counted once (row of its first fold);
  * pooled AUC (rows pooled over folds) and per-fold mean AUC;
  * two-way concept bootstrap (2,000 replicates, seed 0), 95% and 90% intervals;
  * equivalence (TOST, margin +/-0.03 AUC, alpha 0.05 -> 90% interval inside the margin) for DGCPL minus the
    fixed BERT-directional comparator.
Writes results/v48/eval_v48.json.
"""
import os
import json, glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

R = os.environ.get("AUDIT_WORK", "."); MARGIN = 0.03
DS = ("University_Course", "LectureBank", "MOOC")
BASE = ["label_counts", "bert_dir", "bert_sym", "minilm_dir", "minilm_sym"]
AUTH = json.load(open(f"{R}/results/v46/dgcpl_multiseed_auc.json"))


def boot_idx(df, B=2000, seed=0):
    rng = np.random.default_rng(seed); C = np.array(sorted(set(df.c1) | set(df.c2))); ci = {c: i for i, c in enumerate(C)}
    ia = df.c1.map(ci).to_numpy(); ib = df.c2.map(ci).to_numpy(); y = df.y.to_numpy(); out = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(C), len(C)), minlength=len(C)); idx = np.repeat(np.arange(len(df)), w[ia] * w[ib])
        if len(set(y[idx])) == 2:
            out.append(idx)
    return out


def q(a, lo, hi):
    return [float(np.quantile(a, lo)), float(np.quantile(a, hi))]


def per_fold_mean(df, col):
    v = [roc_auc_score(g.y, g[col]) for _, g in df.groupby("fold") if g.y.nunique() == 2]
    return float(np.mean(v)), float(np.std(v, ddof=1)), len(v)


out = {}
for ds in DS:
    D = pd.concat([pd.read_csv(f).assign(fold=int(f[-5])) for f in sorted(glob.glob(f"{R}/results/v46/pred_{ds}_v45k*.csv"))]).rename(columns={"p": "DGCPL"})
    Bf = pd.read_csv(f"{R}/results/v48/baselines_released.csv"); Bf = Bf[Bf.benchmark == ds]
    M = D.merge(Bf, on=["c1", "c2", "y", "fold"], how="inner"); assert len(M) == len(D) == len(Bf), (len(M), len(D), len(Bf))
    once = M.sort_values("fold").drop_duplicates(["c1", "c2"], keep="first")
    auth_seed = float(np.mean([v for k, v in AUTH.items() if k.startswith(ds + "_auth")]))
    auth_ens = float(roc_auc_score(*(lambda P: (P.y, P.p))(pd.read_csv(f"{R}/results/v46/pred_{ds}_auth.csv"))))
    r = {"authors_split_mean_seed_auc": auth_seed, "authors_split_ensemble_auc": auth_ens}
    cols = ["DGCPL"] + BASE
    for name, sub in (("ge1", M), ("exactly1", M[M.setting == "one_unseen"]), ("both", M[M.setting == "both_unseen"]), ("ge1_once", once)):
        sub = sub.reset_index(drop=True); I = boot_idx(sub); y = sub.y.to_numpy()
        bs = {c: np.array([roc_auc_score(y[i], sub[c].to_numpy()[i]) for i in I]) for c in cols}
        e = {"n_rows": len(sub), "n_pairs": int(sub[["c1", "c2"]].drop_duplicates().shape[0])}
        for c in cols:
            pm = per_fold_mean(sub, c)
            e[c] = {"auc": float(roc_auc_score(y, sub[c])), "ci95": q(bs[c], .025, .975), "per_fold_mean": pm[0], "per_fold_sd": pm[1], "folds": pm[2]}
        best = max(BASE, key=lambda c: e[c]["auc"]); d = bs["DGCPL"] - bs[best]
        e["minus_best"] = {"best": best, "diff": e["DGCPL"]["auc"] - e[best]["auc"], "ci95": q(d, .025, .975)}
        d = bs["DGCPL"] - bs["bert_dir"]; ci90 = q(d, .05, .95)
        e["minus_bert_dir"] = {"diff": e["DGCPL"]["auc"] - e["bert_dir"]["auc"], "ci95": q(d, .025, .975), "ci90": ci90,
                               "equivalent_at_0.03": bool(ci90[0] > -MARGIN and ci90[1] < MARGIN),
                               "per_fold_mean_diff": e["DGCPL"]["per_fold_mean"] - e["bert_dir"]["per_fold_mean"]}
        dd = auth_seed - bs["DGCPL"]
        e["drop"] = {"drop": auth_seed - e["DGCPL"]["auc"], "ci95": q(dd, .025, .975), "width": float(np.diff(q(dd, .025, .975))[0]),
                     "drop_per_fold_mean": auth_seed - e["DGCPL"]["per_fold_mean"]}
        e["_boot_dgcpl_minus_bertdir"] = d.tolist(); e["_boot_drop"] = dd.tolist()
        r[name] = e
    out[ds] = r
    f = lambda x: f"{x['auc']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}] pf {x['per_fold_mean']:.3f}"
    for name in ("ge1", "exactly1", "both", "ge1_once"):
        e = r[name]
        print(ds, name, e["n_rows"], e["n_pairs"], "DGCPL", f(e["DGCPL"]), "| drop %.3f [%.3f, %.3f] w %.3f" % (e["drop"]["drop"], *e["drop"]["ci95"], e["drop"]["width"]),
              "| -BERTdir %+.3f 90%% [%.3f, %.3f] eq=%s" % (e["minus_bert_dir"]["diff"], *e["minus_bert_dir"]["ci90"], e["minus_bert_dir"]["equivalent_at_0.03"]),
              "| best", e["minus_best"]["best"], "%+.3f" % e["minus_best"]["diff"])
# equal-weight averages over benchmarks (independent bootstraps; replicate-wise mean)
avg = {}
for name in ("ge1", "exactly1", "both"):
    n = min(len(out[d][name]["_boot_drop"]) for d in DS)
    for key, bk in (("drop", "_boot_drop"), ("minus_bert_dir", "_boot_dgcpl_minus_bertdir")):
        A = np.mean([np.array(out[d][name][bk][:n]) for d in DS], axis=0)
        pt = float(np.mean([out[d][name][key]["drop" if key == "drop" else "diff"] for d in DS]))
        avg[f"{name}_{key}"] = {"est": pt, "ci95": q(A, .025, .975), "ci90": q(A, .05, .95)}
        print("AVG", name, key, "%.3f 95%% [%.3f, %.3f] 90%% [%.3f, %.3f]" % (pt, *avg[f"{name}_{key}"]["ci95"], *avg[f"{name}_{key}"]["ci90"]))
for d in DS:
    for name in out[d]:
        if isinstance(out[d][name], dict):
            out[d][name].pop("_boot_dgcpl_minus_bertdir", None); out[d][name].pop("_boot_drop", None)
out["average"] = avg
json.dump(out, open(f"{R}/results/v48/eval_v48.json", "w"), indent=1)
