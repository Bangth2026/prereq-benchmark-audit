#!/usr/bin/env python3
"""v48: evaluate the DGCPL sensitivity runs (Colab T4; notebooks/v48_dgcpl_full.py).
Sets: lbfix (corrected LectureBank labels), fixed (CPL-CD without dropped pairs), cval (concept-disjoint validation).
Input: results/v48/dgcpl_v48.json (decoded notebook output). Writes results/v48/gpu_eval_v48.json."""
import os, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R = os.environ.get("AUDIT_WORK", ".")
G = json.load(open(f"{R}/results/v48/dgcpl_v48.json"))
AUTH = json.load(open(f"{R}/results/v46/dgcpl_multiseed_auc.json"))
DS = ("University_Course", "LectureBank", "MOOC"); BASE = ["label_counts", "bert_dir", "bert_sym", "minilm_dir", "minilm_sym"]


def boot_idx(df, B=2000, seed=0):
    rng = np.random.default_rng(seed); C = np.array(sorted(set(df.c1) | set(df.c2))); ci = {c: i for i, c in enumerate(C)}
    ia = df.c1.map(ci).to_numpy(); ib = df.c2.map(ci).to_numpy(); y = df.y.to_numpy(); out = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(C), len(C)), minlength=len(C)); idx = np.repeat(np.arange(len(df)), w[ia] * w[ib])
        if len(set(y[idx])) == 2: out.append(idx)
    return out


q = lambda a, lo=.025, hi=.975: [float(np.quantile(a, lo)), float(np.quantile(a, hi))]


def frame(st, ds):
    rows = []
    for k in range(5):
        key = f"{st}|{ds}|{k}"
        if key not in G["pred"]: continue
        n, c1, c2, y, pm, ps = G["pred"][key]
        d = pd.DataFrame({"c1": c1, "c2": c2, "y": y, "DGCPL": np.array(pm) / 1e4, "fold": k})
        for j, s in enumerate(ps): d[f"seed{j}"] = np.array(s) / 1e4
        rows.append(d)
    return pd.concat(rows)


def per_fold(df, col):
    return float(np.mean([roc_auc_score(g.y, g[col]) for _, g in df.groupby("fold") if g.y.nunique() == 2]))


def analyse(M, cols, ref=None, comps=("bert_dir",)):
    out = {}
    parts = {"ge1": M, "exactly1": M[M.setting == "one_unseen"], "both": M[M.setting == "both_unseen"]}
    for name, sub in parts.items():
        sub = sub.reset_index(drop=True); I = boot_idx(sub); y = sub.y.to_numpy()
        bs = {c: np.array([roc_auc_score(y[i], sub[c].to_numpy()[i]) for i in I]) for c in cols}
        e = {"n_rows": len(sub)}
        for c in cols:
            e[c] = {"auc": float(roc_auc_score(y, sub[c])), "ci95": q(bs[c]), "per_fold_mean": per_fold(sub, c)}
        for c in comps:
            if c in cols:
                d = bs["DGCPL"] - bs[c]; e[f"DGCPL_minus_{c}"] = {"diff": e["DGCPL"]["auc"] - e[c]["auc"], "ci95": q(d), "ci90": q(d, .05, .95)}
        base = [c for c in BASE if c in cols]
        if base:
            best = max(base, key=lambda c: e[c]["auc"]); d = bs["DGCPL"] - bs[best]
            e["DGCPL_minus_best"] = {"best": best, "diff": e["DGCPL"]["auc"] - e[best]["auc"], "ci95": q(d)}
        if ref is not None:
            d = ref - bs["DGCPL"]; e["drop"] = {"drop": ref - e["DGCPL"]["auc"], "ci95": q(d)}
        seeds = [c for c in sub.columns if c.startswith("seed")]
        e["per_seed_auc"] = [float(roc_auc_score(y, sub[s])) for s in seeds]
        out[name] = e
    return out


res = {"runs": len(G["runs"]), "best_epochs": {}}
for st in ("fixed", "cval", "lbfix"):
    ep = [r["best_epoch"] for r in G["runs"] if r["job"][0] == st]
    res["best_epochs"][st] = {"median": float(np.median(ep)), "min": int(min(ep)), "max": int(max(ep))} if ep else None
for st, bfile in (("fixed", "baselines_fixed.csv"), ("cval", "baselines_fixed.csv")):
    res[st] = {}
    for ds in DS:
        D = frame(st, ds)
        Bf = pd.read_csv(f"{R}/results/v48/{bfile}"); Bf = Bf[Bf.benchmark == ds].drop(columns=["benchmark"])
        M = D.merge(Bf, on=["c1", "c2", "y", "fold"], how="inner"); assert len(M) == len(D), (st, ds, len(M), len(D))
        ref = float(np.mean([v for k, v in AUTH.items() if k.startswith(ds + "_auth")]))
        res[st][ds] = analyse(M, ["DGCPL"] + BASE, ref=ref)
        e = res[st][ds]
        print(st, ds, " | ".join(f"{p}: DGCPL {e[p]['DGCPL']['auc']:.3f} [{e[p]['DGCPL']['ci95'][0]:.3f}, {e[p]['DGCPL']['ci95'][1]:.3f}] drop {e[p]['drop']['drop']:.3f} "
                                  f"-BERTdir {e[p]['DGCPL_minus_bert_dir']['diff']:+.3f} [{e[p]['DGCPL_minus_bert_dir']['ci95'][0]:.3f}, {e[p]['DGCPL_minus_bert_dir']['ci95'][1]:.3f}] "
                                  f"best {e[p]['DGCPL_minus_best']['best']} {e[p]['DGCPL_minus_best']['diff']:+.3f}" for p in ("ge1", "both")), flush=True)
# corrected LectureBank labels
D = frame("lbfix", "LectureBank")
Bf = pd.read_csv(f"{R}/results/v48/baselines_lbfix.csv").drop(columns=["benchmark"])
L = json.load(open(f"{R}/results/v47/llm_lbfix_scores.json")); Ld = pd.DataFrame(L["scores"], columns=["c1", "c2", "llm"]); Ld["llm"] /= L["scale"]
M = D.merge(Bf, on=["c1", "c2", "y", "fold"], how="inner").merge(Ld, on=["c1", "c2"], how="left"); assert len(M) == len(D) and M.llm.notna().all()
res["lbfix"] = analyse(M, ["DGCPL", "llm"] + BASE, comps=("bert_dir", "llm", "minilm_dir"))
for p in ("ge1", "exactly1", "both"):
    e = res["lbfix"][p]
    print("lbfix", p, e["n_rows"], " ".join(f"{c} {e[c]['auc']:.3f}" for c in ["DGCPL", "llm"] + BASE),
          "| -llm %+.3f [%.3f, %.3f]" % (e["DGCPL_minus_llm"]["diff"], *e["DGCPL_minus_llm"]["ci95"]),
          "| -minilm %+.3f [%.3f, %.3f]" % (e["DGCPL_minus_minilm_dir"]["diff"], *e["DGCPL_minus_minilm_dir"]["ci95"]),
          "| -bert %+.3f [%.3f, %.3f]" % (e["DGCPL_minus_bert_dir"]["diff"], *e["DGCPL_minus_bert_dir"]["ci95"]), flush=True)
print("best epochs", res["best_epochs"])
json.dump(res, open(f"{R}/results/v48/gpu_eval_v48.json", "w"), indent=1)
