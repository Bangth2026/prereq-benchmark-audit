#!/usr/bin/env python3
"""v49 (exploratory, R5): analysis E1 (Table 8) restricted by the provenance of the rebuilt LectureBank positives.
Positives are split by whether the edge is found, by exact topic name, in an annotation file (LectureBank 2.0
final_new_annotation.csv or LectureBank 1.0 prerequisite_annotation.csv; same matching as v48_lb_provenance.py).
Each subset keeps all negatives of the fold. Scores are those of Table 8 (no model is refitted).
Needs the LectureBank repository at ./LectureBank and the DGCPL data at ./DGCPL."""
import os, sys, csv, glob, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R = os.path.abspath(os.environ.get("AUDIT_WORK", ".")); sys.path.insert(0, os.environ.get("PAIRAUDIT", R))
from pairaudit import two_way_bootstrap
L = f"{R}/LectureBank/LB-Paper/"; B = L + "LectureBank2/data/"
t = pd.read_csv(B + "322topics_final.tsv", sep="|", header=None, names=["id", "n"], keep_default_na=False); n2 = dict(zip(t.n.str.strip().str.lower(), t.id))
id1 = {int(r[0]): r[1].strip().lower() for r in csv.reader(open(L + "208topics.csv")) if r and r[0].strip().isdigit()}
a1 = pd.read_csv(L + "prerequisite_annotation.csv", header=None, names=["a", "b", "y"])
P1 = {(n2.get(id1.get(a)), n2.get(id1.get(b))) for a, b, y in a1.itertuples(index=False) if y == 1}
ann = pd.read_csv(B + "final_new_annotation.csv", header=None, names=["a", "b", "y"]); P2 = {(a, b) for a, b, y in ann.itertuples(index=False) if y == 1}
nm = pd.read_csv(f"{R}/DGCPL/data/LectureBank/concepts_index.csv", header=None, keep_default_na=False)
sid = {k: n2[v.strip().lower()] for k, v in zip(nm[0], nm[1])}
P = {}
for f in glob.glob(f"{R}/results/v48/dgcpl_cpu_lbfix/lbfix_k*_s*.csv"):
    k = int(f.split("_k")[1].split("_")[0]); P.setdefault(k, []).append(pd.read_csv(f))
D = []
for k, Lk in sorted(P.items()):
    d = Lk[0][["c1", "c2", "y"]].copy(); d["DGCPL"] = np.mean([x.p.to_numpy() for x in Lk], axis=0); d["fold"] = k; D.append(d)
D = pd.concat(D)
Bs = pd.read_csv(f"{R}/results/v48/baselines_lbfix.csv").drop(columns=["benchmark"])
S = json.load(open(f"{R}/results/v47/llm_lbfix_scores.json")); Lm = pd.DataFrame(S["scores"], columns=["c1", "c2", "llm"]); Lm["llm"] /= S["scale"]
M = D.merge(Bs, on=["c1", "c2", "y", "fold"]).merge(Lm, on=["c1", "c2"]); assert len(M) == len(D)
tr = lambda a, b: (sid[a], sid[b]) in P1 or (sid[a], sid[b]) in P2
M["traced"] = [bool(y == 1 and tr(a, b)) for a, b, y in zip(M.c1, M.c2, M.y)]
M = M.rename(columns={"c1": "a", "c2": "b"})
cols = ["llm", "DGCPL", "minilm_dir", "bert_dir", "label_counts"]; out = {}
for sname, keep in (("all", lambda m: m), ("traced_positives", lambda m: m[(m.y == 0) | m.traced]), ("untraced_positives", lambda m: m[(m.y == 0) | ~m.traced])):
    for setting, lab in (("one_unseen", "exactly1"), ("both_unseen", "both")):
        sub = keep(M[M.setting == setting]).reset_index(drop=True); bs = two_way_bootstrap(sub, cols)
        e = {"n_pos": int(sub.y.sum()), "n_neg": int((sub.y == 0).sum())}
        for c in cols:
            e[c] = {"auc": float(roc_auc_score(sub.y, sub[c])), "ci95": [float(np.quantile(bs[c], .025)), float(np.quantile(bs[c], .975))]}
        d = bs["llm"] - bs["DGCPL"]; e["llm_minus_DGCPL"] = {"diff": e["llm"]["auc"] - e["DGCPL"]["auc"], "ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))]}
        out[f"{sname}/{lab}"] = e
        print(sname, lab, e["n_pos"], e["n_neg"], " | ".join(f"{c} {e[c]['auc']:.3f} [{e[c]['ci95'][0]:.3f}, {e[c]['ci95'][1]:.3f}]" for c in cols),
              "| llm-DGCPL %+.3f [%.3f, %.3f]" % (e["llm_minus_DGCPL"]["diff"], *e["llm_minus_DGCPL"]["ci95"]))
json.dump(out, open(f"{R}/results/v49/e1_traced.json", "w"), indent=1)
