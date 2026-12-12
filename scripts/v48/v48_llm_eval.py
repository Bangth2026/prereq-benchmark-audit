#!/usr/bin/env python3
"""v48 (exploratory): robustness of the zero-shot reference (notebooks/v48_llm_full.py).
For each variant: AUC on CPL-CD exactly-one-unseen and both-unseen rows (as Table 8), on the corrected LectureBank
labels (E1 folds) and on the negative-matched version; two-way concept bootstrap (1,000 replicates) for the
both-unseen difference to the BERT-directional comparator, averaged over the three benchmarks (as L1).
Also reports agreement of each variant with the registered scores (Spearman) as a check."""
import os, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
R = os.environ.get("AUDIT_WORK", ".")
V = json.load(open(f"{R}/results/v48/llm_v48.json"))
reg = json.load(open(f"{R}/results/v47/llm_scores.json"))
DS = ("University_Course", "LectureBank", "MOOC")


def boot(df, cols, B=1000, seed=0):
    rng = np.random.default_rng(seed); C = np.array(sorted(set(df.c1) | set(df.c2))); ci = {c: i for i, c in enumerate(C)}
    ia = df.c1.map(ci).to_numpy(); ib = df.c2.map(ci).to_numpy(); y = df.y.to_numpy(); out = {c: [] for c in cols}
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(C), len(C)), minlength=len(C)); idx = np.repeat(np.arange(len(df)), w[ia] * w[ib])
        if len(set(y[idx])) == 2:
            for c in cols: out[c].append(roc_auc_score(y[idx], df[c].to_numpy()[idx]))
    return {c: np.array(v) for c, v in out.items()}


def scores(var, key):
    return {(a, b): s / 1e4 for a, b, s in V["variants"][var][key]}


variants = list(V["variants"]); res = {"variants": {}, "paraphrase_examples": {}}
Bf = pd.read_csv(f"{R}/results/v48/baselines_released.csv")
Bfx = pd.read_csv(f"{R}/results/v48/baselines_lbfix.csv"); Bm = pd.read_csv(f"{R}/results/v48/baselines_lbfix_matched.csv")
for var in variants:
    e = {}; avg_b = []
    for ds in DS:
        S = scores(var, ds); M = Bf[Bf.benchmark == ds].copy(); M["llm"] = [S[(a, b)] for a, b in zip(M.c1, M.c2)]
        rs = {(a, b): s / reg["scale"] for a, b, s in reg["scores"][ds]}
        rho = spearmanr([rs[k] for k in S if k in rs], [S[k] for k in S if k in rs]).correlation
        one, both = M[M.setting == "one_unseen"], M[M.setting == "both_unseen"].reset_index(drop=True)
        bs = boot(both, ["llm", "bert_dir"]); avg_b.append(bs["llm"] - bs["bert_dir"])
        e[ds] = {"exactly1": float(roc_auc_score(one.y, one.llm)), "both": float(roc_auc_score(both.y, both.llm)),
                 "both_minus_bert_dir": float(roc_auc_score(both.y, both.llm) - roc_auc_score(both.y, both.bert_dir)), "spearman_vs_registered": float(rho)}
    n = min(len(a) for a in avg_b); A = np.mean([a[:n] for a in avg_b], axis=0)
    e["L1_average"] = {"est": float(np.mean([e[d]["both_minus_bert_dir"] for d in DS])), "ci95": [float(np.quantile(A, .025)), float(np.quantile(A, .975))]}
    S = scores(var, "LectureBank_fixed")
    for nm, T in (("lbfix", Bfx), ("lbfix_matched", Bm)):
        T = T.copy(); T["llm"] = [S[(a, b)] for a, b in zip(T.c1, T.c2)]
        e[nm] = {p: float(roc_auc_score(T[T.setting == s].y, T[T.setting == s].llm)) for p, s in (("exactly1", "one_unseen"), ("both", "both_unseen"))}
        if nm == "lbfix_matched":
            mp = pd.read_csv(f"{R}/results/v48/lbfix_matched_pairs.csv"); rev = set(zip(mp[mp.neg_type == "reversed"].start_concept, mp[mp.neg_type == "reversed"].end_concept))
            T["rev"] = [(a, b) in rev for a, b in zip(T.c1, T.c2)]
            for c in ("llm", "minilm_dir", "minilm_sym"):
                sub = T[(T.y == 1) | T.rev]; e[nm][f"order_{c}"] = float(roc_auc_score(sub.y, sub[c]))
    res["variants"][var] = e
    print(var, " ".join(f"{d[:4]} {e[d]['exactly1']:.3f}/{e[d]['both']:.3f}" for d in DS), "| L1 %+.3f [%.3f, %.3f]" % (e["L1_average"]["est"], *e["L1_average"]["ci95"]),
          "| E1 %.3f/%.3f" % (e["lbfix"]["exactly1"], e["lbfix"]["both"]), "| matched %.3f/%.3f" % (e["lbfix_matched"]["exactly1"], e["lbfix_matched"]["both"]),
          "| rho", " ".join(f"{e[d]['spearman_vs_registered']:.2f}" for d in DS), flush=True)
for ds in DS:
    P = V["paraphrases"][ds]; names = pd.read_csv(f"{R}/DGCPL/data/{ds}/concepts_index.csv", header=None, keep_default_na=False)
    nm = dict(zip(names[0].astype(str), names[1])); ks = sorted(P, key=int)[:: max(1, len(P) // 6)][:6]
    res["paraphrase_examples"][ds] = [[nm.get(k, k), P[k]] for k in ks]
    same = np.mean([P[k].strip().lower() == nm.get(k, "").replace("_", " ").strip().lower() for k in P])
    res["paraphrase_examples"][ds + "_identical_share"] = float(same)
print(json.dumps(res["paraphrase_examples"], indent=0)[:1500])
json.dump(res, open(f"{R}/results/v48/llm_eval_v48.json", "w"), indent=1)
