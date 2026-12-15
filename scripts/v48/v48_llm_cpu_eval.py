#!/usr/bin/env python3
"""v48 (exploratory): evaluate the CPU robustness run of the zero-shot reference (llama.cpp Q4_K_M GGUF).
Sets (results/v48/llm_cpu/pair_sets.csv): both-unseen pairs of the three CPL-CD benchmarks, a stratified sample of 150
exactly-one-unseen pairs per benchmark, both-unseen pairs of the corrected LectureBank labels (E1) and of the
negative-matched version. Compares every variant with the registered NF4 scores on the same pairs."""
import os, sys, json, glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
sys.path.insert(0, os.environ.get("PAIRAUDIT", "/home/claude/prereq-benchmark-audit"))
from pairaudit import two_way_bootstrap
R = os.environ.get("AUDIT_WORK", "."); D = os.environ.get("LLM_DIR", f"{R}/results/v48/llm_cpu")
S = pd.read_csv(f"{D}/pair_sets.csv")
reg = json.load(open(f"{R}/results/v47/llm_scores.json")); regfx = json.load(open(f"{R}/results/v47/llm_lbfix_scores.json"))
regs = {}
for ds, L in reg["scores"].items():
    for a, b, s in L: regs[(ds, a, b)] = s / reg["scale"]
for a, b, s in regfx["scores"]: regs[("LectureBank_fixed", a, b)] = s / regfx["scale"]
# Score files are named explicitly (not globbed): scores from superseded llama.cpp builds are kept in
# results/v48/llm_cpu/superseded_builds/ and must not enter Table S10. Override with LLM_FILES=a.jsonl,b.jsonl.
FILES = os.environ.get("LLM_FILES", "out_qwen_p0.jsonl,out_qwen_p1.jsonl,out_qwen_p2.jsonl,out_olmo_p0.jsonl").split(",")
V = {}
for fn in FILES:
    for l in open(f"{D}/{fn}"):
        d = json.loads(l); key = (d["ds"], d["a"], d["b"]); var = V.setdefault(f"{d['model']}_{d['variant']}", {})
        if key in var and abs(var[key] - d["p"]) > 1e-9:
            sys.exit(f"conflicting scores for {key} in {fn}: remove duplicate score files")
        var[key] = d["p"]
B = pd.read_csv(f"{R}/results/v48/baselines_released.csv")
bert = {(r.benchmark, r.c1, r.c2): r.bert_dir for r in B[B.setting == "both_unseen"].itertuples()}
mp = pd.read_csv(f"{R}/results/v48/lbfix_matched_pairs.csv"); rev = set(zip(mp[mp.neg_type == "reversed"].start_concept, mp[mp.neg_type == "reversed"].end_concept))
out = {}
for var in ["registered"] + sorted(V):
    e = {}
    def sc(ds, a, b):
        if var == "registered":
            return regs.get((ds, a, b)) if ds != "LectureBank_fixed" else regs.get(("LectureBank_fixed", a, b), regs.get(("LectureBank", a, b)))
        return V[var].get(("LectureBank" if ds == "LectureBank_fixed" else ds, a, b))
    for (ds, st), g in S.groupby(["dataset", "set"]):
        s = np.array([sc(ds, a, b) for a, b in zip(g.a, g.b)], dtype=float)
        if np.isnan(s).any(): continue
        e[f"{ds}|{st}"] = {"n": len(g), "auc": float(roc_auc_score(g.y, s))}
        if st == "lbfix_matched_both":
            m = np.array([(y == 1) or ((a, b) in rev) for a, b, y in zip(g.a, g.b, g.y)])
            e[f"{ds}|order_matched"] = {"n": int(m.sum()), "auc": float(roc_auc_score(g.y[m], s[m]))}
    if var != "registered":
        k = [x for x in V[var] if x in regs or ("LectureBank_fixed",) + x[1:] in regs]
        a1 = [V[var][x] for x in k]; a2 = [regs.get(x, regs.get(("LectureBank_fixed",) + x[1:])) for x in k]
        e["spearman_vs_registered"] = float(spearmanr(a1, a2).correlation); e["n_scored"] = len(V[var])
    # L1-like: equal-weight average over benchmarks of (variant - BERT-dir) on both-unseen pairs
    reps = []
    for ds in ("University_Course", "LectureBank", "MOOC"):
        g = S[(S.dataset == ds) & (S.set == "both")].copy()
        g["llm"] = [sc(ds, a, b) for a, b in zip(g.a, g.b)]; g["bert"] = [bert[(ds, a, b)] for a, b in zip(g.a, g.b)]
        if g.llm.isna().any(): reps = None; break
        bs = two_way_bootstrap(g.reset_index(drop=True), ["llm", "bert"], B=1000); reps.append(bs["llm"] - bs["bert"])
    if reps:
        n = min(len(r) for r in reps); A = np.mean([r[:n] for r in reps], axis=0)
        est = np.mean([e[f"{ds}|both"]["auc"] for ds in ("University_Course", "LectureBank", "MOOC")]) - np.mean([roc_auc_score(S[(S.dataset == ds) & (S.set == "both")].y, [bert[(ds, a, b)] for a, b in zip(S[(S.dataset == ds) & (S.set == "both")].a, S[(S.dataset == ds) & (S.set == "both")].b)]) for ds in ("University_Course", "LectureBank", "MOOC")])
        e["L1_like"] = {"est": float(est), "ci95": [float(np.quantile(A, .025)), float(np.quantile(A, .975))]}
    out[var] = e
    print(var, " ".join(f"{k.split('|')[0][:4]}/{k.split('|')[1]} {v['auc']:.3f}" for k, v in e.items() if isinstance(v, dict) and "auc" in v),
          "| L1", "%+.3f [%.3f, %.3f]" % (e["L1_like"]["est"], *e["L1_like"]["ci95"]) if "L1_like" in e else "-", "| rho", round(e.get("spearman_vs_registered", 1), 3), flush=True)
json.dump(out, open(f"{R}/results/v48/llm_cpu_eval.json", "w"), indent=1)
