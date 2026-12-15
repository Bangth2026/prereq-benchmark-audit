#!/usr/bin/env python3
"""Build Table 10 (markdown) from results/v48/llm_cpu_eval.json, plus subset checks for 300-pair variants."""
import json, os, sys, glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
R = os.environ.get("AUDIT_WORK", "."); D = os.environ.get("LLM_DIR", f"{R}/results/v48/llm_cpu")
E = json.load(open(f"{R}/results/v48/llm_cpu_eval.json"))
name = {"registered": "Qwen2.5-7B, registered prompt, NF4 (registered)", "qwen_p1": "Qwen2.5-7B, prompt p1, Q4_K_M",
        "qwen_p2": "Qwen2.5-7B, prompt p2, Q4_K_M", "olmo_p0": "OLMo-2-7B, registered prompt, Q4_K_M"}
cols = [("University_Course|both", "UC 2"), ("University_Course|one_sample", "UC 1*"), ("LectureBank|both", "LB 2"),
        ("LectureBank|one_sample", "LB 1*"), ("MOOC|both", "MOOC 2"), ("MOOC|one_sample", "MOOC 1*"),
        ("LectureBank_fixed|lbfix_both", "LB corr. 2"), ("LectureBank_fixed|lbfix_matched_both", "LB corr. matched 2")]
rows = ["| Scorer | " + " | ".join(c for _, c in cols) + " | L1-like diff. vs MiniLM [95% CI] | Spearman vs registered |",
        "|---" * (len(cols) + 3) + "|"]
for v in ["registered", "qwen_p1", "qwen_p2", "olmo_p0"]:
    if v not in E: continue
    e = E[v]; c = [f"{e[k]['auc']:.3f}" if k in e else "-" for k, _ in cols]
    l1 = e.get("L1_like"); l1s = "%+.3f [%+.3f, %+.3f]" % (l1["est"], *l1["ci95"]) if l1 else "-"
    rows.append(f"| {name[v]} | " + " | ".join(c) + f" | {l1s} | {e.get('spearman_vs_registered', 1):.2f} |")
print("\n".join(rows))
# 300-pair subset checks (quantisation and chat template)
reg = json.load(open(f"{R}/results/v47/llm_scores.json")); regfx = json.load(open(f"{R}/results/v47/llm_lbfix_scores.json"))
regs = {(ds, a, b): s / reg["scale"] for ds, L in reg["scores"].items() for a, b, s in L}
for a, b, s in regfx["scores"]: regs.setdefault(("LectureBank", a, b), s / regfx["scale"])
# 300-pair build/template checks: the current run and the superseded-build runs kept in superseded_builds/
for f in [f"{D}/out_qwen_p0.jsonl"] + sorted(glob.glob(f"{D}/superseded_builds/out_qwen_p0*.jsonl")):
    X = [json.loads(l) for l in open(f)]
    k = [(d["ds"], d["a"], d["b"]) for d in X if (d["ds"], d["a"], d["b"]) in regs]
    p = {(d["ds"], d["a"], d["b"]): d["p"] for d in X}
    r = spearmanr([p[x] for x in k], [regs[x] for x in k]).correlation
    q = [p[x] for x in k]; g = [regs[x] for x in k]
    agree = np.mean([(a > .5) == (b > .5) for a, b in zip(q, g)])
    print(os.path.basename(f), "n", len(X), "matched", len(k), "spearman %.3f" % r, "same side of 0.5 %.3f" % agree,
          "mean abs diff %.3f" % np.mean(np.abs(np.array(q) - np.array(g))))
