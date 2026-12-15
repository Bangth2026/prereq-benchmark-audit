#!/usr/bin/env python3
"""v49: evaluate the registered-prompt Q4_K_M run of Qwen2.5-7B-Instruct and print every value the manuscript needs.
Reruns scripts/v48/v48_llm_cpu_eval.py and v48_llm_cpu_vs_dgcpl.py (which pick up out_qwen_p0.jsonl once it covers
all 1,885 pairs), then writes results/v49/qwen_q4_fill.md with the values for the [[...]] slots of Manuscript_v49.
usage (from the repository root): python scripts/v49/v49_qwen_q4_eval.py"""
import json, os, sys, subprocess
R = os.path.abspath(os.environ.get("AUDIT_WORK", ".")); env = dict(os.environ, AUDIT_WORK=R, PAIRAUDIT=R)
n = sum(1 for _ in open(f"{R}/results/v48/llm_cpu/out_qwen_p0.jsonl"))
if n < 1885: sys.exit(f"out_qwen_p0.jsonl has {n} of 1,885 pairs; finish runs 1 and 2 first")
subprocess.run([sys.executable, f"{R}/scripts/v48/v48_llm_cpu_eval.py"], check=True, env=env, cwd=R)
src = open(f"{R}/scripts/v48/v48_llm_cpu_vs_dgcpl.py", encoding="utf-8").read()  # DGCPL run folder now set inside the script
os.environ.update(env); sys.argv = ["vs_dgcpl"]; exec(compile(src, "v48_llm_cpu_vs_dgcpl.py", "exec"), {"__name__": "__main__"})
E = json.load(open(f"{R}/results/v48/llm_cpu_eval.json")); V = json.load(open(f"{R}/results/v48/llm_cpu_vs_dgcpl.json"))
q, o, g = E["qwen_p0"], E["olmo_p0"], E["registered"]
cols = [("University_Course|both", "UC 2"), ("University_Course|one_sample", "UC 1*"), ("LectureBank|both", "LB 2"),
        ("LectureBank|one_sample", "LB 1*"), ("MOOC|both", "MOOC 2"), ("MOOC|one_sample", "MOOC 1*"),
        ("LectureBank_fixed|lbfix_both", "LB corrected 2"), ("LectureBank_fixed|lbfix_matched_both", "LB corrected, matched 2")]
clean = ["University_Course|both", "University_Course|one_sample", "MOOC|both", "MOOC|one_sample"]
gap = [q[k]["auc"] - o[k]["auc"] for k in clean]; gapn = [g[k]["auc"] - o[k]["auc"] for k in clean]
l1 = q["L1_like"]; vd = V["qwen_p0"]
L = ["# Values for the [[...]] slots of Manuscript_v49 (computed by v49_qwen_q4_eval.py)", "",
     "## Supplementary Table S10 (formerly Table 10), row 'Qwen2.5-7B, registered prompt, Q4_K_M'", ""]
L += [f"- {c}: {q[k]['auc']:.3f}" for k, c in cols]
L += [f"- L1 difference [95% CI]: {l1['est']:+.3f} [{l1['ci95'][0]:+.3f}, {l1['ci95'][1]:+.3f}]",
      f"- Spearman vs registered: {q['spearman_vs_registered']:.2f}", "",
      "## Text", "",
      f"- Section 5.7 and 6.3: OLMo-2 below Qwen registered prompt at Q4_K_M on the clean benchmarks: {min(gap):.2f}-{max(gap):.2f}",
      f"  (for reference, below the NF4 registered scores: {min(gapn):.2f}-{max(gapn):.2f})",
      f"- Section 5.7: Spearman of the Q4_K_M run with the registered NF4 scores, all pairs that have one: {q['spearman_vs_registered']:.2f}",
      f"- Section 5.8: registered prompt, Q4_K_M, matched both-unseen (n = 375): {q['LectureBank_fixed|lbfix_matched_both']['auc']:.3f}; corrected both-unseen (n = 373): {q['LectureBank_fixed|lbfix_both']['auc']:.3f}",
      f"- Section 5.8: minus DGCPL on the 373 corrected both-unseen pairs: {vd['minus_DGCPL']:+.3f} [{vd['ci95'][0]:+.3f}, {vd['ci95'][1]:+.3f}]"]
os.makedirs(f"{R}/results/v49", exist_ok=True); open(f"{R}/results/v49/qwen_q4_fill.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
