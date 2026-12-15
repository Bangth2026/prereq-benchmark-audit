#!/usr/bin/env python3
"""v49: prepare the two CPU runs of Qwen2.5-7B-Instruct with the registered prompt at Q4_K_M (Table 10, second row).
Run 1 scores the 375 both-unseen pairs of the negative-matched corrected LectureBank labels (missing cell of Table 10).
Run 2 scores the rest of the 1,885-pair sample (same-quantisation comparison with OLMo-2 and the other variants).
Writes results/v48/llm_cpu/pairs_matched.csv and prints how many pairs remain in each run.
usage (from the repository root): python scripts/v49/v49_qwen_prepare.py"""
import json, os, pandas as pd
D = os.path.join(os.environ.get("AUDIT_WORK", "."), "results", "v48", "llm_cpu")
S = pd.read_csv(f"{D}/pair_sets.csv"); T = pd.read_csv(f"{D}/pairs_to_score.csv", keep_default_na=False)
m = S[S.set == "lbfix_matched_both"]; keys = {("LectureBank", a, b) for a, b in zip(m.a, m.b)}
M = T[[(d, a, b) in keys for d, a, b in zip(T.ds, T.a, T.b)]]
assert len(M) == len(keys) == 375, (len(M), len(keys))
M.to_csv(f"{D}/pairs_matched.csv", index=False)
out = f"{D}/out_qwen_p0.jsonl"
done = {(d["ds"], d["a"], d["b"]) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
r1 = sum((d, a, b) not in done for d, a, b in zip(M.ds, M.a, M.b))
r2 = sum((d, a, b) not in done for d, a, b in zip(T.ds, T.a, T.b)) - r1
print(f"already scored: {len(done)} of {len(T)}; run 1 (matched set): {r1} pairs; run 2 (rest): {r2} pairs")
print(f"at about 2.5 s per pair: run 1 ~{r1*2.5/60:.0f} min, run 2 ~{r2*2.5/60:.0f} min")
