#!/usr/bin/env python3
"""v49: check that the local llama.cpp setup reproduces the v48 Q4_K_M scores before the long run.
Compares results/v48/llm_cpu/check_p0.jsonl (first 20 pairs, scored locally) with out_qwen_p0.jsonl (v48).
usage: python scripts/v48/llm_cpu/run_llm.py qwen p0 results/v48/llm_cpu/pairs_to_score.csv results/v48/llm_cpu/check_p0.jsonl 4 20
       python scripts/v49/v49_qwen_check_env.py"""
import json, os, numpy as np
D = os.path.join(os.environ.get("AUDIT_WORK", "."), "results", "v48", "llm_cpu")
old = {(d["ds"], d["a"], d["b"]): d["p"] for d in map(json.loads, open(f"{D}/out_qwen_p0.jsonl"))}
new = {(d["ds"], d["a"], d["b"]): d["p"] for d in map(json.loads, open(f"{D}/check_p0.jsonl"))}
k = [x for x in new if x in old]; diff = np.abs(np.array([new[x] - old[x] for x in k]))
print(f"pairs compared: {len(k)}; max |difference| = {diff.max():.4f}; mean = {diff.mean():.4f}")
print("OK: setup matches v48" if diff.max() < 0.02 else "WARNING: scores differ from v48 by more than 0.02; report the llama-cpp-python version before going on")
