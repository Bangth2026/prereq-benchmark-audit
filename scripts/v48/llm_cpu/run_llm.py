#!/usr/bin/env python3
"""v48 (exploratory): CPU robustness run of the zero-shot reference with llama.cpp (Q4_K_M GGUF).
usage: run_llm.py MODEL(qwen|olmo) VARIANT(p0|p1|p2|p0_raw) PAIRS.csv OUT.jsonl [THREADS] [LIMIT]"""
import sys, json, os, time, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llmcpu import Scorer
W = {'p0': 'Concept A: {a}. Concept B: {b}. Is concept A a prerequisite for learning concept B? Answer Yes or No.',
     'p1': 'Should a student learn "{a}" before learning "{b}"? Answer Yes or No.',
     'p2': 'Does understanding "{b}" require prior knowledge of "{a}"? Answer Yes or No.'}
m, v, pf, out = sys.argv[1:5]; th = int(sys.argv[5]) if len(sys.argv) > 5 else 2; lim = int(sys.argv[6]) if len(sys.argv) > 6 else None
P = pd.read_csv(pf, keep_default_na=False)
if lim: P = P.iloc[:lim]
P = P.sort_values(['ds', 'na', 'nb'] if v != 'p2' else ['ds', 'nb', 'na'])
done = set()
if os.path.exists(out):
    for l in open(out): d = json.loads(l); done.add((d['ds'], d['a'], d['b']))
s = Scorer(m, th); t0 = time.time(); n = 0
with open(out, 'a') as f:
    for r in P.itertuples(index=False):
        if (r.ds, r.a, r.b) in done: continue
        w = W[v[:2]]; txt = s.text(w.format(a=r.na, b=r.nb), chat=not v.endswith('raw'))
        f.write(json.dumps({'ds': r.ds, 'a': int(r.a), 'b': int(r.b), 'model': m, 'variant': v, 'p': round(s.score(txt), 5)}) + '\n'); f.flush(); n += 1
        if n % 100 == 0: print(m, v, n, round(time.time() - t0), flush=True)
print('DONE', m, v, n, round(time.time() - t0), flush=True)
