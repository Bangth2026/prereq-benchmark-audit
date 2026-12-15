#!/usr/bin/env python3
"""Exploratory contamination check (v50): concept-name frequency and co-occurrence in OLMo-2's public pretraining
mix (OLMo-mix-1124, infini-gram index v4_olmo-mix-1124_llama). For every pair of the 1,885-pair CPU sample, counts
spans where both names occur within 1,000 tokens (max_clause_freq 500,000; counts above that are estimated by the index), and single-name counts for a PMI score."""
import json, os, re, sys, time, math, urllib.request, pandas as pd, concurrent.futures as cf
R = sys.argv[1] if len(sys.argv) > 1 else '.'; OUT = sys.argv[2] if len(sys.argv) > 2 else 'results/v51'; IDX = 'v4_olmo-mix-1124_llama'
def q(query, tries=8):
    d = {'index': IDX, 'query_type': 'count', 'query': query}
    if ' AND ' in query: d.update(max_clause_freq=500000, max_diff_tokens=1000)
    body = json.dumps(d).encode()
    for t in range(tries):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request('https://api.infini-gram.io/', body, {'Content-Type': 'application/json'}), timeout=60))
            if 'error' in r: raise RuntimeError(r['error'])
            return r['count'], r.get('approx', False)
        except Exception as e:
            time.sleep(15 * (t + 1)); err = e
    return None, str(err)
def name(s):
    s = re.sub(r'\s*\([^)]*\)', '', str(s)).replace('_', ' ').strip()
    lo = s.lower(); cap = lo[:1].upper() + lo[1:]
    return lo, cap
names = {}
for ds in ('University_Course', 'LectureBank', 'MOOC'):
    for i, n in pd.read_csv(f'{R}/DGCPL/data/{ds}/concepts_index.csv', header=None).values: names[(ds, int(i))] = name(n)
S = pd.read_csv(f'{R}/results/v48/llm_cpu/pair_sets.csv'); S['dsn'] = S.dataset.replace({'LectureBank_fixed': 'LectureBank'})
clause = lambda k: f'{names[k][0]} OR {names[k][1]}' if names[k][0] != names[k][1] else names[k][0]
cache = f'{OUT}/infinigram_cache.json'; C = json.load(open(cache)) if os.path.exists(cache) else {}
todo = set()
for ds, a, b in zip(S.dsn, S.a, S.b):
    for k in ((ds, a), (ds, b)): todo.add(clause(k))
    todo.add(f'{clause((ds, a))} AND {clause((ds, b))}')
todo = [t for t in todo if t not in C]; print('queries', len(todo), flush=True)
with cf.ThreadPoolExecutor(2) as ex:
    for i, (t, r) in enumerate(zip(todo, ex.map(q, todo))):
        C[t] = r
        if i % 200 == 0: json.dump(C, open(cache, 'w')); print(i, t, r, flush=True)
json.dump(C, open(cache, 'w'))
rows = []
for r in S.itertuples():
    ka, kb = (r.dsn, r.a), (r.dsn, r.b)
    rows.append(dict(dataset=r.dataset, set=r.set, a=r.a, b=r.b, y=r.y, name_a=names[ka][0], name_b=names[kb][0],
                     n_a=C[clause(ka)][0], n_b=C[clause(kb)][0], n_ab=C[f'{clause(ka)} AND {clause(kb)}'][0]))
pd.DataFrame(rows).to_csv(f'{OUT}/cooc_counts.csv', index=False); print('done')
