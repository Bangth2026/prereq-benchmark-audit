#!/usr/bin/env python3
"""v52 (exploratory): verbatim and sentence-level search of OLMo-2's public pretraining mix (OLMo-mix-1124,
infini-gram index v4_olmo-mix-1124_llama; Liu et al., 2024) for the benchmark files and for written prerequisite
statements (Supplementary Section S12, Tables S14-S15).
Three query families, all exact n-gram counts:
  A  concept-index files: three consecutive lines at offsets 0, 50 and 100 of each benchmark's concepts_index.csv and
     of LectureBank 208topics.csv (the twelve queries of v51), plus one positive control (an MIT-licence sentence);
  B  labelled-pair files: five consecutive lines at offsets 0, 100 and 200 of each released pair file (DGCPL
     *_data.csv for the three benchmarks; LectureBank prerequisite_annotation.csv and LectureBank 2.0
     final_new_annotation.csv), and each benchmark's first ten positive pairs written as "name_a,name_b" with the
     underscore form of the concept index;
  C  prerequisite sentences: for every both-unseen pair of the language-model sample (results/v48/llm_cpu/pair_sets.csv),
     the count of "<a> is a prerequisite for <b>" OR "<a> is a prerequisite of <b>" (a lower-case or capitalised),
     in the stated direction and reversed.
usage (repository root, DGCPL/ at commit 8bfa55ac and LectureBank/ cloned there): python scripts/v52/v52_verbatim_check.py"""
import json, os, re, sys, time, urllib.request, concurrent.futures as cf, pandas as pd, numpy as np
R = os.environ.get('AUDIT_WORK', '.'); OUT = f'{R}/results/v52'; IDX = 'v4_olmo-mix-1124_llama'; os.makedirs(OUT, exist_ok=True)
cache_f = f'{OUT}/verbatim_cache.json'; C = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
def q(query, tries=8):
    if query in C: return C[query]
    body = json.dumps({'index': IDX, 'query_type': 'count', 'query': query}).encode(); err = None
    for t in range(tries):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request('https://api.infini-gram.io/', body, {'Content-Type': 'application/json'}), timeout=90))
            if 'error' in r: raise RuntimeError(r['error'])
            return [r['count'], r.get('approx', False)]
        except Exception as e:
            err = e; time.sleep(10 * (t + 1))
    return [None, str(err)]
def run(queries):
    todo = [x for x in dict.fromkeys(queries) if x not in C]
    with cf.ThreadPoolExecutor(3) as ex:
        for i, (x, r) in enumerate(zip(todo, ex.map(q, todo))):
            C[x] = r
            if i % 100 == 0: json.dump(C, open(cache_f, 'w')); print(i, len(todo), repr(x[:60]), r, flush=True)
    json.dump(C, open(cache_f, 'w'))
lines = lambda f: open(f, encoding='utf-8').read().splitlines()
DS = {'University_Course': 'UC_data.csv', 'LectureBank': 'LectureBank_data.csv', 'MOOC': 'MOOC_data.csv'}
# family A
A = {}
for ds in DS:
    L = lines(f'{R}/DGCPL/data/{ds}/concepts_index.csv')
    for i in (0, 50, 100): A[f'{ds} concepts_index.csv @{i}'] = '\n'.join(L[i:i + 3])
L = lines(f'{R}/LectureBank/LB-Paper/208topics.csv')
for i in (0, 50, 100): A[f'LectureBank 208topics.csv @{i}'] = '\n'.join(L[i:i + 3])
A['control: MIT licence'] = 'Permission is hereby granted, free of charge, to any person obtaining a copy\nof this software and associated documentation files'
# family B
B = {}
for ds, f in DS.items():
    L = lines(f'{R}/DGCPL/data/{ds}/{f}')[1:]
    for i in (0, 100, 200): B[f'{ds} {f} @{i}'] = '\n'.join(L[i:i + 5])
for f in ('LB-Paper/prerequisite_annotation.csv', 'LB-Paper/LectureBank2/data/final_new_annotation.csv'):
    L = lines(f'{R}/LectureBank/{f}')
    for i in (0, 100, 200): B[f'LectureBank {os.path.basename(f)} @{i}'] = '\n'.join(L[i:i + 5])
for ds, f in DS.items():
    nm = dict(pd.read_csv(f'{R}/DGCPL/data/{ds}/concepts_index.csv', header=None).values)
    P = pd.read_csv(f'{R}/DGCPL/data/{ds}/{f}'); P = P[P.result == 1].head(10)
    for a, b in zip(P.start_concept, P.end_concept): B[f'{ds} named pair {a},{b}'] = f'{nm[a]},{nm[b]}'
run(list(A.values()) + list(B.values()))
# family C
def name(s):
    s = re.sub(r'\s*\([^)]*\)', '', str(s)).replace('_', ' ').strip(); return s.lower()
names = {}
for ds in DS:
    for i, n in pd.read_csv(f'{R}/DGCPL/data/{ds}/concepts_index.csv', header=None).values: names[(ds, int(i))] = name(n)
def sent(a, b):
    v = []
    for x in dict.fromkeys([a, a[:1].upper() + a[1:]]):
        v += [f'{x} is a prerequisite for {b}', f'{x} is a prerequisite of {b}']
    return ' OR '.join(v)
S = pd.read_csv(f'{R}/results/v48/llm_cpu/pair_sets.csv'); S = S[S.set.isin(['both', 'lbfix_both'])].copy()
S['dsn'] = S.dataset.replace({'LectureBank_fixed': 'LectureBank'})
S['q_fwd'] = [sent(names[(d, a)], names[(d, b)]) for d, a, b in zip(S.dsn, S.a, S.b)]
S['q_rev'] = [sent(names[(d, b)], names[(d, a)]) for d, a, b in zip(S.dsn, S.a, S.b)]
run(list(S.q_fwd) + list(S.q_rev))
S['n_fwd'] = [C[x][0] for x in S.q_fwd]; S['n_rev'] = [C[x][0] for x in S.q_rev]
S.drop(columns=['q_fwd', 'q_rev', 'dsn']).to_csv(f'{OUT}/prereq_sentences.csv', index=False)
res = {'index': IDX, 'family_A': {k: C[v] for k, v in A.items()}, 'family_B': {k: C[v] for k, v in B.items()}, 'family_C': {}}
for (ds, st), g in S.groupby(['dataset', 'set']):
    r = {'n_pairs': len(g), 'n_pos': int(g.y.sum()), 'failed_queries': int(g.n_fwd.isna().sum() + g.n_rev.isna().sum())}
    for y, h in g.groupby('y'):
        k = 'pos' if y == 1 else 'neg'
        r[f'{k}_any_sentence'] = int(((h.n_fwd > 0) | (h.n_rev > 0)).sum()); r[f'{k}_fwd_sentence'] = int((h.n_fwd > 0).sum())
        r[f'{k}_rev_sentence'] = int((h.n_rev > 0).sum())
    res['family_C'][f'{ds}|{st}'] = r
json.dump(res, open(f'{OUT}/verbatim_check.json', 'w'), indent=1); print(json.dumps(res, indent=1))
