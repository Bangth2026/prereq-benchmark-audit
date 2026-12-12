# Exploratory (not preregistered): provenance of the LectureBank labels in the DGCPL release.
# Source candidate: LectureBank 2.0 (Li et al., COLING 2020) split files, whose topic ids are 0-based (0..321),
# while 322topics_final.tsv numbers topics 1..322.
import pandas as pd, glob, json, numpy as np
B = 'LectureBank/LB-Paper/LectureBank2/data/'
t = pd.read_csv(B + '322topics_final.tsv', sep='|', header=None, names=['id', 'n'], keep_default_na=False)
n2id = dict(zip(t.n.str.strip().str.lower(), t.id)); id2n = dict(zip(t.id, t.n.str.strip()))
E = set()
for f in glob.glob(B + 'split/*positive*'):
    for l in open(f):
        if l.strip(): a, b = map(int, l.strip().split(',')); E.add((a, b))
ann = pd.read_csv(B + 'final_new_annotation.csv', header=None, names=['a', 'b', 'y']); P = {(a, b) for a, b, y in ann.itertuples(index=False) if y == 1}
nm = pd.read_csv('DGCPL/data/LectureBank/concepts_index.csv', header=None, keep_default_na=False); dn = dict(zip(nm[0], nm[1].str.strip()))
d = pd.concat([pd.read_csv(f'DGCPL/data/LectureBank/{s}.csv') for s in ('train', 'val', 'test')]).drop_duplicates()
pos = [(a, b) for a, b, y in zip(d.start_concept, d.end_concept, d.result) if y == 1]
neg = [(a, b) for a, b, y in zip(d.start_concept, d.end_concept, d.result) if y == 0]
sid = {k: n2id[v.lower()] for k, v in dn.items()}  # 1-based topic id of each DGCPL concept
out = {'dgcpl_positives': len(pos), 'dgcpl_negatives': len(neg), 'lb2_split_positive_edges': len(E), 'lb2_annotation_positives': len(P),
       'split_ids_0based_check': {'split(+1) in annotation positives': sum((a + 1, b + 1) in P for a, b in E), 'split(+0) in annotation positives': sum((a, b) in P for a, b in E)}}
for k in (-2, -1, 0, 1, 2):  # split id assumed = 1-based topic id + k ; correct reading is k = -1
    out[f'k={k}'] = {'pos_matched': sum((sid[a] + k, sid[b] + k) in E for a, b in pos), 'neg_matched': sum((sid[a] + k, sid[b] + k) in E for a, b in neg)}
rng = np.random.default_rng(0); ids = np.array(list(sid.values())); keys = list(sid.keys()); null = []
for _ in range(1000):
    perm = dict(zip(keys, rng.permutation(ids))); null.append(sum((perm[a], perm[b]) in E for a, b in pos))
out['permutation_null_pos_matched'] = {'mean': float(np.mean(null)), 'max': int(np.max(null)), 'p_value_k0': float((1 + sum(x >= out['k=0']['pos_matched'] for x in null)) / 1001)}
ex = []
for a, b in pos[:200]:
    if (sid[a], sid[b]) in E: ex.append({'dgcpl_label_1_on': f'{dn[a]} -> {dn[b]}', 'intended_lb2_pair': f'{id2n[sid[a] + 1]} -> {id2n[sid[b] + 1]}'})
out['examples'] = ex[:8]
print(json.dumps(out, indent=1)); json.dump(out, open('results/v47/lb_label_audit.json', 'w'), indent=1)
