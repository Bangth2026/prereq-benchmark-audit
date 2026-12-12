# E1 (exploratory, plan filed as OSF update): corrected LectureBank labels for the 246 DGCPL concepts.
import pandas as pd, numpy as np, glob, os
B = 'LectureBank/LB-Paper/LectureBank2/data/'
def load(p):
    S = set()
    for f in glob.glob(B + f'split/*{p}*'):
        for l in open(f):
            if l.strip(): a, b = map(int, l.strip().split(',')); S.add((a, b))
    return S
E, N = load('positive'), load('negative')
t = pd.read_csv(B + '322topics_final.tsv', sep='|', header=None, names=['id', 'n'], keep_default_na=False)
n2id = dict(zip(t.n.str.strip().str.lower(), t.id))
nm = pd.read_csv('DGCPL/data/LectureBank/concepts_index.csv', header=None, keep_default_na=False)
z = {n2id[v.strip().lower()] - 1: k for k, v in zip(nm[0], nm[1])}  # 0-based split id -> DGCPL concept id
P = {(z[a], z[b]) for a, b in E if a in z and b in z}; Q = {(z[a], z[b]) for a, b in N if a in z and b in z}
both = P & Q; P -= both; Q -= both
Qs = sorted(Q); rng = np.random.default_rng(100); neg = [Qs[i] for i in rng.choice(len(Qs), len(P), replace=False)]
df = pd.DataFrame(sorted(P) + neg, columns=['start_concept', 'end_concept']); df['result'] = [1] * len(P) + [0] * len(neg)
os.makedirs('LBfix', exist_ok=True); df.to_csv('LBfix/LectureBank_fixed_pairs.csv', index=False)
print('positives', len(P), 'negatives', len(neg), 'dropped conflicting', len(both), 'overlap with DGCPL pairs:',
      len(set(zip(df.start_concept, df.end_concept)) & set(zip(*[pd.concat([pd.read_csv(f'DGCPL/data/LectureBank/{s}.csv') for s in ('train','val','test')])[c] for c in ('start_concept','end_concept')]))))
