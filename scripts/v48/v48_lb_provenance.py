#!/usr/bin/env python3
"""v48: which annotation file each LectureBank 2.0 split positive edge comes from (exact topic-name match)."""
import os, csv, glob, json, pandas as pd
R = os.environ.get("AUDIT_WORK", "."); L = f"{R}/LectureBank/LB-Paper/"; B = L + "LectureBank2/data/"
t = pd.read_csv(B + "322topics_final.tsv", sep="|", header=None, names=["id", "n"], keep_default_na=False); n2 = dict(zip(t.n.str.strip().str.lower(), t.id))
id1 = {int(r[0]): r[1].strip().lower() for r in csv.reader(open(L + "208topics.csv")) if r and r[0].strip().isdigit()}
a1 = pd.read_csv(L + "prerequisite_annotation.csv", header=None, names=["a", "b", "y"])
P1 = {(n2.get(id1.get(a)), n2.get(id1.get(b))) for a, b, y in a1.itertuples(index=False) if y == 1}; P1 = {p for p in P1 if None not in p}
E = set()
for f in glob.glob(B + "split/*positive*"):
    E |= {tuple(int(x) + 1 for x in l.split(",")) for l in open(f) if l.strip()}
ann = pd.read_csv(B + "final_new_annotation.csv", header=None, names=["a", "b", "y"]); P2 = {(a, b) for a, b, y in ann.itertuples(index=False) if y == 1}
fx = pd.read_csv(f"{R}/results/v47/LectureBank_fixed_pairs.csv"); nm = pd.read_csv(f"{R}/DGCPL/data/LectureBank/concepts_index.csv", header=None, keep_default_na=False)
sid = {k: n2[v.strip().lower()] for k, v in zip(nm[0], nm[1])}; pos = [(sid[a], sid[b]) for a, b, y in fx.itertuples(index=False) if y == 1]
cnt = lambda S: {"lb2_annotation": sum(p in P2 for p in S), "lb1_only": sum(p in P1 and p not in P2 for p in S), "neither": sum(p not in P1 and p not in P2 for p in S), "n": len(S)}
out = {"split_positives": cnt(E), "rebuilt_positives": cnt(pos), "lb1_positive_pairs_mappable": len(P1)}
print(json.dumps(out)); json.dump(out, open(f"{R}/results/v48/lb_provenance.json", "w"), indent=1)
