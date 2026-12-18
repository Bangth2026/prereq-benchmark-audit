#!/usr/bin/env python3
"""v57 (JASIST revision): one provenance label per pair of the rebuilt LectureBank labels.

Reads data/LectureBank_corrected_pairs.csv (unchanged; its SHA-256 is in the OSF update) and writes
data/LectureBank_corrected_pairs_provenance.csv with the same rows plus

  provenance  lb2_annotation   positive found, by exact topic name, in LectureBank 2.0 final_new_annotation.csv
              lb1_annotation   positive found only in LectureBank 1.0 prerequisite_annotation.csv
              split_only       positive present in the LectureBank 2.0 split files but in neither annotation file
              split_negative   negative drawn from the split negative edges
  traced      1 for lb2_annotation, lb1_annotation and split_negative; 0 for split_only
  lb2_src, lb2_dst  LectureBank 2.0 topic ids (as numbered in 322topics_final.tsv)

Matching is that of v48_lb_provenance.py and v49_e1_traced.py. Needs ./LectureBank (Yale-LILY/LectureBank) and
./DGCPL (wisejw/DGCPL) under AUDIT_WORK. Recommended default for new work: traced == 1 (578 positives).
"""
import os, csv, json, pandas as pd

R = os.path.abspath(os.environ.get("AUDIT_WORK", ".")); X = os.environ.get("EXT", R)
L = f"{X}/LectureBank/LB-Paper/"; B = L + "LectureBank2/data/"
t = pd.read_csv(B + "322topics_final.tsv", sep="|", header=None, names=["id", "n"], keep_default_na=False)
n2 = dict(zip(t.n.str.strip().str.lower(), t.id))
id1 = {int(r[0]): r[1].strip().lower() for r in csv.reader(open(L + "208topics.csv")) if r and r[0].strip().isdigit()}
a1 = pd.read_csv(L + "prerequisite_annotation.csv", header=None, names=["a", "b", "y"])
P1 = {(n2.get(id1.get(a)), n2.get(id1.get(b))) for a, b, y in a1.itertuples(index=False) if y == 1}
ann = pd.read_csv(B + "final_new_annotation.csv", header=None, names=["a", "b", "y"])
P2 = {(a, b) for a, b, y in ann.itertuples(index=False) if y == 1}
nm = pd.read_csv(f"{X}/DGCPL/data/LectureBank/concepts_index.csv", header=None, keep_default_na=False)
sid = {k: n2[v.strip().lower()] for k, v in zip(nm[0], nm[1])}

D = pd.read_csv(f"{R}/data/LectureBank_corrected_pairs.csv")
prov = []
for a, b, y in D[["start_concept", "end_concept", "result"]].itertuples(index=False):
    e = (sid[a], sid[b])
    prov.append("split_negative" if y == 0 else "lb2_annotation" if e in P2 else "lb1_annotation" if e in P1 else "split_only")
D["provenance"] = prov; D["traced"] = (D.provenance != "split_only").astype(int)
D["lb2_src"] = D.start_concept.map(sid); D["lb2_dst"] = D.end_concept.map(sid)
D.to_csv(f"{R}/data/LectureBank_corrected_pairs_provenance.csv", index=False)
c = D.provenance.value_counts().to_dict(); print(c)
os.makedirs(f"{R}/results/v57", exist_ok=True)
json.dump({"counts": {k: int(v) for k, v in c.items()}, "rows": len(D)}, open(f"{R}/results/v57/provenance_column.json", "w"), indent=1)
