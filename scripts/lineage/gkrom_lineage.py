#!/usr/bin/env python3
"""Lineage record for a second derived release: the GKROM data (github.com/wisejw/GKROM, data/), exploratory.

Fills the five items of the lineage record proposed in the article (Section 5.2) for the three label sets that the
GKROM repository redistributes, using only public files:
  1. Sources: which source files the release ships (data/raw_data) and whether they equal the upstream files.
  2. Transformation: where each positive label comes from -- a source pair as written, a pair implied by a path of
     source pairs (transitive closure), a LectureBank 2.0 split edge, or none of these.
  3. Row-level links: whether the release links rows to source rows (it does not; we rebuild the links by name).
  4. Sampling and splitting: share of negatives that are reversed positives; share of test positives implied by a
     path of training positives, and the AUC of a rule that scores a test pair 1 if such a path exists, else 0.
  5. Corrections: not computable from files (no version identifier or known-issues list in the release).
Names are compared after lower-casing and removing non-alphanumeric characters. Upstream repositories are cloned
under EXT: GKROM, PREREQ-IAAI-19 (github.com/suderoy/PREREQ-IAAI-19), LectureBank (github.com/Yale-LILY/LectureBank).
Writes results/lineage/gkrom_lineage.json.
"""
import collections, csv, glob, json, os, re, time
import pandas as pd
from sklearn.metrics import roc_auc_score

t0 = time.time()
R = os.environ.get("AUDIT_WORK", "."); X = os.environ.get("EXT", R)
G = f"{X}/GKROM/data/"; LB = f"{X}/LectureBank/LB-Paper/"; L2 = LB + "LectureBank2/data/"
norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())


def reach_fn(S):
    adj = collections.defaultdict(set)
    for a, b in S:
        adj[a].add(b)
    def reach(s):
        st, seen = [s], set()
        while st:
            u = st.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v); st.append(v)
        return seen
    return reach


def closure(S):
    r = reach_fn(S); return {(a, b) for a in {x for x, _ in S} for b in r(a) if b != a}


def load(ds):
    ci = pd.read_csv(G + f"preprocess_data/{ds}/concepts_index.csv", header=None, keep_default_na=False)
    nm = dict(zip(ci[0], ci[1].map(norm)))
    parts = {s: pd.read_csv(G + f"train_test_data/{ds}/depend_on_c_data_{s}.csv") for s in ("train", "val", "test")}
    d = pd.concat(parts.values())
    pos = {(nm[a], nm[b]) for a, b, y in d.values if y == 1}; neg = {(nm[a], nm[b]) for a, b, y in d.values if y == 0}
    return parts, d, pos, neg


def split_stats(parts):
    tr, te = parts["train"], parts["test"]
    P = {(a, b) for a, b, y in tr.values if y == 1}; reach = reach_fn(P)
    path = [1.0 if b in reach(a) else 0.0 for a, b in te[["concept_1", "concept_2"]].values]
    tp = te.result.values == 1
    return {"test_rows": int(len(te)), "test_positives": int(tp.sum()),
            "test_positives_implied_by_training_path": int(sum(p for p, t in zip(path, tp) if t)),
            "test_negatives_implied_by_training_path": int(sum(p for p, t in zip(path, tp) if not t)),
            "path_rule_auc": round(float(roc_auc_score(te.result, path)), 4)}


out = {}
up = {"University_Course": f"{X}/PREREQ-IAAI-19/datasets/University Course Dataset/cs_preqs.csv",
      "MOOC": f"{X}/PREREQ-IAAI-19/datasets/NPTEL MOOC Dataset/cs_preq.csv"}
for ds, src in (("University_Course", "cs_preqs.csv"), ("MOOC", "cs_preq.csv")):
    parts, d, pos, neg = load(ds)
    S = {(norm(a), norm(b)) for a, b in pd.read_csv(G + f"raw_data/{ds}/{src}", header=None, keep_default_na=False).values}
    U = {(norm(a), norm(b)) for a, b in pd.read_csv(up[ds], header=None, keep_default_na=False).values}
    C = closure(S)
    out[ds] = {"rows": int(len(d)), "distinct_rows": int(len(d.drop_duplicates())), "positives": len(pos), "negatives": len(neg),
               "shipped_source_pairs": len(S), "shipped_source_equals_upstream_after_name_normalisation": S == U,
               "positives_that_are_source_pairs_as_written": len(pos & S),
               "positives_implied_by_source_paths_only": len((pos & C) - S),
               "positives_outside_source_closure": len(pos - C - S), "source_closure_size": len(C | S),
               "negatives_that_are_reversed_positives": len(neg & {(b, a) for a, b in pos}),
               "split": split_stats(parts)}

# LectureBank
parts, d, pos, neg = load("LectureBank")
t = pd.read_csv(L2 + "322topics_final.tsv", sep="|", header=None, names=["id", "n"], keep_default_na=False)
id2n = {int(i): norm(n) for i, n in zip(t.id, t.n)}
ann = pd.read_csv(L2 + "final_new_annotation.csv", header=None, names=["a", "b", "y"])
annG = pd.read_csv(G + "raw_data/LectureBank/final_new_annotation.csv", header=None, names=["a", "b", "y"])
P2 = {(id2n.get(a), id2n.get(b)) for a, b, y in ann.values if y == 1}
id1 = {int(r[0]): norm(r[1]) for r in csv.reader(open(LB + "208topics.csv")) if r and r[0].strip().isdigit()}
a1 = pd.read_csv(LB + "prerequisite_annotation.csv", header=None, names=["a", "b", "y"])
P1 = {(id1.get(a), id1.get(b)) for a, b, y in a1.values if y == 1}
files = sorted(glob.glob(L2 + "split/*positive*"))
def split_edges(off):
    E = set()
    for f in files:
        E |= {tuple(id2n.get(int(x) + off) for x in l.split(",")) for l in open(f) if l.strip()}
    return E
E = split_edges(1)  # split files number topics from 0, the topic list from 1
annotation_by_shift = {s: len(pos & {(id2n.get(a + s), id2n.get(b + s)) for a, b, y in ann.values if y == 1}) for s in range(-2, 3)}
C2 = closure(P2)
cls = collections.Counter()
for p in pos:
    cls["lb2_annotation" if p in P2 else "implied_by_lb2_annotation_paths" if p in C2 else "split_only" if p in E
        else "lb1_annotation" if p in P1 else "other"] += 1
out["LectureBank"] = {"rows": int(len(d)), "distinct_rows": int(len(d.drop_duplicates())), "positives": len(pos), "negatives": len(neg),
                      "concepts_in_index": int(len(pd.read_csv(G + "preprocess_data/LectureBank/concepts_index.csv", header=None))),
                      "shipped_annotation_equals_upstream": bool(ann.equals(annG)),
                      "positives_matching_lb2_annotation_by_index_shift": annotation_by_shift,
                      "positives_matching_split_edges_read_correctly": len(pos & E),
                      "positives_matching_split_edges_read_unshifted": len(pos & split_edges(0)),
                      "positive_provenance": dict(cls),
                      "negatives_that_are_reversed_positives": len(neg & {(b, a) for a, b in pos}),
                      "split": split_stats(parts)}
out["runtime_seconds"] = round(time.time() - t0, 1)
os.makedirs(f"{R}/results/lineage", exist_ok=True)
json.dump(out, open(f"{R}/results/lineage/gkrom_lineage.json", "w"), indent=1)
print(json.dumps(out, indent=1))
