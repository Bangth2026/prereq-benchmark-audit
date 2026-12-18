#!/usr/bin/env python3
"""v57 (JASIST revision, exploratory): lineage of the University Course (UCD) and MOOC labels in the DGCPL release.

Sources (github.com/suderoy/PREREQ-IAAI-19, cloned under EXT):
  datasets/University Course Dataset/cs_preqs.csv  -- CPR-Recover release 1 (Liang et al., 2017): majority-vote
      prerequisite pairs; a line "A,B" means that B is a prerequisite of A (CPR-Recover README).
  datasets/NPTEL MOOC Dataset/cs_preq.csv           -- PREREQ (Roy et al., 2019): pairs used with NPTEL video
      transcripts; same format.
The DGCPL paper cites PREREQ-IAAI-19 as the URL of both its UCD and MOOC data and attributes MOOC to Liang et al.
(2017). Checks: whether DGCPL positives (start_concept, end_concept) are source pairs in their own or reversed
orientation; whether DGCPL negatives are source pairs; and how much the UCD and MOOC label sets overlap.
Writes results/v57/ucd_mooc_lineage.json.
"""
import os, json, pandas as pd
R = os.environ.get("AUDIT_WORK", "."); X = os.environ.get("EXT", R)
P = f"{X}/PREREQ-IAAI-19/datasets/"
src_files = {"University_Course": P + "University Course Dataset/cs_preqs.csv", "MOOC": P + "NPTEL MOOC Dataset/cs_preq.csv"}
out, sets = {}, {}
for ds, sf in src_files.items():
    ci = pd.read_csv(f"{X}/DGCPL/data/{ds}/concepts_index.csv", header=None, keep_default_na=False); nm = dict(zip(ci[0], ci[1].str.strip()))
    d = pd.concat([pd.read_csv(f"{X}/DGCPL/data/{ds}/{s}.csv") for s in ("train", "val", "test")]).drop_duplicates()
    pos = {(nm[a], nm[b]) for a, b, y in d[["start_concept", "end_concept", "result"]].values if y == 1}
    neg = {(nm[a], nm[b]) for a, b, y in d[["start_concept", "end_concept", "result"]].values if y == 0}
    S = {(a.strip(), b.strip()) for a, b in pd.read_csv(sf, header=None, keep_default_na=False).values}  # (dependent, prerequisite)
    rev = {(b, a) for a, b in S}                                                                          # (prerequisite, dependent)
    sets[ds] = {"pos": pos, "S": S, "concepts": set(nm.values())}
    out[ds] = {"dgcpl_positives": len(pos), "dgcpl_negatives": len(neg), "source_pairs": len(S),
               "positives_equal_to_source_as_prerequisite_then_dependent": len(pos & rev),
               "positives_equal_to_source_as_written": len(pos & S),
               "negatives_that_are_source_pairs_as_written": len(neg & S),
               "unmatched_positives": sorted(f"{a} -> {b}" for a, b in pos - rev)}
U, M = sets["University_Course"], sets["MOOC"]
out["overlap"] = {"source_pairs_shared": len(U["S"] & M["S"]), "dgcpl_positives_shared": len(U["pos"] & M["pos"]),
                  "share_of_MOOC_positives_also_UCD": len(U["pos"] & M["pos"]) / len(M["pos"]),
                  "concepts_shared": len(U["concepts"] & M["concepts"]), "concepts_UCD": len(U["concepts"]), "concepts_MOOC": len(M["concepts"])}
os.makedirs(f"{R}/results/v57", exist_ok=True)
json.dump(out, open(f"{R}/results/v57/ucd_mooc_lineage.json", "w"), indent=1); print(json.dumps(out, indent=1))
