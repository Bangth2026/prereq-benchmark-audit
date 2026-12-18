#!/usr/bin/env python3
"""v57 (JASIST revision, exploratory): check the DGCPL authors' account of their LectureBank labels
(reply of 17 Dec 2026 to issue wisejw/DGCPL#1): all 601 positives come from LectureBank 2.0
split/train_edges_positive_0.txt read with the topic list's 1-based numbering ("unadjusted" indexing), once
duplicate and variant topic names are allowed (named entity recognition 34/264, semi-supervised learning 14/181,
first-order logic 236/283). Names are compared after lower-casing and removing non-alphanumerics; a DGCPL
concept may map to several topic ids. Needs ./LectureBank and ./DGCPL. Writes results/v57/dgcpl_source_file_check.json."""
import os, re, json, glob, pandas as pd
R = os.environ.get("AUDIT_WORK", "."); X = os.environ.get("EXT", R)
B = f"{X}/LectureBank/LB-Paper/LectureBank2/data/"
t = pd.read_csv(B + "322topics_final.tsv", sep="|", header=None, names=["id", "n"], keep_default_na=False)
norm = lambda x: re.sub(r"[^a-z0-9]", "", x.lower()); ids = {}
for i, n in zip(t.id, t.n):
    ids.setdefault(norm(n), []).append(int(i))
nm = pd.read_csv(f"{X}/DGCPL/data/LectureBank/concepts_index.csv", header=None, keep_default_na=False)
cid = {int(k): ids[norm(v)] for k, v in zip(nm[0], nm[1])}
d = pd.concat([pd.read_csv(f"{X}/DGCPL/data/LectureBank/{s}.csv") for s in ("train", "val", "test")]).drop_duplicates()
pos = [(a, b) for a, b, y in zip(d.start_concept, d.end_concept, d.result) if y == 1]
out = {"dgcpl_positives": len(pos), "concepts_with_several_topic_ids": {str(nm[1][k]): v for k, v in cid.items() if len(v) > 1}, "files": {}}
for f in sorted(glob.glob(B + "split/*positive*.txt")):
    E = {tuple(map(int, l.strip().split(","))) for l in open(f) if l.strip()}
    m_unadj = sum(any((x, y) in E for x in cid[a] for y in cid[b]) for a, b in pos)              # ids read as 1-based
    m_corr = sum(any((x - 1, y - 1) in E for x in cid[a] for y in cid[b]) for a, b in pos)      # ids read as 0-based
    out["files"][os.path.basename(f)] = {"matched_unadjusted": m_unadj, "matched_correct": m_corr, "edges": len(E)}
json.dump(out, open(f"{R}/results/v57/dgcpl_source_file_check.json", "w"), indent=1); print(json.dumps(out, indent=1))
