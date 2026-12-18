# Release 1.9.0 (18 December 2026)

Additions for the third JASIST revision round. Exploratory; no earlier file changed.

1. `docs/file_index.csv`: the identifiers F01-F89 by which the Supplementary Material now cites files, with the path
   and SHA-256 hash of each file (folders have no hash). Directory names are unchanged, so earlier citations still resolve.
2. `scripts/lineage/gkrom_lineage.py` -> `results/lineage/gkrom_lineage.json` (Supplementary Section S17, Table S21;
   main-text Section 5.2). Fills in the five-item lineage record for the data that the GKROM repository redistributes
   (github.com/wisejw/GKROM, commit 1880f59), against PREREQ-IAAI-19 (commit 2d0c27c) and LectureBank (commit b237565).
   Run: clone the three repositories under `$EXT`, then `EXT=... AUDIT_WORK=. python scripts/lineage/gkrom_lineage.py`
   (under one second). Main counts:
   - University Course / MOOC: 4,347 / 4,332 positives = 1,007 / 1,004 source pairs as written + 3,340 / 3,328 pairs
     implied by paths of source pairs (none outside the closure); 121 / 113 negatives are reversed positives.
   - LectureBank: 821 positives = 467 LectureBank 2.0 annotation edges read with the correct index + 348 implied by
     paths of annotation edges + 6 in no LectureBank file; no index shift.
   - Random pair split: 371/454 and 382/452 test positives (UCD, MOOC) implied by a path of training positives, against
     23/416 and 21/414 test negatives; a rule scoring that path alone: AUC 0.881, 0.897 (LectureBank 0.805).

Rough power note used in main-text Limitations: both-unseen DGCPL-minus-best intervals of Table 5 have widths 0.141
(University Course) and 0.183 (MOOC), i.e. SE about 0.036 and 0.047; an SE of 0.0107 (0.03 / 2.80) is needed for 80%
power at alpha = 0.05, so about (0.036/0.0107)^2 = 11 and (0.047/0.0107)^2 = 19 times as many concepts, assuming SE
scales with the inverse square root of the number of concepts.
