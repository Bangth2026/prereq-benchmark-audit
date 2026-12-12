# Analysis history

Stages of the audit in the order they were run. Each stage had a written plan with decision rules before its runs;
the last stage was preregistered on OSF (osf.io/zrhn6). Failed designs are listed, not hidden.

| Stage | Dates (2026) | Question | Plan fixed | Outcome |
|---|---|---|---|---|
| v43 | 9 Dec | Do nine prerequisite label sets reward relatedness rather than direction? | Plan written before runs | Not supported on 8 of 9 sets. Exploratory finding: a label-count model reaches 0.73-0.99 AUC under pair splits (led to v44). |
| v44 | 9 Dec | Leakage descriptors of the DGCPL splits; DGCPL rerun on authors' and single concept-disjoint splits | R1-R3 fixed before runs | R1 failed (label counts within 0.02 of reported AUC on 0 of 3); R2, R3 held. Single both-unseen splits held only 18-44 pairs. |
| v45 | 9-10 Dec | Concept-group five-fold CV (CPL-CD), DGCPL with five seeds, five simple baselines | Q1, Q2 fixed before runs | Q1 failed (both-unseen drop intervals 0.20-0.35 wide); Q2 held. |
| v46 | 10 Dec | Fixed comparator (BERT-directional), three-benchmark averages, closed-form reverse-rule AUC | Exploratory, after v45 results | Reported as exploratory. |
| v47 | 10-12 Dec | GKROM and a zero-shot LLM on CPL-CD; LectureBank label provenance; E1 corrected labels | OSF zrhn6, 10 Dec 15:31 ICT; Update 1 (E1) before E1 runs | L1: no difference claimed; L2 failed; G1 held and G2 failed on 2 of 5 GKROM folds (incomplete); label shift found (589/601). |
| v48 | 12 Dec | Revision after internal review: sensitivity analyses, DGCPL on corrected labels, LLM robustness, extended label sets recomputed | Exploratory, after all registered results | See docs/v48_revision_log.md. |

## Known issues

- CPL-CD as used in v45-v47 lost 13-51 training/validation pairs per fold through an index error in the split
  script (never test pairs). `data/cpl-cd-splits` keeps those files for exact reproduction;
  `data/cpl-cd-splits-corrected` restores the pairs (identical test sets). v48 reruns every model on both.
- GKROM: folds 2-4 never started on Kaggle; folds 0-1 were stopped during epochs 478 and 468 of 500.
  The checkpoints of best validation AUC are in `results/v47/gkrom/` (SHA-256 in the manuscript supplement, Table S1).
