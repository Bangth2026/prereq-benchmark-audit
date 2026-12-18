# Releases 1.7.0-1.7.2, 18 December 2026

Analyses for the revision of the manuscript for the Journal of the Association for Information Science and
Technology (new title: "Lost lineage, inflated scores: Leakage and label provenance in a derived release of
concept prerequisite benchmarks"). All are exploratory and were added after every earlier result was known.
No registered result changes.

- Repeated rows (`scripts/v57/duplicate_rows.py`, `results/v57/duplicate_rows.json`; main-text Tables 1 and 3,
  Supplementary Table S2b). The DGCPL pair files repeat 122, 57 and 122 rows exactly (2, 0 and 2 positives),
  which explains why the concept folds hold 1,892, 1,145 and 1,884 distinct pairs rather than 2,014, 1,202 and
  2,006 rows. In the published split 19/202, 16/121 and 23/201 test rows repeat a training row (all negatives
  but one MOOC positive).
- `pairaudit.audit_split` now also returns `test_rows_in_train` and `duplicate_train_rows`; tests extended
  (`pytest tests`: 6 passed, including the reproduction of main-text Table 3 when DGCPL data are present).
- Mean-of-fold columns of main-text Tables 4 and 5 (`scripts/v57/mean_of_folds.py`), read from
  `results/v48/eval_v48.json`.
- Coverage simulation of the two-way concept bootstrap (`scripts/v57/bootstrap_coverage.py`, Table S18): on the
  real both-unseen pair structures, 1,000 simulated data sets per setting and 1,000 replicates each, the two-way
  bootstrap covered the population AUC in 98.7-100% and the difference in 99.6-100% of data sets (conservative);
  a bootstrap over pairs covered the AUC in as few as 81.5%; a fold-level t interval was close to nominal.
- Fold-level t intervals for every both-unseen contrast (`scripts/v57/fold_t_check.py`, Table S19). No conclusion
  changes; among the both-unseen DGCPL drops only LectureBank's excludes zero, as with Holm-adjusted p-values.
- Per-pair provenance of the corrected LectureBank labels (`scripts/v57/provenance_column.py`,
  `data/LectureBank_corrected_pairs_provenance.csv`): 223 positives from the LectureBank 2.0 annotation, 355 from
  the 1.0 annotation only, 337 from the split files only, 915 split negatives. The original file is unchanged.
- DGCPL hyperparameter check on University Course with concept-disjoint validation (`scripts/v57/dgcpl_run_hp.py`,
  `dgcpl_grid.sh`, `dgcpl_grid_eval.py`; Table S20): three configurations, seed 42, CPU. Tuning moved DGCPL's
  pooled AUC by -0.002 (>=1 unseen) and +0.002 (both unseen); the BERT-directional regression with C tuned on the
  same validation pairs stayed ahead on both-unseen pairs (-0.021 [-0.094, 0.038]).
- Source file of the DGCPL LectureBank positives (`scripts/v57/dgcpl_source_file_check.py`,
  `results/v57/dgcpl_source_file_check.json`; Supplementary Table S6b), checking the DGCPL authors' reply of
  17 Dec 2026 on issue wisejw/DGCPL#1: allowing for duplicate and variant topic names, LectureBank 2.0
  `split/train_edges_positive_0.txt` read with identifiers numbered from 1 reproduces 601 of the 601 positives
  (read correctly, 2); no other split file reproduces more than 549.
- README, CITATION.cff and .zenodo.json at version 1.7.0; `docs/hashes.txt` regenerated.

## Release 1.7.1 (18 December 2026)

- Lineage of the University Course and MOOC labels (`scripts/v57/ucd_mooc_lineage.py`,
  `results/v57/ucd_mooc_lineage.json`; Supplementary Table S6c). Against the PREREQ repository that the DGCPL paper
  links: 999 of 1,005 University Course and 999 of 1,001 MOOC positives are source pairs (CPR-Recover format
  "A,B" = B is a prerequisite of A) reversed into prerequisite-first order; the others are an NP-complete name
  variant (4) and two pairs with C (programming language) absent from the source. The two source files share 985
  pairs, and 979 of the 1,001 DGCPL MOOC positives (97.8%) are also University Course positives (401 of 406 MOOC
  concepts shared): the two benchmarks are largely one label set with two resource collections.

## Release 1.7.2 (18 December 2026)

- E1 restricted to the positives of the DGCPL release's source file (`scripts/v57/e1_train0_subset.py`,
  `results/v57/e1_train0_subset.json`; Supplementary Table S13b). 824 of the 915 E1 positive pairs lie in
  LectureBank 2.0 `split/train_edges_positive_0.txt` read correctly. Keeping those positives and all negatives, with
  the existing scores (no refit): language model minus DGCPL 0.104 [0.040, 0.178] on exactly-one-unseen and
  0.209 [0.077, 0.363] on both-unseen rows, as on all E1 positives.

