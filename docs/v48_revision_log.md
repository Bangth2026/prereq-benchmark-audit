# v48 revision log (12 December 2026)

Analyses added after an internal pre-submission review. All are exploratory; none changes a registered rule.

1. Recomputed the five baselines (`v48_baselines.py`): released folds reproduce the v45 values to within 0.002.
2. `v48_eval.py`: pooled AUC, mean of fold AUCs, each pair counted once, exactly-one-unseen; TOST (margin 0.03, 90% interval) for DGCPL minus BERT-directional; equal-weight averages.
3. `v48_build_folds.py`: corrected folds (dropped pairs restored) and concept-disjoint validation folds; fold-file SHA-256 1b74c3a5...1a25 checked in every remote run.
4. DGCPL sensitivity runs on Colab T4 (`notebooks/v48_dgcpl_full.py`): corrected LectureBank labels (5 folds x 5 seeds), corrected folds (15 x 3 seeds), concept-disjoint validation (15 x 3 seeds). All 115 runs finished; per-run results are in `results/v48/dgcpl_v48_run_log.txt`. The pooled prediction file could not be retrieved because the hosted session lost its connection; results are therefore reported as per-seed, per-fold AUCs.
5. Negative-matched corrected LectureBank labels (`v48_lbfix_matched.py`) with baselines.
6. Extended label sets recomputed with the CPL-CD conventions (`v48_nine_sets.py`).
7. Provenance of the rebuilt LectureBank positives (`v48_lb_provenance.py`).
8. Language-model robustness run (`notebooks/v48_llm_full.py`): prepared, not completed (session lost before it started).

## Release 1.1.0 (12 December 2026, afternoon)

9. Label-count model aligned with the version used for Table 2 and CPL-CD (five features); all v48 baselines rerun (released folds now reproduce the v45 values exactly).
10. `pairaudit` package (Algorithm 1): audit_split, member_folds, two_way_bootstrap; tests reproduce Table 2.
11. DGCPL on the corrected LectureBank labels rerun on CPU with seeds 42, 1, 2 to obtain predictions by test setting (`results/v48/dgcpl_cpu_lbfix/`, `v48_lbfix_dgcpl_eval.py`).
12. Holm-adjusted bootstrap p-values for the twelve DGCPL contrasts (`v48_holm.py`).
13. Audit of GKROM's published MOOC split with pairaudit.
14. The language-model robustness run could not be completed: the hosted GPU quota was exhausted.
