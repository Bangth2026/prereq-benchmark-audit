# Release 1.8.0 (18 December 2026)

Analyses added for the second JASIST revision round. All exploratory; no earlier file changed.

1. `scripts/v58/bootstrap_coverage_corr.py` -> `results/v58/bootstrap_coverage_corr*.csv/json` (Supplementary Section S15, Table S18b).
   Coverage of the two-way concept bootstrap, a bootstrap over pairs and the fold-level t interval when the two scorers'
   concept effects are correlated at kappa in {1, 0.5, 0} (kappa = 1 is the v57 design); 3 settings of (tau2, rho2),
   1,000 simulated data sets x 1,000 bootstrap replicates each, real both-unseen pair structures of the three benchmarks.
   Run per benchmark: `NSIM=1000 python3 scripts/v58/bootstrap_coverage_corr.py <benchmark>`; the combined table is
   `bootstrap_coverage_corr.csv`.
2. `scripts/v58/build_lbfix_cval.py` -> `data/sensitivity/concept-disjoint-validation-lbfix/LectureBank/`:
   corrected LectureBank folds (E1) with a concept-disjoint validation set built as variant C of `v48_build_folds.py`
   (1/8 of the non-withheld concepts, seed 200 + fold); test files unchanged.
3. `scripts/v58/dgcpl_grid_lbfix.sh` (DGCPL, released code, CPU; (lr, dropout) in {(1e-4, 0.5), (3e-4, 0.5),
   (1e-4, 0.2)} x seeds {42, 1, 2} x 5 folds = 45 runs; predictions in `results/v58/dgcpl_grid_lbfix/`) and
   `scripts/v58/dgcpl_grid_lbfix_eval.py` -> `results/v58/dgcpl_grid_lbfix.json`, `dgcpl_grid_lbfix_runs.jsonl`
   (Supplementary Section S16, Table S20b). Selection per fold by validation AUC averaged over seeds; BERT-directional
   regression with C in {0.1, 0.5, 2} selected on the same validation pairs; registered zero-shot scores for comparison.
