# Release 1.6.1, 17 December 2026

Two exploratory recomputations from outputs already in the repository; no model was trained or rerun.

- GKROM, training length (main-text Section 5.5 and limitation 1; Supplementary Table S9 note). `scripts/v56/gkrom_epoch_sensitivity.py` reads `results/v55/gkrom/gkrom_eval_rows.csv` and applies the two-way concept bootstrap of `scripts/v50/gkrom/gkrom_eval_v50.py` (2,000 resamples, seed 0) to subsets of folds. It reproduces the registered five-fold values exactly.
  - Folds 2-3, the only folds trained for all 500 epochs (675 both-unseen rows): GKROM 0.798 [0.693, 0.877]; drop from the reported 0.9417: 0.143 [0.065, 0.249]; GKROM minus MiniLM-directional: -0.038 [-0.109, 0.034]. G1 holds; the G2 interval includes zero.
  - Per fold, GKROM minus MiniLM on both-unseen rows: -0.105, -0.148, -0.062, -0.009, -0.065 (folds 0-4).
  - Output: `results/v56/gkrom/gkrom_epoch_sensitivity.json`.
- ConLearn F1 at threshold 0.5 (Supplementary Section S13). `scripts/v56/conlearn_threshold.py` reads `results/v53/conlearn_folds/`. On ML, ConLearn scores 16.6% of test rows at or above 0.5 against a positive share of 33.3% (recall 0.244, median score of positives 0.317), which explains the low F1 of mode M3 at an AUC of 0.76; on DSA: 45.4%, 0.687, 0.589. Output: `results/v56/conlearn_threshold.json`.
- `notebooks/v51_conlearn_grid.ipynb`: note that the launcher is stored without outputs and where its outputs are.
- README, CITATION.cff and .zenodo.json at version 1.6.1; `docs/hashes.txt` regenerated.
- Release 1.6.0 (commit 4176b98) was not archived on Zenodo separately; its content is part of this release.
