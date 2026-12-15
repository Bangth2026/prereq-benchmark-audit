# Release 1.5.2, 15 December 2026

- ConLearn under concept-group five-fold evaluation (exploratory; Supplementary Table S17; main-text Section 5.9). `scripts/v53/v53_conlearn_folds.py` repeats mode M3 of the ConLearn audit over five concept groups (seed 100), three training seeds per fold, and scores the BERT-dir and label-count baselines on the same rows; test-row predictions in `results/v53/conlearn_folds/` (30 files, `runs.jsonl`). `scripts/v53/v53_conlearn_folds_eval.py` averages probabilities over seeds, averages fold AUCs, and computes two-way concept-bootstrap intervals with concept weights shared across folds (`results/v53/conlearn_folds_eval.json`). Run on CPU on 15 December 2026, 14:24-14:37 ICT.
  - ConLearn minus BERT-dir, all test rows: DSA -0.052 [-0.080, -0.026]; ML -0.010 [-0.040, 0.019].
  - Both-unseen rows: DSA -0.053 [-0.138, 0.039]; ML 0.119 [0.066, 0.177] (higher in all five folds).
  - The single concept split of release 1.5.1 (mode M3, ConLearn below BERT-dir on both datasets) is therefore not representative of ML; the manuscript reports the five-fold result.
- `docs/hashes.txt` regenerated.
