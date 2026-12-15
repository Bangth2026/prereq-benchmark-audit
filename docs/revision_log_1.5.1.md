# Release 1.5.1, 15 December 2026

- ConLearn audit (exploratory; Supplementary Section S13, Table S16; main-text Section 5.9). The grid of `scripts/v51/conlearn/` (two datasets, four modes, three seeds, two baselines) was run on Kaggle CPU with `notebooks/v51_conlearn_grid.ipynb` (released ConLearn code at commit 5574fad). The per-run lines printed by the notebook are in `results/v53/conlearn_results.jsonl` (24 runs) and `results/v53/conlearn_baselines.jsonl` (12 runs); `scripts/v53/v53_conlearn_eval.py` writes `results/v53/conlearn_eval.json`.
  - As released (M0): F1 0.772 (DSA) and 0.814 (ML) on evaluation sets that are 63% positive (all-positive F1 0.770 and 0.771); AUC 0.647 and 0.759.
  - Second concept indexed correctly (M1; train.py lines 77-78 take both indices from the first concept): AUC 0.751 and 0.840.
  - Graph from training labels only, reversed positives among negatives (M2): AUC 0.765 and 0.818; BERT-dir 0.742 and 0.796.
  - A fifth of the concepts withheld (M3): AUC 0.744 and 0.760; BERT-dir on ConLearn's own embeddings 0.810 and 0.810 (lower in every seed); label counts 0.666 and 0.528.
- Count of verbatim queries in `docs/revision_log_1.5.0.md` corrected from 60 to 57 (the JSON was always 57).
- `docs/hashes.txt` regenerated.

GKROM concept folds 2-4 are still running.
