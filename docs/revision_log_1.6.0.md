# Release 1.6.0, 17 December 2026

- GKROM on all five registered concept folds (preregistered analyses G1 and G2, osf.io/zrhn6; main-text Section 5.5, Table 2; Supplementary Table S9).
  - Folds 2 and 3: Kaggle T4 GPUs, 15-16 December 2026, 500 epochs each (Kaggle sessions 383538624, 383538834). Test predictions written by `train_v50.py` from the best-validation checkpoint: `results/v55/gkrom/pred_fold2.csv`, `pred_fold3.csv`.
  - Fold 4: epochs 0-96 on Colab T4 (16 Dec), 97-263 on Kaggle T4 (session 383590445), 264-312 on Colab T4 (17 Dec); stopped after epoch 312 when the free GPU allowance ran out, with validation AUC still rising (0.9227 at epoch 263, 0.9270 at 312). Best-validation checkpoint (epoch 312) scored on the test file on 17 Dec 2026, 11:36 ICT: `pred_fold4.csv`, `progress_fold4.jsonl`, `log_fold4.txt`, `results_fold4.jsonl` (test AUC 0.845). Training state for resuming: branch `gkrom-fold4-state`.
  - Evaluation (`scripts/v50/gkrom/gkrom_eval_v50.py`, folds 0-1 from `results/v47/`): `results/v55/gkrom/gkrom_eval.json`, `gkrom_eval_rows.csv`.
    - Both-unseen (1,719 rows): GKROM 0.769 [0.703, 0.827]; drop from the reported 0.9417: 0.172 [0.115, 0.239]; GKROM minus MiniLM-directional: -0.081 [-0.133, -0.032]. G1 holds; G2 fails (GKROM lower).
    - Without fold 4 (1,345 rows; `results/v54/gkrom/interim_folds0-3/`, computed on 17 Dec, 09:00, while fold 4 was training): -0.076 [-0.138, -0.017]; same outcomes. Folds 0-1 reproduce release 1.2.0 (`results/v47/gkrom_eval.json`) exactly.
- `train_v50.py`: random-number states restored as CPU tensors (commit 023ae66) and only for the GPUs present (commit d81e097). Both errors stopped a resume before any training step.
- `docs/hashes.txt` regenerated.
