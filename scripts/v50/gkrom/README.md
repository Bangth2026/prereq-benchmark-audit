# GKROM on MOOC concept folds (G1, G2)

- `train_v45.py`: released GKROM train.py (github.com/wisejw/GKROM) with the v45 changes used for folds 0-1: `--split_dir/--tag/--out_dir`, test scoring of the best-validation checkpoint after training, and the fix `['auc']` -> `['AUC']`.
- `train_v50.py`: the same file plus a per-epoch state file and a wall-time stop, so that a run can continue across 12-hour GPU sessions. Model, data, hyperparameters and checkpoint selection are unchanged.
- `gkrom_eval_v50.py`: G1/G2 evaluation, identical computation to `scripts/v47/v47_gkrom_eval.py` with configurable paths; on folds 0-1 it reproduces `results/v47/gkrom_eval.json`.
- `kaggle_cell.py`, `HASHES.json`: the notebook cell for folds 2-4 and the SHA-256 of every file it uses.
- Folds: `data/gkrom-cpl-cd-folds/k0..k4` (seed 100 concept groups of the DGCPL MOOC concepts; seed 101 for the remaining GKROM concepts). Copy them to `v45_folds/` inside a GKROM checkout.
