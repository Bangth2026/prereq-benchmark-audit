# Release 1.4.0, 15 December 2026 (manuscript revision of 15 December; the file was named v50_revision_log.md in release 1.4.0)

- Evaluation scripts read the language-model score files by name (`LLM_FILES`), not by `out_*.jsonl`; a score that appears twice with different values stops the run. Scores of superseded llama.cpp builds moved to `results/v48/llm_cpu/superseded_builds/`.
- DGCPL CPU run folder is `results/v48/dgcpl_cpu_lbfix/` by default (`DGCPL_LBFIX_DIR` overrides); the former `runs_cpu/` path no longer exists.
- `v49_q4_vs_dgcpl.py`: Windows relative paths replaced by repository paths.
- Added v49 scripts and results (Tables S10-S13, C sensitivity) and the DGCPL CPU runs on the matched folds.
- Reproduced Tables 8, S10-S13 and the C-sensitivity values from a clean extraction; all agree with the shipped JSON files.
- Added the GKROM code used for the registered concept-fold analysis (`scripts/v50/gkrom/`: patched `train_v45.py`, resumable `train_v50.py`, `gkrom_eval_v50.py`, Kaggle cell) and the five GKROM concept folds (`data/gkrom-cpl-cd-folds/`). Folds 0-1 match the test rows of `results/v47/gkrom_pred_fold*.csv` line by line. Folds 2-4 are pending.
- `docs/hashes.txt` regenerated for this release.
