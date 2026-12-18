# prereq-benchmark-audit

Code, data splits, predictions and analysis logs for

> Truong, H.B. *Lost lineage, inflated scores: Leakage and label provenance in a derived release of concept prerequisite benchmarks.* Manuscript submitted to the Journal of the Association for Information Science and Technology (2026).

The audit covers the University Course, LectureBank and MOOC benchmarks as released with DGCPL
(github.com/wisejw/DGCPL, commit 8bfa55ac), DGCPL itself, GKROM (github.com/wisejw/GKROM, MOOC only),
five simple inductive baselines and a zero-shot language-model reference. The last analysis stage was
preregistered on OSF: osf.io/zrhn6 (embargoed until publication).

Archived on Zenodo: release 1.0.0, https://doi.org/10.5281/zenodo.25113923 (all versions: https://doi.org/10.5281/zenodo.25113922); release 1.1.0: https://doi.org/10.5281/zenodo.25115108; release 1.2.0: https://doi.org/10.5281/zenodo.25123978; release 1.3.0 (https://doi.org/10.5281/zenodo.25143197) adds `pairaudit.order_structure_scores` and Section 5.9; release 1.4.0 adds the v49 revision analyses (Tables S10-S13); release 1.5.0 adds the corpus checks for the OLMo-2 reference (Tables S14-S15); release 1.5.1 adds the ConLearn audit (Table S16); release 1.5.2 adds its concept-group five-fold evaluation (Table S17); release 1.6.0 completes the registered GKROM analysis on all five concept folds (Section 5.5, Table S9); release 1.6.1 adds two exploratory recomputations from existing outputs: G1/G2 on the two GKROM folds trained for all 500 epochs and ConLearn's scores at threshold 0.5 (Table S9 note, Section S13). Release 1.6.0 was not archived separately; its content is in 1.6.1. Release 1.7.0 adds the analyses of the JASIST revision: repeated rows in the DGCPL files, a provenance field for every pair of the corrected LectureBank labels, a coverage simulation of the two-way bootstrap with fold-level t intervals, and a small DGCPL hyperparameter check (`scripts/v57/`, `results/v57/`; see `docs/revision_log_1.7.0.md`; Zenodo: https://doi.org/10.5281/zenodo.25367095; release 1.7.1 adds the University Course and MOOC lineage check, https://doi.org/10.5281/zenodo.25367294; release 1.7.2 adds Table S13b, https://doi.org/10.5281/zenodo.25367475). Release 1.8.0 adds a coverage simulation with partly shared concept effects (Table S18b) and a DGCPL hyperparameter grid on the corrected LectureBank labels with three seeds (Table S20b); see `docs/revision_log_1.8.0.md`; Zenodo: https://doi.org/10.5281/zenodo.25372699. Release 1.9.0 adds the lineage record of the GKROM data (Table S21) and `docs/file_index.csv`; see `docs/revision_log_1.9.0.md`; Zenodo: https://doi.org/10.5281/zenodo.25375937.

## Contents

| Path | What it is |
|---|---|
| `data/cpl-cd-splits/` | CPL-CD: concept-group five-fold splits (seed 100) as used for the main results; `test.csv` has a `setting` column (`one_unseen` = exactly one withheld concept, `both_unseen`). `fold_stats.csv` confirms zero reverse pairs and zero withheld concepts in training. |
| `data/cpl-cd-splits-corrected/` | The same folds with the 13-51 training/validation pairs per fold that an index error dropped restored (`dropped_pairs.csv`); identical test files. **Use these for new work.** |
| `data/sensitivity/concept-disjoint-validation/` | Corrected folds whose validation set is all training pairs touching one eighth of the training concepts (seed 200 + fold). |
| `data/LectureBank_corrected_pairs.csv` | LectureBank labels for the 246 DGCPL concepts rebuilt from the LectureBank 2.0 split files read with 0-based ids (915 + 915 pairs; SHA-256 0f0488ca...78858). |
| `data/LectureBank_corrected_pairs_provenance.csv` | The same 1,830 rows with a `provenance` field (`lb2_annotation`, `lb1_annotation`, `split_only`, `split_negative`), a `traced` flag and the LectureBank 2.0 topic ids of both concepts. **Default for new work: rows with `traced == 1`** (578 positives, 915 negatives). The original file is unchanged so that its registered SHA-256 still holds. |
| `data/LectureBank_corrected_matched_pairs.csv` | The same positives with half the negatives replaced by reversed positives (DGCPL negative mix). |
| `data/lecturebank-corrected-folds/`, `data/lecturebank-corrected-matched-folds/` | Concept-group folds on the corrected labels. |
| `results/v46/` | DGCPL predictions (five-seed probability average) on authors' splits and CPL-CD; per-seed AUCs; evaluation. |
| `results/v47/` | Registered language-model scores and evaluation, LectureBank label-provenance check, E1 results, GKROM folds 0-1 (best-validation checkpoints, predictions, evaluation). |
| `results/v48/` | Revision analyses: baselines recomputed on released / corrected / corrected-label folds, sensitivity evaluation, DGCPL sensitivity runs (`dgcpl_v48_run_log.txt`), extended label sets, provenance of the rebuilt LectureBank positives. |
| `scripts/` | Scripts by stage (v46-v49). Scripts in v46-v47 keep the absolute paths of the original run and are archived as run; v48-v49 scripts run from the repository root with `AUDIT_WORK` set. `scripts/v48/dgcpl_run.py` runs the released DGCPL model on any fold directory, CPU or GPU. `scripts/v48/llm_cpu/` scores pairs with a GGUF model through llama.cpp on CPU (robustness run of the zero-shot reference, Table 10); `v48_llm_cpu_eval.py`, `v48_llm_cpu_vs_dgcpl.py` and `v48_llm_table10.py` evaluate it. |
| `scripts/v49/` | Order-structure leakage on AL-CPL and the Course label sets (Section 5.9, Table 11). Needs local clones of `harrylclc/AL-CPL-dataset` and `harrylclc/RefD-dataset`; set `EXT_DATA` to their parent folder. |
| `scripts/v49/`, `results/v49/` (release 1.4.0) | Revision analyses for the matched-negative and traced-positive checks: `v49_matched_dgcpl_eval.py` (Tables S11-S12; DGCPL CPU runs in `results/v49/dgcpl_cpu_lbfix_matched/`), `v49_e1_traced.py` (Table S13), `v49_labelcount_C.py` (regularisation sensitivity of the label-count model, Section 4.2), `v49_qwen_q4_eval.py` and `v49_q4_vs_dgcpl.py` (registered prompt at Q4_K_M, Tables S5, S10, S11). |
| `scripts/v51/`, `results/v51/`, `scripts/v52/`, `results/v52/` (release 1.5.0) | Corpus checks for the OLMo-2 reference through the infini-gram API (Section 5.7, Supplementary S12): `v51_corpus_counts.py` (name and co-occurrence counts), `v51_corpus_check.py` (Table S14), `v52_verbatim_check.py` (verbatim file excerpts and prerequisite sentences, Table S15). Raw API responses are cached next to the outputs, so the tables rebuild without network access. `scripts/v51/conlearn/` holds the ConLearn audit harness; its results are in `results/v53/` and are summarised by `scripts/v53/v53_conlearn_eval.py` (Supplementary S13, Table S16; release 1.5.1); `scripts/v53/v53_conlearn_folds.py` and `v53_conlearn_folds_eval.py` give the concept-group five-fold evaluation (Table S17; release 1.5.2). |
| `scripts/v56/`, `results/v56/` (release 1.6.1) | Exploratory recomputations from existing outputs, no model run: `gkrom_epoch_sensitivity.py` (G1/G2 on folds 2-3, the GKROM folds trained for all 500 epochs, with the bootstrap of `gkrom_eval_v50.py`; it also reproduces the five-fold values) and `conlearn_threshold.py` (share of rows ConLearn scores at or above 0.5, recall and F1, Section S13). |
| `scripts/v57/`, `results/v57/` (release 1.7.0) | JASIST revision: `duplicate_rows.py` (repeated rows in the DGCPL files; test rows that repeat a training row), `mean_of_folds.py` (mean-of-fold columns of Tables 4-5), `bootstrap_coverage.py` (coverage simulation of the two-way concept bootstrap, Table S18), `fold_t_check.py` (both-unseen contrasts with fold-level t intervals, Table S19), `provenance_column.py` (per-pair provenance of the corrected labels), `dgcpl_source_file_check.py` (which LectureBank 2.0 split file the DGCPL positives come from, Table S6b), `ucd_mooc_lineage.py` (University Course and MOOC labels against their PREREQ/CPR-Recover sources and their overlap, Table S6c; release 1.7.1), `e1_train0_subset.py` (E1 on the positives of the DGCPL source file, Table S13b; release 1.7.2), `dgcpl_run_hp.py` and `dgcpl_grid.sh` (DGCPL learning-rate and dropout check on concept-disjoint validation, Table S20). |
| `scripts/v58/`, `results/v58/` (release 1.8.0) | Second JASIST revision: `bootstrap_coverage_corr.py` (coverage when the two scorers' concept effects are correlated at kappa = 1, 0.5, 0; Table S18b), `build_lbfix_cval.py` (concept-disjoint validation for the corrected LectureBank folds, `data/sensitivity/concept-disjoint-validation-lbfix/`), `dgcpl_grid_lbfix.sh` and `dgcpl_grid_lbfix_eval.py` (DGCPL learning-rate and dropout grid, three seeds, on the corrected labels; Table S20b). |
| `scripts/lineage/`, `results/lineage/` (release 1.9.0) | Third JASIST revision: `gkrom_lineage.py` fills in the lineage record of the paper (Section 5.2) for the data the GKROM repository redistributes: shipped sources, where each positive comes from (source pair, implied by a path of source pairs, LectureBank 2.0 annotation), and the share of test positives implied by training paths (Supplementary S17, Table S21). |
| `docs/file_index.csv` | Identifiers F01-F89 used by the Supplementary Material, with path and SHA-256 of each file. |
| `results/v48/llm_cpu/superseded_builds/` | Scores from earlier llama.cpp builds on 300-pair subsets, kept for the build-agreement check of Supplementary S5 only. The evaluation scripts read score files by name and never read this folder. |
| `figures/` | Figures 1-2 and the graphical abstract (PNG and PDF). |
| `notebooks/` | Self-contained Colab cells for the v48 GPU runs (they rebuild folds and labels and check their SHA-256 before running). `v51_conlearn_grid.ipynb` is the Kaggle launcher of the ConLearn grid, stored without cell outputs; its outputs are `results/v53/conlearn_results.jsonl` and `conlearn_baselines.jsonl`. |
| `pairaudit/`, `tests/` | The audit package (Algorithm 1 of the paper) and its tests. |
| `docs/` | Analysis history, revision log, OSF registration text, file hashes. |

## pairaudit: audit any pair-input benchmark

```
pip install .            # from this repository
python -c "
import pandas as pd
from pairaudit import audit_split, member_folds, two_way_bootstrap
tr = pd.read_csv('train.csv'); te = pd.read_csv('test.csv')   # columns a, b, y
print(audit_split(tr, te))   # members seen, repeated rows, reverse leakage, reverse-rule AUC and its bound, label-count AUC
"
```

`member_folds(pairs, k, seed)` yields member-disjoint folds tagged one_unseen / both_unseen; `two_way_bootstrap(df, cols)`
returns replicate AUCs for intervals and paired differences. `pytest tests` checks Proposition 1 and the repeated-row count and reproduces Table 3 of the paper.

## Reproducing

```
pip install numpy pandas scikit-learn scipy torch sentence-transformers
git clone https://github.com/wisejw/DGCPL && git -C DGCPL checkout 8bfa55ac97b64f29017acf604bc18bb15d0abb68
git clone https://github.com/Yale-LILY/LectureBank
export AUDIT_WORK=$PWD           # scripts read DGCPL/, LectureBank/, results/ and release/ under this folder
python scripts/v48/v48_build_folds.py
python scripts/v48/v48_baselines.py data/cpl-cd-splits results/v48/baselines_released.csv
python scripts/v48/v48_eval.py
```

Intervals throughout are two-way concept bootstraps (each concept gets a multinomial weight w; a pair (a, b) enters a replicate w(a)·w(b) times).

## Recommended protocol for these benchmarks

Concept-group folds with exactly-one-unseen and both-unseen test sets; no pair and its reverse on different sides of a split; label-count and directional name-embedding baselines on the same folds; concept-level intervals; the corrected LectureBank labels; a label-free reference score.

## Licence

Code and derived files: MIT. The benchmark data belong to their original authors (DGCPL, LectureBank, AL-CPL, PREREQ releases); the files here contain only concept ids, labels and derived splits.

## Reproducing the revision tables (releases 1.4.0-1.6.1)

```
export AUDIT_WORK=$PWD PAIRAUDIT=$PWD     # with DGCPL/ (commit 8bfa55ac) and LectureBank/ cloned here
python scripts/v48/v48_llm_cpu_eval.py      # Table S10
python scripts/v48/v48_lbfix_dgcpl_eval.py  # Table 8
python scripts/v49/v49_matched_dgcpl_eval.py   # Tables S11-S12
python scripts/v49/v49_e1_traced.py         # Table S13
python scripts/v49/v49_labelcount_C.py      # Section 4.2, C sensitivity
python scripts/v49/v49_q4_vs_dgcpl.py       # Q4_K_M minus DGCPL, Section 5.8
pytest tests
python scripts/v51/v51_corpus_check.py     # Table S14 (release 1.5.0)
python scripts/v52/v52_verbatim_check.py   # Table S15 (reads the cached API responses)
python scripts/v53/v53_conlearn_eval.py    # Table S16 (release 1.5.1)
python scripts/v53/v53_conlearn_folds_eval.py   # Table S17 (release 1.5.2; reads results/v53/conlearn_folds/)
# Table S9, G1/G2 on five folds (release 1.6.0); needs a GKROM clone (commit 1880f59) and sentence-transformers
mkdir -p gk_preds && for k in 0 1; do cp results/v47/gkrom_pred_fold$k.csv gk_preds/pred_fold$k.csv; done
GKROM_DIR=GKROM PRED_DIRS=gk_preds:results/v55/gkrom OUT_DIR=gk_out DGCPL_MOOC=DGCPL/data/MOOC python scripts/v50/gkrom/gkrom_eval_v50.py
python scripts/v56/gkrom_epoch_sensitivity.py   # Table S9 note: folds 2-3 only (release 1.6.1; reads results/v55/gkrom/gkrom_eval_rows.csv)
python scripts/v56/conlearn_threshold.py        # Section S13: ConLearn F1 at threshold 0.5 (release 1.6.1)
```
These commands were run from a clean extraction of this release on 15 December 2026; every output matched the JSON files shipped in `results/` to the third decimal.
