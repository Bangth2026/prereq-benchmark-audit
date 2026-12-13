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

## Round 3 (12 Dec 2026, evening): robustness of the zero-shot reference on CPU

The Colab GPU and TPU quotas were exhausted, so the planned robustness run (`notebooks/v48_llm_full.py`) was replaced by a CPU run with llama-cpp-python 0.3.38 and Q4_K_M GGUF weights (`scripts/v48/llm_cpu/`). Pair sample: `results/v48/llm_cpu/pair_sets.csv` (1,885 unique pairs). Variants: Qwen2.5-7B-Instruct with prompts p1 and p2 (all pairs), OLMo-2-1124-7B-Instruct with the registered prompt (all pairs), Qwen with the registered prompt with and without the chat template (first 300 pairs; quantisation and template checks). Paraphrased concept names were not run.

Results (Table 10 of the manuscript; `results/v48/table10.md`, `llm_cpu_eval.json`, `llm_cpu_vs_dgcpl.json`):
- Both-unseen AUC, UC / LB shifted / MOOC / LB corrected: p1 0.837 / 0.540 / 0.845 / 0.827; p2 0.888 / 0.475 / 0.871 / 0.769; OLMo-2 0.727 / 0.546 / 0.753 / 0.779.
- L1 difference to BERT-directional: p1 -0.015 [-0.110, 0.082]; p2 -0.010 [-0.076, 0.068]; OLMo-2 -0.080 [-0.159, 0.013]. No variant changes the registered L1 outcome.
- Minus DGCPL on corrected-label both-unseen pairs (n = 373): p1 +0.156 [0.027, 0.304]; p2 +0.098 [-0.036, 0.251]; OLMo-2 +0.108 [-0.038, 0.277].
- Q4_K_M vs registered NF4 (281 pairs): Spearman 0.95, same side of 0.5 for 96%. Without chat template: Spearman 0.91.
Consequence for the text: the LectureBank collapse and recovery hold across prompts and models; the 0.91-0.92 level and the size of the lead over DGCPL are specific to the registered Qwen prompt, and the manuscript now says so.

## Round 4 (13 Dec 2026): order-structure leakage and protocol table (Section 5.9)

- AL-CPL (4 domains) and Course CS/MATH (RefD) added. In AL-CPL every positive has its reverse labelled negative and 62-79% of positives are implied by transitivity.
- Semantics-free order-structure scorer (four indicators from training labels, LR C = 0.5; `pairaudit.order_structure_scores`): AUC 0.956-0.975 under random ordered-pair folds, 0.790-0.905 with pair and reverse in one fold, 0.488-0.498 under concept-group folds (`results/v48/v49_order_struct.json`, `v49_course_sets.json`).
- Course CS: directional MiniLM drops 0.206 (0.871 -> 0.665 [0.589, 0.762]) from pair split to concept-group folds; Course MATH 0.020.
- Table 12: split protocols of ten CPL studies (2019-2026), as stated in each paper; none withholds test concepts within a domain; Layoun et al. (2024) remove transitive leakage only.
- Scripts: `scripts/v49/`. Data are read from local clones (env EXT_DATA) and not redistributed.
