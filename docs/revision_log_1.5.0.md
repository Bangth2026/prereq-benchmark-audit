# Release 1.5.0, 15 December 2026

Corpus checks for the OLMo-2 reference (Supplementary Section S12, Tables S14-S15; main-text Section 5.7). Both are exploratory and were added after all registered results were known.

- `scripts/v51/v51_corpus_counts.py`: name and co-occurrence counts for the 1,885-pair language-model sample in OLMo-mix-1124 through the infini-gram API (index `v4_olmo-mix-1124_llama`); raw responses in `results/v51/infinigram_cache.json`, per-pair counts in `results/v51/cooc_counts.csv`.
- `scripts/v51/v51_corpus_check.py`: co-occurrence count and cross-validated corpus model as scores, compared with OLMo-2 and Qwen (Table S14, `results/v51/contamination_eval.json`). Rerun from `cooc_counts.csv` on 15 December 2026: output identical to the shipped file.
- `scripts/v52/v52_verbatim_check.py`: exact-string search for (A) twelve concept-list excerpts and a positive control, (B) fifteen labelled-pair-file excerpts from five files and thirty named positive pairs, (C) the sentences "a is a prerequisite for/of b" for the 1,342 both-unseen pairs in both directions. Outputs `results/v52/verbatim_check.json`, `prereq_sentences.csv` and the raw cache `verbatim_cache.json`. Results: 0 of 57 excerpts found (12 concept-list, 15 pair-file and 30 named-pair queries; control found, count 124). (An earlier version of this note said 60; the JSON always held 57.) Sentences found for 4 of 704 positive pairs (labelled direction) and 1 of 638 negatives.
- `scripts/v51/conlearn/`: harness for an exploratory audit of the released ConLearn code (`notebooks/v51_conlearn_grid.ipynb`). Not used in the manuscript; results will be added in a later release.
- Revision logs are named by release (`revision_log_1.4.0.md`, `revision_log_1.5.0.md`).
- `docs/hashes.txt` regenerated.

GKROM concept folds 2-4 (`notebooks/v50_gkrom_fold{2,3,4}.ipynb`) are running; not yet in the results.
