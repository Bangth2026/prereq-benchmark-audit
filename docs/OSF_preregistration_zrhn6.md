# Preregistration (OSF zrhn6): GKROM and a zero-shot language-model scorer on CPL-CD

Registered on OSF 10 December 2026, 15:31 ICT; embargoed until publication. Update 1 filed before the E1 runs.
This file mirrors the registered text.

Already known at registration: all DGCPL and baseline results (v44-v46).

## Data and splits
CPL-CD concept-disjoint five-fold splits (University Course, LectureBank, MOOC; files and fold_stats.csv frozen,
SHA-256 in the OSF upload). GKROM: MOOC only (its released features cover MOOC only), same MOOC concept groups
(seed 100; concepts absent from the DGCPL MOOC files grouped with seed 101).

## Models
1. GKROM (Zhang et al., AAAI 2025), released code and hyperparameters (500 epochs, batch 4, lr 1e-6), one seed per
   fold, model selection on validation AUC. Code changes: metric key 'auc' -> 'AUC'; training-set evaluation skipped;
   checkpoint/resume added; test predictions written to file. The authors'-split rerun is not performed.
2. LLM zero-shot: Qwen2.5-7B-Instruct, 4-bit NF4, no fine-tuning, no training labels. Fixed prompt:
   "Concept A: {a}. Concept B: {b}. Is concept A a prerequisite for learning concept B? Answer Yes or No."
   Score = softmax over the "Yes"/"No" logits at the first answer position; both orders scored separately.

## Outcomes
Pooled test AUC over five folds, separately for one-unseen and both-unseen pairs; 95% two-way concept-bootstrap
intervals (2,000 replicates, seed 0).

## Hypotheses and decision rules
- G1: GKROM's both-unseen AUC is below its reported authors'-split AUC by at least 0.05, interval of the drop above zero.
- G2: GKROM minus MiniLM-directional LR refit on the GKROM folds on both-unseen MOOC pairs has an interval that includes zero.
- L1 (two-sided): LLM minus BERT-directional LR on both-unseen pairs, equal-weight average over the three benchmarks;
  a difference is claimed only if the interval excludes zero.
- L2: |AUC one-unseen - AUC both-unseen| < 0.05 for the LLM on each benchmark.

## Update 1 (exploratory, filed before running)
Sample-size field corrected (total test rows had been given as one-unseen counts).
E1: LLM and baselines on corrected LectureBank labels (off-by-one topic index in the DGCPL release; 589/601
positives match the shifted reading). 915 positive + 915 negative pairs, 246 concepts;
SHA-256 0f0488ca656b9c2408cdf365309284ce256e0ecf34c504c85b91ada8aff78858. Labelled exploratory.
