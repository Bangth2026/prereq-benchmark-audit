# CPL-CD: concept-disjoint splits for concept prerequisite benchmarks

Concept-group five-fold splits of the University Course, LectureBank and MOOC pair files released with DGCPL
(github.com/wisejw/DGCPL). Concepts are assigned to five groups (numpy default_rng(100) permutation modulo 5).
In fold k, every pair that contains a group-k concept is a test pair; all other pairs are training or validation pairs.

- `test.csv` has a `setting` column: `one_unseen` (exactly one concept withheld) or `both_unseen`.
- No test pair has its reverse in training or validation, and no withheld concept occurs in training or validation
  (checked in `fold_stats.csv`).
- Exact duplicate rows in the source files are removed.
- Known issue, kept for reproducibility: an index error in our split script also dropped 22-40 training pairs per fold
  (never test pairs). The files are exactly those used for the reported results.

Evaluation: pool the test predictions of the five folds, report AUC separately for `one_unseen` and `both_unseen`,
with 95% intervals from a two-way concept bootstrap (2,000 replicates), and report the label-count and
directional name-embedding baselines on the same folds (`leaderboard.csv`).
