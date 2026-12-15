# Values for the [[...]] slots of Manuscript_v49 (computed by v49_qwen_q4_eval.py)

## Supplementary Table S10 (formerly Table 10), row 'Qwen2.5-7B, registered prompt, Q4_K_M'

- UC 2: 0.909
- UC 1*: 0.937
- LB 2: 0.530
- LB 1*: 0.434
- MOOC 2: 0.922
- MOOC 1*: 0.908
- LB corrected 2: 0.839
- LB corrected, matched 2: 0.803
- L1 difference [95% CI]: +0.032 [-0.039, +0.113]
- Spearman vs registered: 0.96

## Text

- Section 5.7 and 6.3: OLMo-2 below Qwen registered prompt at Q4_K_M on the clean benchmarks: 0.17-0.23
  (for reference, below the NF4 registered scores: 0.16-0.23)
- Section 5.7: Spearman of the Q4_K_M run with the registered NF4 scores, all pairs that have one: 0.96
- Section 5.8: registered prompt, Q4_K_M, matched both-unseen (n = 375): 0.803; corrected both-unseen (n = 373): 0.839
- Section 5.8: minus DGCPL on the 373 corrected both-unseen pairs: +0.168 [+0.037, +0.320]
