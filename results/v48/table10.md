| Scorer | UC 2 | UC 1* | LB 2 | LB 1* | MOOC 2 | MOOC 1* | LB corr. 2 | LB corr. matched 2 | L1-like diff. vs MiniLM [95% CI] | Spearman vs registered |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B, registered prompt, NF4 (registered) | 0.911 | 0.939 | 0.553 | 0.421 | 0.915 | 0.916 | 0.881 | - | +0.038 [-0.047, +0.129] | 1.00 |
| Qwen2.5-7B, prompt p1, Q4_K_M | 0.837 | 0.889 | 0.540 | 0.462 | 0.845 | 0.864 | 0.827 | 0.841 | -0.015 [-0.110, +0.082] | 0.72 |
| Qwen2.5-7B, prompt p2, Q4_K_M | 0.888 | 0.929 | 0.475 | 0.456 | 0.871 | 0.878 | 0.769 | 0.761 | -0.010 [-0.076, +0.068] | 0.75 |
| OLMo-2-7B, registered prompt, Q4_K_M | 0.727 | 0.745 | 0.546 | 0.405 | 0.753 | 0.683 | 0.779 | 0.682 | -0.080 [-0.159, +0.013] | 0.64 |
out_qwen_p0.jsonl n 300 matched 281 spearman 0.954 same side of 0.5 0.957 mean abs diff 0.044
out_qwen_p0_raw.jsonl n 300 matched 281 spearman 0.905 same side of 0.5 0.904 mean abs diff 0.098
