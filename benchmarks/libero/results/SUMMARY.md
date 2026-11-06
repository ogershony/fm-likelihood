# LIBERO failure detection: likelihood vs denoising acceleration

Policy `lerobot/smolvla_libero`, suite `libero_10`, every executed chunk scored online. Likelihood: real dims, t_min = 0.02, K = 8 Heun steps, 1 probe. Baseline: velocity change across the 10 sampler steps that produced the executed chunk.

**Episodes:** 200 (110 success, 90 failure, success rate 55.0%). Balance gate (≥ 20% each class): PASS.

| task | success |
|---|---|
| 0 | 5/20 |
| 1 | 11/20 |
| 2 | 15/20 |
| 3 | 17/20 |
| 4 | 4/20 |
| 5 | 19/20 |
| 6 | 10/20 |
| 7 | 6/20 |
| 8 | 9/20 |
| 9 | 14/20 |

## AUROC (failure = positive), 95% bootstrap CI, stratified by task

W = 4 chunks (shortest successful episode). Primary row in bold.

| pooling | likelihood (−logp) | accel mean | accel max | Δ lik − accel mean [CI] |
|---|---|---|---|---|
| **window_mean** | 0.533 [0.463, 0.605] | 0.683 [0.615, 0.752] | 0.705 [0.638, 0.769] | -0.150 [-0.200, -0.104] |
| window_worst | 0.491 [0.425, 0.564] | 0.681 [0.612, 0.749] | 0.707 [0.636, 0.777] | -0.190 [-0.251, -0.131] |
| window_mean_ztask | 0.441 [0.371, 0.515] | 0.564 [0.491, 0.633] | 0.610 [0.528, 0.683] | -0.123 [-0.211, -0.037] |
| window_worst_ztask | 0.401 [0.326, 0.478] | 0.579 [0.511, 0.651] | 0.597 [0.522, 0.666] | -0.179 [-0.271, -0.087] |
| all_mean | 0.453 [0.378, 0.532] | 0.874 [0.832, 0.916] | 0.828 [0.773, 0.882] | -0.421 [-0.487, -0.357] |
| all_worst | 0.552 [0.487, 0.624] | 0.896 [0.857, 0.935] | 0.907 [0.869, 0.942] | -0.345 [-0.417, -0.272] |
| all_mean_ztask | 0.389 [0.318, 0.465] | 0.861 [0.812, 0.909] | 0.831 [0.776, 0.882] | -0.472 [-0.543, -0.402] |
| all_worst_ztask | 0.504 [0.428, 0.577] | 0.845 [0.794, 0.894] | 0.861 [0.813, 0.907] | -0.341 [-0.425, -0.263] |

`all_*` pooling uses every chunk; failed episodes have more chunks, so it is length-confounded.

## Per-chunk AUROC (chunk index k, episodes still running)

| k | n (fail) | likelihood | accel mean | accel max |
|---|---|---|---|---|
| 0 | 200 (90) | 0.540 | 0.604 | 0.624 |
| 1 | 200 (90) | 0.523 | 0.594 | 0.617 |
| 2 | 200 (90) | 0.561 | 0.729 | 0.672 |
| 3 | 200 (90) | 0.490 | 0.576 | 0.647 |
| 4 | 182 (90) | 0.645 | 0.694 | 0.734 |
| 5 | 123 (90) | 0.716 | 0.738 | 0.746 |
| 6 | 102 (90) | 0.621 | 0.691 | 0.683 |
| 7 | 101 (90) | 0.602 | 0.761 | 0.777 |
| 8 | 93 (90) | 0.648 | 0.693 | 0.693 |
| 9 | 92 (90) | 0.617 | 0.956 | 0.950 |
| 10 | 91 (90) | 0.967 | 0.989 | 0.989 |

## Online alarm at 10% FPR on successful episodes

| signal | window: failures flagged | window: median alarm step | all chunks: flagged | all: median alarm step |
|---|---|---|---|---|
| likelihood (−logp) | 4% | 150.0 | 7% | 175.0 |
| accel (mean) | 44% | 100.0 | 71% | 200.0 |
| accel (max) | 47% | 100.0 | 71% | 150.0 |

Spearman(−logp, accel mean) over all chunks: 0.49. Median time per chunk batch: sampler+baseline 0.81 s, likelihood 1.44 s.

Plots: `roc.png`, `traces.png`. Raw numbers: `analysis.json`.
