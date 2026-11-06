# LIBERO failure detection: likelihood vs denoising acceleration

Mode: `consistency`, 25 actions executed per chunk. Policy `lerobot/smolvla_libero`, suite `libero_10`, every executed chunk scored online. Likelihood: real dims, t_min = 0.02, K = 8 Heun steps, 1 probe. Baseline: velocity change across the 10 sampler steps that produced the executed chunk.

**Episodes:** 2 (1 success, 1 failure, success rate 50.0%). Balance gate (≥ 20% each class): FAIL — see balanced subset.

| task | success |
|---|---|
| 0 | 1/2 |

## AUROC (failure = positive), 95% bootstrap CI, stratified by task

W = 8 chunks (shortest successful episode). Primary row in bold.

| pooling | likelihood (−logp) | accel (mean) | accel (max) | old plan −logp | consistency drop | Δ consistency drop − accel mean [CI] |
|---|---|---|---|---|---|---|
| **window_mean** | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.000 [-0.000, -0.000] |
| window_worst | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.000 [-0.000, -0.000] |
| window_mean_ztask | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.000 [-0.000, -0.000] |
| window_worst_ztask | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.000 [-0.000, -0.000] |
| all_mean | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.000 [-0.000, -0.000] |
| all_worst | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.000 [-0.000, -0.000] |
| all_mean_ztask | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.000 [-0.000, -0.000] |
| all_worst_ztask | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.000 [-0.000, -0.000] |

`all_*` pooling uses every chunk; failed episodes have more chunks, so it is length-confounded.

**Balanced subset** (2 episodes), window_mean AUROC: likelihood (−logp) 1.000 [1.000, 1.000], accel (mean) 0.000 [0.000, 0.000], accel (max) 0.000 [0.000, 0.000], old plan −logp 0.000 [0.000, 0.000], consistency drop 0.000 [0.000, 0.000].

## Per-chunk AUROC (chunk index k, episodes still running)

| k | n (fail) | likelihood (−logp) | accel (mean) | accel (max) | old plan −logp | consistency drop |
|---|---|---|---|---|---|---|

## Online alarm at 10% FPR on successful episodes

| signal | window: failures flagged | window: median alarm step | all chunks: flagged | all: median alarm step |
|---|---|---|---|---|
| likelihood (−logp) | 0% | None | 0% | None |
| accel (mean) | 0% | None | 0% | None |
| accel (max) | 0% | None | 0% | None |
| old plan −logp | 0% | None | 0% | None |
| consistency drop | 0% | None | 0% | None |

Spearman(−logp, accel mean) over all chunks: 0.36. Median time per chunk batch: sampler+baseline 0.40 s, likelihood 1.05 s.

Plots: `roc.png`, `traces.png`. Raw numbers: `analysis.json`.
