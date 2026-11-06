# LIBERO failure detection: likelihood vs denoising acceleration

Mode: `consistency`, 25 actions executed per chunk. Policy `lerobot/smolvla_libero`, suite `libero_10`, every executed chunk scored online. Likelihood: real dims, t_min = 0.02, K = 8 Heun steps, 1 probe. Baseline: velocity change across the 10 sampler steps that produced the executed chunk.

**Episodes:** 200 (135 success, 65 failure, success rate 67.5%). Balance gate (≥ 20% each class): PASS.

| task | success |
|---|---|
| 0 | 8/20 |
| 1 | 17/20 |
| 2 | 19/20 |
| 3 | 19/20 |
| 4 | 6/20 |
| 5 | 20/20 |
| 6 | 9/20 |
| 7 | 11/20 |
| 8 | 12/20 |
| 9 | 14/20 |

## AUROC (failure = positive), 95% bootstrap CI, stratified by task

W = 7 chunks (shortest successful episode). Primary row in bold.

| pooling | likelihood (−logp) | accel (mean) | accel (max) | old plan −logp | consistency drop | Δ consistency drop − accel mean [CI] |
|---|---|---|---|---|---|---|
| **window_mean** | 0.495 [0.407, 0.578] | 0.640 [0.560, 0.723] | 0.612 [0.528, 0.696] | 0.673 [0.589, 0.752] | 0.706 [0.626, 0.779] | +0.066 [-0.007, +0.144] |
| window_worst | 0.493 [0.405, 0.578] | 0.655 [0.574, 0.729] | 0.623 [0.545, 0.702] | 0.691 [0.611, 0.765] | 0.698 [0.621, 0.771] | +0.043 [-0.030, +0.121] |
| window_mean_ztask | 0.547 [0.464, 0.629] | 0.517 [0.435, 0.588] | 0.475 [0.391, 0.550] | 0.608 [0.528, 0.681] | 0.603 [0.524, 0.676] | +0.086 [+0.019, +0.155] |
| window_worst_ztask | 0.529 [0.444, 0.601] | 0.508 [0.426, 0.590] | 0.463 [0.385, 0.542] | 0.595 [0.518, 0.671] | 0.589 [0.506, 0.667] | +0.081 [+0.013, +0.153] |
| all_mean | 0.403 [0.317, 0.491] | 0.866 [0.805, 0.918] | 0.809 [0.740, 0.872] | 0.817 [0.741, 0.882] | 0.880 [0.821, 0.931] | +0.014 [-0.046, +0.075] |
| all_worst | 0.564 [0.478, 0.643] | 0.931 [0.895, 0.960] | 0.909 [0.867, 0.948] | 0.882 [0.836, 0.927] | 0.890 [0.847, 0.933] | -0.041 [-0.080, -0.001] |
| all_mean_ztask | 0.451 [0.365, 0.529] | 0.836 [0.775, 0.889] | 0.789 [0.720, 0.847] | 0.776 [0.707, 0.838] | 0.809 [0.747, 0.863] | -0.027 [-0.080, +0.027] |
| all_worst_ztask | 0.647 [0.569, 0.717] | 0.859 [0.803, 0.906] | 0.846 [0.789, 0.898] | 0.825 [0.767, 0.884] | 0.831 [0.774, 0.888] | -0.028 [-0.078, +0.032] |

`all_*` pooling uses every chunk; failed episodes have more chunks, so it is length-confounded.

## Per-chunk AUROC (chunk index k, episodes still running)

| k | n (fail) | likelihood (−logp) | accel (mean) | accel (max) | old plan −logp | consistency drop |
|---|---|---|---|---|---|---|
| 0 | 200 (65) | 0.505 | 0.547 | 0.575 | — | — |
| 1 | 200 (65) | 0.485 | 0.530 | 0.546 | 0.541 | 0.575 |
| 2 | 200 (65) | 0.544 | 0.525 | 0.550 | 0.551 | 0.534 |
| 3 | 200 (65) | 0.615 | 0.649 | 0.624 | 0.670 | 0.694 |
| 4 | 200 (65) | 0.466 | 0.648 | 0.559 | 0.716 | 0.700 |
| 5 | 200 (65) | 0.435 | 0.645 | 0.592 | 0.661 | 0.674 |
| 6 | 200 (65) | 0.464 | 0.577 | 0.597 | 0.652 | 0.702 |
| 7 | 187 (65) | 0.520 | 0.597 | 0.622 | 0.735 | 0.774 |
| 8 | 182 (65) | 0.619 | 0.733 | 0.715 | 0.752 | 0.757 |
| 9 | 154 (65) | 0.677 | 0.767 | 0.750 | 0.765 | 0.760 |
| 10 | 113 (65) | 0.645 | 0.725 | 0.690 | 0.713 | 0.721 |
| 11 | 94 (65) | 0.602 | 0.798 | 0.768 | 0.726 | 0.747 |
| 12 | 87 (65) | 0.560 | 0.748 | 0.717 | 0.735 | 0.766 |
| 13 | 82 (65) | 0.550 | 0.766 | 0.780 | 0.557 | 0.616 |
| 14 | 79 (65) | 0.574 | 0.827 | 0.834 | 0.579 | 0.597 |
| 15 | 76 (65) | 0.708 | 0.910 | 0.919 | 0.676 | 0.673 |
| 16 | 71 (65) | 0.492 | 0.803 | 0.787 | 0.700 | 0.744 |
| 17 | 71 (65) | 0.444 | 0.826 | 0.815 | 0.656 | 0.667 |
| 18 | 71 (65) | 0.669 | 0.877 | 0.913 | 0.562 | 0.567 |
| 19 | 68 (65) | 0.836 | 0.933 | 0.974 | 0.785 | 0.795 |
| 20 | 66 (65) | 0.723 | 0.738 | 0.846 | 0.677 | 0.692 |

## Online alarm at 10% FPR on successful episodes

| signal | window: failures flagged | window: median alarm step | all chunks: flagged | all: median alarm step |
|---|---|---|---|---|
| likelihood (−logp) | 14% | 150.0 | 23% | 150.0 |
| accel (mean) | 35% | 125.0 | 85% | 200.0 |
| accel (max) | 29% | 125.0 | 82% | 200.0 |
| old plan −logp | 43% | 75.0 | 54% | 150.0 |
| consistency drop | 43% | 75.0 | 58% | 150.0 |

Spearman(−logp, accel mean) over all chunks: 0.46. Median time per chunk batch: sampler+baseline 0.56 s, likelihood 1.20 s.

Plots: `roc.png`, `traces.png`. Raw numbers: `analysis.json`.
