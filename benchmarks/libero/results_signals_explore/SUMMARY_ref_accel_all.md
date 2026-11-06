# Candidate failure-detection signals

Mode `plain`, 50 actions per chunk. Episodes 200 (110 success, 90 failure). Balance gate: PASS. W = 4 chunks. AUROC with 95% bootstrap CI (stratified by task); Δ is paired vs `sig_accel_all`.

| signal | window_mean | Δ vs ref [CI] | window_mean_ztask | window_worst | all_worst | alarm@10%FPR (window) |
|---|---|---|---|---|---|---|
| `sig_rt_euler10` | 0.793 [0.728, 0.848] | +0.110 [+0.030, +0.194] | 0.607 [0.535, 0.678] | 0.746 [0.678, 0.808] | 0.935 [0.898, 0.966] | 43% |
| `sig_rt_heun8` | 0.791 [0.727, 0.847] | +0.108 [+0.026, +0.192] | 0.610 [0.539, 0.679] | 0.749 [0.679, 0.809] | 0.938 [0.903, 0.968] | 43% |
| `sig_rt_heun32` | 0.779 [0.713, 0.836] | +0.096 [+0.016, +0.178] | 0.619 [0.546, 0.689] | 0.745 [0.675, 0.804] | 0.931 [0.891, 0.962] | 42% |
| `sig_straight` | 0.739 [0.670, 0.807] | +0.056 [+0.022, +0.091] | 0.586 [0.513, 0.656] | 0.749 [0.679, 0.810] | 0.937 [0.901, 0.969] | 54% |
| `sig_rt_heun8_tmin` | 0.722 [0.649, 0.783] | +0.039 [-0.057, +0.140] | 0.569 [0.495, 0.641] | 0.706 [0.631, 0.772] | 0.875 [0.828, 0.915] | 37% |
| `sig_accel_real_max` | 0.706 [0.638, 0.769] | +0.023 [-0.007, +0.052] | 0.605 [0.525, 0.678] | 0.708 [0.637, 0.776] | 0.901 [0.861, 0.937] | 48% |
| `sig_accel_real_late` | 0.689 [0.622, 0.755] | +0.006 [-0.012, +0.020] | 0.568 [0.494, 0.636] | 0.686 [0.610, 0.758] | 0.902 [0.860, 0.941] | 49% |
| `sig_accel_real` | 0.685 [0.617, 0.754] | +0.002 [-0.002, +0.005] | 0.561 [0.489, 0.631] | 0.681 [0.612, 0.749] | 0.895 [0.855, 0.935] | 44% |
| `sig_accel_all` | 0.683 [0.615, 0.752] | — | 0.564 [0.492, 0.634] | 0.681 [0.612, 0.749] | 0.896 [0.856, 0.934] | 44% |
| `sig_accel_real_early` | 0.642 [0.572, 0.708] | -0.041 [-0.078, -0.005] | 0.555 [0.485, 0.625] | 0.660 [0.594, 0.730] | 0.869 [0.821, 0.914] | 30% |
| `sig_spread` | 0.620 [0.551, 0.685] | -0.063 [-0.103, -0.017] | 0.519 [0.442, 0.590] | 0.631 [0.566, 0.695] | 0.836 [0.785, 0.885] | 11% |
| `sig_cycle_act` | 0.613 [0.544, 0.686] | -0.071 [-0.113, -0.026] | 0.484 [0.407, 0.559] | 0.618 [0.550, 0.690] | 0.814 [0.753, 0.868] | 31% |
| `sig_sens_t05` | 0.602 [0.525, 0.671] | -0.082 [-0.185, +0.026] | 0.542 [0.463, 0.621] | 0.672 [0.593, 0.737] | 0.809 [0.748, 0.864] | 29% |
| `sig_dist_exec` | 0.598 [0.529, 0.671] | -0.085 [-0.135, -0.035] | 0.512 [0.442, 0.585] | 0.601 [0.528, 0.670] | 0.841 [0.783, 0.887] | 14% |
| `sig_sens_t01` | 0.554 [0.478, 0.627] | -0.129 [-0.258, -0.003] | 0.551 [0.480, 0.625] | 0.508 [0.432, 0.583] | 0.633 [0.561, 0.703] | 8% |
| `sig_neg_logp` | 0.551 [0.478, 0.624] | -0.132 [-0.180, -0.088] | 0.475 [0.402, 0.547] | 0.491 [0.422, 0.563] | 0.551 [0.480, 0.623] | 6% |

## Definitions

- `sig_rt_euler10`: ‖x_end−z‖ real, reverse Euler 10 steps on the sampler's grid, padding as sampled
- `sig_rt_heun8`: ‖x_end−z‖ real, reverse Heun 8 steps from t=0, padding as sampled
- `sig_rt_heun32`: ‖x_end−z‖ real, reverse Heun 32 steps from t=0 (near-exact inverse)
- `sig_straight`: path length / displacement − 1, real dims (0 = straight path)
- `sig_rt_heun8_tmin`: ‖x_end−z‖ real, reverse Heun 8 steps from t=0.02, padding zeroed (= likelihood pass)
- `sig_accel_real_max`: max ‖Δv‖, real dims
- `sig_accel_real_late`: mean ‖Δv‖, real dims, last 3 steps (t near 0, action end)
- `sig_accel_real`: mean ‖Δv‖ over the real action dims only
- `sig_accel_all`: mean ‖v_{k+1}−v_k‖ over all 32 padded dims (the original baseline)
- `sig_accel_real_early`: mean ‖Δv‖, real dims, first 3 steps (t near 1, noise end)
- `sig_spread`: mean distance of N fresh samples to their mean, real dims
- `sig_cycle_act`: ‖x''−x‖ real: x → Heun32 → z' → Euler10 → x'' (action-space cycle error)
- `sig_sens_t05`: same at t=0.5
- `sig_dist_exec`: distance of the executed chunk to the mean of N fresh samples, real dims
- `sig_sens_t01`: ‖v(x_t+σε)−v(x_t)‖/σ, real dims, at the sampler state t=0.1
- `sig_neg_logp`: −logp of the executed chunk (K=8, 1 probe, real dims, t_min=0.02)

Median time per chunk batch: sampler 0.81 s, all other signals 1.44 s.
