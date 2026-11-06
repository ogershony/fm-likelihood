# Candidate failure-detection signals

Mode `signals`, 50 actions per chunk. Episodes 300 (150 success, 150 failure). Balance gate: PASS. W = 4 chunks. AUROC with 95% bootstrap CI (stratified by task); Δ is paired vs `sig_accel_all`.

| signal | window_mean | Δ vs ref [CI] | window_mean_ztask | window_worst | all_worst | alarm@10%FPR (window) |
|---|---|---|---|---|---|---|
| `sig_rt_heun8` | 0.820 [0.775, 0.864] | +0.125 [+0.057, +0.192] | 0.649 [0.594, 0.708] | 0.763 [0.712, 0.812] | 0.955 [0.933, 0.976] | 57% |
| `sig_rt_euler10` | 0.819 [0.773, 0.863] | +0.124 [+0.057, +0.189] | 0.647 [0.591, 0.706] | 0.761 [0.711, 0.811] | 0.953 [0.930, 0.974] | 57% |
| `sig_rt_heun32` | 0.802 [0.755, 0.849] | +0.107 [+0.045, +0.170] | 0.655 [0.600, 0.713] | 0.757 [0.706, 0.806] | 0.948 [0.924, 0.972] | 53% |
| `sig_straight` | 0.767 [0.715, 0.816] | +0.072 [+0.048, +0.098] | 0.672 [0.617, 0.728] | 0.761 [0.705, 0.810] | 0.958 [0.939, 0.976] | 58% |
| `sig_rt_heun8_tmin` | 0.762 [0.710, 0.811] | +0.067 [-0.004, +0.139] | 0.601 [0.542, 0.659] | 0.701 [0.650, 0.756] | 0.927 [0.896, 0.954] | 41% |
| `sig_accel_real_max` | 0.709 [0.653, 0.763] | +0.014 [-0.010, +0.037] | 0.643 [0.589, 0.707] | 0.699 [0.641, 0.757] | 0.913 [0.880, 0.943] | 54% |
| `sig_accel_real_late` | 0.703 [0.645, 0.758] | +0.008 [-0.004, +0.020] | 0.639 [0.583, 0.700] | 0.696 [0.638, 0.754] | 0.927 [0.897, 0.953] | 54% |
| `sig_accel_real` | 0.696 [0.636, 0.749] | +0.000 [-0.002, +0.003] | 0.633 [0.577, 0.689] | 0.693 [0.635, 0.746] | 0.916 [0.888, 0.945] | 53% |
| `sig_accel_all` | 0.695 [0.636, 0.748] | — | 0.636 [0.580, 0.692] | 0.690 [0.632, 0.743] | 0.916 [0.887, 0.944] | 53% |
| `sig_cycle_act` | 0.676 [0.617, 0.731] | -0.019 [-0.053, +0.014] | 0.572 [0.514, 0.632] | 0.665 [0.604, 0.722] | 0.835 [0.791, 0.878] | 49% |
| `sig_accel_real_early` | 0.628 [0.571, 0.683] | -0.067 [-0.102, -0.034] | 0.593 [0.538, 0.649] | 0.631 [0.577, 0.689] | 0.881 [0.849, 0.913] | 30% |
| `sig_spread` | 0.616 [0.556, 0.677] | -0.079 [-0.119, -0.041] | 0.564 [0.505, 0.623] | 0.606 [0.543, 0.663] | 0.861 [0.819, 0.898] | 19% |
| `sig_dist_exec` | 0.583 [0.522, 0.645] | -0.112 [-0.155, -0.070] | 0.535 [0.472, 0.597] | 0.573 [0.511, 0.635] | 0.852 [0.810, 0.891] | 19% |
| `sig_neg_logp` | 0.571 [0.508, 0.632] | -0.124 [-0.169, -0.081] | 0.520 [0.459, 0.580] | 0.496 [0.435, 0.557] | 0.558 [0.499, 0.617] | 4% |
| `sig_sens_t05` | 0.560 [0.498, 0.624] | -0.135 [-0.223, -0.044] | 0.445 [0.380, 0.508] | 0.622 [0.558, 0.683] | 0.830 [0.786, 0.873] | 27% |
| `sig_sens_t01` | 0.541 [0.480, 0.604] | -0.154 [-0.258, -0.046] | 0.544 [0.482, 0.606] | 0.475 [0.414, 0.538] | 0.707 [0.649, 0.762] | 18% |

## Definitions

- `sig_rt_heun8`: ‖x_end−z‖ real, reverse Heun 8 steps from t=0, padding as sampled
- `sig_rt_euler10`: ‖x_end−z‖ real, reverse Euler 10 steps on the sampler's grid, padding as sampled
- `sig_rt_heun32`: ‖x_end−z‖ real, reverse Heun 32 steps from t=0 (near-exact inverse)
- `sig_straight`: path length / displacement − 1, real dims (0 = straight path)
- `sig_rt_heun8_tmin`: ‖x_end−z‖ real, reverse Heun 8 steps from t=0.02, padding zeroed (= likelihood pass)
- `sig_accel_real_max`: max ‖Δv‖, real dims
- `sig_accel_real_late`: mean ‖Δv‖, real dims, last 3 steps (t near 0, action end)
- `sig_accel_real`: mean ‖Δv‖ over the real action dims only
- `sig_accel_all`: mean ‖v_{k+1}−v_k‖ over all 32 padded dims (the original baseline)
- `sig_cycle_act`: ‖x''−x‖ real: x → Heun32 → z' → Euler10 → x'' (action-space cycle error)
- `sig_accel_real_early`: mean ‖Δv‖, real dims, first 3 steps (t near 1, noise end)
- `sig_spread`: mean distance of N fresh samples to their mean, real dims
- `sig_dist_exec`: distance of the executed chunk to the mean of N fresh samples, real dims
- `sig_neg_logp`: −logp of the executed chunk (K=8, 1 probe, real dims, t_min=0.02)
- `sig_sens_t05`: same at t=0.5
- `sig_sens_t01`: ‖v(x_t+σε)−v(x_t)‖/σ, real dims, at the sampler state t=0.1

Median time per chunk batch: sampler 0.56 s, all other signals 6.79 s.
