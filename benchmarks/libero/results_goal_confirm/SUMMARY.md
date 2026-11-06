# Candidate failure-detection signals

Mode `signals`, 50 actions per chunk. Episodes 450 (344 success, 106 failure). Balance gate: PASS. W = 2 chunks. AUROC with 95% bootstrap CI (stratified by task); Δ is paired vs `sig_accel_pub_real`.

| signal | window_mean | Δ vs ref [CI] | window_mean_ztask | window_worst | all_worst | alarm@10%FPR (window) |
|---|---|---|---|---|---|---|
| `sig_accel_pub_real` | 0.715 [0.655, 0.772] | — | 0.677 [0.614, 0.739] | 0.701 [0.642, 0.758] | 0.947 [0.924, 0.969] | 41% |
| `sig_accel_pub_all` | 0.709 [0.647, 0.768] | -0.005 [-0.024, +0.016] | 0.690 [0.628, 0.751] | 0.707 [0.643, 0.764] | 0.943 [0.919, 0.965] | 40% |
| `sig_straight_pub_real` | 0.707 [0.646, 0.766] | -0.008 [-0.018, +0.003] | 0.682 [0.621, 0.741] | 0.703 [0.648, 0.761] | 0.946 [0.923, 0.968] | 42% |
| `sig_accel_pub_full_real` | 0.703 [0.639, 0.758] | -0.012 [-0.043, +0.020] | 0.658 [0.596, 0.717] | 0.717 [0.658, 0.771] | 0.954 [0.928, 0.973] | 38% |
| `sig_accel_real_max` | 0.695 [0.639, 0.755] | -0.019 [-0.068, +0.030] | 0.655 [0.595, 0.713] | 0.702 [0.645, 0.760] | 0.927 [0.896, 0.956] | 42% |
| `sig_accel_all` | 0.690 [0.628, 0.748] | -0.025 [-0.058, +0.011] | 0.683 [0.622, 0.742] | 0.705 [0.642, 0.761] | 0.942 [0.915, 0.963] | 40% |
| `sig_accel_real` | 0.689 [0.628, 0.747] | -0.026 [-0.058, +0.010] | 0.682 [0.623, 0.739] | 0.701 [0.637, 0.758] | 0.940 [0.913, 0.962] | 39% |
| `sig_straight` | 0.686 [0.628, 0.743] | -0.028 [-0.062, +0.005] | 0.630 [0.568, 0.692] | 0.695 [0.636, 0.751] | 0.955 [0.931, 0.974] | 37% |
| `sig_accel_real_late` | 0.679 [0.618, 0.737] | -0.035 [-0.076, +0.007] | 0.648 [0.589, 0.710] | 0.691 [0.630, 0.748] | 0.933 [0.905, 0.958] | 39% |
| `sig_accel_real_early` | 0.671 [0.609, 0.725] | -0.044 [-0.087, -0.003] | 0.687 [0.627, 0.742] | 0.671 [0.608, 0.728] | 0.891 [0.858, 0.920] | 34% |
| `sig_cycle_act` | 0.657 [0.596, 0.717] | -0.057 [-0.111, -0.006] | 0.582 [0.526, 0.638] | 0.655 [0.592, 0.712] | 0.884 [0.852, 0.914] | 28% |
| `sig_rt_rows10_25` | 0.649 [0.592, 0.706] | -0.065 [-0.128, -0.007] | 0.581 [0.521, 0.642] | 0.649 [0.587, 0.711] | 0.894 [0.861, 0.922] | 38% |
| `sig_rt_rel` | 0.637 [0.575, 0.700] | -0.077 [-0.145, -0.004] | 0.586 [0.515, 0.652] | 0.659 [0.598, 0.719] | 0.955 [0.936, 0.972] | 30% |
| `sig_rt_heun32` | 0.630 [0.566, 0.692] | -0.084 [-0.150, -0.020] | 0.590 [0.529, 0.656] | 0.666 [0.604, 0.728] | 0.957 [0.939, 0.973] | 37% |
| `sig_rt_fresh_mean` | 0.628 [0.560, 0.696] | -0.087 [-0.155, -0.019] | 0.613 [0.545, 0.682] | 0.670 [0.605, 0.733] | 0.957 [0.939, 0.972] | 37% |
| `sig_rt_heun8` | 0.623 [0.561, 0.686] | -0.092 [-0.158, -0.025] | 0.598 [0.538, 0.664] | 0.666 [0.604, 0.727] | 0.955 [0.935, 0.970] | 34% |
| `sig_rt_euler10` | 0.620 [0.556, 0.683] | -0.095 [-0.163, -0.027] | 0.596 [0.536, 0.661] | 0.661 [0.600, 0.723] | 0.951 [0.931, 0.967] | 34% |
| `sig_neg_logp` | 0.616 [0.551, 0.677] | -0.099 [-0.163, -0.042] | 0.525 [0.464, 0.588] | 0.532 [0.468, 0.592] | 0.738 [0.683, 0.790] | 20% |
| `sig_spread` | 0.613 [0.546, 0.672] | -0.102 [-0.161, -0.046] | 0.634 [0.575, 0.694] | 0.598 [0.527, 0.661] | 0.826 [0.778, 0.869] | 29% |
| `sig_rt_grip` | 0.609 [0.546, 0.671] | -0.106 [-0.173, -0.040] | 0.579 [0.517, 0.642] | 0.639 [0.578, 0.700] | 0.852 [0.806, 0.895] | 31% |
| `sig_rt_heun8_tmin` | 0.607 [0.548, 0.669] | -0.107 [-0.173, -0.039] | 0.579 [0.512, 0.647] | 0.643 [0.580, 0.705] | 0.956 [0.939, 0.972] | 32% |
| `sig_rt_arm` | 0.603 [0.543, 0.666] | -0.111 [-0.183, -0.034] | 0.600 [0.540, 0.665] | 0.609 [0.548, 0.668] | 0.925 [0.900, 0.950] | 19% |
| `sig_dist_exec` | 0.593 [0.532, 0.655] | -0.121 [-0.176, -0.067] | 0.598 [0.536, 0.662] | 0.588 [0.520, 0.653] | 0.809 [0.759, 0.857] | 24% |
| `sig_rt_rows25_50` | 0.572 [0.508, 0.638] | -0.143 [-0.215, -0.075] | 0.573 [0.506, 0.636] | 0.582 [0.517, 0.644] | 0.927 [0.900, 0.948] | 16% |
| `sig_rt_rows0_10` | 0.566 [0.506, 0.635] | -0.148 [-0.229, -0.065] | 0.556 [0.496, 0.624] | 0.556 [0.499, 0.622] | 0.884 [0.852, 0.916] | 22% |
| `sig_img_sens` | 0.562 [0.496, 0.630] | -0.153 [-0.222, -0.082] | 0.646 [0.586, 0.709] | 0.528 [0.463, 0.594] | 0.696 [0.639, 0.756] | 13% |
| `sig_img_rt` | 0.536 [0.473, 0.597] | -0.179 [-0.246, -0.110] | 0.584 [0.522, 0.644] | 0.510 [0.448, 0.576] | 0.693 [0.635, 0.749] | 18% |
| `sig_state_sens` | 0.500 [0.438, 0.564] | -0.214 [-0.284, -0.138] | 0.490 [0.428, 0.550] | 0.493 [0.432, 0.555] | 0.670 [0.609, 0.726] | 10% |
| `sig_rt_self_pct` | 0.489 [0.427, 0.554] | -0.226 [-0.314, -0.136] | 0.503 [0.440, 0.568] | 0.490 [0.432, 0.554] | 0.676 [0.627, 0.721] | 0% |
| `sig_sens_t01` | 0.483 [0.429, 0.547] | -0.232 [-0.321, -0.141] | 0.540 [0.477, 0.605] | 0.429 [0.369, 0.488] | 0.844 [0.800, 0.883] | 8% |
| `sig_sens_t05` | 0.475 [0.416, 0.535] | -0.240 [-0.324, -0.154] | 0.496 [0.435, 0.555] | 0.478 [0.419, 0.533] | 0.791 [0.742, 0.838] | 10% |
| `sig_para_sens` | 0.465 [0.409, 0.522] | -0.250 [-0.320, -0.174] | 0.547 [0.477, 0.608] | 0.493 [0.428, 0.551] | 0.577 [0.522, 0.634] | 12% |

## Definitions

- `sig_accel_pub_real`: published accel (Rao et al. 2026): p·Σ_{t<p}‖v_t−v_{t−1}‖ / Σ_{t<p}‖v_t‖, prefix p=K−2, real dims
- `sig_accel_pub_all`: published accel, prefix p=K−2, all 32 padded dims
- `sig_straight_pub_real`: 1 − chord/arc of the denoising path (published 'Straightness'), prefix p=K−2, real dims
- `sig_accel_pub_full_real`: published accel normalization over the full path (p=K), real dims
- `sig_accel_real_max`: max ‖Δv‖, real dims
- `sig_accel_all`: mean ‖v_{k+1}−v_k‖ over all 32 padded dims (the original baseline)
- `sig_accel_real`: mean ‖Δv‖ over the real action dims only
- `sig_straight`: path length / displacement − 1, real dims (0 = straight path)
- `sig_accel_real_late`: mean ‖Δv‖, real dims, last 3 steps (t near 0, action end)
- `sig_accel_real_early`: mean ‖Δv‖, real dims, first 3 steps (t near 1, noise end)
- `sig_cycle_act`: ‖x''−x‖ real: x → Heun32 → z' → Euler10 → x'' (action-space cycle error)
- `sig_rt_rows10_25`: 
- `sig_rt_rel`: 
- `sig_rt_heun32`: ‖x_end−z‖ real, reverse Heun 32 steps from t=0 (near-exact inverse)
- `sig_rt_fresh_mean`: 
- `sig_rt_heun8`: ‖x_end−z‖ real, reverse Heun 8 steps from t=0, padding as sampled
- `sig_rt_euler10`: ‖x_end−z‖ real, reverse Euler 10 steps on the sampler's grid, padding as sampled
- `sig_neg_logp`: −logp of the executed chunk (K=8, 1 probe, real dims, t_min=0.02)
- `sig_spread`: mean distance of N fresh samples to their mean, real dims
- `sig_rt_grip`: 
- `sig_rt_heun8_tmin`: ‖x_end−z‖ real, reverse Heun 8 steps from t=0.02, padding zeroed (= likelihood pass)
- `sig_rt_arm`: 
- `sig_dist_exec`: distance of the executed chunk to the mean of N fresh samples, real dims
- `sig_rt_rows25_50`: 
- `sig_rt_rows0_10`: 
- `sig_img_sens`: 
- `sig_img_rt`: 
- `sig_state_sens`: 
- `sig_rt_self_pct`: 
- `sig_sens_t01`: ‖v(x_t+σε)−v(x_t)‖/σ, real dims, at the sampler state t=0.1
- `sig_sens_t05`: same at t=0.5
- `sig_para_sens`: 

Median time per chunk batch: sampler 0.56 s, all other signals 6.61 s.
