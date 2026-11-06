# Candidate failure-detection signals

Mode `plain`, 50 actions per chunk. Episodes 200 (110 success, 90 failure). Balance gate: PASS. W = 4 chunks. AUROC with 95% bootstrap CI (stratified by task); Δ is paired vs `sig_accel_pub_full_real`.

| signal | window_mean | Δ vs ref [CI] | window_mean_ztask | window_worst | all_worst | alarm@10%FPR (window) |
|---|---|---|---|---|---|---|
| `sig_rt_euler10` | 0.793 [0.728, 0.848] | +0.041 [-0.033, +0.114] | 0.607 [0.535, 0.677] | 0.746 [0.678, 0.808] | 0.935 [0.898, 0.966] | 43% |
| `sig_accel_pub_full_real` | 0.752 [0.686, 0.813] | — | 0.594 [0.523, 0.663] | 0.765 [0.695, 0.826] | 0.940 [0.903, 0.971] | 56% |
| `sig_straight` | 0.739 [0.670, 0.807] | -0.013 [-0.028, +0.002] | 0.585 [0.513, 0.655] | 0.749 [0.679, 0.810] | 0.938 [0.902, 0.970] | 54% |
| `sig_accel_pub_real` | 0.718 [0.650, 0.783] | -0.034 [-0.060, -0.007] | 0.560 [0.487, 0.628] | 0.722 [0.650, 0.785] | 0.929 [0.891, 0.964] | 48% |
| `sig_dvac` | 0.688 [0.620, 0.758] | -0.064 [-0.099, -0.031] | 0.569 [0.494, 0.639] | 0.692 [0.620, 0.762] | 0.898 [0.856, 0.937] | 49% |
| `sig_stepdbl` | 0.678 [0.613, 0.742] | -0.074 [-0.122, -0.030] | 0.580 [0.500, 0.655] | 0.697 [0.630, 0.763] | 0.867 [0.814, 0.914] | 43% |
| `sig_pmi_null` | 0.623 [0.555, 0.689] | -0.129 [-0.221, -0.041] | 0.507 [0.434, 0.579] | 0.591 [0.514, 0.665] | 0.727 [0.656, 0.788] | 14% |
| `sig_neg_logp` | 0.551 [0.478, 0.624] | -0.201 [-0.254, -0.139] | 0.475 [0.402, 0.547] | 0.491 [0.422, 0.563] | 0.551 [0.480, 0.623] | 6% |
| `sig_cf_rank` | 0.500 [0.500, 0.500] | -0.252 [-0.313, -0.186] | 0.368 [0.322, 0.416] | 0.500 [0.500, 0.500] | 0.512 [0.492, 0.534] | 0% |
| `sig_cf_lse` | 0.479 [0.408, 0.545] | -0.273 [-0.363, -0.182] | 0.531 [0.464, 0.601] | 0.470 [0.403, 0.535] | 0.600 [0.532, 0.663] | 1% |
| `sig_cf_margin` | 0.479 [0.408, 0.545] | -0.273 [-0.363, -0.182] | 0.532 [0.464, 0.601] | 0.470 [0.403, 0.534] | 0.600 [0.532, 0.663] | 1% |
| `sig_noise_sens` | 0.473 [0.399, 0.550] | -0.279 [-0.343, -0.207] | 0.397 [0.324, 0.466] | 0.460 [0.387, 0.537] | 0.679 [0.609, 0.747] | 10% |

## Definitions

- `sig_rt_euler10`: ‖x_end−z‖ real, reverse Euler 10 steps on the sampler's grid, padding as sampled
- `sig_accel_pub_full_real`: published accel normalization over the full path (p=K), real dims
- `sig_straight`: path length / displacement − 1, real dims (0 = straight path)
- `sig_accel_pub_real`: published accel (Rao et al. 2026): p·Σ_{t<p}‖v_t−v_{t−1}‖ / Σ_{t<p}‖v_t‖, prefix p=K−2, real dims
- `sig_dvac`: 
- `sig_stepdbl`: 
- `sig_pmi_null`: 
- `sig_neg_logp`: −logp of the executed chunk (K=8, 1 probe, real dims, t_min=0.02)
- `sig_cf_rank`: 
- `sig_cf_lse`: 
- `sig_cf_margin`: 
- `sig_noise_sens`: 

Median time per chunk batch: sampler 0.81 s, all other signals 1.44 s.
