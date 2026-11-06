# Candidate failure-detection signals

Mode `plain`, 50 actions per chunk. Episodes 2 (1 success, 1 failure). Balance gate: FAIL. W = 5 chunks. AUROC with 95% bootstrap CI (stratified by task); Δ is paired vs `sig_accel_all`.

| signal | window_mean | Δ vs ref [CI] | window_mean_ztask | window_worst | all_worst | alarm@10%FPR (window) |
|---|---|---|---|---|---|---|
| `sig_accel_all` | 1.000 [1.000, 1.000] | — | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 100% |
| `sig_accel_real` | 1.000 [1.000, 1.000] | -0.000 [-0.000, -0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 100% |
| `sig_accel_real_early` | 1.000 [1.000, 1.000] | -0.000 [-0.000, -0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 100% |
| `sig_accel_real_late` | 1.000 [1.000, 1.000] | -0.000 [-0.000, -0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 100% |
| `sig_accel_real_max` | 1.000 [1.000, 1.000] | -0.000 [-0.000, -0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 100% |
| `sig_cycle_act` | 1.000 [1.000, 1.000] | -0.000 [-0.000, -0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 100% |
| `sig_dist_exec` | 1.000 [1.000, 1.000] | -0.000 [-0.000, -0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 100% |
| `sig_neg_logp` | 1.000 [1.000, 1.000] | -0.000 [-0.000, -0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 100% |
| `sig_rt_euler10` | 1.000 [1.000, 1.000] | -0.000 [-0.000, -0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 100% |
| `sig_rt_heun32` | 1.000 [1.000, 1.000] | -0.000 [-0.000, -0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 100% |
| `sig_rt_heun8` | 1.000 [1.000, 1.000] | -0.000 [-0.000, -0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 100% |
| `sig_rt_heun8_tmin` | 1.000 [1.000, 1.000] | -0.000 [-0.000, -0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 100% |
| `sig_sens_t01` | 1.000 [1.000, 1.000] | -0.000 [-0.000, -0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 100% |
| `sig_sens_t05` | 1.000 [1.000, 1.000] | -0.000 [-0.000, -0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 100% |
| `sig_spread` | 1.000 [1.000, 1.000] | -0.000 [-0.000, -0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 100% |
| `sig_straight` | 1.000 [1.000, 1.000] | -0.000 [-0.000, -0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 100% |

## Definitions

- `sig_accel_all`: mean ‖v_{k+1}−v_k‖ over all 32 padded dims (the original baseline)
- `sig_accel_real`: mean ‖Δv‖ over the real action dims only
- `sig_accel_real_early`: mean ‖Δv‖, real dims, first 3 steps (t near 1, noise end)
- `sig_accel_real_late`: mean ‖Δv‖, real dims, last 3 steps (t near 0, action end)
- `sig_accel_real_max`: max ‖Δv‖, real dims
- `sig_cycle_act`: ‖x''−x‖ real: x → Heun32 → z' → Euler10 → x'' (action-space cycle error)
- `sig_dist_exec`: distance of the executed chunk to the mean of N fresh samples, real dims
- `sig_neg_logp`: −logp of the executed chunk (K=8, 1 probe, real dims, t_min=0.02)
- `sig_rt_euler10`: ‖x_end−z‖ real, reverse Euler 10 steps on the sampler's grid, padding as sampled
- `sig_rt_heun32`: ‖x_end−z‖ real, reverse Heun 32 steps from t=0 (near-exact inverse)
- `sig_rt_heun8`: ‖x_end−z‖ real, reverse Heun 8 steps from t=0, padding as sampled
- `sig_rt_heun8_tmin`: ‖x_end−z‖ real, reverse Heun 8 steps from t=0.02, padding zeroed (= likelihood pass)
- `sig_sens_t01`: ‖v(x_t+σε)−v(x_t)‖/σ, real dims, at the sampler state t=0.1
- `sig_sens_t05`: same at t=0.5
- `sig_spread`: mean distance of N fresh samples to their mean, real dims
- `sig_straight`: path length / displacement − 1, real dims (0 = straight path)

Median time per chunk batch: sampler 0.81 s, all other signals 1.44 s.
