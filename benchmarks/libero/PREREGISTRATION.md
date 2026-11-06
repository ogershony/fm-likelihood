# Pre-registration: confirmatory test of round-trip error as a failure detector

Written 2026-11-06T01:46:41Z, after the exploration analysis
(`results_signals_explore/`, first run, init states 0–19) and **before any analysis of the
confirmation run** (`results_signals_confirm/`, init states 20–49). At this time the confirmation run
has 230 of 300 episodes logged; only episode counts and success counts have been looked at.

## Data
`libero_10`, `lerobot/smolvla_libero`, init states 20–49 for all 10 tasks (300 episodes),
50 actions executed per chunk, signals computed online by `signals.py` (`rollout.py --mode signals`).
All episodes are used; the balance gate (≥ 20% of each class) must pass.

## Primary hypothesis (one test)
`sig_rt_euler10` (‖x_end − z‖ over real dims, reverse Euler 10 steps on the sampler's grid, padding as sampled)
detects failure better than the original baseline `sig_accel_all` (mean denoising acceleration).

- Episode score: mean over the first W chunks (W = shortest successful episode), as in `analyze.py` (`window_mean`).
- Statistic: AUROC(`sig_rt_euler10`) − AUROC(`sig_accel_all`), failure = positive.
- Confirmed if the 95% paired bootstrap CI (1000 resamples, stratified by task) lies entirely above 0.

Exploration values: 0.793 vs 0.683, Δ = +0.110 [+0.030, +0.194].

## Secondary (reported, not used to claim confirmation)
1. Same comparison against `sig_accel_real` (acceleration on real dims only).
2. `sig_rt_heun32` (near-exact inverse; i.e. the sampler's own discretization error) and `sig_rt_heun8`, vs `sig_accel_all`.
3. `sig_straight` vs `sig_accel_all`.
4. The same comparisons with within-task z-scoring (`window_mean_ztask`).
5. `sig_neg_logp` vs `sig_accel_all` (expected: likelihood loses, as in every earlier run).

## Exploration findings this rests on
- Acceleration on real dims only ≈ all dims (Δ = +0.002): padding does **not** handicap the baseline.
- Round-trip error with padding as sampled (0.78–0.79) beats the version with padding zeroed (0.72).
- The near-exact inverse (Heun 32) is as good as the coarse ones, so the signal is the forward sampler's
  deviation from the exact flow, not an artifact of mismatched solvers.
