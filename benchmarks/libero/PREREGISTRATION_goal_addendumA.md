# Addendum A to PREREGISTRATION_goal.md: two detectors developed on libero_10 exploration data

Written 2026-11-06 (UTC) while the libero_goal confirmation run (inits 5–49) was still running. **No goal
confirmation episode or signal had been downloaded or looked at.** This addendum does not change H1/H2 of the
main pre-registration. It defines a separate family of 4 tests with its own Bonferroni correction.

## How the detectors were chosen
They were picked on libero_10 exploration data (inits 0–19, 200 episodes) from about 80 variants, using
`detectors_explore.py` and `detectors_explore2.py`. The variants were self-normalization, success-calibrated
z-scores, logistic-regression combinations, proprio/image/action features, the number of fresh samples, and
kNN OOD on policy embeddings. Because of that selection, the exploration values below are optimistic.

## Detectors (exact computation: `addendum_goal_test.py`, hashed below)
- **D1, `rt_fresh@8`:** observation-level round-trip error. For each chunk's observation, draw fresh noise, sample
  with Euler 10, invert with reverse Euler 10, and take ‖x_end − z‖ over the real dims, averaged over 8 fresh
  samples (the first 8 of the 16 that `signals_extra2.py` computes). The episode score is the mean over the
  first W chunks.
- **D2, rank-sum:** rank(D1) + rank(knn_out_idx) + rank(`sig_rt_euler10`), using global ranks with no fitted
  weights. knn_out_idx is the mean over window chunks of 1 − (mean cosine similarity to the 3 nearest
  last-layer VLM prefix embeddings among chunks at index ±1 of the *other successful* episodes of the same task).
  This assumes known-good rollouts of each task are available.

Reference: `sig_accel_pub_real` (published acceleration, window mean).

## Tests
D1 and D2 × {pooled AUROC, mean per-task AUROC over tasks with both classes} = 4 tests. Each is confirmed if its
98.75% paired bootstrap CI (2000 resamples, stratified by task, seed 0) lies above 0 and the balance gate passes.

Exploration values (98.75% CI, the same script run on libero_10 inits 0–19):

| | pooled Δ | per-task Δ |
|---|---|---|
| D1 | +0.078 [−0.018, +0.173] | +0.145 [−0.030, +0.250] |
| D2 | +0.103 [+0.023, +0.185] | +0.151 [−0.010, +0.255] |

The reference scores 0.718 pooled and 0.612 per task.

## Data
The same 450 libero_goal episodes as the main pre-registration. `signals_extra2.py --src results_goal_confirm
--out results_goal_confirm` is run on the saved observations after the rollouts finish.
