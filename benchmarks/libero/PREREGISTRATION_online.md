# Pre-registration: online (matched-time) detection, holdout on libero_spatial late window

Written 2026-11-06 (UTC) before running any online analysis on libero_spatial or libero_object. Earlier use of
these suites: the offline C1/C2 holdout test scored only chunks 0..W−1. Its per-suite breakdown also looked only at
window scores. **No spatial/object signal at chunks ≥ W has been evaluated.** The libero_spatial late window is
therefore unseen for evaluation purposes. It is not unseen as data (the episodes were collected and partly scored
before), and that caveat is stated here.

## Protocol (`online_eval.py`, `online_holdout_test.py`, hashed below)
- **Matched-time AUROC at chunk t:** only episodes still running at t; each is scored using chunks 0..t (all
  signals causal); failure = positive. Time point t is evaluable if ≥ 15 per class are alive and the minority
  class is ≥ 20% of the alive episodes.
- **Late AUROC** = the mean over evaluable t ≥ W (W = shortest successful episode). The early window is the offline
  protocol already tested.
- **Reference:** `sig_accel_pub_real` running mean, rank-normalized among the alive episodes (the best
  aggregator for the reference on dev).

## Candidates
Selected on libero_10 explore + libero_goal from about 700 online candidates (signals × aggregators × rank-sums).
Dev Δ late AUROC [98.33% CI]:
- **O1** = r(knn_state_k3|rmean) + r(pub): L10 +0.063 [+0.017, +0.109], GOAL +0.060 [+0.017, +0.103]
- **O2** = r(sig_rt_euler10|rrank) + r(pub) + r(knn_out_k3|rmean): L10 +0.090 [+0.040, +0.143], GOAL +0.070 [+0.026, +0.115]
- **O3** = r(sig_rt_euler10|rmean) + r(pub), label-free: L10 +0.079 [+0.034, +0.128], GOAL +0.034 [−0.011, +0.079]
  (O3 already fails on dev. It is included as the label-free hypothesis.)

knn_state_k3: mean L2 distance of the standardized 8-d proprio state to the 3 nearest chunks at index ±1 of the
*other successful* episodes of the same task. Like the offline kNN, it needs known-good rollouts.

## Test
Three tests, Bonferroni: each is confirmed if its 98.33% paired bootstrap CI (2000 resamples, stratified by task,
seed 0) of Δ late AUROC lies above 0 on every holdout suite that has a late time point.
- Expected: spatial has only t = 2 (178 successes / 201 failures alive).
- Object has no evaluable late point (by t = 3 only 14 successes are alive), so it is reported as not testable.
- There is one holdout suite and one time point. Even a pass is weak evidence: it is a replication on one suite.
