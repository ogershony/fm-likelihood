# Pre-registration: round-trip error vs the published acceleration baseline, libero_goal

Written 2026-11-06 (UTC), **before any libero_goal episode beyond the pilot was run**. The pilot (inits 0–4,
`results_goal_pilot/`, 50 episodes, 37 successes) was used only to check the success rate. Its signal values
have not been looked at, and it is not part of the confirmation data.

## Data
- Suite `libero_goal`, policy `lerobot/smolvla_libero`, all 10 tasks, **init states 5–49** (45 per task, 450 episodes).
- `rollout.py --mode signals --suite libero_goal --init-states 5-49 --seed 0`, 50 actions executed per chunk.
  Signals are computed online by `signals.py` at the code version hashed below. Output: `results_goal_confirm/`.
- All episodes are used. No episode is excluded after the run. If an episode crashes, it is rerun with the same init
  state, and the crash is reported.
- Balance gate (`balance.check`, ≥ 20% of each class and the minimum count): if it fails, no confirmatory claim is made.

## Hypotheses (two tests, Bonferroni-corrected, familywise α = 0.05)
In both tests the signals are `sig_rt_euler10` (A) and `sig_accel_pub_real` (B). B is the published denoising
acceleration of Rao et al. 2026 (arXiv 2607.27933), with prefix p = K−2 on the real action dims, as the paper
defines it. In both, failure is the positive class, and the episode score is the mean over the first W chunks,
where W is the shortest successful episode in the data.

- **H1 (pooled):** AUROC(A) − AUROC(B) > 0 on `window_mean`.
- **H2 (within task):** AUROC(A) − AUROC(B) > 0 on `window_mean_ztask` (chunk scores z-scored within task
  before pooling, as in `analyze.py`).

Each test is confirmed if its **97.5% paired bootstrap CI** (2000 resamples, stratified by task, seed 0) lies
entirely above 0. The computation is exactly `prereg_goal_test.py` (hashed below).

Exploration values (libero_10, inits 0–19, 200 episodes):
- H1: 0.793 vs 0.718, Δ = +0.075, 97.5% CI [−0.011, +0.162].
- H2: 0.607 vs 0.560, Δ = +0.047, 97.5% CI [−0.029, +0.125].

Neither would have passed at n = 200. With 450 episodes, the power is moderate for H1 and low for H2, so a
null on H2 is the expected outcome unless the effect is larger on this suite.

## Secondary (reported, not used to claim confirmation)
1. H1/H2 with B replaced by `sig_accel_pub_full_real` (the strongest published variant in exploration, 0.752)
   and by `sig_accel_all`.
2. `sig_rt_heun8` and `sig_rt_heun32` in place of A.
3. Offline signals from `signals_extra.py` (`sig_rt_rel`, `sig_rt_fresh_mean`), computed on the saved observations.
4. Any detector developed after this date on libero_10 data. Each one is pre-specified in an addendum written
   before the goal confirmation data is analyzed.
5. Full `analyze.py` table (`--ref sig_accel_pub_real`).

## Interpretation fixed in advance
- H1 alone: round-trip error beats the published baseline at the population level, but the gain may come from
  separating tasks by difficulty.
- H1 and H2: it also detects failures better within a task.
- Neither: no claim over the published baseline on this suite.
