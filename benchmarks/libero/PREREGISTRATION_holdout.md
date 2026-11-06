# Pre-registration: holdout test on libero_spatial + libero_object

Written 2026-11-06 (UTC) while the holdout rollouts were still running on Antioch. **No holdout episode, signal or
success count had been downloaded or looked at.**

## How the candidates were found
Development used only libero_10 exploration (inits 0–19, 200 episodes) and libero_goal (inits 5–49, 450 episodes).
The search code is `dev_search.py` and `dev_search2.py`, covering about 650 variants:
- aggregations (mean, max, time-aligned z, per-chunk rank)
- rank-sum pairs
- logistic combinations, including cross-suite transfer
- kNN / progress-lag / Mahalanobis on policy embeddings and proprio state

The selection rule was a positive Δ against `sig_accel_pub_real` on **both** dev suites. Learned weights did
not transfer better than equal-weight rank sums, so both candidates use equal weights.

## Candidates (exact computation: `holdout_test.py` with `dev_search*.py`; all hashed below)
- **C1** = rank(`sig_accel_pub_real`) + rank(`knn_out_k10_w1`), tested on **pooled AUROC**.
- **C2** = rank(`sig_accel_pub_real`) + rank(`rt_fresh8`) + rank(`knn_out_k3_w1`), tested on **mean per-task AUROC**.

Definitions:
- `knn_out_k{k}_w1`: per chunk, the mean cosine distance from the chunk's last-layer VLM prefix embedding to its k
  nearest chunks at index ±1 among the *other successful* episodes of the same task. It assumes known-good
  rollouts per task. Each episode's score is the mean over its first W chunks.
- `rt_fresh8`: observation-level round-trip error, the mean over 8 fresh samples (`signals_extra2.py`).
- Ranks are label-free and computed within each suite. The baseline is rank-normalized within each suite in
  exactly the same way.

## Data and tests
- `libero_spatial` and `libero_object`, all 10 tasks, inits 0–49 (500 episodes each), `rollout.py --mode signals
  --seed 0`, followed by `signals_extra.py` and `signals_extra2.py`.
- Each suite gets its own W and its own reference pools. Episodes are then pooled, with strata = suite × task.
- Two tests, Bonferroni-corrected: each is confirmed if its **97.5% paired bootstrap CI** (2000 resamples, seed 0)
  lies above 0 **and both suites pass the balance gate**.
- If a suite fails the gate (the policy may succeed on > 80% of episodes), there is no confirmatory claim.
  Results are then reported as exploratory, and a further suite or policy is needed.

Dev values (the same script run on libero_10 explore + libero_goal):
- C1 pooled: 0.753 vs 0.706, Δ +0.047 [+0.019, +0.077].
- C2 per-task: 0.735 vs 0.662, Δ +0.073 [+0.016, +0.115].
