# Why the likelihood fails as a failure detector — diagnosis

800 chunks (first 4 of each of 200 episodes) from the first libero_10 run, re-scored offline from saved observations.

## 1. Estimator noise

- Per-chunk probe noise (K=8, 1 probe): sd 11.9 nats; between-chunk sd 87.0. Reliability (test–retest r) = 0.981.
- corr(K=8/P=1, K=32/P=4) = 0.971; mean offset -79.7 nats.

## 2. Episode AUROC (failure = positive), mean over first chunks, 200 episodes, 90 failures

| variant | AUROC [95% CI] |
|---|---|
| −logp (K=8, P=1, as deployed) | 0.553 [0.481, 0.627] |
| −logp (K=32, P=4) | 0.531 [0.457, 0.605] |
| −logp arm dims only (K=8, P=4) | 0.527 [0.456, 0.603] |
| −logp gripper only (K=8, P=4) | 0.675 [0.604, 0.742] |
| −logp, t_min = 0.1 (K=8, P=4) | 0.422 [0.348, 0.499] |
| −log_prior term only (K=32) | 0.601 [0.529, 0.675] |
| −int_div term only (K=32) | 0.506 [0.434, 0.582] |
| round-trip error ‖x_end − noise‖ | 0.722 [0.649, 0.783] |
| self-rank of executed chunk (low = unusual) | 0.523 [0.445, 0.599] |
| self-z of executed chunk | 0.515 [0.442, 0.594] |
| policy entropy proxy (mean −logp of fresh samples) | 0.544 [0.473, 0.618] |
| sd of logp across fresh samples | 0.482 [0.398, 0.559] |
| sample spread (mean dist. to sample mean) | 0.627 [0.560, 0.693] |
| executed chunk speed (motion only, no model) | 0.518 [0.447, 0.588] |
| accel mean (baseline, logged) | 0.683 [0.615, 0.752] |

## 3. Is the executed chunk unusual among the policy's own samples?

Rank of the executed chunk's logp among 8 fresh samples at the same observation. If it is uniform for both classes, the likelihood of the executed chunk has no information beyond the observation-level terms.

- successes: mean rank 0.423 (uniform = 0.5), KS vs uniform D = 0.205, p = 0.00
- failures:  mean rank 0.417, KS D = 0.189, p = 0.00

## 4. What logp measures

- corr(logp K=32, executed-chunk speed) = -0.82; corr(entropy proxy, mean speed of fresh samples) = +0.83.
- Variance of logp (K=32): between observations 6939 vs within observation (across samples) 210 (K=8, P=1, includes probe noise 142).
- Gripper vs arm: sd of logp gripper-only 13.1, arm-only 81.8; corr(full, arm-only) = 0.98.
- log_prior gap vs generating noise: mean +107.4 nats, corr with accel -0.58; corr(rt_err, accel) = +0.28.

