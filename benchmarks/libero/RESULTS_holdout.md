# Holdout confirmation (PREREGISTRATION_holdout.md): CONFIRMED, 2026-11-06

libero_spatial (500 eps, 299 S / 201 F, W=2) + libero_object (500 eps, 346 S / 154 F, W=3). Both balance gates
passed. All hashes in PREREGISTRATION_holdout.sha256 checked OK before the test was run.

| test | candidate | published accel | Δ [97.5% CI] | result |
|---|---|---|---|---|
| C1 pooled AUROC | 0.854 | 0.795 | +0.059 [+0.039, +0.077] | confirmed |
| C2 mean per-task AUROC | 0.853 | 0.802 | +0.052 [+0.020, +0.077] | confirmed |

C1 = rank(published accel) + rank(policy-embedding kNN distance to successful runs of the same task, k=10, ±1 chunk).
C2 = C1 with k=3, plus rank(observation-level round trip over 8 fresh samples).

## Per suite (exploratory)
| | spatial pooled / per-task | object pooled / per-task |
|---|---|---|
| published accel | 0.691 / 0.675 | 0.919 / 0.929 |
| embedding kNN alone | 0.659 / 0.678 | 0.990 / 0.992 |
| C1 | 0.732 / 0.703 | 0.976 / 0.975 |
| C2 | 0.715 / 0.739 | 0.973 / 0.968 |

## Caveats
- The kNN term needs known-good rollouts of each task (here, leave-one-out over that suite's successful episodes,
  about 30 per task). The published baseline needs none, so this is a stronger deployment assumption.
- On libero_object, kNN alone (0.990) beats C1. The combination is the robust choice across suites, not the best on each.
- Round-trip error alone remains worse than published accel on every suite except libero_10.
