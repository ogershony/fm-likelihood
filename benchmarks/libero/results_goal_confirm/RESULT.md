# libero_goal confirmation (PREREGISTRATION_goal.md + addendum A): NOT CONFIRMED

Run 2026-11-06 on Antioch (RTX PRO 6000). 450 episodes, inits 5–49, 344 successes / 106 failures,
balance gate passed, W = 2 chunks. All hashes in PREREGISTRATION_goal*.sha256 checked OK before analysis.

## Main pre-registration (97.5% CI)
| test | rt_euler10 | accel_pub_real | Δ [97.5% CI] | result |
|---|---|---|---|---|
| H1 pooled | 0.620 | 0.715 | −0.095 [−0.176, −0.018] | not confirmed; significantly worse |
| H2 within task (ztask) | 0.596 | 0.677 | −0.082 [−0.163, −0.001] | not confirmed; significantly worse |

## Addendum A (98.75% CI, vs accel_pub_real)
| detector | pooled Δ | per-task Δ |
|---|---|---|
| D1 rt_fresh@8 | −0.084 [−0.168, −0.000] | +0.007 [−0.079, +0.093] |
| D2 rank-sum | −0.026 [−0.109, +0.048] | +0.023 [−0.075, +0.123] |
None confirmed.

## Exploratory notes (not confirmatory)
- Per-chunk AUROC alternates between round trip and acceleration on both suites (goal: chunk 1 accel 0.76 vs rt 0.70,
  chunk 2 rt 0.79 vs accel 0.71). The libero_10 advantage came from the chunks its W = 4 window happened to include.
- Successful goal episodes finish in a median of 2 chunks, so only the first 100 steps are scored.
- The full secondary table is in SUMMARY.md (`--ref sig_accel_pub_real`).
