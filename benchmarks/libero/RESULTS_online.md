# Online (matched-time) detection: results, 2026-11-06

Protocol, candidates and test: PREREGISTRATION_online.md (hashes verified OK before running). Raw: ONLINE_HOLDOUT_RESULT.json.
Exploration: `online_eval.py` (dev: libero_10 explore, libero_goal).

## Holdout (libero_spatial, late window = t=2 only; 178 successes / 201 failures still running)
| | late AUROC | Δ vs accel [98.33% CI] | result |
|---|---|---|---|
| accel (pub, running mean) | 0.824 | | |
| O1 r(state-kNN)+r(accel) | 0.851 | +0.027 [−0.001, +0.059] | not confirmed |
| **O2 r(round-trip, rrank)+r(accel)+r(emb-kNN)** | **0.873** | **+0.049 [+0.014, +0.088]** | **confirmed** |
| O3 r(round-trip)+r(accel), label-free | 0.841 | +0.016 [−0.022, +0.057] | not confirmed (also failed on dev) |

libero_object: not testable (no late time point; only 14 successes are still running at t=3).

## Caveats
- One holdout suite, one time point. This is a single replication, not a general result.
- O2 needs known-good rollouts of each task, like the offline C1/C2. It is the online analogue of C2.
- Successes finish fast in LIBERO, so online evaluation adds only 1–2 time points beyond the offline window.
- Matched-time AUROC rises with t for every signal (spatial accel: 0.49, 0.69, 0.82 at t = 0, 1, 2). Failures
  are easier to spot the longer an episode runs, but successes still running at late t are a selected group
  (slow successes).
