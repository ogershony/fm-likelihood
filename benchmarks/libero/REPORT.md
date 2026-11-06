# Failure detection for VLA policies on LIBERO: full report (2026-11-06)

This report covers the whole LIBERO line of work: the search for a better failure detector, its confirmations, and the
pivot to a methodological result. That result is that the published evaluation protocols leak episode length, and we
propose a fix. Detailed write-ups are linked in each section. Everything here is in `benchmarks/libero/`.

## Summary
1. **Detectors.** A new detector, round-trip error, beat our own acceleration signal on libero_10 but **lost to the
   published acceleration signal** (Rao et al. 2026, arXiv 2607.27933) on a pre-registered libero_goal test.
   **Combining published accel with a VLM-embedding kNN** to successful runs of the same task **was confirmed** on two
   held-out suites (AUROC 0.854 vs 0.795) and, in an online variant, on one late time window.
   These are modest gains, and they need known-good rollouts for each task.
2. **Protocol flaw.** LIBERO successes stop when the task is solved, while failures run to the step limit. The published
   "alarm at any time over the episode" protocols therefore reward any score that grows with time.
   - We reran Rao et al.'s pipeline end to end on π0.5 and **reproduced their headline**: Accel TPR 0.86 at FPR 0.1
     (published 0.85).
   - On their own streams and in their own harness, **random noise scores 0.26** and **an elapsed-time counter scores
     1.00**.
   - 4 of the 5 papers audited have at least one headline metric exposed to this.
3. **Fix.** We compare failures and successes at **matched exposure**.
   - This report adds a third length-matched metric, matched-time CUSUM@W (§5), next to LMC and LM-TPR.
   - All three pass the random and elapsed-time nulls.
   - **New finding: only LMC is also immune to task identity.** A score that knows nothing but which task is running
     (task-prior control) reaches **0.45 on LM-TPR** and **0.53 at @W** on π0.5, more than accel itself (0.38 / 0.40).
     That is because failures cluster in a few tasks: 17 of 52 failures come from 2 of 40 tasks.
   - **Recommendation:** use LMC as the primary metric, and report the threshold metrics only next to a task-prior
     control.

## 1. Setup
- **Policies.**
  - SmolVLA (`smolvla_libero`) on all four LIBERO suites, recorded by us.
  - π0.5 on LIBERO-all (2000 episodes, 97.4% success), recorded with Rao et al.'s own pipeline (§4).
- **Episodes.** SmolVLA decides in 50-step chunks. Successes end in a median of 2–5 chunks, and failures run to the
  limit (median 6–11).
- **Data splits.**
  - libero_10 initial states 0–19 were used for exploration and 20–49 for confirmation.
  - libero_goal was a pre-registered confirmation.
  - libero_spatial and libero_object were the holdout.
  - **Every LIBERO suite has now been used for confirmation, under both the offline and the online protocol.** Further
    confirmatory claims need a new policy or benchmark.
- **Class balance.** Every evaluation cell has at least 20% of each class (goal 24% failures, spatial 40%, object 31%).
  The π0.5 cell is an exception: it has 2.6% failures, which is Rao et al.'s setting, and it is used only for the
  protocol analysis.

## 2. Detector search (offline AUROC over a common window)
| stage | result | write-up |
|---|---|---|
| libero_10 confirm (inits 20–49, 300 eps) | round-trip error `sig_rt_euler10` 0.819 vs our accel 0.695, Δ +0.124 [+0.057, +0.189]: **confirmed vs our accel** | `results_signals_confirm/SUMMARY.md` |
| same, vs published accel | exploratory Δ +0.041 [−0.033, +0.114]: not established | |
| libero_goal pre-registered (450 eps, W=2) | rt 0.620 vs published accel 0.715, Δ −0.095 [97.5% −0.176, −0.018]: **significantly worse**; addendum A variants not confirmed | `results_goal_confirm/RESULT.md` |
| holdout spatial+object (1000 eps) | **C1** = rank(pub accel) + rank(embedding kNN, k=10): 0.854 vs 0.795, Δ +0.059 [+0.039, +0.077]: **confirmed**; C2 (+rt_fresh8) per-task Δ +0.052 [+0.020, +0.077]: **confirmed** | `RESULTS_holdout.md` |
| online matched-time (spatial, t=2) | **O2** = r(rt) + r(accel) + r(emb kNN): 0.873 vs 0.824, Δ +0.049 [+0.014, +0.088]: **confirmed**; state-kNN and label-free rt+accel not confirmed | `RESULTS_online.md` |

**Dead ends:**
- −log p (0.57)
- instruction counterfactual PMI and margin (the true instruction always ranks top)
- step doubling (0.68)
- noise sensitivity (0.47)
- DVAC (0.69)
- rounds 3–4 (fixed-noise coherence, perturbation sensitivity, tracking surprise, stagnation and gripper features,
  action-space kNN): none beat C1 on either development suite

The common window is tiny (W = 2–4 chunks), and every detector plateaus around AUROC 0.77.

**A leakage gotcha we hit ourselves:** any score at chunk c that uses chunk c+1 leaks the label through episode length,
because the shortest successes have no chunk W. Masking c ≥ W−1 fixed it. Without the mask, one signal's apparent gain
went from −0.033 to +0.066.

## 3. Length leakage in published protocols
Full write-up: `REPORT_length_leakage.md`. Audit table: `AUDIT_protocols.md`.

- **Mechanism.** Any-time alarm over each episode's own length, with failures 2–3× longer than successes, means any score
  that drifts with time, or simply has more chances to fire, separates the classes.
- **Audit.** These protocols are exposed:
  - Rao et al. accel CUSUM
  - FIPER (window sums, any-time alarm)
  - STAC (cumulative sum)
  - SAFE's conformal metrics on LIBERO

  SAFE's AUROC (common window) and FAIL-Detect in simulation (fixed horizon) are not.
- **Replication on SmolVLA.** Under Rao et al.'s CUSUM at nominal FPR 0.10:
  - Random noise gets TPR 0.24–0.33 (0.08–0.11 on a common window).
  - STAC's cumulative sum gives random noise 0.86–0.96.
  - Simulated at Rao et al.'s stated lengths: 0.21–0.57.

## 4. Rerun of Rao et al.'s pipeline (π0.5 × LIBERO-all)
- **Reproduction.** Recording, `geometry.py` and `failure_detection.py score` all ran unmodified at fm-geometry commit
  `1cb8af4`. Accel CUSUM TPR 0.84–0.86 (published 0.85 ± 0.02); success rate 97.4% (published 96.3%).
- **Controls in their harness:** random noise 0.27 ± 0.06; elapsed counter 1.00 at realized FPR 0.09.
- **Blockers we had to work around:**
  - The gated PaliGemma tokenizer needs HF access (since resolved).
  - lerobot is pinned to 0.5.2, which was never released, so we used 0.6.1.
  - `cli/profile.py` shadows the stdlib module (worked around with `rao_launch.py`).
  - Their FD task names include the initial state, so we group by instruction.

## 5. Length-matched evaluation, and the fixed-protocol table (new)
Earlier report: `REPORT_length_leakage.md` §6 (LMC, LM-TPR). New today: `fixed_protocol.py` → `fixed_protocol.json`.
Every number below uses Rao et al.'s `cusum_online`, unmodified, with α = 0.1, 20 calibration draws, and 50 held-out
calibration successes.

**Metrics:**
- **full:** full-length CUSUM TPR at realized FPR. This is the published protocol, and it is length-leaky.
- **LM-TPR:** each failure is truncated at a length drawn from the pooled distribution of success lengths.
- **LMC:** for each same-task (failure, success) pair, compare the CUSUM statistic at the success's last decision.
  P(failure > success), with ties counted as ½.
- **@W (new), matched-time CUSUM.** At deadline W:
  - Only episodes of either class still running at chunk W are included, each cut to its first W chunks.
  - Calibration uses held-out surviving successes (min(50, n/2)).
  - W is set at the 25th, 50th, 75th and 90th percentiles of success length. It is omitted when fewer than 10
    calibration successes or 5 failures survive.

**Controls:**
- random (10 seeds)
- elapsed counter
- elapsed + N(0, 3²)
- **task-prior (new):** each episode's stream is its task's oracle failure rate plus a small jitter. It carries no
  information beyond which task is running.

### π0.5 × LIBERO-all (Rao et al.'s streams; 1948 S / 52 F; median length 13 / 30)
TPR@FPR. Episodes still running at W, successes / failures: @10 1563/52, @13 1126/52, @18 521/52, @25 233/52.
| detector | full | LM-TPR | LMC | @10 | @13 | @18 | @25 |
|---|---|---|---|---|---|---|---|
| **accel** | 0.86@0.09 | 0.38@0.09 | **0.77** | 0.40@0.10 | 0.39@0.09 | 0.60@0.11 | 0.65@0.10 |
| random | 0.26@0.10 | 0.09@0.10 | 0.49 | 0.11@0.10 | 0.10@0.10 | 0.09@0.10 | 0.09@0.09 |
| elapsed | **1.00**@0.09 | 0.08@0.09 | 0.50 | 0.00@0.00 | 0.00@0.00 | 0.00@0.00 | 0.00@0.00 |
| elapsed + noise | **1.00**@0.11 | 0.09@0.11 | 0.45 | 0.09@0.11 | 0.11@0.09 | 0.06@0.08 | 0.08@0.11 |
| **task-prior** | 0.63@0.10 | **0.45**@0.10 | 0.46 | **0.53**@0.09 | 0.52@0.09 | 0.42@0.11 | 0.26@0.11 |

### SmolVLA × LIBERO (TPR@FPR, LMC)
| suite (S/F; W) | detector | full | LM-TPR | LMC | @W (low → high) |
|---|---|---|---|---|---|
| L10 (110/90; @5, @6) | accel | 0.89@0.08 | 0.40@0.08 | 0.83 | 0.41, 0.26 |
| | rt | 0.94@0.09 | 0.49@0.09 | 0.75 | 0.46, 0.37 |
| | safe_probe | 0.94@0.10 | 0.54@0.10 | 0.83 | 0.57, 0.52 |
| | ood_knn | 0.93@0.11 | 0.29@0.11 | 0.70 | 0.23, 0.26 |
| | fiper | 0.94@0.10 | 0.32@0.10 | 0.84 | 0.29, 0.16 |
| | task-prior | 0.55@0.11 | 0.33@0.11 | 0.53 | 0.28, 0.25 |
| | random | 0.28@0.10 | 0.11@0.10 | 0.50 | 0.10, 0.08 |
| GOAL (344/106; @2, @3, @4) | accel | 0.89@0.10 | 0.45@0.10 | 0.83 | 0.37, 0.54, 0.68 |
| | rt | 0.89@0.09 | 0.32@0.09 | 0.72 | 0.31, 0.54, 0.42 |
| | safe_probe | 0.97@0.10 | 0.44@0.10 | 0.74 | 0.43, 0.46, 0.41 |
| | ood_knn | 0.98@0.10 | 0.43@0.10 | 0.77 | 0.46, 0.62, 0.56 |
| | fiper | 0.81@0.08 | 0.25@0.08 | 0.77 | 0.38, 0.36, 0.49 |
| | task-prior | 0.55@0.10 | 0.13@0.10 | 0.51 | 0.27, 0.30, 0.12 |
| | random | 0.28@0.09 | 0.08@0.09 | 0.50 | 0.09, 0.09, 0.12 |
| SPATIAL (299/201; @2, @3) | accel | 0.97@0.10 | 0.52@0.10 | 0.74 | 0.35, 0.68 |
| | rt | 0.98@0.11 | 0.28@0.11 | 0.67 | 0.17, 0.34 |
| | safe_probe | 1.00@0.10 | 0.62@0.10 | 0.74 | 0.45, 0.72 |
| | ood_knn | 0.91@0.10 | 0.57@0.10 | 0.77 | 0.43, 0.73 |
| | fiper | 0.89@0.10 | 0.52@0.10 | 0.78 | 0.37, 0.63 |
| | task-prior | 0.60@0.09 | 0.42@0.09 | 0.51 | 0.42, 0.34 |
| | random | 0.30@0.10 | 0.10@0.10 | 0.49 | 0.11, 0.11 |
| OBJECT (346/154; @3) | accel | 0.89@0.10 | 0.83@0.10 | 0.91 | 0.83 |
| | rt | 0.89@0.09 | 0.67@0.09 | 0.88 | 0.68 |
| | safe_probe | 1.00@0.11 | 0.99@0.11 | 1.00 | 0.98 |
| | ood_knn | 1.00@0.08 | 0.94@0.08 | 0.99 | 1.00 |
| | fiper | 0.97@0.11 | 0.84@0.11 | 0.96 | 0.83 |
| | task-prior | 0.42@0.11 | 0.21@0.11 | 0.49 | 0.21 |
| | random | 0.27@0.10 | 0.11@0.10 | 0.51 | 0.11 |

In every SmolVLA suite, elapsed scores 1.00 full / 0.03–0.06 LM-TPR / 0.50 LMC / 0.00 at every W. Elapsed + noise scores
0.70–0.96 full, 0.09–0.14 LM-TPR, 0.50–0.54 LMC and 0.05–0.18 at W. Full rows are in `fixed_protocol.json`.

### What the table shows
1. **All three matched metrics pass the length nulls.**
   - Random noise sits at the realized FPR (0.08–0.12) under LM-TPR and @W, and at 0.49–0.51 under LMC.
   - The elapsed counter scores exactly 0 at @W (identical streams cannot exceed their own calibrated height) and 0.50
     under LMC.
   - Under the full-length protocol, both nulls look like detectors (random 0.26–0.30, elapsed 1.00).
2. **The threshold metrics are not immune to task identity; LMC is.**
   - Task-prior scores 0.13–0.45 under LM-TPR and up to 0.53 at @W, against a null of about 0.10.
   - It scores 0.46–0.53 under LMC, because LMC compares only pairs from the same task.
   - On π0.5 this is decisive: task-prior beats accel under LM-TPR (0.45 vs 0.38) and at early W (0.53 vs 0.40). The
     cause is failure concentration (17 of 52 failures in 2 of 40 tasks).
   - So accel's threshold-metric numbers on π0.5 cannot be separated from "this task is hard". Only its LMC (0.77 vs 0.46
     for task-prior) is clean evidence of a within-task signal.
   - Caveat: task-prior is an oracle (in-sample failure rates). A real detector can reach it only through task-dependent
     score scale, but accel and the embedding-based detectors plausibly do.
3. **@W rises with W for good detectors, while task-prior falls.**
   - Survivors at late W come mostly from hard tasks in both classes, so task identity stops helping (π0.5 task-prior
     0.53 → 0.26), while accel rises (0.40 → 0.65).
   - So late-W TPR is the cleaner threshold number. But it is measured on a selected population (slow successes) and
     cannot be compared across W.
4. **Rankings change.**
   - Under the full-length protocol, all five SmolVLA detectors score 0.81–1.00 and are nearly indistinguishable.
   - Under LMC:
     - fiper/accel/safe_probe lead on L10 (0.83–0.84)
     - accel leads on GOAL (0.83)
     - ood_knn/fiper lead on SPATIAL (0.77–0.78)
     - safe_probe/ood_knn lead on OBJECT (0.99–1.00)
   - Round-trip error is last or second to last everywhere under LMC (0.67–0.88), although it ties at full length.
5. **Accel is a real signal but much weaker than published.** On π0.5, about 0.5 of its 0.86 headline TPR is not
   attributable to the signal: LM-TPR 0.38, @W 0.40–0.65. LMC 0.77 is the honest threshold-free summary.

## 6. Recommendations for reporting
- **Primary metric:** LMC. It is threshold-free, compares same-task pairs at matched exposure, and passes all four
  controls (random, elapsed, elapsed + noise, task-prior).
- **Operating-point metrics:** LM-TPR@α and matched-time TPR@W at a few W. Always report them next to the random,
  elapsed and **task-prior** rows, plus the number of episodes still running at each W and the median success and
  failure lengths.
- **Never quote full-length any-time-alarm TPR without an elapsed-counter row.** If elapsed scores about 1.0, the protocol
  is not measuring detection.
- **Scope limit:** once every success has ended, there is nothing left to compare a failure against. Matched metrics
  measure early detection (within the time successes take). Claiming value from late detection needs a benchmark
  without early termination.

## 7. Caveats
- **Small failure set:** π0.5 has 52 failures, concentrated in a few tasks. SmolVLA has 90–201 per suite.
- **Approximate baselines:** the SmolVLA safe_probe, ood_knn and fiper are family-level reimplementations on our
  features, not the published code. Accel matches the paper's formula.
- **Short windows:** SmolVLA windows are very short (median success length 2–5 chunks), so @W has 1–3 usable deadlines.
- **No CIs for the new table:** it reports means over calibration draws. LMC differences of a few hundredths are within
  noise.
- **No confirmatory tests here:** every suite has already been used for confirmation. §5 is exploratory and
  methodological.

## 8. Next steps
1. Score Rao et al.'s other Table 2 baselines (ACE, STAC, FIPER, SAFE) on π0.5 under LMC. This needs re-recording with
   `--record-context`.
2. Collect more π0.5 failures (more episodes per task, or harder initial states), so that LMC and per-task analyses have
   power.
3. Add a second benchmark with longer horizons, or with early termination disabled, to test late detection and show the
   effect isn't specific to LIBERO.
4. Use a new policy or benchmark for any further confirmatory detector claim, such as C1 or O2.

## Reproduce
```
cd benchmarks/libero
python fixed_protocol.py --repo <fm-geometry checkout @1cb8af4>   # §5 -> fixed_protocol.json
python bias_free_eval.py --repo <fm-geometry checkout>            # LMC / LM-TPR on SmolVLA -> bias_free_eval.json
# §2–4: see REPORT_length_leakage.md "Reproduce", RESULTS_holdout.md, RESULTS_online.md
```
