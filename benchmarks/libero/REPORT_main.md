# Failure detection for VLA policies on LIBERO: two findings (2026-11-06)

1. **Protocol finding.** Published failure-detection protocols leak episode length. On LIBERO, a success ends as soon as
   the task is solved, while a failure runs to the step limit. So "alarm at any time over the episode" rewards a score
   just for having more time to fire.
   - We reran Rao et al. 2026 (arXiv 2607.27933) end to end and **reproduced their headline**: accel TPR 0.86 at
     FPR 0.1 (published 0.85).
   - In their own harness, **random noise scores 0.26** and **an elapsed-time counter scores 1.00**.
   - Under matched exposure, accel drops to 0.38–0.65. Same-task concordance (LMC) is 0.77.
   - LMC is the only metric we tested that passes all four null controls (§1.4).
2. **Metric ablation.** Accel plus a VLM-embedding kNN to successful runs of the same task is the best combination on
   held-out data, **by a small margin**.
   - On the held-out suites it gives per-task AUROC 0.839 vs 0.802 for accel, Δ +0.037 [95% CI +0.021, +0.054].
   - This confirms the pre-registered pooled test: Δ +0.059 [97.5% +0.039, +0.077].
   - Its nearest rivals are within 0.004: accel+kNN+rt_fresh8 0.836, and kNN alone 0.835.
   - The essential ingredient is the kNN term. Accel adds robustness across suites.

Code and data: `benchmarks/libero/`. Raw numbers: `fixed_protocol.json`, `ablation.json`, `HOLDOUT_RESULT.json`.

---

## 1. Protocol finding: length leakage

### 1.1 Mechanism
| | SmolVLA (ours) | π0.5 (Rao et al. pipeline) |
|---|---|---|
| median length, success / failure (decisions) | 2–5 / 6–11 | 13 / 30 |
| success rate | 55–76% | 97.4% |

When an alarm can fire at any time over each episode's own length, failures get 2–3× more chances to fire. Any score
that drifts with time therefore separates the classes, even with no failure information in it. So does pure noise,
which simply has more chances to cross the threshold.

### 1.2 Audit of published protocols (`AUDIT_protocols.md`)
| paper | protocol | exposed? |
|---|---|---|
| Rao et al. 2026 (accel) | CUSUM over the episode's own length, conformal height from success peaks, TPR@FPR 0.1 | **yes** |
| FIPER | window sums, any-time alarm against a conformal band | **yes** (mitigated by windowing) |
| STAC | cumulative sum against a success quantile | **yes** (likely) |
| SAFE | AUROC on a common window / conformal metrics with last-value padding | AUROC no / conformal **yes** |
| FAIL-Detect | per-step conformal band, fixed horizon (simulation) | no |

### 1.3 Reproduction in Rao et al.'s own harness
- **Setup:** π0.5 × LIBERO-all, 2000 episodes, recorded and scored with their unmodified pipeline (fm-geometry
  `1cb8af4`). Results are in `results_pi05_rao/`.
- **Headline reproduced:** accel CUSUM TPR **0.84–0.86** at FPR 0.1 (published 0.85 ± 0.02).
- **Same streams, same scorer:**
  - **random noise TPR 0.27 ± 0.06**
  - **elapsed-chunk counter TPR 1.00** at realized FPR 0.09
- **SmolVLA:** random noise reaches 0.24–0.33 under the same CUSUM. Under STAC's cumulative sum it reaches 0.86–0.96.

### 1.4 Length-matched metrics, and how they fare against four null controls (`fixed_protocol.py`)
Every number uses their `cusum_online`, unmodified, with α = 0.1 and 20 calibration draws.

**Metrics:**
- **full:** the published protocol.
- **LM-TPR:** failures truncated to the pooled distribution of success lengths.
- **@W:** only episodes still running at chunk W are scored, each cut to W chunks.
- **LMC:** same-task (failure, success) pairs compared at the success's last decision. Threshold-free, with 0.5 as
  chance.

**Controls:**
- random noise
- elapsed counter
- elapsed + noise
- task-prior: a stream that is just the task's oracle failure rate, so it knows only which task is running

**π0.5 × LIBERO-all (1948 S / 52 F):**
| | full | LM-TPR | @10 | @25 | LMC |
|---|---|---|---|---|---|
| **accel** | 0.86 | 0.38 | 0.40 | 0.65 | **0.77** |
| random | 0.26 | 0.09 | 0.11 | 0.09 | 0.49 |
| elapsed | **1.00** | 0.08 | 0.00 | 0.00 | 0.50 |
| elapsed + noise | **1.00** | 0.09 | 0.09 | 0.08 | 0.45 |
| task-prior | 0.63 | **0.45** | **0.53** | 0.26 | 0.46 |

Realized FPR is 0.09–0.11 in every cell. **SmolVLA, all four suites:**
- **Random noise:**
  - full 0.27–0.30
  - LM-TPR and @W 0.08–0.12
  - LMC 0.49–0.51
- **Elapsed counter:** full 1.00, LM-TPR 0.03–0.06, @W 0.00, LMC 0.50.
- **Task-prior:** LM-TPR 0.13–0.42, LMC 0.49–0.53.

**What this shows:**
- **Matching on length fixes the length leak.** Every matched metric holds random noise at the FPR and the elapsed
  counter at 0, or at 0.5 for LMC.
- **The threshold-based matched metrics still leak task identity.** Failures cluster in a few tasks (π0.5: 17 of 52
  failures come from 2 of 40 tasks). A score that knows only the task therefore beats accel under LM-TPR and early @W.
- **Only LMC passes all four controls**, because it compares only failures and successes from the same task.
- **Rankings change.** Under the full protocol, all five SmolVLA detectors score 0.81–1.00 and are indistinguishable.
  Under LMC they spread over 0.67–0.84 on L10, GOAL and SPATIAL (0.88–1.00 on OBJECT).
- **Accel is real but oversold.** About 0.5 of its 0.86 headline TPR is not attributable to the signal.

### 1.5 Recommended protocol
- **Primary metric:** report LMC.
- **Operating-point metrics:** if you report LM-TPR@α or TPR@W, put them next to random, elapsed and task-prior rows,
  plus the number of episodes still running at each W and the median length per class.
- **Never quote full-length any-time-alarm TPR without an elapsed-counter row.**

---

## 2. Metric ablation: accel + embedding kNN (`ablation.py`)

### 2.1 Setup
Every score is length-safe by construction:
- **Window:** the mean over the suite's common window W, the first W chunks with W = the shortest success
  (L10 4, GOAL 2, SPATIAL 2, OBJECT 3).
- **Normalization:** rank-normalized within each suite, without labels.
- **Combinations:** equal-weight rank sums.

Metrics:
- **Primary, per-task AUROC:** the mean over tasks. Task identity cannot help here, which matters given §1.4.
- **Secondary, pooled AUROC.**
- **CIs:** paired bootstrap 95% CIs against published accel, stratified by suite × task (2000 resamples).

**Data:**
- **Holdout = spatial + object** (1000 episodes, 355 failures). These suites were never used to choose the candidates.
- **All four suites** also includes L10 and GOAL, the development suites that C1 was selected on, so those numbers are
  partly in-sample.

**Signals:**
- **accel:** Rao et al.'s published action acceleration.
- **kNN:** mean cosine distance from the chunk's last-layer VLM prefix embedding to its 10 nearest chunks (within ±1
  chunk index) from other successful episodes of the same task. It needs about 30 known-good rollouts per task, and no
  failure labels.
- **rt / rt_fresh8:** round-trip reconstruction error, on 10 / 8 fresh samples.
- **safe_probe:** a SAFE-style logistic probe on embeddings. It is **trained with failure labels** (5-fold).
- **maha:** Mahalanobis distance to the successful embeddings.

### 2.2 Results
| signal | holdout per-task | Δ vs accel [95% CI] | holdout pooled | all-4 per-task | all-4 pooled |
|---|---|---|---|---|---|
| **accel + kNN (C1)** | **0.839** | **+0.037 [+0.021, +0.054]** | 0.854 | 0.757 | 0.816 |
| accel + kNN + rt_fresh8 | 0.836 | +0.035 [+0.013, +0.057] | 0.848 | **0.776** | 0.819 |
| kNN | 0.835 | +0.034 [+0.001, +0.067] | 0.812 | 0.721 | 0.780 |
| accel + kNN + rt | 0.832 | +0.030 [+0.005, +0.056] | 0.849 | 0.766 | 0.819 |
| accel + kNN + safe_probe | 0.830 | +0.029 [+0.003, +0.053] | **0.882** | 0.758 | **0.844** |
| kNN + rt | 0.818 | +0.017 [−0.018, +0.053] | 0.830 | 0.763 | 0.803 |
| accel + safe_probe | 0.815 | +0.013 [−0.009, +0.035] | 0.869 | 0.736 | 0.830 |
| **accel** (published) | 0.802 | | 0.795 | 0.732 | 0.761 |
| accel + rt | 0.799 | −0.003 [−0.026, +0.024] | 0.794 | 0.751 | 0.769 |
| safe_probe | 0.795 | −0.007 [−0.048, +0.036] | 0.868 | 0.722 | 0.823 |
| accel + maha | 0.777 | −0.025 [−0.055, −0.000] | 0.795 | 0.692 | 0.741 |
| rt_fresh8 | 0.757 | −0.044 [−0.078, −0.006] | 0.725 | 0.748 | 0.709 |
| rt | 0.739 | −0.062 [−0.100, −0.020] | 0.718 | 0.722 | 0.702 |
| maha | 0.622 | −0.180 [−0.234, −0.139] | 0.693 | 0.532 | 0.616 |

Per suite (per-task AUROC):
| | L10 | GOAL | SPATIAL | OBJECT |
|---|---|---|---|---|
| accel | 0.612 | 0.711 | 0.675 | 0.929 |
| kNN | 0.524 | 0.689 | 0.678 | 0.992 |
| accel + kNN (C1) | 0.620 | 0.730 | 0.703 | 0.975 |
| accel + kNN + rt_fresh8 | 0.681 | 0.752 | 0.705 | 0.968 |

### 2.3 Reading the ablation
1. **Accel + kNN is the best combination on held-out data, by a small margin.** It ranks first on holdout per-task AUROC
   and improves on accel significantly (+0.037 [+0.021, +0.054]). This agrees with the pre-registered holdout test on
   pooled AUROC (`RESULTS_holdout.md`): 0.854 vs 0.795, Δ +0.059 [97.5% +0.039, +0.077], confirmed.
2. **"Small margin" is literal.**
   - The next two entries sit within 0.004: adding rt_fresh8 gives 0.836, and kNN alone gives 0.835.
   - Their CIs overlap C1 almost entirely.
   - Across all four suites, accel+kNN+rt_fresh8 is ahead (0.776 vs 0.757). That gain comes mainly from L10, where
     round-trip is strong. But L10 and GOAL were the selection suites.
   - The claim we can defend is that accel+kNN beats accel and is never beaten by a significant margin, not that it
     dominates.
3. **kNN is the essential ingredient, and accel makes it robust.**
   - kNN alone is excellent on OBJECT (0.992) and weak on L10 (0.524).
   - Accel alone is the reverse in relative terms.
   - The sum is never the worst of the two on any suite, and it is significantly above accel in every pool. So is
     accel+kNN+rt_fresh8, which adds a third signal and costs extra sampling.
   - Round-trip error alone is worse than accel on held-out data (−0.062), and adding it to accel does nothing (−0.003).
4. **Pooled AUROC flatters supervised probes, which ties back to §1.**
   - safe_probe has the highest holdout pooled AUROC (0.868, or 0.882 with accel+kNN) but gains nothing per task
     (0.795).
   - It learns which tasks are hard, which is the task-identity effect behind the task-prior control in §1.4.
   - It also needs failure labels. kNN needs only successes.

### 2.4 Caveats
- **Only two held-out suites:** every LIBERO suite has now been used, and further confirmation needs a new policy or
  benchmark.
- **Unequal requirements:** kNN needs known-good rollouts for every deployed task. Published accel needs none.
- **Reimplemented baselines:** safe_probe and maha are family-level reimplementations on our embeddings, not the
  published code.
- **Short windows (2–4 chunks):** the comparison is about early detection only.

---

## Reproduce
```
cd benchmarks/libero
python fixed_protocol.py --repo <fm-geometry @1cb8af4>   # §1.4 -> fixed_protocol.json  (~2 min)
python ablation.py                                       # §2   -> ablation.json        (~5 min)
python holdout_test.py                                   # pre-registered C1/C2 test -> HOLDOUT_RESULT.json
# π0.5 rerun and protocol audit: REPORT_length_leakage.md "Reproduce"
```
