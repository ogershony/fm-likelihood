# Length leakage in published failure-detection protocols for VLA policies

Draft for review, 2026-11-06. All numbers below were produced in this session. Each one points to the script
that regenerates it.

## TL;DR
- On LIBERO, successful episodes end as soon as the task is solved, while failures run to the step limit.
  Detection protocols that score each episode over its own full length, with an "alarm at any time" rule,
  therefore give failures 2–3× more chances to raise an alarm.
- **We reran Rao et al. 2026's (arXiv 2607.27933) own pipeline end to end on π0.5 × LIBERO-all (§3e).**
  - Recording, `geometry.py`, and `failure_detection.py score` all ran unmodified, on 2000 episodes.
  - **It reproduces their headline:** Accel CUSUM TPR **0.84–0.86** at FPR 0.1 (published 0.85 ± 0.02); success rate 97.4%
    (published 96.3%).
- **On their own scored streams, in their own harness:**
  - random noise reaches **TPR 0.27 ± 0.06**;
  - an elapsed-chunk counter reaches **TPR 1.00** at realized FPR 0.09.
- **With failures and successes compared at matched length (§6), on the same streams:**
  - Accel: LM-TPR **0.38** (noise 0.09, elapsed 0.08) and LMC **0.77** (noise 0.50, elapsed 0.50).
  - Accel is a real signal. Roughly 0.5 of its 0.85 headline TPR is not attributable to it.
- **The same pattern holds on SmolVLA × LIBERO (§3a):** random noise gets TPR 0.29–0.31 under their harness.
- **Of the 5 papers audited, 4 have at least one headline metric exposed to this.** FAIL-Detect (simulation) and SAFE's AUROC
  use a common window and are not.

## 1. The mechanism
- **Per-chunk score:** let s_t be the detector's score at decision t.
- **Episode-level alarm rule:** an episode raises an alarm if any of its statistics crosses a threshold η, where η is
  calibrated on successful episodes (for example, the CUSUM peak max_t S_t).
- **The leak:** if failures have more decisions than successes, the maximum of any noisy statistic tends to be larger
  for them, even when the score carries no information. Calibrating η on successes (short) fixes the false-positive
  rate on successes, but failures (long) cross η more often purely because they run longer.
- **Elapsed time:** a statistic that drifts with time does even better.
  - A plain timer (constant score) does not alarm under CUSUM, because its σ is 0 and so its slack k is 0.
  - Any score that rises with elapsed time does alarm.
- **Fix:** compare episodes over the same horizon, using either a common window or matched-time comparisons (only
  episodes still running at t, scored on data ≤ t). Then report a noise floor and an elapsed-time control alongside
  every method.

## 2. Protocol audit (papers and public code)
| Paper | Episode score / alarm | Success episodes shorter? | Length leakage |
|---|---|---|---|
| Rao et al. 2026, accel (2607.27933) | CUSUM over each episode's own length, conformal on success peaks (M=50), TPR@FPR 0.1 | Yes, stated: "successes ~15.5 decisions while failures run to 28–52" (repo docs/method.md §4) | **Exposed** |
| FIPER (2510.09459) | Window sums vs functional CP band, alarm at any t; window w chosen on test TWA | Yes (variable episode_lengths; paper notes cumulative scores flag failures "primarily due to their greater length") | **Exposed** (mitigated by windowing) |
| STAC / Sentinel (2410.04640) | Cumulative sum vs constant success quantile | Early termination allowed by the problem statement; not confirmed for their sims | **Likely exposed** |
| SAFE (2506.09937) | AUROC: max over the first `task_min_step` (common window). CP metrics: last-value padding, alarm at any t | Yes, LIBERO (App. B.5) | AUROC **safe**; CP/Bal-Acc on LIBERO **exposed** |
| FAIL-Detect (2503.08558) | Per-step CP band, alarm at any t | Fixed horizon in sim (inferred from code) | **Safe** (sim); unclear (hardware) |

The audit was done by reading the arXiv HTML and grepping the public repos (cloned to the session scratchpad). Each row is
the paper's evaluation as written and coded, not a judgment of the method.

Rao et al.'s own code flags the issue in its diagnostics. `cusum.py` reports a "[B] length confound" and a survival-conditioned
early-window AUROC "[D]", and calls [D] and [E] the honest claims. However, the headline table and the README report [E], the
any-time CUSUM, without a noise floor.

## 3. Verification

### 3a. Their scoring code on our rollouts (`verify_with_rao_code.py`)
- **Setup:**
  - Policy: SmolVLA (`lerobot/smolvla_libero`), 4 LIBERO suites, 1650 episodes.
  - Stream: one value per executed chunk.
  - Harness: `fmaccel.detection.cusum.analyze_key` with `_draw_cusum_calib(n=50, n_draws=20)`, exactly as their
    `failure_detection.py` calls it (α=0.1, k=0.25σ).
- **Common window:** "@W" truncates every episode to the first W chunks, where W is the length of the shortest success.

| suite (median chunks succ/fail) | accel | accel @W | random | random @W |
|---|---|---|---|---|
| libero_10 (5 / 11) | 0.93 @0.13 | 0.53 @0.12 | **0.31** @0.10 | 0.11 @0.11 |
| libero_goal (2 / 6) | 0.90 @0.11 | 0.38 @0.10 | **0.29** @0.09 | 0.12 @0.10 |
| libero_spatial (3 / 6) | 0.97 @0.09 | 0.33 @0.08 | **0.29** @0.10 | 0.13 @0.10 |
| libero_object (3 / 6) | 0.89 @0.10 | 0.83 @0.10 | **0.30** @0.12 | 0.14 @0.11 |
Entries: CUSUM TPR @ realized out-of-sample FPR (mean over 20 calibration draws).

Elapsed-time controls, same harness:
- **score = chunk index:** TPR **1.00** @ FPR 0.04–0.06 on all 4 suites.
- **score = chunk index + N(0, 3²):** TPR 0.67–0.96 @ FPR 0.09–0.10.

Accel itself rises with time in failing episodes (Spearman with chunk index +0.16 to +0.56; in successes −0.10 to +0.26).
That drift is part of why it does well under a full-length CUSUM. Some of it is legitimate, because a stalled robot can look
abnormal, but the protocol cannot tell that apart from elapsed time.

### 3b. Independent reimplementation agrees (`published_protocols.py`)
- My own implementation of their CUSUM protocol (50 random calibration splits) gives:
  - random-noise TPR 0.24–0.33 at full length, 0.08–0.11 at @W;
  - accel 0.88–0.98 → 0.35–0.80.
- These match 3a within calibration noise.
- Same script, STAC-style cumulative sum: random-noise TPR 0.86–0.96; a constant timer reaches TPR 1.00.
- AUROC variants (`rescore.py`): whole-episode max gives random noise 0.67–0.71; whole-episode sum gives 0.95–0.98.

### 3c. At Rao et al.'s episode lengths (`sim_rao_lengths.py`, their `cusum_online`, unmodified)
- **Setup:** synthetic noise episodes with their documented length regime: 350 successes with lengths ~N(μ, 4), 150 failures with lengths
  uniform in the failure range; 50 successes held out for calibration. 200 repetitions.

| success length μ | failures 28 | failures 28–52 | failures 52 |
|---|---|---|---|
| 15.5 | 0.21–0.22 | 0.30–0.32 | 0.37–0.41 |
| 10 | 0.32–0.34 | 0.42–0.48 | 0.53–0.57 |
Entries: random-noise TPR at realized FPR 0.09–0.11. Ranges cover iid and AR(1) noise (ρ = 0.5, 0.8); autocorrelation changes
the floor by ≤ 0.06.

**Caveat:** this uses their stated mean success length with an assumed spread. Their real length distribution is not
published, so this estimates their noise floor rather than measuring it.

### 3e. Rerun of Rao et al.'s pipeline on π0.5 × LIBERO-all (`results_pi05_rao/`)
**Setup.**
- Code: fm-geometry `1cb8af4`, unmodified, launched through `rao_launch.py` (see §5).
- Checkpoint: `lerobot/pi05_libero_finetuned_v044`; 10 denoising steps; 10 executed actions per decision (their settings).
- Data: 4 suites × 10 tasks × 50 episodes = 2000 episodes. They were recorded with `cli/eval.py --record-fm`, sharded over two
  Antioch sessions (tasks 0–4 and 5–9), and merged with their `sharding.merge_eval_info` and `merge_fm_manifests`.
- Scoring:
  - `cli/geometry.py`;
  - then `experiments/failure_detection.py score --detectors accel,straightness --repeats 5`, with their defaults (M = 50
    held-out successes, 20 calibration draws, α = 0.1, k = 0.25σ);
  - then the controls (`rao_controls.py`), which read their scorer's output with their own `load_episodes`.

**Reproduction of their numbers:**
| | published | rerun |
|---|---|---|
| success rate | 96.3% | 97.4% (1948 / 2000) |
| Accel CUSUM TPR @ FPR 0.1 (5 repeats) | 0.85 ± 0.02 | 0.841 / 0.862 / 0.851 / 0.863 / 0.845 (realized FPR 0.08–0.11) |
| Straightness | 0.78 ± 0.02 | 0.80–0.82 |
| median detection lead | 19 chunks | 16 chunks |
Lengths: successes have median 13 decisions; failures have median 30 (range up to 52). This matches their documented ~15.5 vs 28–52.

**Controls on their accel streams** (repeat_00; random noise over 10 seeds, mean ± sd):
| cell (fail / succ) | detector | full-length CUSUM TPR @ FPR | LM-TPR @ FPR | LMC |
|---|---|---|---|---|
| LIBERO-all (52 / 1948) | accel | **0.86** @ 0.10 | **0.38** @ 0.10 | **0.77** |
| | random | 0.27 ± 0.06 @ 0.10 | 0.09 ± 0.03 | 0.50 ± 0.05 |
| | elapsed | **1.00** @ 0.09 | 0.08 @ 0.09 | 0.500 |
| | elapsed + N(0, 3²) | 1.00 @ 0.11 | 0.09 @ 0.11 | 0.45 |
| libero_10 (18 / 482) | accel | 0.60 @ 0.11 | 0.35 | 0.71 |
| | random | 0.22 ± 0.08 | 0.10 ± 0.07 | 0.50 ± 0.03 |
| libero_goal (16 / 484) | accel | 0.92 @ 0.09 | 0.35 | 0.83 |
| | random | 0.35 ± 0.08 | 0.12 ± 0.06 | 0.55 ± 0.07 |
| libero_spatial (14 / 486) | accel | 1.00 @ 0.10 | 0.55 | 0.76 |
| | random | 0.31 ± 0.13 | 0.07 ± 0.05 | 0.51 ± 0.05 |
The elapsed counter scores TPR 1.00 under full-length CUSUM in every suite. libero_object has only 4 failures and is not scored
on its own.

**Reading.**
- Under their protocol, a score with no information about the robot gets TPR ≈ 0.27, and a clock gets 1.00.
- Under length matching, accel keeps clear signal: LMC 0.77 is about 5.7 noise-sd above 0.5, and LM-TPR 0.38 is about
  4× the noise floor.
- Its early-detection rate at a 10% false-alarm rate is about 0.38, not 0.85.

**Limitations.**
- Only 52 failures, so the per-suite numbers are noisy (see the random-noise sd).
- The checkpoint is the public LeRobot fine-tune, not the authors' own (their success rate is close: 96.3% vs 97.4%).
- lerobot 0.6.1 was used instead of the repo's unreleased 0.5.2 pin.
- Their scorer names tasks by instruction + initial state. For LMC we group by instruction (`rao_controls.py`); this does not
  affect their CUSUM numbers.

### 3d. Method rankings change with the protocol (`rescore.py`)
- **Setup:** seven detector families, reimplemented on SmolVLA features:
  - accel, round-trip error and action-sample spread;
  - a SAFE-style probe and FIPER-style OOD/kNN detectors on the VLM prefix embedding.
- **Ranking agreement:** Kendall τ between each protocol's ranking and the matched-time ranking is 0.33–0.90 for the leaky
  protocols and 0.71–1.00 for the common window.
- **Example:** on libero_spatial, round-trip error ties accel under full-length CUSUM (0.98 vs 0.98) but scores half of it
  under @W (0.18 vs 0.35).

These detectors are family-level reimplementations, not the published code. They are used only to show that rankings can
move, not to rank the published methods.

## 4. What this does and does not show
**Shows**
- Rao et al.'s pipeline reproduces their π0.5 headline (Accel TPR 0.85). On the same streams, the same harness gives random
  noise TPR 0.27 and an elapsed-time counter 1.00 (§3e).
- Rao et al.'s scoring harness, run unmodified on early-terminating LIBERO rollouts, gives a non-informative detector about
  3× its nominal TPR, and an elapsed-time counter a perfect score.
- At their documented lengths, the expected noise floor for their headline metric is about 0.2–0.4 TPR.
- Several other published protocols share the same structure.

**Does not show**
- **It does not show that accel or any other method is useless.** Accel stays well above the noise floor on a common window,
  and under length matching on π0.5 (§3e).
- **It does not show how the other π0.5 Table 2 baselines change.** Only Accel and Straightness were rescored (§7).
- **It does not show that comparisons in those papers are wrong.** Every method there is scored under the same harness, so they
  share the advantage. The rankings could still move, as in 3d, but this has not been measured on their setups.

## 5. Deviations and caveats
- **Policy:** SmolVLA, not their π0.5. Chunks are executed 50 steps at a time, so our episodes are 2–11 decisions long versus
  their 15–52. The leakage grows with the length gap, which is why 3c simulates their lengths.
- **Accel scaling:** our accel stream is `sig_accel_pub_real`, their Eq. 11 prefix accel (p = K−2) on the real action
  dims. Their run-pooled per-dimension std normalization is not applied. CUSUM is scale-invariant (μ0, σ and η all come from the
  calibration set), so this does not affect TPR or FPR.
- **lerobot version:** the repo pins `lerobot==0.5.2`, a version that was never released (PyPI and GitHub stop at 0.5.1).
  0.5.1 lacks the APIs the repo imports (`lerobot.envs.make_env`). lerobot 0.6.1 provides all of them, and its π0.5
  `sample_actions`/`denoise_step` signatures match their recording hooks, so 0.6.1 is what a π0.5 rerun would use.
- **Launcher shim:** `cli/profile.py` in their repo shadows Python's stdlib `profile` module, which torch 2.10 imports, so their
  scripts crash on import as shipped. `rao_launch.py` runs their scripts unmodified with `cli/` moved to the end of `sys.path`.
- **Data reuse:** the same 1650 episodes were used earlier in this project for detector development. That does not matter for
  this analysis: the protocols, controls and accel formula were all fixed by the published papers and code, not tuned here.

## 6. Proposed bias-free protocol: length-matched evaluation (`bias_free_eval.py`)
**Principle:** compare a failure and a success only at matched exposure, meaning the same number of decisions, using the
detector's causal statistic (data ≤ t). The protocol must pass two null controls by construction: random noise, and an
elapsed-time counter.

**LMC (length-matched concordance), threshold-free, replaces AUROC.**
- For every same-task pair (failure f, success s), evaluate the detector's statistic Z_t at t = L_s − 1 (the success's last
  decision) in both episodes.
- LMC = P(Z_f > Z_s), with ties counted as ½.
- Failures run to the limit, so f is always observed at that t. Both sides therefore have identical exposure, and any score
  that depends only on t scores exactly 0.5.
- Z is either the CUSUM path S_t (μ0 and k from calibration successes) or the running mean.

**LM-TPR@α, a drop-in for any alarm/conformal harness (here Rao et al.'s `cusum_online`, unmodified).**
- Truncate each failure at a length drawn from the **pooled** length distribution of the evaluation successes, so that length is
  independent of the label.
- Then calibrate on M = 50 held-out successes and report TPR at realized FPR.
- Under the null, E[TPR] = realized FPR.
- Per-task length matching is **not** sufficient. Hard tasks have both more failures and longer successes, so elapsed time
  still carries task identity: the elapsed counter scores TPR 0.15 at FPR 0.05 on libero_spatial.

**Null validation** (4 suites; random noise averaged over 10 seeds):
| control | full-length CUSUM TPR @ FPR | LM-TPR @ FPR | LMC |
|---|---|---|---|
| random noise | 0.26–0.30 @ 0.10 | **0.08–0.11 @ 0.10** (sd 0.02) | **0.49–0.50** (sd 0.03) |
| elapsed counter | 1.00 @ 0.04–0.06 | **0.03–0.06 @ 0.04–0.06** | **0.500** |
| elapsed + N(0, 3²) | 0.66–0.99 @ 0.09–0.12 | 0.08–0.15 @ 0.09–0.12 | 0.46–0.56 |

**Rejected candidate.** "BeatTimer" counted the fraction of failures that alarm before the timer rule (episode outlasts the
(1−α) success-length quantile). It **fails the null**: elapsed + noise scores 0.29 on libero_10, because exposure is not
matched before the timer either. This is dropped.

**Real detectors under length matching** (LMC with the CUSUM statistic / LM-TPR at FPR ≈ 0.1):
| detector | libero_10 | libero_goal | libero_spatial | libero_object |
|---|---|---|---|---|
| accel | 0.83 / 0.40 | 0.83 / 0.45 | 0.74 / 0.52 | 0.91 / 0.83 |
| round-trip | 0.75 / 0.49 | 0.72 / 0.32 | 0.67 / 0.28 | 0.88 / 0.67 |
| SAFE-style probe | 0.83 / 0.54 | 0.74 / 0.44 | 0.74 / 0.62 | 1.00 / 0.99 |
| embedding kNN | 0.70 / 0.29 | 0.77 / 0.43 | 0.77 / 0.57 | 0.99 / 0.94 |
| FIPER-style | 0.84 / 0.32 | 0.77 / 0.25 | 0.78 / 0.52 | 0.96 / 0.84 |
Under full-length CUSUM the same detectors all score 0.81–1.00.

**What it cannot do.** Once every success has ended, there is no negative left to compare against. Detecting a failure late
(after the success-length support) can then only be judged against the clock, and the clock is itself a valid detector there
("this is taking too long"). The protocol therefore measures early detection, within the time successes take, which is the
regime where a monitor adds value over a timer. A method claiming late-detection value would need a benchmark where successes
and failures have overlapping lengths, for example by disabling early termination and recording the success time.

**Recommended reporting:** LMC and LM-TPR@α, plus the random and elapsed-time controls for every table, and the median
success/failure lengths.

## 7. Open items
1. **π0.5 rerun: done (§3e).** Possible follow-ups:
   - Score the other Table 2 baselines (ACE, STAC, FIPER, SAFE, …) under LMC / LM-TPR. This needs their capture stages
     (`fd_gpu_stages.sh`, with `--record-context` at recording time), so the recording would have to be redone with context.
   - Collect more failures, for example with more episodes per task or harder initial states. 52 failures is small.
2. **Fixed protocol, same harness: done (`fixed_protocol.py`, REPORT.md §5).** Adds matched-time CUSUM@W and a task-prior control; LM-TPR and @W leak task identity (π0.5 task-prior 0.45 / 0.53 > accel 0.38 / 0.40), LMC does not. Original item: report each method's TPR under matched-time CUSUM (or @W) next to the full-length numbers,
   plus random and elapsed controls. This turns the critique into a usable protocol.
3. **Second policy or benchmark** with longer horizons, to show the effect is not specific to LIBERO.

## Reproduce
```
cd benchmarks/libero
python verify_with_rao_code.py --repo <fm-geometry checkout>   # 3a  -> verify_rao.json
python published_protocols.py                                   # 3b  -> published_protocols.json
python sim_rao_lengths.py --repo <fm-geometry checkout>         # 3c  -> sim_rao_lengths.json
python rescore.py                                               # 3b/3d -> rescore.json
python bias_free_eval.py --repo <fm-geometry checkout>          # 6   -> bias_free_eval.json
# 3e (pi0.5, Antioch): TASKS="0 1 2 3 4" PREFIX=sA bash antioch_rao_eval.sh ; TASKS="5 6 7 8 9" PREFIX=sB bash antioch_rao_eval.sh
#   then copy sB's run files into sA's run dir and: bash antioch_rao_score.sh  -> results_pi05_rao/
```
fm-geometry commit: `1cb8af4` (https://github.com/rrrrrrzy/fm-geometry). Protocol audit details: AUDIT_protocols.md.
