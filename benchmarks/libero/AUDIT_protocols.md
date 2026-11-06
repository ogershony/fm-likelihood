# Audit: length leakage in published failure-detection protocols (2026-11-06)

## Step 1: protocol audit (papers and public code)
| Paper | Protocol | Length leakage | Window robustness |
|---|---|---|---|
| Rao et al. 2026 (arXiv 2607.27933), accel | CUSUM over each episode's own length; conformal on success peaks; TPR@FPR 0.1. Successes ~15.5 decisions, failures 28–52 (their docs/method.md §4) | **EXPOSED** | prefix/denoising steps only |
| FIPER (2510.09459) | window sums, any-time alarm vs functional CP band; w picked on test TWA | **EXPOSED** (mitigated by windowing) | yes, but w selected on test |
| STAC (2410.04640) | cumulative sum vs constant success quantile | **EXPOSED (likely)**, early termination not confirmed | horizons only |
| SAFE (2506.09937) | AUROC: max over common per-task window (safe). CP metrics on LIBERO: last-value padding, any-time alarm | AUROC **SAFE**, CP **EXPOSED** | single window |
| FAIL-Detect (2503.08558) | per-step CP band, fixed horizon in sim | **SAFE** (sim), unclear (hardware) | α only |
Sources and code paths are in the session audit report; repos were cloned to the scratchpad.

## Step 2: replication on our SmolVLA × LIBERO data (`rescore.py`, `published_protocols.py`)
Controls: **random** (iid noise per chunk) and **timer** (constant per chunk). "@W" = the same protocol on episodes
truncated to a common window (first W chunks).

Random-noise TPR at nominal FPR 0.10 (should be ≈ 0.10):
| protocol | L10 | GOAL | SPATIAL | OBJECT |
|---|---|---|---|---|
| Rao CUSUM (full length) | 0.26 | 0.33 | 0.32 | 0.24 |
| Rao CUSUM @W | 0.09 | 0.11 | 0.10 | 0.08 |
| STAC cumsum (full length) | 0.96 | 0.91 | 0.91 | 0.86 |
| STAC cumsum @W | 0.11 | 0.12 | 0.12 | 0.10 |
The timer alone reaches TPR 1.00 at FPR 0.04–0.09 under STAC cumsum.

Simulation at Rao et al.'s stated lengths (successes ~10–15.5 decisions, failures 28–52, iid noise): random-noise
TPR **0.21–0.57** at FPR 0.10. Autocorrelation (AR(1), ρ up to 0.8) changes this by ≤ 0.06 (sim_rao_lengths.py, using their cusum_online). See REPORT_length_leakage.md.

Published accel (sig_accel_pub_real) under Rao CUSUM: TPR full length → @W:
L10 0.90 → 0.52, GOAL 0.90 → 0.38, SPATIAL 0.98 → 0.35, OBJECT 0.88 → 0.80.
Detector rankings shift with the protocol. For example, on SPATIAL rt ties accel at full length (0.98 vs 0.98)
but is half as good at @W (0.18 vs 0.35). AUROC versions: whole-episode max gives random 0.67–0.71 and
whole-episode sum gives random 0.95–0.98 (rescore.py).

## Caveats
- SAFE/FIPER/FAIL-Detect scores are family-level reimplementations on SmolVLA prefix embeddings, not the
  published code. Accel matches the paper's formula.
- fiper_band/safe_pad in published_protocols.py use a pointwise (not simultaneous) band, so their FPR exceeds α.
  Do not use them for claims beyond the random/timer comparison.
- Leakage inflates the numbers; it does not show the detectors are useless. accel@W is still well above chance.
- One policy (SmolVLA). Reproducing on Rao's own released per-step scores (π0.5 etc.) would make the claim
  direct rather than a replication.
