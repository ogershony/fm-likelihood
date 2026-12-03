# Real-Robot Observations & Engineering Log (Tranche 3 LED Pilot, *n* = 11; Grand Total *n* = 152)

This document records the **11 newly collected, hardware-clean in-distribution LED episodes** (`v35`, `v38`, `v39`, `v41`, `v42`; December 2, 2026) together with key empirical, latency, hardware, and autonomous-reset observations collected prior to launching the full strictly block-paired **25 / 25 / 25 (75-episode)** LED verifier benchmark.

- **New clean pilot CSV (11 episodes):** [`episodes_tranche3_led_pilot_11.csv`](episodes_tranche3_led_pilot_11.csv)
- **Updated master CSV (152 valid episodes total):** [`episodes_all_152.csv`](episodes_all_152.csv)
- **Original published baseline CSV (141 episodes, preserved unchanged):** [`episodes_all_141.csv`](episodes_all_141.csv)
- **Exact statistics reproduction:** `python3 benchmarks/so101_bon/verify_stats.py`

---

## 1. Tranche 3 In-Distribution LED Pilot Results (*n* = 11 Clean Episodes)

**Protocol:** Identical frozen SmolVLA checkpoint (`τ = 1.0`), 5 autonomous multi-position starts (`P0–P4`), blue target bin, evening overhead LED room lighting (zero oblique sunlight shadows), 3-arm head-to-head (`N = 1` vs `N = 4 FastSmolVLA logp` vs `N = 4 cfm_elbo_temporal`). Nineteen episodes in `v35` that suffered wrist-camera USB disconnects (`FAIL_CAM_CABLE_DROP`) before the cable was reseated are strictly excluded from the clean CSV.

| Arm (`τ = 1.0`) | Success Rate | Mean Drop Error (`dBin`) | Mean Duration | Median Plan Time | Mean ELBO |
|---|---:|---:|---:|---:|---:|
| **`N = 1 (first)`** | 42.9% (3/7) | 85.6 px | 11.99 s | 67.0 ms | — |
| **`N = 4 (FastSmolVLA logp)`** | 50.0% (1/2) | 112.7 px | 12.90 s | 261.3 ms | — |
| **`N = 4 (cfm_elbo_temporal)`** | 50.0% (1/2) | 71.3 px | 13.59 s | 117.2 ms | **−1.933** |
| **Pilot Total** | **45.5% (5/11)** | **87.9 px** | **12.45 s** | — | — |

> **Statistical caveat:** With only *n* = 11 clean pilot episodes (unbalanced at 7 / 2 / 2 because `v38–v42` halted after episode 1 during auto-reset debugging), this tranche is **not yet powered for arm-to-arm significance testing**. The full strictly block-paired **25 / 25 / 25** run (`v43`) is queued next once auto-reset verification passes 3/3.

### Visual Audit of All 5/5 Pilot Successes (0 False Positives)

Every recorded `SUCCESS` in `v35–v42` was visually verified on its final top-camera frame to confirm the red cube came to rest strictly inside the blue bin hull:

![Tranche 3 LED Pilot 5/5 Visual Audit](figures/tranche3_pilot_success_audit.jpg)

### Per-Episode Log (11 Clean Pilot Episodes)

| Run | Blk | Ep | Pos | Arm | Outcome | `dBin` (px) | Steps | Dur (s) | Plan (ms) | Mean ELBO | Max Temp | Min Volt |
|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `v35` | 1 | 1 | `P0` | `N=1` | `FAIL_DROPPED` | 111.6 | 286 | 9.79 | 67.0 | — | 34 °C | 11.6 V |
| `v35` | 1 | 2 | `P0` | `N=4(logp)` | **`SUCCESS`** | **21.4** | 288 | 12.45 | 262.1 | — | 34 °C | 10.9 V |
| `v35` | 2 | 3 | `P1` | `N=4(logp)` | `FAIL_DROPPED` | 204.0 | 376 | 13.35 | 260.5 | — | 35 °C | 12.0 V |
| `v35` | 2 | 4 | `P1` | `N=4(elbo)` | `FAIL_DROPPED` | 113.2 | 331 | 13.70 | 117.6 | −1.926 | 36 °C | 11.6 V |
| `v35` | 2 | 5 | `P1` | `N=1` | **`SUCCESS`** | **29.2** | 280 | 11.80 | 67.0 | — | 37 °C | 11.7 V |
| `v35` | 3 | 6 | `P2` | `N=4(elbo)` | **`SUCCESS`** | **29.5** | 394 | 13.48 | 116.7 | −1.940 | 37 °C | 11.1 V |
| `v35` | 4 | 7 | `P3` | `N=1` | `FAIL_DROPPED` | 170.8 | 424 | 14.37 | 67.1 | — | 38 °C | 11.5 V |
| `v38` | 1 | 1 | `P0` | `N=1` | `FAIL_DROPPED` | 102.0 | 318 | 10.73 | 66.8 | — | 36 °C | 11.6 V |
| `v39` | 1 | 1 | `P0` | `N=1` | `FAIL_DROPPED` | 124.0 | 382 | 12.90 | 66.5 | — | 37 °C | 11.5 V |
| `v41` | 1 | 1 | `P0` | `N=1` | **`SUCCESS`** | **34.2** | 354 | 11.93 | 66.5 | — | 36 °C | 11.6 V |
| `v42` | 1 | 1 | `P0` | `N=1` | **`SUCCESS`** | **27.5** | 370 | 12.44 | 67.9 | — | 35 °C | 11.6 V |

---

## 2. Updated Pooled Totals Across All 152 Valid Episodes

Adding the 11 verified LED pilot episodes to the 141 published episodes (zero valid runs excluded):

| Scope | Best-of-N (`N ≥ 4`) | Single-Sample (`N = 1`) | Exact Fisher (1-sided / 2-sided) |
|---|---:|---:|---:|
| **Core Multi-Position Benchmark (Tranche 1, *n* = 49)** | **68.8% (22/32)** (`N=4`: 75.0% 12/16) | 23.5% (4/17) | *p* = 0.0030 / 0.0059 (`N=4`: 0.0041 / 0.0053) |
| **All In-Distribution Episodes (Tranche 1 + Tranche 3 pilot, *n* = 60)** | **66.7% (24/36)** | 29.2% (7/24) | **p = 0.0046 / 0.0078** |
| **Grand Total — All Valid Episodes Ever Run (*n* = 152)** | **38.8% (38/98)** | 22.2% (12/54) | **p = 0.0274 / 0.0473** |

---

## 3. Key Scientific, Hardware & Engineering Observations

### A. Lighting Regime & Self-Verification Signal Confirmation
- **ELBO tracks visual shift cleanly:** Under evening overhead LED lighting (`v35`), `cfm_elbo_temporal` scored **`mean_elbo = −1.933`** (`−1.926`, `−1.940`), returning squarely into the in-distribution training regime observed in Tranche 1 (`v19`, `~ −2.0`) and sharply separated from both sunlit/shadow OOD runs and hardware-corrupted blank frames (`−0.32` to `−0.48` during `v35` USB camera drops).
- **Policy recovery under in-dist lighting:** Even on this small sample, `N = 1` rebounded from **16.7% (5/30)** under harsh afternoon shadows (Tranche 2) to **42.9% (3/7)** under pure overhead LED lighting, confirming that visual lighting shift — not hardware degradation — drove the lower absolute success rate in Tranche 2.
- **Real-time inference & thermal stability:** Across all 11 clean episodes, live replanning latency remained rock-steady (`N = 1`: **67.0 ms**, `N = 4 cfm_elbo_temporal`: **117.2 ms**, `N = 4 FastSmolVLA logp`: **261.3 ms**), with motor temperatures staying cool at **34–38 °C** and bus voltage healthy at **10.9–12.0 V**.

### B. Wrist Camera USB Disconnect Diagnosis & Resolution
- Episodes 8–26 of `v35` failed with `errno=19 (No such device)` on the wrist camera (`FAIL_CAM_CABLE_DROP`), triggered whenever the arm extended to the right edge and tugged the loose USB connector.
- Physically reseating the wrist USB cable (`05a3:9230`, `/dev/v4l/by-path/...-usb-0:2:1.0-video-index0`) eliminated disconnects completely (**0 USB drops** across `v37–v42` and all subsequent diagnostics).

### C. Physical Safety & Anti-Tray-Throw Hardening
During `v41–v42`, two safety issues were observed and immediately fixed in the autonomous reset & evaluation harness:
1. **Preventing tray flinging on homing:** Bare homing commands while jaws were closed (`~5–15°`) or post-episode cube-carry re-clamping (`grip >= 18° -> 15.5°`) could grip a plastic bin wall and swing the bin off the table. All homing paths now call `safe_release_and_home()` (open jaws wide to `52°` **in place**, pause `0.25 s`, lift vertically clear, then home), post-episode carry only triggers on `timed_out and bins_intact and 19.0 <= grip <= 24.1°`, and near-bin wall-pinch abort is tightened to `>= 24.2°` (clean 40 mm cube reads `22.2–23.7°`).
2. **Preventing right-edge bin push-off & visual watchdog false alarms:** Clamped rightward blue-bin slide push target to `push_x <= 490 px`, and fixed a visual watchdog false positive where lifting the red cube cleanly out of the blue bin un-occluded the bin interior (`area 2082 -> 7410 px`) and shifted its visible crescent centroid by `> 35 px`.

### D. Root Cause of Autonomous Reset Grasp Misses (Diagnosed via Closed-Jaw Imaging)
Closed-jaw visual diagnostics taken before pausing for room lights shutoff identified the exact physical causes of reset grasp misses inside the blue bin:
1. **Stale single-point `base_calib.json` elbow offset (`+6.83°`):** Calibrated earlier at one close-to-base point (`r = 214 px`), applying `+6.83°` globally to `elbow_flex` retracted the arm **~2.5 cm too short** at the far blue bin (`r = 321 px`, commanding `elb = −6.2°` instead of the `−12°..−17°` that succeeded 1-shot throughout `v19`). Closed-jaw frames confirmed the jaws closed cleanly right *behind* the cube (`16.5°` empty width).
2. **Shifted wrist-camera target + diagonal axis coupling + post-servo roll:** After the wrist camera cable was reseated, the hardcoded high-hover target `(335, 255)` shifted relative to the jaws; uncoupled servo updates (`~38°` camera mounting angle) drove `pan` ~11° too far right and retracted the elbow further, and rotating `wrist_roll` to `±36°` *after* servoing swung the jaws off-axis inside the narrow 75 mm bin.
3. **Camera distortion note:** Both wide-angle cameras have noticeable lens distortion; because SmolVLA was trained directly on the raw distorted feeds, policy inference continues to use raw frames (with optional AprilTag/ChArUco calibration noted for future geometry work).

---

## 4. Immediate Next Milestones

1. **Perfect autonomous resets (3/3 verified 1-shot table + in-bin):** Remove the stale global `elbow_flex` offset, update `wrist_servo_align` with the empirically measured 2×2 Jacobian inverse and recalibrated target, disable destructive post-servo `wrist_roll` inside bins, and pass a 3/3 live table + blue-bin reset stress test.
2. **Collect full 25 / 25 / 25 in-distribution LED head-to-head (75 episodes):** Strictly block-paired `N = 1` vs `N = 4 FastSmolVLA logp` vs `N = 4 cfm_elbo_temporal` across `P0–P4` under pure overhead LED lighting, with 100% end-frame visual verification.
3. **Out-of-distribution target generalization probe (grey bin):** Once the 75-episode blue-bin dataset is verified complete, evaluate zero-shot/OOD grey-bin targeting (`--bin grey`, never trained on) and optionally randomized bin placement in a follow-up study.
