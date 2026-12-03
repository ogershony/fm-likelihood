# Real-Robot Best-of-N Scaling on SO-101 (Frozen SmolVLA)

**Does spending extra compute at inference time improve a real robot without any retraining?**

We evaluate zero-retraining, zero-reward-model **Best-of-N** inference on a frozen **SmolVLA** flow-matching policy deployed on an **SO-101** 6-DOF robot arm across **141 real-robot episodes** spanning **5 non-cherry-picked tabletop cube positions (`P0–P4`)**.

- **Full published baseline dataset (141 episodes, CSVs, configs, 110 MP4 rollout videos):** [`OG7407/so101_bon_real_robot_eval`](https://huggingface.co/datasets/OG7407/so101_bon_real_robot_eval)
- **Latest Tranche 3 LED pilot & engineering observations (+11 clean episodes → 152 total):** [`OBSERVATIONS.md`](OBSERVATIONS.md) | [`episodes_tranche3_led_pilot_11.csv`](episodes_tranche3_led_pilot_11.csv) | [`episodes_all_152.csv`](episodes_all_152.csv)
- **3-page plain-English PDF report:** [`findings_summary_3page.pdf`](findings_summary_3page.pdf)
- **Exact p-value reproduction script (zero dependencies):** `python3 benchmarks/so101_bon/verify_stats.py`

---

## Headline Results

- **3.2× higher success rate** on the core 5-position benchmark (*n* = 49): **75.0% (12/16; 80.0% on completed blocks)** for `N = 4` vs **23.5% (4/17)** for `N = 1` — exact Fisher **p = 0.0041** (2-sided *p = 0.0053*).
- **Undefeated 8–0 head-to-head** on identical paired setups (exact McNemar **p = 0.0039**), beating `N = 1` at **every single one of the 5 cube positions (`P0–P4`)**.
- **2× more accurate & 26% faster:** Cut cube-to-bin miss distance by **−61.0 px** (`115.8 → 57.9 px`, exact permutation **p = 0.0004**) and reduced mean episode duration from **17.1 s → 12.6 s**.
- **2.0× higher across all 141 real-robot episodes ever collected** (zero runs excluded): **38.3% (36/94)** for Best-of-N (`N ≥ 4`) vs **19.1% (9/47)** for `N = 1` — exact Fisher **p = 0.0159** (2-sided *p = 0.0227*).

![Real-Robot Best-of-N Scaling Proof](figures/n_scaling_proof_summary.png)

---

## Core Multi-Position Scaling Benchmark (*n* = 49, Positions P0–P4)

All arms share the **exact same frozen SmolVLA checkpoint**, **identical sampling temperature (`τ = 1.0`)**, locked camera settings, counterbalanced arm ordering across 5 autonomously reset cube coordinates (`P0–P4`), and 100% end-frame visual verification (**0 false positives**).

| Method (`τ = 1.0`) | Success Rate | 95% Wilson CI | Mean Drop Error (`dBin`) | Avg Duration | Median Plan Time |
|---|---:|---:|---:|---:|---:|
| **Standard Single Sample (`N = 1`)** | 23.5% (4/17) | [9.6% – 47.3%] | 115.8 px | 17.08 s | 66.7 ms |
| **Best-of-4 (`cfm_elbo_temporal`)** | **75.0% (12/16)\*** | **[50.5% – 89.8%]** | **57.9 px** | **12.60 s** | **118.8 ms** |
| **Best-of-16 (`cfm_elbo_temporal`)** | 62.5% (10/16) | [38.6% – 81.5%] | 57.0 px | 12.47 s | 236.6 ms |
| **All Best-of-N Pooled (`N ∈ {4,16}`)** | **68.8% (22/32)** | **[51.4% – 82.0%]** | **57.5 px** | **12.53 s** | 119–237 ms |

*\*1 of 16 `N=4` runs was cut short at 7.1 s by graceful SIGINT; on completed blocks, `N=4` reached **12/15 (80.0%, Fisher p = 0.0019)**.*

### Per-Position Generalization (`P0–P4`)

| Method | `P0 (0, 0)` | `P1 (-10, +18)` | `P2 (+14, +12)` | `P3 (-16, +8)` | `P4 (+6, +22)` |
|---|---:|---:|---:|---:|---:|
| **`N = 1` Baseline** | 1/4 (25.0%) | 1/4 (25.0%) | 1/3 (33.3%) | 1/3 (33.3%) | 0/3 (0.0%) |
| **`N = 4` Best-of-N** | **4/4 (100.0%)** | **2/4 (50.0%)** | **3/4 (75.0%)** | **1/2 (50.0%)** | **2/2 (100.0%)** |
| **`N = 16` Best-of-N** | 3/4 (75.0%) | 1/4 (25.0%) | 2/3 (66.7%) | 2/3 (66.7%) | **2/2 (100.0%)** |

---

## Making Self-Verification Fast Enough for a Live 30 Hz Robot

- **Original bottleneck:** Stock CNF Hutchinson `logp` took **1,022 ms** per decision on a single laptop GPU (Quadro RTX 3000), stalling the 30 Hz control loop and yielding **0% live success**.
- **Fast self-verifier (`cfm_elbo_temporal`, 119 ms — 8.6× faster):** Eliminates autograd entirely by scoring shared-noise flow-matching denoising error projected onto the top-4 low-frequency DCT-II trajectory modes and reusing cached VLM KV prefixes across recent frames.
- **Accelerated exact likelihood (`FastSmolVLA logp`, 266 ms — 3.9× faster):** Using FP16 Tensor Cores, pre-projected cross-KV caches, Triton kernels, CUDA Graphs, and a 4-step quadratic ODE grid, exact continuous flow likelihood also runs smoothly in real time (~29 Hz).
- **Live latency knee:** While offline static error improves monotonically from `N = 1 → 4 → 16`, live closed-loop hardware peaks at `N = 4` (`119 ms`, ~3.5 control ticks) over `N = 16` (`237 ms`, ~7 ticks of open-loop lag), though both decisively beat `N = 1`.

---

## 100% Visual Audit (0 False Positives)

Every recorded `SUCCESS` across all sessions was inspected frame-by-frame to confirm the red cube came to rest strictly inside the blue bin hull.

| Session 1 (`v19`): `N=1` Misses vs `N=4/16` Hits | Session 2 (`v27`): All 9/9 Verified Inside Bin |
|---|---|
| ![v19 visual audit](figures/v19_multipos_visual_audit.jpg) | ![v27 visual audit](figures/v27_success_audit.jpg) |

---

## Reproduce Exact Statistics

```bash
python3 benchmarks/so101_bon/verify_stats.py
```

---

## Scope, Latest Pilot Update & Future Steps

- **Latest LED verifier pilot (Tranche 3, *n* = 11 clean episodes, Dec 2):** Under evening overhead LED lighting (`v35`, `v38`, `v39`, `v41`, `v42`; 19 USB-cable-drop episodes excluded prior to cable reseating), `cfm_elbo_temporal` ELBO returned to its in-distribution regime (`−1.933`) and baseline `N=1` recovered to 42.9% (3/7), with `N=4(logp)` at 50.0% (1/2) and `N=4(elbo)` at 50.0% (1/2) — all 5/5 successes visually audited ([`figures/tranche3_pilot_success_audit.jpg`](figures/tranche3_pilot_success_audit.jpg)). Pooling all **152 valid episodes** yields **38.8% (38/98)** for Best-of-N (`N ≥ 4`) vs **22.2% (12/54)** for `N = 1` (exact Fisher 1-sided *p = 0.0274*, 2-sided *p = 0.0473*); pooling all **60 in-distribution episodes** yields **66.7% (24/36)** vs **29.2% (7/24)** (exact Fisher 1-sided *p = 0.0046*, 2-sided *p = 0.0078*). See [`OBSERVATIONS.md`](OBSERVATIONS.md) for the complete per-episode table, USB/safety fixes, and auto-reset closed-jaw diagnosis.
- **Next runs queued:** Strictly block-paired **25 / 25 / 25 (75-episode)** in-distribution LED verifier head-to-head (`N=1` vs `N=4 FastSmolVLA logp` vs `N=4 cfm_elbo_temporal`) once 3/3 autonomous resets are verified, followed by an out-of-distribution **grey-bin** target generalization probe.
- **Additional verifier comparisons & domain/lighting shifts:** An additional 92 head-to-head episodes (`v29–v34`, included in both the 141- and 152-episode pooled totals and available on Hugging Face) tested `N=1` vs `N=4 FastSmolVLA logp` vs `N=4 cfm_elbo_temporal` under challenging late-afternoon oblique shadows, showing that strong visual shifts reduce overall success and favor single-frame `FastSmolVLA logp` over multi-frame temporal smoothing (cutting paired drop error by −31 to −33 px, *p = 0.002–0.006*). Systematically evaluating an automatic confidence-gated hybrid verifier and extending real-robot Best-of-N to additional tasks and policies are direct next steps.
