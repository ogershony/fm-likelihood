"""Summarize results/diagnose/rows.jsonl into results/diagnose/REPORT.md.

    python benchmarks/libero/diagnose_report.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from metrics import auroc, bootstrap_auroc  # noqa: E402


def ks_uniform(u):
    u = np.sort(np.asarray(u))
    n = len(u)
    d = max(np.max(np.arange(1, n + 1) / n - u), np.max(u - np.arange(n) / n))
    # asymptotic p-value
    lam = (np.sqrt(n) + 0.12 + 0.11 / np.sqrt(n)) * d
    p = 2 * sum((-1) ** (k - 1) * np.exp(-2 * k * k * lam * lam) for k in range(1, 100))
    return float(d), float(min(max(p, 0), 1))


def main():
    d = HERE / "results" / "diagnose"
    R = [json.loads(l) for l in (d / "rows.jsonl").read_text().splitlines() if l.strip()]
    for r in R:
        s = np.array(r["self_logp"])
        r["self_pct"] = float((s < r["rep"]).mean() + 0.5 * (s == r["rep"]).mean())  # rank of executed among samples
        r["self_z"] = float((r["rep"] - s.mean()) / (s.std() + 1e-9))
        r["entropy"] = float(-s.mean())
        r["self_sd"] = float(s.std())
        r["self_speed_mean"] = float(np.mean(r["self_speed"]))
        r["rt_gap"] = r["rep_lp"] - r["noise0_lp"]
    col = lambda k: np.array([r[k] for r in R], dtype=float)
    fail = col("fail").astype(bool)
    L = ["# Why the likelihood fails as a failure detector — diagnosis\n",
         f"{len(R)} chunks (first {1 + max(r['idx'] for r in R)} of each of {len({(r['task_id'], r['init_state']) for r in R})} "
         f"episodes) from the first libero_10 run, re-scored offline from saved observations.\n"]

    # 1. estimator noise
    rep, s1, hi = col("rep"), col("seed1"), col("hi")
    noise_var = np.var(rep - s1) / 2
    L.append("## 1. Estimator noise\n")
    L.append(f"- Per-chunk probe noise (K=8, 1 probe): sd {np.sqrt(noise_var):.1f} nats; between-chunk sd {rep.std():.1f}. "
             f"Reliability (test–retest r) = {np.corrcoef(rep, s1)[0, 1]:.3f}.")
    L.append(f"- corr(K=8/P=1, K=32/P=4) = {np.corrcoef(rep, hi)[0, 1]:.3f}; mean offset {np.mean(hi - rep):+.1f} nats.\n")

    # 2. episode-level AUROC of many variants (mean over the diagnosed chunks)
    eps = defaultdict(list)
    for r in R:
        eps[(r["task_id"], r["init_state"])].append(r)
    keys = sorted(eps)
    y = np.array([eps[k][0]["fail"] for k in keys])
    tasks = np.array([k[0] for k in keys])
    variants = {
        "−logp (K=8, P=1, as deployed)": ("rep", -1),
        "−logp (K=32, P=4)": ("hi", -1),
        "−logp arm dims only (K=8, P=4)": ("arm", -1),
        "−logp gripper only (K=8, P=4)": ("grip", -1),
        "−logp, t_min = 0.1 (K=8, P=4)": ("tmin", -1),
        "−log_prior term only (K=32)": ("hi_lp", -1),
        "−int_div term only (K=32)": ("hi_div", -1),
        "round-trip error ‖x_end − noise‖": ("rt_err", 1),
        "self-rank of executed chunk (low = unusual)": ("self_pct", -1),
        "self-z of executed chunk": ("self_z", -1),
        "policy entropy proxy (mean −logp of fresh samples)": ("entropy", 1),
        "sd of logp across fresh samples": ("self_sd", 1),
        "sample spread (mean dist. to sample mean)": ("spread", 1),
        "executed chunk speed (motion only, no model)": ("speed", -1),
        "accel mean (baseline, logged)": ("accel_mean", 1),
    }
    scores = {name: np.array([sg * np.mean([r[k] for r in eps[e]]) for e in keys]) for name, (k, sg) in variants.items()}
    bt = bootstrap_auroc(scores, y, n_boot=1000, strata=tasks)
    L.append(f"## 2. Episode AUROC (failure = positive), mean over first chunks, {len(keys)} episodes, {int(y.sum())} failures\n")
    L.append("| variant | AUROC [95% CI] |\n|---|---|")
    for name in variants:
        b = bt[name]
        L.append(f"| {name} | {b['auroc']:.3f} [{b['ci'][0]:.3f}, {b['ci'][1]:.3f}] |")
    L.append("")

    # 3. self-rank uniformity
    pct = col("self_pct")
    ds, ps = ks_uniform(pct[~fail] + 1e-6 * np.random.default_rng(0).random((~fail).sum()))
    df, pf = ks_uniform(pct[fail] + 1e-6 * np.random.default_rng(1).random(fail.sum()))
    L.append("## 3. Is the executed chunk unusual among the policy's own samples?\n")
    L.append(f"Rank of the executed chunk's logp among {len(R[0]['self_logp'])} fresh samples at the same observation. "
             f"If it is uniform for both classes, the likelihood of the executed chunk has no information beyond "
             f"the observation-level terms.\n")
    L.append(f"- successes: mean rank {pct[~fail].mean():.3f} (uniform = 0.5), KS vs uniform D = {ds:.3f}, p = {ps:.2f}")
    L.append(f"- failures:  mean rank {pct[fail].mean():.3f}, KS D = {df:.3f}, p = {pf:.2f}\n")

    # 4. what logp measures
    sp = col("speed")
    L.append("## 4. What logp measures\n")
    L.append(f"- corr(logp K=32, executed-chunk speed) = {np.corrcoef(hi, sp)[0, 1]:+.2f}; "
             f"corr(entropy proxy, mean speed of fresh samples) = {np.corrcoef(col('entropy'), col('self_speed_mean'))[0, 1]:+.2f}.")
    L.append(f"- Variance of logp (K=32): between observations {np.var([np.mean(r['self_logp']) for r in R]):.0f} vs "
             f"within observation (across samples) {np.mean([np.var(r['self_logp']) for r in R]):.0f} (K=8, P=1, includes probe noise {noise_var:.0f}).")
    L.append(f"- Gripper vs arm: sd of logp gripper-only {col('grip').std():.1f}, arm-only {col('arm').std():.1f}; "
             f"corr(full, arm-only) = {np.corrcoef(col('rep'), col('arm'))[0, 1]:.2f}.")
    L.append(f"- log_prior gap vs generating noise: mean {col('rt_gap').mean():+.1f} nats, corr with accel {np.corrcoef(col('rt_gap'), col('accel_mean'))[0, 1]:+.2f}; "
             f"corr(rt_err, accel) = {np.corrcoef(col('rt_err'), col('accel_mean'))[0, 1]:+.2f}.\n")
    md = "\n".join(L) + "\n"
    (d / "REPORT.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
