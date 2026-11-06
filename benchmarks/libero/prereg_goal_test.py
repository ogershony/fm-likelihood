"""Pre-registered confirmatory test on libero_goal (see PREREGISTRATION_goal.md). Fixed before any goal data
beyond the pilot (inits 0-4) existed; do not edit after the run starts.

    python benchmarks/libero/prereg_goal_test.py [--results benchmarks/libero/results_goal_confirm]

H1: AUROC(sig_rt_euler10) - AUROC(sig_accel_pub_real), episode score = window_mean (pooled), failure = positive.
H2: the same difference on window_mean_ztask (chunk scores z-scored within task before pooling).
Each is confirmed if its 97.5% paired bootstrap CI (2000 resamples, stratified by task) lies above 0
(Bonferroni over the two tests, familywise alpha = 0.05). Writes <results>/PREREG_RESULT.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from balance import check, load_episodes  # noqa: E402
from metrics import auroc, zscore_within  # noqa: E402

A, B = "sig_rt_euler10", "sig_accel_pub_real"
N_BOOT, SEED, LO, HI = 2000, 0, 1.25, 98.75


def chunk_vals(eps, sig, z_task):
    vals = [np.array([c.get(sig, np.nan) for c in e["chunks"]], dtype=float) for e in eps]
    if not z_task:
        return vals
    flat = np.concatenate(vals)
    groups = np.concatenate([[e["task_id"]] * len(v) for e, v in zip(eps, vals)])
    ok = np.isfinite(flat)
    z = np.full_like(flat, np.nan)
    z[ok] = zscore_within(flat[ok], groups[ok])
    out, i = [], 0
    for v in vals:
        out.append(z[i : i + len(v)]); i += len(v)
    return out


def window_mean(vals, W):
    return np.array([np.nanmean(v[:W]) if np.isfinite(v[:W]).any() else np.nan for v in vals])


def paired(sa, sb, y, tasks):
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(tasks == g) for g in np.unique(tasks)]
    d = []
    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        d.append(auroc(sa[idx], y[idx]) - auroc(sb[idx], y[idx]))
    d = np.array(d)
    lo, hi = float(np.nanpercentile(d, LO)), float(np.nanpercentile(d, HI))
    return {"auroc_a": auroc(sa, y), "auroc_b": auroc(sb, y), "diff": auroc(sa, y) - auroc(sb, y),
            "ci_97_5": [lo, hi], "confirmed": lo > 0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(HERE / "results_goal_confirm"))
    a = p.parse_args()
    eps = load_episodes(Path(a.results))
    gate = check(eps)
    out = {"n": gate["n"], "success": gate["success"], "failure": gate["failure"], "balanced": gate["balanced"]}
    if not gate["balanced"]:
        out["note"] = "balance gate failed: no confirmatory claim (pre-registered)"
    y = np.array([not e["success"] for e in eps])
    tasks = np.array([e["task_id"] for e in eps])
    W = int(min(e["n_chunks"] for e in eps if e["success"]))
    out["W"] = W
    for name, z in (("H1_window_mean", False), ("H2_window_mean_ztask", True)):
        sa, sb = window_mean(chunk_vals(eps, A, z), W), window_mean(chunk_vals(eps, B, z), W)
        out[name] = paired(sa, sb, y, tasks)
        if not gate["balanced"]:
            out[name]["confirmed"] = False
    (Path(a.results) / "PREREG_RESULT.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
