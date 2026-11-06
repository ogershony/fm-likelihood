"""Exploratory failure detectors built on top of saved signals and observations (libero_10 exploration data only
unless --results says otherwise). Higher score = more suspicious. Episode window = first W chunks
(W = shortest successful episode), as in analyze.py.

Families
  base        window mean of an existing chunk signal
  selfnorm    window mean over chunks 1..W-1 divided by chunk 0 (removes per-task/per-scene offset, label-free)
  calib       per-task z-score against *successful* calibration episodes of the same task (leave-one-out),
              i.e. a deployment with a few known-good rollouts per task
  obs         proprio / image / action features: end-effector progress, gripper toggles, chunk-boundary jump,
              frame change
  combo       logistic regression on several window features, leave-one-task-out CV (unseen-task generalization)

Metrics: pooled AUROC, within-task AUROC (episode scores z-scored within task, label-free), and the mean of
per-task AUROCs over tasks with both classes.

    python benchmarks/libero/detectors_explore.py [--results results_signals_explore] [--obs results/obs]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from balance import load_episodes  # noqa: E402
from metrics import auroc, zscore_within  # noqa: E402

BASE = ["sig_rt_euler10", "sig_rt_rel", "sig_rt_fresh_mean", "sig_rt_grip", "sig_accel_pub_real",
        "sig_accel_pub_full_real", "sig_accel_all", "sig_straight", "sig_spread", "sig_neg_logp"]


def series(e, sig):
    return np.array([c.get(sig, np.nan) for c in e["chunks"]], dtype=float)


def obs_features(e, obs_dir: Path, W: int) -> dict:
    f = obs_dir / f"t{e['task_id']}_i{e['init_state']}.npz"
    if not f.exists():
        return {}
    with np.load(f) as z:
        st, ch = z["state"][:W], z["chunk_norm"][:W]
        im = z["img1"][: W + 1].astype(np.float32) / 255.0
    pos = st[:, :3]
    out = {}
    # less progress of the end effector from its start over the window = more suspicious
    out["obs_neg_ee_disp"] = -float(np.linalg.norm(pos[-1] - pos[0])) if len(pos) > 1 else np.nan
    out["obs_ee_path"] = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()) if len(pos) > 1 else np.nan
    out["obs_path_over_disp"] = out["obs_ee_path"] / (abs(out["obs_neg_ee_disp"]) + 1e-3) if len(pos) > 1 else np.nan
    g = np.sign(ch[..., 6].reshape(-1))
    out["obs_grip_toggles"] = float((np.diff(g) != 0).sum())
    jumps = [np.linalg.norm(ch[k, 0, :6] - ch[k - 1, -1, :6]) for k in range(1, len(ch))]
    out["obs_chunk_jump"] = float(np.mean(jumps)) if jumps else np.nan
    if len(im) > 1:
        d = np.abs(np.diff(im, axis=0)).mean(axis=(1, 2, 3))
        out["obs_neg_frame_change"] = -float(d.mean())
    return out


def per_task_mean(s, y, t):
    vals = [auroc(s[t == k], y[t == k]) for k in np.unique(t)]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else np.nan


def calib_z(s, y, t):
    """z-score each episode against the successful episodes of its task, leaving itself out."""
    out = np.full_like(s, np.nan)
    for i in range(len(s)):
        m = (t == t[i]) & (~y) & np.isfinite(s)
        m[i] = False
        if m.sum() >= 3:
            ref = s[m]
            out[i] = (s[i] - ref.mean()) / (ref.std() + 1e-8)
    return out


def logreg_loto(X, y, t, l2=1.0, iters=500):
    """Leave-one-task-out logistic regression (numpy, standardized features, Newton steps)."""
    X = np.where(np.isfinite(X), X, np.nan)
    out = np.full(len(y), np.nan)
    for k in np.unique(t):
        tr, te = t != k, t == k
        mu, sd = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0) + 1e-8
        Z = np.nan_to_num((X - mu) / sd)
        A = np.c_[np.ones(len(Z)), Z]
        w = np.zeros(A.shape[1])
        for _ in range(iters):
            p = 1 / (1 + np.exp(-A[tr] @ w))
            g = A[tr].T @ (p - y[tr]) + l2 * np.r_[0, w[1:]]
            H = (A[tr].T * (p * (1 - p))) @ A[tr] + l2 * np.diag(np.r_[0, np.ones(len(w) - 1)])
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        out[te] = A[te] @ w
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(HERE / "results_signals_explore"))
    p.add_argument("--obs", default=str(HERE / "results" / "obs"))
    p.add_argument("--out", default=None)
    a = p.parse_args()
    eps = load_episodes(Path(a.results))
    y = np.array([not e["success"] for e in eps])
    t = np.array([e["task_id"] for e in eps])
    W = int(min(e["n_chunks"] for e in eps if e["success"]))
    base = [s for s in BASE if any(s in c for c in eps[0]["chunks"])]
    S: dict[str, np.ndarray] = {}
    for s in base:
        v = [series(e, s) for e in eps]
        S[s] = np.array([np.nanmean(x[:W]) for x in v])
        S[s + "|selfnorm"] = np.array([np.nanmean(x[1:W]) / x[0] if len(x) > 1 and x[0] > 0 else np.nan for x in v])
        S[s + "|max_minus_first"] = np.array([np.nanmax(x[:W]) - x[0] for x in v])
        S[s + "|calib"] = calib_z(S[s], y, t)
    of = [obs_features(e, Path(a.obs), W) for e in eps]
    for k in sorted({k for d in of for k in d}):
        S[k] = np.array([d.get(k, np.nan) for d in of])
        S[k + "|calib"] = calib_z(S[k], y, t)
    combos = {
        "combo_rt+accel": ["sig_rt_euler10", "sig_accel_pub_real"],
        "combo_rt_family": ["sig_rt_euler10", "sig_rt_rel", "sig_rt_fresh_mean", "sig_rt_grip"],
        "combo_rt+obs": ["sig_rt_euler10", "sig_rt_rel", "obs_neg_ee_disp", "obs_grip_toggles", "obs_chunk_jump"],
        "combo_all": [k for k in S if "|" not in k],
    }
    for name, feats in combos.items():
        feats = [f for f in feats if f in S]
        if feats:
            S[name] = logreg_loto(np.c_[[S[f] for f in feats]].T, y.astype(float), t)
            S[name + "|calib"] = calib_z(S[name], y, t)
    rows = []
    for k, s in S.items():
        ok = np.isfinite(s)
        rows.append((k, auroc(s[ok], y[ok]), auroc(zscore_within(s[ok], t[ok]), y[ok]), per_task_mean(s[ok], y[ok], t[ok]), int(ok.sum())))
    rows.sort(key=lambda r: -np.nan_to_num(r[3]))
    print(f"{len(eps)} episodes ({int(y.sum())} fail), W={W}. Sorted by mean per-task AUROC.")
    print(f"{'detector':44s} {'pooled':>7s} {'ztask':>7s} {'pertask':>7s} {'n':>4s}")
    for k, a1, a2, a3, n in rows:
        print(f"{k:44s} {a1:7.3f} {a2:7.3f} {a3:7.3f} {n:4d}")
    if a.out:
        Path(a.out).write_text(json.dumps([dict(zip(["detector", "pooled", "ztask", "per_task_mean", "n"], r)) for r in rows], indent=1))


if __name__ == "__main__":
    main()
