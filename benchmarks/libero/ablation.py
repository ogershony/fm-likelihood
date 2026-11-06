"""Metric ablation: single signals vs rank-sum combinations, scored length-safe and task-safe.

Every score = mean over the suite's common window W (first W chunks; W = shortest success), rank-normalized within the
suite (label-free). Metrics: pooled AUROC and mean per-task AUROC (task identity cannot help; this is the primary one).
Δ vs published accel with paired bootstrap 95% CIs stratified by suite×task (2000 resamples, seed 0), for the holdout
pool (spatial+object, never used for selection) and for all four suites.

    python ablation.py   -> ablation.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dev_search import DS, REF, grank, per_task_mean  # noqa: E402
from dev_search2 import detectors  # noqa: E402
from metrics import auroc  # noqa: E402
from rescore import learned  # noqa: E402

SUITES = {"L10": "results_signals_explore", "GOAL": "results_goal_confirm",
          "SPATIAL": "results_spatial", "OBJECT": "results_object"}
HOLDOUT = ("SPATIAL", "OBJECT")
SINGLE = {"accel": REF, "kNN": "knn_out_k10_w1", "rt": "sig_rt_euler10", "rt_fresh8": "rt_fresh8",
          "safe_probe": "safe_probe", "maha": "ood_maha"}
COMBOS = {"accel+kNN (C1)": ["accel", "kNN"], "accel+rt": ["accel", "rt"], "kNN+rt": ["kNN", "rt"],
          "accel+kNN+rt_fresh8": ["accel", "kNN", "rt_fresh8"], "accel+kNN+rt": ["accel", "kNN", "rt"],
          "accel+safe_probe": ["accel", "safe_probe"], "accel+kNN+safe_probe": ["accel", "kNN", "safe_probe"],
          "accel+maha": ["accel", "maha"]}
N_BOOT = 2000


def main():
    per = {}
    for sn, d in SUITES.items():
        ds = DS(HERE / d)
        M = {**ds.M, **detectors(ds), **learned(ds)}
        fill = lambda v: np.where(np.isfinite(v), v, np.nanmedian(v))  # noqa: E731
        R = {k: grank(fill(ds.agg(M[src], "mean"))) for k, src in SINGLE.items() if src in M}
        for c, parts in COMBOS.items():
            if all(p in R for p in parts):
                R[c] = sum(R[p] for p in parts)
        per[sn] = {"y": ds.y, "t": ds.t, "W": ds.W, "S": R}
        print(sn, "W", ds.W, "missing:", [k for k in SINGLE if k not in R])
    names = [k for k in [*SINGLE, *COMBOS] if all(k in per[s]["S"] for s in SUITES)]
    out = {"suites": {}, "pools": {}}
    for sn, p in per.items():
        out["suites"][sn] = {"W": p["W"], "n_fail": int(p["y"].sum()), "n": int(len(p["y"])),
                             **{k: {"pooled": auroc(p["S"][k], p["y"]), "per_task": per_task_mean(p["S"][k], p["y"], p["t"])} for k in names}}
    for pool, suites in (("holdout", HOLDOUT), ("all4", tuple(SUITES))):
        y = np.concatenate([per[s]["y"] for s in suites])
        t = np.concatenate([i * 100 + per[s]["t"] for i, s in enumerate(suites)])
        S = {k: np.concatenate([per[s]["S"][k] for s in suites]) for k in names}
        rng = np.random.default_rng(0)
        G = [np.flatnonzero(t == g) for g in np.unique(t)]
        B = [np.concatenate([rng.choice(g, len(g)) for g in G]) for _ in range(N_BOOT)]
        res = {}
        for k in names:
            r = {}
            for metric, f in (("pooled", lambda s, i: auroc(s[i], y[i])), ("per_task", lambda s, i: per_task_mean(s[i], y[i], t[i]))):
                al = np.arange(len(y))
                dd = np.array([f(S[k], i) - f(S["accel"], i) for i in B]) if k != "accel" else np.zeros(1)
                r[metric] = f(S[k], al)
                r[metric + "_diff"] = f(S[k], al) - f(S["accel"], al)
                r[metric + "_ci"] = [float(np.nanpercentile(dd, 2.5)), float(np.nanpercentile(dd, 97.5))]
            res[k] = r
        out["pools"][pool] = res
        print(f"\n== {pool} {suites}")
        print(f"{'signal':24s} {'pooled':>7s} {'Δ [95% CI]':>22s} {'per-task':>9s} {'Δ [95% CI]':>22s}")
        for k in sorted(names, key=lambda k: -res[k]["per_task"]):
            r = res[k]
            print(f"{k:24s} {r['pooled']:7.3f} {r['pooled_diff']:+.3f} [{r['pooled_ci'][0]:+.3f},{r['pooled_ci'][1]:+.3f}] "
                  f"{r['per_task']:9.3f} {r['per_task_diff']:+.3f} [{r['per_task_ci'][0]:+.3f},{r['per_task_ci'][1]:+.3f}]")
    print("\nper suite (pooled / per-task):")
    print(f"{'signal':24s} " + " ".join(f"{s:>13s}" for s in SUITES))
    for k in names:
        print(f"{k:24s} " + " ".join(f"{out['suites'][s][k]['pooled']:.3f}/{out['suites'][s][k]['per_task']:.3f}" for s in SUITES))
    (HERE / "ablation.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
