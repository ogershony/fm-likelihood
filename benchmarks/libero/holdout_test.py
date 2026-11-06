"""Pre-registered holdout test (PREREGISTRATION_holdout.md). Fixed before any holdout data was downloaded.

    python benchmarks/libero/holdout_test.py [--suites results_spatial results_object]

Each suite is processed on its own (own W, own leave-one-out reference pools, label-free ranks within the suite),
then episodes are pooled. Strata = (suite, task).
  C1 = rank(sig_accel_pub_real) + rank(knn_out_k10_w1)                 -> pooled AUROC
  C2 = rank(sig_accel_pub_real) + rank(rt_fresh8) + rank(knn_out_k3_w1) -> mean per-task AUROC
Reference: sig_accel_pub_real (window mean), rank-normalized within each suite like the candidates. Confirmed if the 97.5% paired bootstrap CI (2000 resamples,
stratified by suite×task, seed 0) lies above 0 and each suite passes the balance gate. Writes HOLDOUT_RESULT.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from balance import check  # noqa: E402
from dev_search import DS, REF, grank, per_task_mean  # noqa: E402
from dev_search2 import detectors  # noqa: E402
from metrics import auroc  # noqa: E402

N_BOOT, SEED, LO, HI = 2000, 0, 1.25, 98.75


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suites", nargs="+", default=["results_spatial", "results_object"])
    a = p.parse_args()
    Y, T, S = [], [], {"ref": [], "C1": [], "C2": []}
    out = {"suites": {}}
    for si, name in enumerate(a.suites):
        ds = DS(HERE / name)
        g = check(ds.eps)
        out["suites"][name] = {"n": g["n"], "success": g["success"], "failure": g["failure"], "balanced": g["balanced"], "W": ds.W}
        M = detectors(ds)
        fill = lambda v: np.where(np.isfinite(v), v, np.nanmedian(v))  # noqa: E731
        ref = fill(ds.agg(ds.M[REF], "mean"))
        k10 = fill(ds.agg(M["knn_out_k10_w1"], "mean")); k3 = fill(ds.agg(M["knn_out_k3_w1"], "mean"))
        rt8 = fill(ds.agg(ds.M["rt_fresh8"], "mean"))
        S["ref"].append(grank(ref))  # baseline also rank-normalized within suite (fair pooling)
        S["C1"].append(grank(ref) + grank(k10)); S["C2"].append(grank(ref) + grank(rt8) + grank(k3))
        Y.append(ds.y); T.append(si * 100 + ds.t)
    y, t = np.concatenate(Y), np.concatenate(T)
    S = {k: np.concatenate(v) for k, v in S.items()}
    gate = all(v["balanced"] for v in out["suites"].values())
    rng = np.random.default_rng(SEED)
    G = [np.flatnonzero(t == k) for k in np.unique(t)]
    B = [np.concatenate([rng.choice(g, len(g)) for g in G]) for _ in range(N_BOOT)]
    for name, metric, f in (("C1", "pooled", lambda s, i: auroc(s[i], y[i])),
                            ("C2", "per_task", lambda s, i: per_task_mean(s[i], y[i], t[i]))):
        al = np.arange(len(y))
        d = np.array([f(S[name], i) - f(S["ref"], i) for i in B])
        lo, hi = float(np.nanpercentile(d, LO)), float(np.nanpercentile(d, HI))
        out[f"{name}_{metric}"] = {"auroc": f(S[name], al), "ref": f(S["ref"], al), "diff": f(S[name], al) - f(S["ref"], al),
                                   "ci_97_5": [lo, hi], "confirmed": bool(lo > 0 and gate)}
    (HERE / "HOLDOUT_RESULT.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
