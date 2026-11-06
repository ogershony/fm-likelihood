"""Pre-registered online (matched-time) holdout test: PREREGISTRATION_online.md. Frozen before running on spatial.

Primary metric: late AUROC = mean over evaluable t ≥ W of the matched-time AUROC (episodes still running at t,
data from chunks 0..t), evaluable t from online_eval.Online (≥15 per class alive and minority ≥ 20%).
Reference: sig_accel_pub_real|rmean, rank-normalized among alive episodes (rank-sum candidates use the same ranks).
  O1 = r(knn_state_k3|rmean) + r(pub)
  O2 = r(sig_rt_euler10|rrank) + r(pub) + r(knn_out_k3|rmean)
  O3 = r(sig_rt_euler10|rmean) + r(pub)                 (label-free)
Each confirmed if the 98.33% (Bonferroni, 3 tests) paired bootstrap CI of Δ late AUROC (2000 resamples stratified
by task, seed 0) lies above 0 on every listed suite that has at least one late time point.

    python benchmarks/libero/online_holdout_test.py --suites SPATIAL OBJECT
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dev_search import DS, REF  # noqa: E402
from online_eval import SUITES, Online, causal_signals  # noqa: E402

N_BOOT, SEED, LO, HI = 2000, 0, 100 * 0.05 / 3 / 2, 100 - 100 * 0.05 / 3 / 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suites", nargs="+", default=["SPATIAL", "OBJECT"])
    p.add_argument("--out", default=str(HERE / "ONLINE_HOLDOUT_RESULT.json"))
    a = p.parse_args()
    out = {}
    for sn in a.suites:
        ds = DS(HERE / SUITES[sn]); O = Online(ds)
        late = [t for t in O.T if t >= ds.W]
        out[sn] = {"W": ds.W, "T": O.T, "late_t": late,
                   "alive": {t: [int((O.alive[:, t] & ~ds.y).sum()), int((O.alive[:, t] & ds.y).sum())] for t in O.T}}
        if not late:
            out[sn]["note"] = "no evaluable late time point: not testable"
            continue
        sig = causal_signals(ds)
        r = lambda k, h: O.rank_alive(O.scores(sig[k], h))  # noqa: E731
        ref = r(REF, "rmean")
        C = {"O1": r("knn_state_k3", "rmean") + ref,
             "O2": r("sig_rt_euler10", "rrank") + ref + r("knn_out_k3", "rmean"),
             "O3": r("sig_rt_euler10", "rmean") + ref}
        rng = np.random.default_rng(SEED)
        G = [np.flatnonzero(ds.t == k) for k in np.unique(ds.t)]
        B = [np.concatenate([rng.choice(g, len(g)) for g in G]) for _ in range(N_BOOT)]
        rs = O.summary(ref); rb = [O.summary(ref, b)["late"] for b in B]
        out[sn]["ref"] = {"late": rs["late"], "curve": rs["curve"]}
        for k, s in C.items():
            sm = O.summary(s)
            d = np.array([O.summary(s, b)["late"] - x for b, x in zip(B, rb)])
            lo, hi = float(np.nanpercentile(d, LO)), float(np.nanpercentile(d, HI))
            out[sn][k] = {"late": sm["late"], "diff": sm["late"] - rs["late"], "ci_98_33": [lo, hi],
                          "curve": sm["curve"], "pass": bool(lo > 0)}
    tested = [s for s in a.suites if "O1" in out[s]]
    out["confirmed"] = {k: bool(tested) and all(out[s][k]["pass"] for s in tested) for k in ("O1", "O2", "O3")}
    out["tested_suites"] = tested
    Path(a.out).write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
