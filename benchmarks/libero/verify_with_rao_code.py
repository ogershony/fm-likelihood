"""Score our SmolVLA x LIBERO per-chunk streams with Rao et al.'s OWN scoring code (fm-geometry,
fmaccel/detection/cusum.py, unmodified): analyze_key + _draw_cusum_calib, exactly as their
failure_detection.py calls them (M = 50 held-out successes, 20 calibration draws, alpha = 0.1, k = 0.25 sigma).

Streams per episode (one value per executed chunk):
  accel       sig_accel_pub_real (their Eq. 11 prefix accel, real dims)
  random      iid U(0,1), same length as the episode (fixed seed per episode)
  accel@W / random@W   the same streams truncated to the first W chunks (W = shortest success): common clock

    python benchmarks/libero/verify_with_rao_code.py --repo <path to fm-geometry> [--out verify_rao.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dev_search import DS  # noqa: E402
from online_eval import SUITES  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--out", default=str(HERE / "verify_rao.json"))
    a = p.parse_args()
    sys.path.insert(0, a.repo)
    from fmaccel.detection.cusum import _draw_cusum_calib, analyze_key  # their code, unmodified

    res = {}
    for sn, d in SUITES.items():
        ds = DS(HERE / d)
        eps = []
        for i, e in enumerate(ds.eps):
            n = e["n_chunks"]
            acc = np.array([c["sig_accel_pub_real"] for c in sorted(e["chunks"], key=lambda c: c["idx"])], float)[:n]
            rnd = np.random.default_rng(10_000 + i).uniform(size=n)
            st = {"accel": acc, "random": rnd, "accel@W": acc[: ds.W], "random@W": rnd[: ds.W]}
            eps.append({"task": f"t{e['task_id']}", "split": sn, "uid": f"{sn}/t{e['task_id']}/i{e['init_state']}",
                        "success": bool(e["success"]), "n_chunks": int(n), "streams": st})
        keys = ["accel", "random", "accel@W", "random@W"]
        calib = _draw_cusum_calib(eps, keys, n=50, seed=0, n_draws=20)
        res[sn] = {}
        for k in keys:
            if k.endswith("@W"):  # truncated episodes: n_chunks = W for the length-based diagnostics
                e2 = [dict(e, n_chunks=min(e["n_chunks"], ds.W)) for e in eps]
            else:
                e2 = eps
            r = analyze_key(e2, k, cusum_calib_uid_sets=calib, early_ks=(1, 2, 3, 4))
            cu = r["cusum_online"]["0.1"]
            res[sn][k] = {"cusum_tpr": cu["tpr"], "cusum_tpr_std": cu.get("tpr_std"), "cusum_fpr": cu["succ_fire_rate"],
                          "median_lead": cu["median_lead"], "whole_ep_auroc": r["whole_ep_auroc"],
                          "succ_median_chunks": r["succ_median_chunks"], "fail_median_chunks": r["fail_median_chunks"],
                          "early_window": [(x["k"], round(x["auroc"], 3)) for x in r["early_window"]]}
        print(f"\n{sn}: success median chunks {res[sn]['accel']['succ_median_chunks']}, failure {res[sn]['accel']['fail_median_chunks']}, W={ds.W}")
        for k in keys:
            r = res[sn][k]
            print(f"  {k:9s} CUSUM TPR {r['cusum_tpr']:.3f} (±{r['cusum_tpr_std']:.3f}) @ FPR {r['cusum_fpr']:.3f}  lead {r['median_lead']:.1f}  "
                  f"whole-ep AUROC {r['whole_ep_auroc']:.3f}  early-window AUROC {r['early_window']}")
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
