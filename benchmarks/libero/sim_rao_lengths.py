"""Random-noise detectors under Rao et al.'s CUSUM harness (their cusum_online, unmodified) at the episode lengths
their docs report for pi0.5 x LIBERO (successes ~15.5 decisions, failures run to 28-52). Noise is iid or AR(1).
    python benchmarks/libero/sim_rao_lengths.py --repo <fm-geometry>
"""
import argparse, json, sys
import numpy as np
p = argparse.ArgumentParser(); p.add_argument("--repo", required=True); p.add_argument("--reps", type=int, default=200)
a = p.parse_args(); sys.path.insert(0, a.repo)
from fmaccel.detection.cusum import cusum_online  # noqa: E402
rng = np.random.default_rng(0)
def noise(n, rho):
    x = np.empty(n); x[0] = rng.normal()
    for t in range(1, n): x[t] = rho * x[t - 1] + np.sqrt(1 - rho ** 2) * rng.normal()
    return x
out = {}
for succ_mu in (10, 15.5):
    for flen in ((28, 28), (28, 52), (52, 52)):
        for rho in (0.0, 0.5, 0.8):
            tp, fp = [], []
            for _ in range(a.reps):
                Ls = np.clip(rng.normal(succ_mu, 4, 350).round().astype(int), 3, flen[0] - 1)
                Lf = rng.integers(flen[0], flen[1] + 1, 150)
                S = [noise(n, rho) for n in Ls]; F = [noise(n, rho) for n in Lf]
                r = cusum_online(S[50:], F, fpr=0.1, calib_streams=S[:50])
                tp.append(r["tpr"]); fp.append(r["succ_fire_rate"])
            key = f"succ~{succ_mu} fail{flen} rho={rho}"
            out[key] = (float(np.mean(tp)), float(np.mean(fp)))
            print(f"{key:34s} random-noise TPR {np.mean(tp):.2f} at realized FPR {np.mean(fp):.2f}")
json.dump(out, open("sim_rao_lengths.json", "w"), indent=1)
