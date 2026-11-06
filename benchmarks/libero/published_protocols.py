"""Replicate the evaluation protocols of published failure detectors (audit: AUDIT_protocols.md) and measure how
much of the reported detection comes from episode length, using two controls:
  random  iid U(0,1) per chunk: carries no information; any TPR above the nominal FPR is length leakage
  timer   score 1 per chunk: "the episode is still running"; a detector is only useful if it beats this

Protocols (alarm-based; calibration = M random successes held out from the test set, repeated over splits):
  rao_cusum    Rao et al. 2026: z_t standardized with calibration-success mean/std, S_t = max(0, S_{t-1}+z_t−k),
               k = 0.25; episode peak max_t S_t over its own length; η = ⌈(M+1)(1−α)⌉-th smallest calibration peak
  stac_cumsum  STAC: cumulative sum of the score, constant threshold = (1−α) quantile of calibration finals
  fiper_band   FIPER: window sum over the last w chunks, functional band = per-time (1−α) quantile of calibration
               successes, extended past calibration support with its last value; alarm at any t
  safe_pad     SAFE CP: cumulative max of the score, calibration episodes padded to max length with their last
               value, per-time band, alarm at any t
Leakage-free counterparts (same detector, same α): every protocol rerun on episodes truncated to the first W chunks
(common clock, W = shortest success), marked "@W".
Reported: TPR at nominal FPR α = 0.1, realized FPR, and the median alarm chunk for detected failures.

    python benchmarks/libero/published_protocols.py [--suites ...] [--splits 50]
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
from online_eval import SUITES, causal_signals  # noqa: E402
from rescore import learned, rankmat  # noqa: E402

ALPHA, M, K_CUSUM = 0.1, 50, 0.25


def streams(m, nc):
    return [np.where(np.isfinite(r[:n]), r[:n], np.nanmedian(r[:n]) if np.isfinite(r[:n]).any() else 0.0) for r, n in zip(m, nc)]


def proto_stats(name, S, cal, w=1):
    """S: list of per-chunk score arrays. Returns per-episode (alarm bool, alarm index) given calibration ids."""
    if name == "rao_cusum":
        v = np.concatenate([S[i] for i in cal]); mu, sd = v.mean(), v.std() + 1e-9
        def peaks(s):
            z = (s - mu) / sd; acc, out = 0.0, []
            for x in z:
                acc = max(0.0, acc + x - K_CUSUM); out.append(acc)
            return np.array(out)
        P = [peaks(S[i]) for i in range(len(S))]
        cp = np.sort([P[i].max() for i in cal]); eta = cp[min(int(np.ceil((len(cal) + 1) * (1 - ALPHA))) - 1, len(cp) - 1)]
        return [(bool((p > eta).any()), int(np.argmax(p > eta)) if (p > eta).any() else -1) for p in P]
    if name == "stac_cumsum":
        P = [np.cumsum(s) for s in S]
        th = np.quantile([P[i][-1] for i in cal], 1 - ALPHA)
        return [(bool((p > th).any()), int(np.argmax(p > th)) if (p > th).any() else -1) for p in P]
    if name in ("fiper_band", "safe_pad"):
        if name == "fiper_band":
            P = [np.convolve(s, np.ones(w))[: len(s)] for s in S]
        else:
            P = [np.maximum.accumulate(s) for s in S]
        L = max(len(p) for p in P)
        if name == "safe_pad":
            C = np.stack([np.r_[P[i], np.full(L - len(P[i]), P[i][-1])] for i in cal])
            band = np.quantile(C, 1 - ALPHA, axis=0)
        else:
            band = []
            for t in range(L):
                v = [P[i][t] for i in cal if len(P[i]) > t]
                band.append(np.quantile(v, 1 - ALPHA) if len(v) >= 5 else band[-1])
            band = np.array(band)
        return [(bool((p > band[: len(p)]).any()), int(np.argmax(p > band[: len(p)])) if (p > band[: len(p)]).any() else -1) for p in P]
    raise ValueError(name)


def run(ds, m, splits, truncate):
    nc = np.array([e["n_chunks"] for e in ds.eps])
    if truncate:
        nc = np.minimum(nc, ds.W)
    S = streams(m, nc)
    succ = np.flatnonzero(~ds.y)
    out = {}
    for pn in ("rao_cusum", "stac_cumsum", "fiper_band", "safe_pad"):
        tpr, fpr, tdet = [], [], []
        for sp in range(splits):
            cal = np.random.default_rng(sp).choice(succ, min(M, len(succ) // 2), replace=False)
            test = np.setdiff1d(np.arange(len(S)), cal)
            r = proto_stats(pn, S, cal)
            al = np.array([r[i][0] for i in test]); yt = ds.y[test]
            tpr.append(al[yt].mean()); fpr.append(al[~yt].mean())
            tdet += [r[i][1] for i in test if ds.y[i] and r[i][0]]
        out[pn] = {"tpr": float(np.mean(tpr)), "fpr": float(np.mean(fpr)), "t_med": float(np.median(tdet)) if tdet else np.nan}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suites", nargs="+", default=["L10", "GOAL", "SPATIAL", "OBJECT"])
    p.add_argument("--splits", type=int, default=50)
    p.add_argument("--out", default=str(HERE / "published_protocols.json"))
    a = p.parse_args()
    res = {}
    for sn in a.suites:
        ds = DS(HERE / SUITES[sn])
        sig = causal_signals(ds); L = learned(ds)
        nc = np.array([e["n_chunks"] for e in ds.eps]); mask = np.arange(ds.C)[None] < nc[:, None]
        D = {"timer": np.where(mask, 1.0, np.nan), "accel": sig["sig_accel_pub_real"], "rt": sig["sig_rt_euler10"],
             "safe_probe": L["safe_probe"], "ood_knn": L["ood_knn"],
             "fiper": rankmat(L["ood_knn"]) + rankmat(sig["fz_spread"])}
        res[sn] = {}
        for k, m in D.items():
            res[sn][k] = run(ds, m, a.splits, False); res[sn][k + "@W"] = run(ds, m, a.splits, True)
        rr = [run(ds, np.where(mask, np.random.default_rng(100 + s).uniform(size=mask.shape), np.nan), a.splits // 5, tr)
              for tr in (False, True) for s in range(10)]
        for tag, chunk in (("random", rr[:10]), ("random@W", rr[10:])):
            res[sn][tag] = {pn: {q: float(np.nanmean([x[pn][q] for x in chunk])) for q in ("tpr", "fpr", "t_med")} for pn in chunk[0]}
        print(f"\n{sn}: success {int((~ds.y).sum())} / failure {int(ds.y.sum())}; chunks success {nc[~ds.y].mean():.1f}, failure {nc[ds.y].mean():.1f}, W={ds.W}")
        print(f"{'detector':14s} " + "  ".join(f"{pn:>22s}" for pn in res[sn]["accel"]) + "     (TPR / FPR / median alarm chunk)")
        for k in ["random", "timer", "accel", "rt", "safe_probe", "ood_knn", "fiper"]:
            for kk in (k, k + "@W"):
                r = res[sn][kk]
                print(f"{kk:14s} " + "  ".join(f"{r[pn]['tpr']:7.2f} /{r[pn]['fpr']:5.2f} / {r[pn]['t_med']:4.1f}" for pn in r))
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
