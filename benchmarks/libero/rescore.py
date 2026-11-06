"""Re-score published failure-detector families under common published protocols vs leakage-free protocols.

Detectors (per-chunk, causal; reimplementations of each family's core score from our saved features):
  random       iid U(0,1) per chunk (control: any protocol giving it AUROC > 0.5 leaks)
  accel        sig_accel_pub_real (Rao et al. 2026)
  safe_probe   SAFE-style: logistic probe on the VLA last-layer prefix embedding, trained on labelled episodes
               (cross-fitted: 5 folds by init state, all chunks of the training episodes labelled with the outcome)
  ood_maha     FAIL-Detect / FIPER-style observation OOD: Mahalanobis distance (PCA 32, shrinkage) of the embedding
               to successful episodes of the other folds (time-agnostic, success-only fit)
  ood_knn      kNN (k=5) cosine distance to successful episodes of the other folds, same task, any time index
  act_spread   FIPER-style action-chunk uncertainty: spread of 8 fixed-noise samples (fz_spread)
  fiper        rank(ood_knn) + rank(act_spread) (both components of FIPER-like monitoring)
  rt           sig_rt_euler10 (ours)

Protocols:
  ep_max       max over ALL chunks of the episode            (exposed to length leakage)
  ep_mean      mean over ALL chunks                          (exposed when the score drifts with time)
  ep_sum       cumulative sum over ALL chunks                (exposed)
  conformal    per-time-index band: threshold = 95% quantile of successful calibration episodes at that chunk
               index (other folds; last available index reused beyond), alarm if any chunk exceeds; reports
               TPR, FPR and balanced accuracy                (exposed: failures get more chances)
  win_mean     mean over the first W chunks (W = shortest success)          (safe)
  matched      matched-time AUROC, mean over evaluable t (online_eval)        (safe)

    python benchmarks/libero/rescore.py [--suites L10 GOAL SPATIAL OBJECT] [--seeds 20]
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
from dev_search2 import feats  # noqa: E402
from metrics import auroc  # noqa: E402
from online_eval import SUITES, Online, causal_signals  # noqa: E402

PROTOS = ("ep_max", "ep_mean", "ep_sum", "conformal_bacc", "win_mean", "matched")


def folds_of(ds):
    return np.array([e["init_state"] for e in ds.eps]) % 5


def learned(ds: DS):
    F, own, task, idx = feats(ds)
    X = F["out"].astype(np.float64)
    fo = folds_of(ds)[own]
    y = ds.y[own]
    n, C = len(ds.eps), ds.C
    probe = np.full((n, C), np.nan); maha = probe.copy(); knn = probe.copy()
    for k in range(5):
        tr, te = fo != k, fo == k
        # SAFE-style probe (sklearn-free logistic regression on PCA-64 features)
        mu = X[tr].mean(0); U, S, Vt = np.linalg.svd(X[tr] - mu, full_matrices=False)
        P = Vt[:64].T
        Ztr, Zte = (X[tr] - mu) @ P, (X[te] - mu) @ P
        sd = Ztr.std(0) + 1e-9; Ztr /= sd; Zte /= sd
        w = np.zeros(Ztr.shape[1] + 1); A = np.c_[Ztr, np.ones(len(Ztr))]; yt = y[tr].astype(float)
        for _ in range(300):  # Newton steps would be overkill; plain GD with L2
            p = 1 / (1 + np.exp(-A @ w))
            w -= 0.5 * (A.T @ (p - yt) / len(yt) + 1e-2 * np.r_[w[:-1], 0])
        pr = 1 / (1 + np.exp(-np.c_[Zte, np.ones(len(Zte))] @ w))
        # success-only OOD
        s_tr = tr & ~y
        mu_s = X[s_tr].mean(0); U, S, Vt = np.linalg.svd(X[s_tr] - mu_s, full_matrices=False)
        Q = Vt[:32].T; Zs = (X[s_tr] - mu_s) @ Q
        cov = np.cov(Zs.T); cov = 0.9 * cov + 0.1 * np.trace(cov) / 32 * np.eye(32)
        ci = np.linalg.inv(cov); Zq = (X[te] - mu_s) @ Q
        md = np.einsum("ij,jk,ik->i", Zq, ci, Zq)
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
        te_i = np.flatnonzero(te)
        for j, q in enumerate(te_i):
            pool = np.flatnonzero(s_tr & (task == task[q]))
            if len(pool) >= 5:
                knn[own[q], idx[q]] = np.sort(1 - Xn[pool] @ Xn[q])[:5].mean()
            probe[own[q], idx[q]] = pr[j]; maha[own[q], idx[q]] = md[j]
    return {"safe_probe": probe, "ood_maha": maha, "ood_knn": knn}


def rankmat(m):
    v = m[np.isfinite(m)]
    r = np.full(m.shape, np.nan)
    order = np.argsort(np.argsort(v))
    r[np.isfinite(m)] = order / max(len(v) - 1, 1)
    return r


def conformal(ds, m, alpha=0.05):
    fo = folds_of(ds); nc = np.array([e["n_chunks"] for e in ds.eps])
    alarm = np.zeros(len(ds.eps), bool)
    for k in range(5):
        cal = (fo != k) & ~ds.y
        th = []
        for c in range(ds.C):
            v = m[cal, c]; v = v[np.isfinite(v)]
            th.append(np.quantile(v, 1 - alpha) if len(v) >= 10 else (th[-1] if th else np.inf))
        th = np.array(th)
        for i in np.flatnonzero(fo == k):
            v = m[i, : nc[i]]
            alarm[i] = bool(np.any(np.isfinite(v) & (v > th[: nc[i]])))
    tpr = alarm[ds.y].mean(); fpr = alarm[~ds.y].mean()
    return {"tpr": float(tpr), "fpr": float(fpr), "bacc": float((tpr + 1 - fpr) / 2)}


def evaluate(ds, O, m):
    fill = lambda v: np.where(np.isfinite(v), v, np.nanmedian(v))  # noqa: E731
    with np.errstate(all="ignore"):
        r = {"ep_max": auroc(fill(np.nanmax(m, 1)), ds.y), "ep_mean": auroc(fill(np.nanmean(m, 1)), ds.y),
             "ep_sum": auroc(fill(np.nansum(m, 1)), ds.y), "win_mean": auroc(fill(np.nanmean(m[:, : ds.W], 1)), ds.y)}
        cf = conformal(ds, m); r["conformal_bacc"] = cf["bacc"]; r["conformal_tpr"] = cf["tpr"]; r["conformal_fpr"] = cf["fpr"]
        r["matched"] = O.summary(O.scores(m, "cur"))["all"]
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suites", nargs="+", default=["L10", "GOAL", "SPATIAL", "OBJECT"])
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--out", default=str(HERE / "rescore.json"))
    a = p.parse_args()
    res = {}
    for sn in a.suites:
        ds = DS(HERE / SUITES[sn]); O = Online(ds)
        sig = causal_signals(ds); L = learned(ds)
        D = {"accel": sig["sig_accel_pub_real"], "rt": sig["sig_rt_euler10"], "act_spread": sig["fz_spread"], **L}
        D["fiper"] = rankmat(D["ood_knn"]) + rankmat(D["act_spread"])
        res[sn] = {k: evaluate(ds, O, m) for k, m in D.items()}
        # random control, averaged over seeds; mask to the chunks each episode actually has
        nc = np.array([e["n_chunks"] for e in ds.eps]); mask = np.arange(ds.C)[None] < nc[:, None]
        rr = []
        for s in range(a.seeds):
            m = np.random.default_rng(s).uniform(size=(len(ds.eps), ds.C)); m[~mask] = np.nan
            rr.append(evaluate(ds, O, m))
        res[sn]["random"] = {k: float(np.mean([x[k] for x in rr])) for k in rr[0]}
        ns, nf = int((~ds.y).sum()), int(ds.y.sum())
        print(f"\n{sn}: {ns} success / {nf} failure, W={ds.W}, mean chunks success {nc[~ds.y].mean():.1f} failure {nc[ds.y].mean():.1f}")
        print(f"{'detector':12s} " + " ".join(f"{p_:>14s}" for p_ in PROTOS) + "   conf TPR/FPR")
        for k in ["random", "accel", "rt", "act_spread", "safe_probe", "ood_maha", "ood_knn", "fiper"]:
            r = res[sn][k]
            print(f"{k:12s} " + " ".join(f"{r[p_]:14.3f}" for p_ in PROTOS) + f"   {r['conformal_tpr']:.2f}/{r['conformal_fpr']:.2f}")
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
