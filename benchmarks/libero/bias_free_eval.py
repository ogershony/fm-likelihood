"""Length-matched (bias-free) failure-detection evaluation, validated with null controls.

Problem: successes terminate early, failures run to the step limit, so any 'alarm at any time over the episode's own
length' protocol gives failures more chances to alarm. Proposed fix: compare failures and successes at MATCHED
EXPOSURE (the same number of decisions).

  LMC   length-matched concordance (threshold-free). For each same-task (failure f, success s) pair, compare the
        detector's causal statistic Z_t (computed from chunks 0..t only) at t = L_s − 1 (the success's last
        decision) in both episodes: LMC = P(Z_f > Z_s), ties = 1/2. Failures are always at least as long as
        successes here (they run to the limit), so f is observed at L_s − 1.
  LM-TPR@α   drop-in for CUSUM + split-conformal (Rao et al.'s harness, their cusum_online unmodified): each failure is
        truncated at a length drawn from its task's success lengths (20 draws), then scored as usual. Calibration:
        M = 50 held-out successes, α = 0.1.
  BeatTimer@α  late detection has no success to compare against, only the clock. Timer rule: alarm when the episode
        outlasts the (1−α) quantile of calibration-success lengths. Report the fraction of failures whose full-length
        CUSUM alarm (same α) fires strictly before the timer would.

Null guarantees (score process exchangeable between classes at each t, given the task):
  LMC = 0.5 and E[LM-TPR] = FPR ≤ α by construction. Validated below with random noise and elapsed-time detectors.

Statistics Z_t: 'cusum' (S_t with μ0, k = 0.25σ from calibration successes) and 'rmean' (running mean).

    python benchmarks/libero/bias_free_eval.py --repo <fm-geometry checkout>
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

ALPHA, M, DRAWS, K_SIG = 0.1, 50, 20, 0.25


def cusum_path(s, mu0, k):
    out, S = np.empty(len(s)), 0.0
    for t, x in enumerate(s):
        S = max(0.0, S + x - mu0 - k); out[t] = S
    return out


def lmc(streams, y, task, L, stat, mu0=None, k=None):
    Z = [cusum_path(s, mu0, k) if stat == "cusum" else np.cumsum(s) / np.arange(1, len(s) + 1) for s in streams]
    num = den = 0.0
    for tk in np.unique(task):
        F = np.flatnonzero((task == tk) & y); S = np.flatnonzero((task == tk) & ~y)
        for s in S:
            t = L[s] - 1
            zs = Z[s][t]
            zf = np.array([Z[f][min(t, L[f] - 1)] for f in F])
            num += (zf > zs).sum() + 0.5 * (zf == zs).sum(); den += len(F)
    return num / den if den else np.nan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--out", default=str(HERE / "bias_free_eval.json"))
    a = p.parse_args()
    sys.path.insert(0, a.repo)
    from fmaccel.detection.cusum import cusum_alarm, cusum_online  # their harness, unmodified

    res = {}
    for sn, d in SUITES.items():
        ds = DS(HERE / d)
        y, task = ds.y, ds.t
        L = np.array([e["n_chunks"] for e in ds.eps])
        sig = causal_signals(ds); Lm = learned(ds)
        mats = {"accel": sig["sig_accel_pub_real"], "rt": sig["sig_rt_euler10"], "safe_probe": Lm["safe_probe"],
                "ood_knn": Lm["ood_knn"], "fiper": rankmat(Lm["ood_knn"]) + rankmat(sig["fz_spread"])}

        def stream(m, i):
            v = m[i, : L[i]]
            return np.where(np.isfinite(v), v, np.nanmedian(v) if np.isfinite(v).any() else 0.0)

        D = {k: [stream(m, i) for i in range(len(L))] for k, m in mats.items()}
        rng0 = np.random.default_rng(7)
        for sd in range(10):
            g = np.random.default_rng(100 + sd); D[f"random#{sd}"] = [g.uniform(size=n) for n in L]
        D["elapsed"] = [np.arange(n, dtype=float) for n in L]
        D["elapsed+noise"] = [np.arange(n) + rng0.normal(0, 3, n) for n in L]
        succ = np.flatnonzero(~y)
        cal_sets = [np.random.default_rng(1000 + d_).choice(succ, M, replace=False) for d_ in range(DRAWS)]
        res[sn] = {}
        for name, St in D.items():
            r = {"full_tpr": [], "full_fpr": [], "lm_tpr": [], "lm_fpr": [], "beat_timer": [], "lmc_cusum": []}
            for di, cal in enumerate(cal_sets):
                cset = set(cal.tolist())
                ev_s = [St[i] for i in succ if i not in cset]
                calib = [St[i] for i in cal]
                F = np.flatnonzero(y)
                full = cusum_online(ev_s, [St[i] for i in F], fpr=ALPHA, calib_streams=calib)
                r["full_tpr"].append(full["tpr"]); r["full_fpr"].append(full["succ_fire_rate"])
                # length-matched: truncate each failure at a same-task success length
                rng = np.random.default_rng(di)
                ev_len = L[[i for i in succ if i not in cset]]
                trunc = [St[f][: min(L[f], int(rng.choice(ev_len)))] for f in F]  # pooled: length ⟂ label
                lm = cusum_online(ev_s, trunc, fpr=ALPHA, calib_streams=calib)
                r["lm_tpr"].append(lm["tpr"]); r["lm_fpr"].append(lm["succ_fire_rate"])
                trunc_t = []
                for f in F:
                    pool = L[(task == task[f]) & ~y]
                    trunc_t.append(St[f][: min(L[f], int(rng.choice(pool if len(pool) else L[~y])))])
                r.setdefault("lm_task_tpr", []).append(cusum_online(ev_s, trunc_t, fpr=ALPHA, calib_streams=calib)["tpr"])
                # beat-the-timer: timer fires at the first t with t+1 > q_{1-α}(calibration success lengths)
                q = np.quantile(L[cal], 1 - ALPHA)
                t_timer = int(np.floor(q))  # index of first decision beyond the quantile
                beat = []
                for f in F:
                    al, _ = cusum_alarm(St[f], full["h"], full["mu0"], full["k"])
                    beat.append(al is not None and al < t_timer)
                r["beat_timer"].append(float(np.mean(beat)))
                if di < 5:
                    r["lmc_cusum"].append(lmc(St, y, task, L, "cusum", full["mu0"], full["k"]))
            out = {k: float(np.mean(v)) for k, v in r.items()}
            out["lmc_rmean"] = lmc(St, y, task, L, "rmean")
            res[sn][name] = out
        print(f"\n{sn}: success/failure {int((~y).sum())}/{int(y.sum())}, median length {np.median(L[~y]):.0f}/{np.median(L[y]):.0f}")
        rk = [k for k in res[sn] if k.startswith("random#")]
        res[sn]["random"] = {q: float(np.mean([res[sn][k][q] for k in rk])) for q in res[sn][rk[0]]}
        res[sn]["random_sd"] = {q: float(np.std([res[sn][k][q] for k in rk])) for q in res[sn][rk[0]]}
        for k in rk:
            del res[sn][k]
        print(f"  {'detector':14s} {'full CUSUM TPR@FPR':>20s} {'LM-TPR@FPR':>14s} {'LM(task)':>9s} {'BeatTimer':>10s} {'LMC(cusum)':>11s} {'LMC(rmean)':>11s}")
        for name in ["random", "random_sd", "elapsed", "elapsed+noise", "accel", "rt", "safe_probe", "ood_knn", "fiper"]:
            o = res[sn][name]
            print(f"  {name:14s} {o['full_tpr']:9.2f} @ {o['full_fpr']:.2f}   {o['lm_tpr']:7.2f} @ {o['lm_fpr']:.2f} {o['lm_task_tpr']:9.2f} {o['beat_timer']:10.2f} {o['lmc_cusum']:11.3f} {o['lmc_rmean']:11.3f}")
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
