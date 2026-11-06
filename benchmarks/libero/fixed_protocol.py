"""Fixed protocol, same harness: each detector's full-length CUSUM TPR next to matched-exposure numbers and controls.

Columns (all use Rao et al.'s `cusum_online`, unmodified; α = 0.1, 20 calibration draws):
  full      full-length CUSUM TPR @ realized FPR (the published protocol; length-leaky)
  LM-TPR    failures truncated to pooled success lengths (bias_free_eval / rao_controls)
  LMC       same-task (failure, success) pairs compared at the success's last decision
  @W        matched-time CUSUM at deadline W: only episodes still running at chunk W (both classes) enter,
            every stream is cut to its first W chunks, calibration = held-out surviving successes
            (min(50, n/2)). Exposure is identical by construction; W = 25/50/75/90th pct of success lengths.
Controls: random noise (10 seeds), elapsed counter, elapsed + N(0, 3²), and task-prior (oracle per-task failure
rate + small jitter) — the last measures what task identity alone buys, which @W does not remove (survivors at
large W come from harder tasks).

    python fixed_protocol.py --repo <fm-geometry checkout>   -> fixed_protocol.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rao_controls import evaluate  # noqa: E402  (full / LM-TPR / LMC)

ALPHA, M, DRAWS, QS = 0.1, 50, 20, (0.25, 0.5, 0.75, 0.9)
PI05 = HERE / "results_pi05_rao/fmgeo_out/failure_detection/repeats/k32/repeat_00/pi05__libero_all_rerun"


def at_w(cusum_online, streams, fail, W):
    L = np.array([len(s) for s in streams])
    S = np.flatnonzero(~fail & (L >= W)); F = np.flatnonzero(fail & (L >= W))
    m = min(M, len(S) // 2)
    if m < 10 or len(F) < 5:
        return {"tpr": float("nan"), "fpr": float("nan"), "n_succ": int(len(S)), "n_fail": int(len(F))}
    tp, fp = [], []
    for d in range(DRAWS):
        cal = np.random.default_rng(2000 + d).choice(S, m, replace=False)
        cs = set(cal.tolist())
        r = cusum_online([streams[i][:W] for i in S if i not in cs], [streams[i][:W] for i in F], fpr=ALPHA,
                         calib_streams=[streams[i][:W] for i in cal])
        tp.append(r["tpr"]); fp.append(r["succ_fire_rate"])
    return {"tpr": float(np.mean(tp)), "fpr": float(np.mean(fp)), "n_succ": int(len(S)), "n_fail": int(len(F))}


def run_cell(cusum_online, dets, fail, task):
    L = np.array([len(s) for s in next(iter(dets.values()))])
    Ws = sorted({max(2, int(np.quantile(L[~fail], q))) for q in QS})
    rate = {t: fail[task == t].mean() for t in np.unique(task)}
    sd = np.std(list(rate.values())) or 1.0
    ctrl = {"elapsed": [np.arange(n, dtype=float) for n in L],
            "elapsed+noise": [np.arange(n) + np.random.default_rng(i).normal(0, 3, n) for i, n in enumerate(L)],
            "task-prior": [rate[t] + np.random.default_rng(i).normal(0, 0.05 * sd, n) for i, (t, n) in enumerate(zip(task, L))]}
    out = {"W": Ws, "n_succ": int((~fail).sum()), "n_fail": int(fail.sum()),
           "len_median": [float(np.median(L[~fail])), float(np.median(L[fail]))], "det": {}}

    def one(st, seed=0):
        r = evaluate(cusum_online, st, fail, task, rng_seed=seed)
        r["atW"] = {str(W): at_w(cusum_online, st, fail, W) for W in Ws}
        return r

    for name, st in {**dets, **ctrl}.items():
        out["det"][name] = one(st)
    rr = [one([np.random.default_rng(10_000 * s + i).uniform(size=n) for i, n in enumerate(L)], seed=s) for s in range(10)]
    rnd = {k: float(np.nanmean([x[k] for x in rr])) for k in ("full_tpr", "full_fpr", "lm_tpr", "lm_fpr", "lmc")}
    rnd["atW"] = {w: {k: float(np.nanmean([x["atW"][w][k] for x in rr])) for k in ("tpr", "fpr", "n_succ", "n_fail")} for w in rr[0]["atW"]}
    rnd["atW_sd"] = {w: float(np.nanstd([x["atW"][w]["tpr"] for x in rr])) for w in rr[0]["atW"]}
    out["det"]["random"] = rnd
    return out


def smolvla_cells():
    from bias_free_eval import SUITES, DS, causal_signals, learned, rankmat  # noqa
    for sn, d in SUITES.items():
        ds = DS(HERE / d)
        L = np.array([e["n_chunks"] for e in ds.eps])
        sig = causal_signals(ds); Lm = learned(ds)
        mats = {"accel": sig["sig_accel_pub_real"], "rt": sig["sig_rt_euler10"], "safe_probe": Lm["safe_probe"],
                "ood_knn": Lm["ood_knn"], "fiper": rankmat(Lm["ood_knn"]) + rankmat(sig["fz_spread"])}

        def stream(m, i):
            v = m[i, : L[i]]
            return np.where(np.isfinite(v), v, np.nanmedian(v) if np.isfinite(v).any() else 0.0)

        yield f"SmolVLA/{sn}", {k: [stream(m, i) for i in range(len(L))] for k, m in mats.items()}, ds.y.astype(bool), np.asarray(ds.t)


def pi05_cell(load_episodes):
    groups = sorted(p.name for p in PI05.iterdir() if p.is_dir())
    E = load_episodes([PI05], splits=groups, score_keys=["accel_scores"])
    fail = np.array([not bool(e["success"]) for e in E], dtype=bool)
    task = np.array([f"{e['split']}/{re.sub(r'_State_.*', '', e['task'])}" for e in E])
    yield "pi0.5/LIBERO-all", {"accel": [np.asarray(e["streams"]["accel_scores"], float) for e in E]}, fail, task


def fmt(x):
    return "  –  " if x is None or not np.isfinite(x) else f"{x:.2f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--out", default=str(HERE / "fixed_protocol.json"))
    a = p.parse_args()
    sys.path.insert(0, a.repo)
    from fmaccel.detection.cusum import cusum_online, load_episodes  # their code, unmodified

    res = {}
    for cell, dets, fail, task in [*pi05_cell(load_episodes), *smolvla_cells()]:
        r = run_cell(cusum_online, dets, fail, task); res[cell] = r
        print(f"\n## {cell}: {r['n_succ']} succ / {r['n_fail']} fail, median length {r['len_median'][0]:.0f}/{r['len_median'][1]:.0f}, W = {r['W']}")
        print(f"{'detector':14s} {'full':>11s} {'LM-TPR':>11s} {'LMC':>5s} " + " ".join(f"{'@'+str(w):>11s}" for w in r["W"]))
        for name, o in r["det"].items():
            ws = " ".join(f"{fmt(o['atW'][str(w)]['tpr'])}@{fmt(o['atW'][str(w)]['fpr'])}" for w in r["W"])
            print(f"{name:14s} {fmt(o['full_tpr'])}@{fmt(o['full_fpr'])} {fmt(o['lm_tpr'])}@{fmt(o['lm_fpr'])} {fmt(o['lmc'])} {ws}")
        print("survivors s/f: " + " ".join(f"@{w}:{r['det']['accel']['atW'][str(w)]['n_succ']}/{r['det']['accel']['atW'][str(w)]['n_fail']}" for w in r["W"]))
        Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
