"""Controls and length-matched metrics on the per-episode streams written by Rao et al.'s own scorer
(experiments/failure_detection.py score → <repeat dir>/<task_group>/<Task>.json, read with their load_episodes).

For the pooled LIBERO-all cell (their Table 2 cell) and for each suite:
  accel (their accel_scores stream), random noise (10 seeds), elapsed counter, elapsed + N(0, 3²)
  → full-length CUSUM TPR @ realized FPR (their cusum_online, M=50 held-out successes, 20 draws, α=0.1)
  → LM-TPR @ FPR (failures truncated to pooled success lengths) and LMC (same-task pairs at the success's last decision)

    python rao_controls.py --repo <fm-geometry> --scored <repeat dir> --out rao_controls.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ALPHA, M, DRAWS = 0.1, 50, 20


def cusum_path(s, mu0, k):
    out, S = np.empty(len(s)), 0.0
    for t, x in enumerate(s):
        S = max(0.0, S + x - mu0 - k); out[t] = S
    return out


def lmc(streams, fail, task, L, mu0, k):
    Z = [cusum_path(s, mu0, k) for s in streams]
    num = den = 0.0
    for tk in np.unique(task):
        F = np.flatnonzero((task == tk) & fail); S = np.flatnonzero((task == tk) & ~fail)
        for s in S:
            t = L[s] - 1
            zf = np.array([Z[f][min(t, L[f] - 1)] for f in F])
            num += (zf > Z[s][t]).sum() + 0.5 * (zf == Z[s][t]).sum(); den += len(F)
    return num / den if den else float("nan")


def evaluate(cusum_online, streams, fail, task, rng_seed=0):
    L = np.array([len(s) for s in streams])
    succ = np.flatnonzero(~fail); F = np.flatnonzero(fail)
    r = {k: [] for k in ("full_tpr", "full_fpr", "lead", "lm_tpr", "lm_fpr", "lmc")}
    for d in range(DRAWS):
        cal = np.random.default_rng(1000 + d).choice(succ, M, replace=False)
        cs = set(cal.tolist()); ev = [i for i in succ if i not in cs]
        calib = [streams[i] for i in cal]; ev_s = [streams[i] for i in ev]
        full = cusum_online(ev_s, [streams[i] for i in F], fpr=ALPHA, calib_streams=calib)
        r["full_tpr"].append(full["tpr"]); r["full_fpr"].append(full["succ_fire_rate"]); r["lead"].append(full["median_lead"])
        g = np.random.default_rng(rng_seed * 100 + d)
        trunc = [streams[f][: min(L[f], int(g.choice(L[ev])))] for f in F]
        lm = cusum_online(ev_s, trunc, fpr=ALPHA, calib_streams=calib)
        r["lm_tpr"].append(lm["tpr"]); r["lm_fpr"].append(lm["succ_fire_rate"])
        if d < 5:
            r["lmc"].append(lmc(streams, fail, task, L, full["mu0"], full["k"]))
    return {k: float(np.nanmean(v)) for k, v in r.items()} | {"full_tpr_std": float(np.std(r["full_tpr"]))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--scored", required=True)
    p.add_argument("--out", default="rao_controls.json")
    a = p.parse_args()
    sys.path.insert(0, a.repo)
    from fmaccel.detection.cusum import cusum_online, load_episodes  # their code, unmodified

    root = Path(a.scored)
    groups = sorted(d.name for d in root.iterdir() if d.is_dir())
    eps = load_episodes([root], splits=groups, score_keys=["accel_scores"])
    print(f"{len(eps)} episodes over {groups}")
    res = {}
    for cell in ["LIBERO-all"] + groups:
        E = [e for e in eps if cell == "LIBERO-all" or e["split"] == cell]
        # their FD task names encode instruction + initial state ("Task_<instr>_State_<...>_Action"): group by instruction
        fail = np.array([not e["success"] for e in E])
        task = np.array([f"{e['split']}/{re.sub(r'_State_.*', '', e['task'])}" for e in E])
        L = np.array([e["n_chunks"] for e in E])
        acc = [np.asarray(e["streams"]["accel_scores"], float) for e in E]
        if (~fail).sum() < M + 10 or fail.sum() < 5:
            res[cell] = {"note": f"too few episodes: {int((~fail).sum())} succ / {int(fail.sum())} fail"}
            print(cell, res[cell]["note"]); continue
        out = {"n_succ": int((~fail).sum()), "n_fail": int(fail.sum()), "n_task_cells": int(len(np.unique(task))),
               "n_lmc_pairs": int(sum(((task == t) & fail).sum() * ((task == t) & ~fail).sum() for t in np.unique(task))),
               "len_succ_median": float(np.median(L[~fail])), "len_fail_median": float(np.median(L[fail])),
               "len_fail_range": [int(L[fail].min()), int(L[fail].max())]}
        out["accel"] = evaluate(cusum_online, acc, fail, task)
        rr = [evaluate(cusum_online, [np.random.default_rng(10_000 * s + i).uniform(size=len(x)) for i, x in enumerate(acc)],
                       fail, task, rng_seed=s) for s in range(10)]
        out["random"] = {k: float(np.mean([x[k] for x in rr])) for k in rr[0]}
        out["random_sd"] = {k: float(np.std([x[k] for x in rr])) for k in rr[0]}
        out["elapsed"] = evaluate(cusum_online, [np.arange(len(x), dtype=float) for x in acc], fail, task)
        out["elapsed+noise"] = evaluate(cusum_online, [np.arange(len(x)) + np.random.default_rng(i).normal(0, 3, len(x))
                                                       for i, x in enumerate(acc)], fail, task)
        res[cell] = out
        print(f"\n{cell}: {out['n_task_cells']} tasks, {out['n_lmc_pairs']} same-task pairs; {out['n_succ']} succ / {out['n_fail']} fail; median length {out['len_succ_median']:.0f} / {out['len_fail_median']:.0f}")
        for k in ("accel", "random", "random_sd", "elapsed", "elapsed+noise"):
            o = out[k]
            print(f"  {k:14s} full CUSUM TPR {o['full_tpr']:.3f} @ FPR {o['full_fpr']:.3f} (lead {o['lead']:.1f})   "
                  f"LM-TPR {o['lm_tpr']:.3f} @ FPR {o['lm_fpr']:.3f}   LMC {o['lmc']:.3f}")
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
