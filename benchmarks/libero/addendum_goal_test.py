"""Addendum A test (PREREGISTRATION_goal_addendumA.md). Fixed before any goal confirmation data was analyzed.

    python benchmarks/libero/addendum_goal_test.py [--results benchmarks/libero/results_goal_confirm]

Needs <results>/episodes (online signals) and <results>/extra2_rows.jsonl + emb.npz (signals_extra2.py).
Detectors (episode score over the first W chunks, W = shortest successful episode):
  D1  rt_fresh@8:      mean over window chunks of the mean round trip of the first 8 of 16 fresh samples
  D2  rank-sum:        rank(D1) + rank(knn_out_idx) + rank(sig_rt_euler10 window mean), global ranks
      knn_out_idx:     mean over window chunks of 1 − mean cosine similarity to the 3 nearest last-layer prefix
                       embeddings among chunks (index within ±1) of the *other successful* episodes of the same task
Reference: sig_accel_pub_real window mean. Metrics: pooled AUROC and mean per-task AUROC (tasks with both classes).
4 tests (D1, D2 × 2 metrics), Bonferroni: confirmed if the 98.75% paired bootstrap CI (2000 resamples, stratified
by task, seed 0) lies above 0. Writes <results>/ADDENDUM_A_RESULT.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from balance import check, load_episodes  # noqa: E402
from metrics import _rankdata, auroc  # noqa: E402

N_BOOT, SEED, LO, HI, K = 2000, 0, 0.625, 99.375, 3


def per_task_mean(s, y, t):
    v = [auroc(s[t == k], y[t == k]) for k in np.unique(t)]
    v = [x for x in v if np.isfinite(x)]
    return float(np.mean(v)) if v else np.nan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(HERE / "results_goal_confirm"))
    a = p.parse_args()
    R = Path(a.results)
    eps = load_episodes(R)
    gate = check(eps)
    y = np.array([not e["success"] for e in eps])
    t = np.array([e["task_id"] for e in eps])
    W = int(min(e["n_chunks"] for e in eps if e["success"]))
    rows = {}
    for l in (R / "extra2_rows.jsonl").read_text().splitlines():
        r = json.loads(l)
        rows[(r["task_id"], r["init_state"], r["idx"])] = r
    Z = np.load(R / "emb.npz")

    def wmean(e, f):
        v = [f(c) for c in e["chunks"][:W]]
        v = [x for x in v if x is not None and np.isfinite(x)]
        return float(np.mean(v)) if v else np.nan

    d1 = np.array([wmean(e, lambda c, e=e: np.mean(rows[(e["task_id"], e["init_state"], c["idx"])]["rt_fresh_all"][:8])) for e in eps])
    rt = np.array([wmean(e, lambda c: c.get("sig_rt_euler10")) for e in eps])
    ref = np.array([wmean(e, lambda c: c.get("sig_accel_pub_real")) for e in eps])
    E, own, task, idx, succ = [], [], [], [], []
    for j, e in enumerate(eps):
        for c in e["chunks"]:
            E.append(Z[f"t{e['task_id']}_i{e['init_state']}_c{c['idx']}_out"].astype(np.float32))
            own.append(j); task.append(e["task_id"]); idx.append(c["idx"]); succ.append(e["success"])
    E = np.stack(E); E /= np.linalg.norm(E, axis=1, keepdims=True)
    own, task, idx, succ = map(np.array, (own, task, idx, succ))
    knn = np.full(len(eps), np.nan)
    for j, e in enumerate(eps):
        ds = []
        for qi in np.flatnonzero((own == j) & (idx < W)):
            m = succ & (own != j) & (task == e["task_id"]) & (np.abs(idx - idx[qi]) <= 1)
            if m.sum() >= K:
                ds.append(1 - np.sort(E[m] @ E[qi])[-K:].mean())
        knn[j] = np.mean(ds) if ds else np.nan
    gr = lambda s: (_rankdata(np.nan_to_num(s, nan=np.nanmedian(s))) - 1) / (len(s) - 1)  # noqa: E731
    d2 = gr(d1) + gr(knn) + gr(rt)
    rng = np.random.default_rng(SEED)
    G = [np.flatnonzero(t == k) for k in np.unique(t)]
    B = [np.concatenate([rng.choice(g, len(g)) for g in G]) for _ in range(N_BOOT)]
    out = {"n": gate["n"], "success": gate["success"], "failure": gate["failure"], "balanced": gate["balanced"], "W": W,
           "ref_pooled": auroc(ref, y), "ref_per_task": per_task_mean(ref, y, t), "n_knn_missing": int(np.isnan(knn).sum())}
    for name, s in (("D1_rt_fresh8", d1), ("D2_ranksum", d2)):
        for mname, f in (("pooled", lambda s, y, t: auroc(s, y)), ("per_task", per_task_mean)):
            diffs = np.array([f(s[i], y[i], t[i]) - f(ref[i], y[i], t[i]) for i in B])
            lo, hi = float(np.nanpercentile(diffs, LO)), float(np.nanpercentile(diffs, HI))
            out[f"{name}_{mname}"] = {"auroc": f(s, y, t), "diff": f(s, y, t) - f(ref, y, t), "ci_98_75": [lo, hi],
                                      "confirmed": bool(lo > 0 and gate["balanced"])}
    (R / "ADDENDUM_A_RESULT.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
