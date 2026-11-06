"""Analysis of signals_extra2 outputs (exploration). Higher = more suspicious; window = first W chunks.

  rt_fresh@n        mean round trip of the first n of 16 fresh samples per chunk (n = 1, 2, 4, 8, 16)
  knn_<emb>_task    mean over window chunks of the cosine distance to the k nearest chunk embeddings from
                    *successful* episodes of the same task (own episode left out); a deployment with
                    known-good rollouts per task
  knn_<emb>_any     same, against successful episodes of all other tasks only (no data for this task)
  knn_<emb>_idx     same task, but neighbours restricted to the same chunk index ±1 (time-aligned)
  stall_<emb>       minus the mean cosine distance between consecutive chunk embeddings (little change = stuck)

    python benchmarks/libero/detectors_explore2.py [--results results_signals_explore]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from balance import load_episodes  # noqa: E402
from detectors_explore import per_task_mean  # noqa: E402
from metrics import auroc, zscore_within  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(HERE / "results_signals_explore"))
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--W", type=int, default=None, help="override window (default: shortest success)")
    a = p.parse_args()
    R = Path(a.results)
    eps = load_episodes(R)
    y = np.array([not e["success"] for e in eps])
    t = np.array([e["task_id"] for e in eps])
    W = a.W or int(min(e["n_chunks"] for e in eps if e["success"]))
    rows = {}
    for l in (R / "extra2_rows.jsonl").read_text().splitlines():
        r = json.loads(l)
        rows[(r["task_id"], r["init_state"], r["idx"])] = r
    Z = np.load(R / "emb.npz")
    S: dict[str, np.ndarray] = {}

    def win(e, f):
        v = [f(e, c["idx"]) for c in e["chunks"][:W]]
        v = [x for x in v if x is not None and np.isfinite(x)]
        return float(np.mean(v)) if v else np.nan

    for n in (1, 2, 4, 8, 16):
        S[f"rt_fresh@{n}"] = np.array([win(e, lambda e, i: np.mean(rows[(e["task_id"], e["init_state"], i)]["rt_fresh_all"][:n])) for e in eps])
    for k in ("median", "max", "std"):
        S[f"rt_fresh16_{k}"] = np.array([win(e, lambda e, i: rows[(e["task_id"], e["init_state"], i)][f"sig_rt_fresh16_{k}"]) for e in eps])
    S["sig_rt_fresh_mean(N=4,old)"] = np.array([win(e, lambda e, i: e["chunks"][i].get("sig_rt_fresh_mean")) for e in eps])
    S["sig_rt_euler10"] = np.array([win(e, lambda e, i: e["chunks"][i].get("sig_rt_euler10")) for e in eps])
    S["sig_accel_pub_real"] = np.array([win(e, lambda e, i: e["chunks"][i].get("sig_accel_pub_real")) for e in eps])

    for name in ("in", "out", "imgout"):
        # all chunk embeddings (whole episodes, not just the window) as the reference pool
        keys, E, own, task, idx, succ = [], [], [], [], [], []
        for j, e in enumerate(eps):
            for c in e["chunks"]:
                kk = f"t{e['task_id']}_i{e['init_state']}_c{c['idx']}_{name}"
                if kk in Z.files:
                    E.append(Z[kk].astype(np.float32)); own.append(j); task.append(e["task_id"]); idx.append(c["idx"])
                    succ.append(e["success"])
        E = np.stack(E); E /= np.linalg.norm(E, axis=1, keepdims=True)
        own, task, idx, succ = map(np.array, (own, task, idx, succ))
        sims = E @ E.T
        sc = {m: np.full(len(eps), np.nan) for m in ("task", "any", "idx")}
        stall = np.full(len(eps), np.nan)
        for j, e in enumerate(eps):
            q = np.flatnonzero((own == j) & (idx < W))
            if not len(q):
                continue
            base = succ & (own != j)
            for m, mask in (("task", base & (task == e["task_id"])), ("any", base & (task != e["task_id"]))):
                if mask.sum() < a.k:
                    continue
                d = 1 - np.sort(sims[np.ix_(q, np.flatnonzero(mask))], axis=1)[:, -a.k:].mean(1)
                sc[m][j] = d.mean()
            ds = []
            for qi in q:
                mask = base & (task == e["task_id"]) & (np.abs(idx - idx[qi]) <= 1)
                if mask.sum() >= a.k:
                    ds.append(1 - np.sort(sims[qi, mask])[-a.k:].mean())
            sc["idx"][j] = np.mean(ds) if ds else np.nan
            qq = np.flatnonzero(own == j)[: W]
            if len(qq) > 1:
                stall[j] = -np.mean([1 - sims[qq[i], qq[i + 1]] for i in range(len(qq) - 1)])
        for m in sc:
            S[f"knn_{name}_{m}"] = sc[m]
        S[f"stall_{name}"] = stall

    out = []
    for k, s in S.items():
        ok = np.isfinite(s)
        out.append((k, auroc(s[ok], y[ok]), auroc(zscore_within(s[ok], t[ok]), y[ok]), per_task_mean(s[ok], y[ok], t[ok]), int(ok.sum())))
    out.sort(key=lambda r: -np.nan_to_num(r[3]))
    print(f"{len(eps)} episodes ({int(y.sum())} fail), W={W}, k={a.k}. Sorted by mean per-task AUROC.")
    print(f"{'detector':32s} {'pooled':>7s} {'ztask':>7s} {'pertask':>7s} {'n':>4s}")
    for k, a1, a2, a3, n in out:
        print(f"{k:32s} {a1:7.3f} {a2:7.3f} {a3:7.3f} {n:4d}")
    np.savez(R / "detectors2_scores.npz", y=y, t=t, **{k.replace("(", "_").replace(")", "").replace(",", "_").replace("=", ""): v for k, v in S.items()})


if __name__ == "__main__":
    main()
