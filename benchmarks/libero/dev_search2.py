"""Round 2 of the dev search: reference-trajectory detectors (need known-good rollouts of the same task).
Per chunk q of episode i, the reference pool is the chunks of the *other successful* episodes of the same task.

  knn_<feat>_k<k>_w<w>   1 − mean cos-sim (emb) or −(mean L2) (state) to the k nearest reference chunks whose
                         index is within ±w of q's (w = 99: any index)
  lag_<feat>             idx(q) − mean index of the 5 nearest reference chunks (any index): > 0 = behind schedule
  maha_<feat>            Mahalanobis distance (PCA 32, shrinkage) to reference chunks at the same index ±1
feat ∈ {in, out, imgout} (policy prefix embeddings), state (8-d proprio), stimg (state ⊕ imgout).
Same protocol / output as dev_search.py.

    python benchmarks/libero/dev_search2.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dev_search import DEV, DS, REF, evaluate, grank  # noqa: E402


def feats(ds: DS):
    Z = np.load(ds.R / "emb.npz")
    own, task, idx, F = [], [], [], {k: [] for k in ("in", "out", "imgout", "state")}
    for i, e in enumerate(ds.eps):
        with np.load(ds.R.parent / "results" / "obs" / f"t{e['task_id']}_i{e['init_state']}.npz"
                     if ds.R.name == "results_signals_explore" else ds.R / "obs" / f"t{e['task_id']}_i{e['init_state']}.npz") as z:
            st = z["state"]
        for c in e["chunks"]:
            for k in ("in", "out", "imgout"):
                F[k].append(Z[f"t{e['task_id']}_i{e['init_state']}_c{c['idx']}_{k}"].astype(np.float32))
            F["state"].append(st[c["idx"]].astype(np.float32))
            own.append(i); task.append(e["task_id"]); idx.append(c["idx"])
    F = {k: np.stack(v) for k, v in F.items()}
    for k in ("in", "out", "imgout"):
        F[k] /= np.linalg.norm(F[k], axis=1, keepdims=True)
    s = F["state"]; F["state"] = (s - s.mean(0)) / (s.std(0) + 1e-6)
    F["stimg"] = np.c_[F["state"] / np.sqrt(F["state"].shape[1]), F["imgout"]]
    return F, *map(np.array, (own, task, idx))


def detectors(ds: DS):
    F, own, task, idx = feats(ds)
    succ = ~ds.y[own]
    n, Wq = len(ds.eps), ds.W
    out = {}
    Q = np.flatnonzero(idx < Wq)
    for fk, X in F.items():
        cos = fk in ("in", "out", "imgout")
        for q_i in [None]:
            pass
        res = {}
        for q in Q:
            pool = np.flatnonzero(succ & (own != own[q]) & (task == task[q]))
            if len(pool) < 5:
                continue
            if cos:
                d = 1 - X[pool] @ X[q]
            else:
                d = np.linalg.norm(X[pool] - X[q], axis=1)
            di = np.abs(idx[pool] - idx[q])
            for k, w in itertools.product((1, 3, 10), (0, 1, 99)):
                m = di <= w
                if m.sum() >= k:
                    res.setdefault(f"knn_{fk}_k{k}_w{w}", {})[q] = np.sort(d[m])[:k].mean()
            nn = np.argsort(d)[:5]
            res.setdefault(f"lag_{fk}", {})[q] = idx[q] - idx[pool[nn]].mean()
        for name, dct in res.items():
            m = np.full((n, ds.C), np.nan)
            for q, v in dct.items():
                m[own[q], idx[q]] = v
            out[name] = m
    return out


def main():
    res = {}
    for name, R in DEV.items():
        ds = DS(R)
        rng = np.random.default_rng(0)
        G = [np.flatnonzero(ds.t == k) for k in np.unique(ds.t)]
        boots = [np.concatenate([rng.choice(g, len(g)) for g in G]) for _ in range(500)]
        ref = ds.agg(ds.M[REF], "mean")
        M = detectors(ds)
        C = {}
        for k, m in M.items():
            s = ds.agg(m, "mean")
            C[k] = s
            C[f"rank({k})+rank(pub)"] = grank(s) + grank(ref)
            C[f"rank({k})+rank(pub)+rank(rt8)"] = grank(s) + grank(ref) + grank(ds.agg(ds.M["rt_fresh8"], "mean"))
        print(f"{name}: {len(C)} candidates", flush=True)
        for k, s in C.items():
            if np.isfinite(s).mean() < 0.95:
                continue
            res.setdefault(k, {})[name] = evaluate(ds, np.where(np.isfinite(s), s, np.nanmedian(s)), ref, boots)
    both = {k: v for k, v in res.items() if len(v) == len(DEV)}
    ranked = sorted(both, key=lambda k: min(both[k][n]["diff"] for n in DEV), reverse=True)
    print(f"{'candidate':46s} " + "  ".join(f"{n:>5s} Δ [95% CI]          pertask" for n in DEV))
    for k in ranked[:40]:
        print(f"{k[:46]:46s} " + "  ".join(
            f"{both[k][n]['auroc']:.3f} {both[k][n]['diff']:+.3f} [{both[k][n]['lo']:+.3f},{both[k][n]['hi']:+.3f}] {both[k][n]['per_task']:.3f}" for n in DEV))


if __name__ == "__main__":
    main()
