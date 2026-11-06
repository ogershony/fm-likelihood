"""Development search for a failure detector that beats the published acceleration baseline on BOTH dev suites
(libero_10 exploration inits 0–19, libero_goal confirm inits 5–49). Holdout suites (spatial, object) are never read.

Protocol per candidate: episode score = aggregate over the first W chunks (W = shortest successful episode of that
dataset), AUROC with failure = positive, Δ vs sig_accel_pub_real with 95% paired bootstrap CI stratified by task.
Ranks are always label-free (computed over all episodes of the dataset).

    python benchmarks/libero/dev_search.py [--top 40] [--n-boot 500]
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from balance import load_episodes  # noqa: E402
from metrics import _rankdata, auroc  # noqa: E402

DEV = {"L10": HERE / "results_signals_explore", "GOAL": HERE / "results_goal_confirm"}
REF = "sig_accel_pub_real"
SKIP = {"sig_cf_rank", "sig_cf_lse", "sig_cf_margin", "sig_pmi_null"}


def grank(s):
    s = np.where(np.isfinite(s), s, np.nanmedian(s))
    return (_rankdata(s) - 1) / max(len(s) - 1, 1)


class DS:
    def __init__(self, R: Path):
        self.eps = load_episodes(R)
        self.y = np.array([not e["success"] for e in self.eps])
        self.t = np.array([e["task_id"] for e in self.eps])
        self.W = int(min(e["n_chunks"] for e in self.eps if e["success"]))
        self.R = R
        # per-chunk matrices, NaN padded: (n_eps, max_chunks)
        self.C = max(e["n_chunks"] for e in self.eps)
        names = sorted({k for e in self.eps for c in e["chunks"] for k in c if k.startswith("sig_") and k not in SKIP})
        self.M = {}
        for k in names:
            m = np.full((len(self.eps), self.C), np.nan)
            for i, e in enumerate(self.eps):
                for c in e["chunks"]:
                    v = c.get(k)
                    if isinstance(v, (int, float)):
                        m[i, c["idx"]] = v
            if np.isfinite(m[:, 0]).mean() > 0.9:
                self.M[k] = m
        # per-step acceleration profile (all dims): accel_norm has K-1 entries
        an = np.full((len(self.eps), self.C, 9), np.nan)
        for i, e in enumerate(self.eps):
            for c in e["chunks"]:
                if "accel_norm" in c:
                    an[i, c["idx"], : len(c["accel_norm"])] = c["accel_norm"]
        for j in range(9):
            self.M[f"accstep{j}"] = an[..., j]
        self.M["accsteps_last2"] = an[..., -2:].mean(-1)
        self.M["accsteps_first4"] = an[..., :4].mean(-1)
        self.M["accsteps_ratio_late_early"] = an[..., -3:].mean(-1) / (an[..., :3].mean(-1) + 1e-6)
        x2 = R / "extra2_rows.jsonl"
        if x2.exists():
            rows = {}
            for l in x2.read_text().splitlines():
                r = json.loads(l)
                rows[(r["task_id"], r["init_state"], r["idx"])] = r
            m8 = np.full((len(self.eps), self.C), np.nan); msd = m8.copy()
            for i, e in enumerate(self.eps):
                for c in e["chunks"]:
                    r = rows.get((e["task_id"], e["init_state"], c["idx"]))
                    if r:
                        m8[i, c["idx"]] = np.mean(r["rt_fresh_all"][:8]); msd[i, c["idx"]] = np.std(r["rt_fresh_all"])
            self.M["rt_fresh8"] = m8; self.M["rt_fresh_std"] = msd
            self._knn()

    def _knn(self, k=3):
        Z = np.load(self.R / "emb.npz")
        E, own, task, idx = [], [], [], []
        for i, e in enumerate(self.eps):
            for c in e["chunks"]:
                E.append(Z[f"t{e['task_id']}_i{e['init_state']}_c{c['idx']}_out"].astype(np.float32))
                own.append(i); task.append(e["task_id"]); idx.append(c["idx"])
        E = np.stack(E); E /= np.linalg.norm(E, axis=1, keepdims=True)
        own, task, idx = map(np.array, (own, task, idx))
        succ = self.y[own] == False  # noqa: E712
        m = np.full((len(self.eps), self.C), np.nan)
        for q in np.flatnonzero(idx < max(self.W, 4)):
            mask = succ & (own != own[q]) & (task == task[q]) & (np.abs(idx - idx[q]) <= 1)
            if mask.sum() >= k:
                m[own[q], idx[q]] = 1 - np.sort(E[mask] @ E[q])[-k:].mean()
        self.M["knn_emb"] = m

    def agg(self, m, how="mean", W=None):
        W = W or self.W
        v = m[:, :W]
        with np.errstate(all="ignore"):
            if how == "mean":
                return np.nanmean(v, 1)
            if how == "max":
                return np.nanmax(v, 1)
            if how == "last":
                return v[:, -1]
            if how == "tz":  # time-aligned z vs successful episodes at the same chunk index (leave-one-out)
                out = np.full(v.shape, np.nan)
                for j in range(v.shape[1]):
                    col = v[:, j]
                    for i in range(len(col)):
                        ref = col[(~self.y) & np.isfinite(col)]
                        if not self.y[i]:
                            ref = col[(~self.y) & np.isfinite(col) & (np.arange(len(col)) != i)]
                        if len(ref) > 3 and np.isfinite(col[i]):
                            out[i, j] = (col[i] - ref.mean()) / (ref.std() + 1e-9)
                return np.nanmean(out, 1)
            if how == "chunkrank":  # rank within each chunk index across episodes, then mean (label-free)
                out = np.full(v.shape, np.nan)
                for j in range(v.shape[1]):
                    ok = np.isfinite(v[:, j])
                    if ok.sum() > 1:
                        out[ok, j] = (_rankdata(v[ok, j]) - 1) / (ok.sum() - 1)
                return np.nanmean(out, 1)
        raise ValueError(how)


def per_task_mean(s, y, t):
    v = [auroc(s[t == k], y[t == k]) for k in np.unique(t)]
    v = [x for x in v if np.isfinite(x)]
    return float(np.mean(v)) if v else np.nan


def evaluate(ds: DS, s, ref, boots):
    a, r = auroc(s, ds.y), auroc(ref, ds.y)
    d = np.array([auroc(s[i], ds.y[i]) - auroc(ref[i], ds.y[i]) for i in boots])
    return {"auroc": a, "ref": r, "diff": a - r, "lo": float(np.nanpercentile(d, 2.5)), "hi": float(np.nanpercentile(d, 97.5)),
            "per_task": per_task_mean(s, ds.y, ds.t), "per_task_ref": per_task_mean(ref, ds.y, ds.t)}


def candidates(ds: DS) -> dict[str, np.ndarray]:
    C = {}
    for k, m in ds.M.items():
        for how in ("mean", "max", "chunkrank", "tz"):
            C[f"{k}|{how}"] = ds.agg(m, how)
    base = {k: ds.agg(m, "mean") for k, m in ds.M.items()}
    for a, b in itertools.combinations(sorted(base), 2):
        if REF in (a, b) or {a, b} & {"sig_rt_euler10", "rt_fresh8", "knn_emb", "sig_accel_pub_full_real", "sig_straight_pub_real", "sig_accel_pub_all"}:
            C[f"rank({a})+rank({b})"] = grank(base[a]) + grank(base[b])
    # chunk-rank sums (rank within chunk index, then average): robust to the per-chunk alternation
    cr = {k: ds.agg(m, "chunkrank") for k, m in ds.M.items()}
    for b in ("sig_rt_euler10", "rt_fresh8", "knn_emb", "sig_rt_heun32", "sig_straight", "sig_spread"):
        if b in cr:
            C[f"crank({REF})+crank({b})"] = cr[REF] + cr[b]
    if "knn_emb" in cr and "rt_fresh8" in cr:
        C["crank(pub)+crank(rt_fresh8)+crank(knn)"] = cr[REF] + cr["rt_fresh8"] + cr["knn_emb"]
        C["rank(pub)+rank(rt_fresh8)+rank(knn)"] = grank(base[REF]) + grank(base["rt_fresh8"]) + grank(base["knn_emb"])
    return C


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--top", type=int, default=40)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--out", default=str(HERE / "dev_search.json"))
    a = p.parse_args()
    D = {k: DS(v) for k, v in DEV.items()}
    res = {}
    for name, ds in D.items():
        rng = np.random.default_rng(0)
        G = [np.flatnonzero(ds.t == k) for k in np.unique(ds.t)]
        boots = [np.concatenate([rng.choice(g, len(g)) for g in G]) for _ in range(a.n_boot)]
        ref = ds.agg(ds.M[REF], "mean")
        C = candidates(ds)
        print(f"{name}: {len(ds.eps)} eps, W={ds.W}, {len(C)} candidates", flush=True)
        for k, s in C.items():
            if np.isfinite(s).mean() < 0.95:
                continue
            res.setdefault(k, {})[name] = evaluate(ds, np.where(np.isfinite(s), s, np.nanmedian(s)), ref, boots)
    both = {k: v for k, v in res.items() if len(v) == len(D)}
    key = lambda k: min(both[k][n]["diff"] for n in D)  # noqa: E731  worst-suite gain
    ranked = sorted(both, key=key, reverse=True)
    print(f"\n{len(both)} candidates on both suites. Sorted by worst-suite Δ vs {REF} (pooled AUROC).")
    print(f"{'candidate':58s} " + "  ".join(f"{n:>5s} Δ [95% CI]          pertask" for n in D))
    for k in ranked[: a.top]:
        print(f"{k[:58]:58s} " + "  ".join(
            f"{both[k][n]['auroc']:.3f} {both[k][n]['diff']:+.3f} [{both[k][n]['lo']:+.3f},{both[k][n]['hi']:+.3f}] {both[k][n]['per_task']:.3f}" for n in D))
    print("refs: " + "  ".join(f"{n} pooled {both[ranked[0]][n]['ref']:.3f} pertask {both[ranked[0]][n]['per_task_ref']:.3f}" for n in D))
    Path(a.out).write_text(json.dumps({k: both[k] for k in ranked}, indent=1))


if __name__ == "__main__":
    main()
