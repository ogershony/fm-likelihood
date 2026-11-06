"""Online (matched-time) failure detection, exploratory.

At each chunk t, compare only the episodes still running at t (n_chunks > t), scoring each with data from chunks
0..t only. This removes length leakage by construction (every compared episode has the same amount of data), and
"still running" itself, which is a strong failure predictor, is controlled for. A time point is evaluated only if
≥ MIN_CLASS successes and failures are alive.

Every per-chunk signal is causal: a value at chunk c uses observations up to chunk c (pair signals use c−1 → c).
Aggregators over chunks 0..t:  cur (chunk t only), rmean, rmax, rrank (rank among episodes alive at each chunk
index, label-free, then running mean), ewma (exponentially weighted ranks, α = 0.5).
Summaries: early = mean AUROC(t) over t < W, late = over t ≥ W (where online adds new information), all.

    python benchmarks/libero/online_eval.py [--suites L10 GOAL] [--top 40]
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dev_search import DS, REF  # noqa: E402
from dev_search2 import feats  # noqa: E402
from dev_search3 import spearman, src_dir  # noqa: E402
from metrics import _rankdata, auroc  # noqa: E402

SUITES = {"L10": "results_signals_explore", "GOAL": "results_goal_confirm",
          "SPATIAL": "results_spatial", "OBJECT": "results_object"}
MIN_CLASS = 15
EXTRA = ["r(sig_rt_euler10|rmean)+r(pub)", "r(knn_state_k3|rmean)+r(pub)", "r(knn_out_k3|rmean)+r(pub)", "sig_rt_euler10|rmean", "knn_state_k3|rmean"]
AGGS = ("cur", "rmean", "rmax", "rrank", "ewma")


def causal_signals(ds: DS) -> dict[str, np.ndarray]:
    n, C = len(ds.eps), ds.C
    out = {k: m for k, m in ds.M.items() if not k.startswith("accstep") and not k.startswith("accsteps")
           and k != "knn_emb"}

    def put(name, i, c, v):
        out.setdefault(name, np.full((n, C), np.nan))[i, c] = v

    # kNN to other successful same-task episodes at index ±1, all chunks (pool shrinks late: successes end early)
    F, own, task, idx = feats(ds)
    succ = ~ds.y[own]
    for q in range(len(own)):
        pool = np.flatnonzero(succ & (own != own[q]) & (task == task[q]) & (np.abs(idx - idx[q]) <= 1))
        for fk in ("out", "imgout"):
            d = np.sort(1 - F[fk][pool] @ F[fk][q])
            for k in (3, 10):
                if len(d) >= k:
                    put(f"knn_{fk}_k{k}", own[q], idx[q], d[:k].mean())
        dz = np.sort(np.linalg.norm(F["state"][pool] - F["state"][q], axis=1))
        if len(dz) >= 3:
            put("knn_state_k3", own[q], idx[q], dz[:3].mean())
    Z = np.load(src_dir(ds) / "extra3.npz")
    E = np.load(ds.R / "emb.npz")
    iu = np.triu_indices(8, 1)
    tr_f, tr_y, tr_o, tr_c = [], [], [], []
    for i, e in enumerate(ds.eps):
        key = f"t{e['task_id']}_i{e['init_state']}"
        idxs = sorted(c["idx"] for c in e["chunks"])
        X = {c: Z[f"{key}_c{c}"].astype(np.float32) for c in idxs}
        em = {}
        for c in idxs:
            v = E[f"{key}_c{c}_out"].astype(np.float64); em[c] = v / np.linalg.norm(v)
        with np.load(src_dir(ds) / "obs" / f"{key}.npz") as z:
            st, ch = z["state"].astype(np.float64), z["chunk_norm"].astype(np.float64)
        ne = e.get("n_action_steps", 50)
        closes = 0
        for c in idxs:
            x = X[c]; b = x[:8]; d = b - b.mean(0)
            sp = np.linalg.norm(d, axis=(1, 2)).mean()
            put("fz_spread", i, c, sp)
            pa = [np.linalg.norm(x[s:s + 4] - x[:4], axis=(1, 2)).mean() for s in (8, 12, 16)]
            for k, v in zip(("shift", "bright", "pix"), pa):
                put(f"pert_{k}", i, c, v); put(f"pert_{k}_rel", i, c, v / (sp + 1e-6))
            put("pert_all_rel", i, c, np.mean(pa) / (sp + 1e-6))
            if c - 1 in X:
                b0 = X[c - 1][:8]; d0 = b0 - b0.mean(0)
                sp0 = np.linalg.norm(d0, axis=(1, 2)).mean()
                put("fz_persist", i, c, np.linalg.norm(d - d0, axis=(1, 2)).mean() / (sp0 + 1e-6))
                f0, f1 = d0.reshape(8, -1), d.reshape(8, -1)
                cs = (f0 * f1).sum(1) / (np.linalg.norm(f0, axis=1) * np.linalg.norm(f1, axis=1) + 1e-9)
                put("fz_cos", i, c, 1 - cs.mean())
                D0 = np.linalg.norm(f0[:, None] - f0[None], axis=-1)[iu]
                D1 = np.linalg.norm(f1[:, None] - f1[None], axis=-1)[iu]
                put("fz_rsa", i, c, 1 - spearman(D0, D1))
                put("stag_emb", i, c, -(1 - em[c] @ em[c - 1]))
                put("stag_pos", i, c, -np.linalg.norm(st[c, :3] - st[c - 1, :3]))
                m0, m1 = ch[c - 1, :ne, :3].mean(0), ch[c, :ne, :3].mean(0)
                put("revers", i, c, -(m0 @ m1) / (np.linalg.norm(m0) * np.linalg.norm(m1) + 1e-9))
                a = ch[c - 1, :ne]
                tr_f.append(np.r_[a.sum(0), a.mean(0), a[-1], st[c - 1], 1.0]); tr_y.append(st[c] - st[c - 1])
                tr_o.append(i); tr_c.append(c)
            prev = [em[k] for k in idxs if k <= c - 2]
            if prev:
                put("loop_emb", i, c, -min(1 - em[c] @ p for p in prev))
            a = ch[c, :ne]; g = np.sign(a[:, 6])
            put("dither", i, c, int((np.diff(g) != 0).sum()))
            closes += int(((g[1:] > 0) & (g[:-1] <= 0)).sum())
            put("grip_cycles", i, c, closes)
            put("wiggle", i, c, np.linalg.norm(a[:, :3], axis=1).sum() / (np.linalg.norm(a[:, :3].sum(0)) + 1e-6))
    Fm, Y, O, Cc = map(np.array, (tr_f, tr_y, tr_o, tr_c))
    R = np.zeros_like(Y)
    for k in range(5):
        tr, te = O % 5 != k, O % 5 == k
        Wt = np.linalg.solve(Fm[tr].T @ Fm[tr] + 1e-3 * np.eye(Fm.shape[1]), Fm[tr].T @ Y[tr])
        R[te] = Y[te] - Fm[te] @ Wt
    R /= R.std(0) + 1e-9
    for j in range(len(R)):
        put("track", O[j], Cc[j], np.linalg.norm(R[j])); put("track_pos", O[j], Cc[j], np.linalg.norm(R[j, :3]))
    return out


class Online:
    def __init__(self, ds: DS):
        self.ds = ds
        nc = np.array([e["n_chunks"] for e in ds.eps])
        self.alive = np.stack([nc > t for t in range(ds.C)], 1)  # (n, C)
        def ok(t):  # ≥ MIN_CLASS of each class alive, minority ≥ 20% of alive (balance rule)
            ns, nf = (self.alive[:, t] & ~ds.y).sum(), (self.alive[:, t] & ds.y).sum()
            return min(ns, nf) >= MIN_CLASS and min(ns, nf) >= 0.2 * (ns + nf)
        self.T = [t for t in range(ds.C) if ok(t)]

    def chunk_ranks(self, m):
        r = np.full(m.shape, np.nan)
        for c in range(m.shape[1]):
            ok = np.isfinite(m[:, c]) & self.alive[:, c]
            if ok.sum() > 1:
                r[ok, c] = (_rankdata(m[ok, c]) - 1) / (ok.sum() - 1)
        return r

    def scores(self, m, how):
        """(n, C) matrix: score of episode i at time t, from chunks 0..t."""
        with np.errstate(all="ignore"):
            if how == "cur":
                s = m.copy()
            elif how in ("rmean", "rmax"):
                s = np.full(m.shape, np.nan)
                for t in range(m.shape[1]):
                    s[:, t] = (np.nanmean if how == "rmean" else np.nanmax)(m[:, : t + 1], 1)
            elif how == "rrank":
                r = self.chunk_ranks(m); s = np.full(m.shape, np.nan)
                for t in range(m.shape[1]):
                    s[:, t] = np.nanmean(r[:, : t + 1], 1)
            elif how == "ewma":
                r = self.chunk_ranks(m); s = np.full(m.shape, np.nan); acc = np.full(len(m), np.nan)
                for t in range(m.shape[1]):
                    acc = np.where(np.isfinite(acc), np.where(np.isfinite(r[:, t]), 0.5 * acc + 0.5 * r[:, t], acc), r[:, t])
                    s[:, t] = acc
            else:
                raise ValueError(how)
        s[~self.alive] = np.nan
        return s

    def rank_alive(self, s):
        """label-free rank of the score among episodes alive at each t (for rank-sum combinations)."""
        r = np.full(s.shape, np.nan)
        for t in range(s.shape[1]):
            a = self.alive[:, t]
            v = np.where(np.isfinite(s[a, t]), s[a, t], np.nanmedian(s[a, t]) if np.isfinite(s[a, t]).any() else 0)
            r[a, t] = (_rankdata(v) - 1) / max(a.sum() - 1, 1)
        return r

    def curve(self, s, idx=None):
        idx = np.arange(len(self.ds.y)) if idx is None else idx
        y, al = self.ds.y[idx], self.alive[idx]
        out = {}
        for t in self.T:
            a = al[:, t]
            v = s[idx, t][a]
            if np.isfinite(v).mean() < 0.9:
                out[t] = np.nan; continue
            out[t] = auroc(np.where(np.isfinite(v), v, np.nanmedian(v)), y[a])
        return out

    def summary(self, s, idx=None):
        c = self.curve(s, idx)
        W = self.ds.W
        early = [v for t, v in c.items() if t < W]; late = [v for t, v in c.items() if t >= W]
        f = lambda L: float(np.mean(L)) if L and np.all(np.isfinite(L)) else np.nan  # noqa: E731
        return {"early": f(early), "late": f(late), "all": f(list(c.values())), "curve": c}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suites", nargs="+", default=["L10", "GOAL"])
    p.add_argument("--top", type=int, default=40)
    p.add_argument("--n-boot", type=int, default=300)
    a = p.parse_args()
    res = {}
    for sn in a.suites:
        ds = DS(HERE / SUITES[sn]); O = Online(ds)
        print(f"{sn}: W={ds.W}, evaluated t={O.T} (late = t ≥ {ds.W})", flush=True)
        sig = causal_signals(ds)
        S = {f"{k}|{h}": O.scores(m, h) for k, m in sig.items() for h in AGGS}
        S = {k: v for k, v in S.items() if np.isfinite(v[O.alive]).mean() > 0.8}
        S = {k: v for k, v in S.items() if all(np.isfinite(v[O.alive[:, t], t]).mean() >= 0.9 for t in O.T)}
        ref = S[f"{REF}|rmean"]
        Rr = O.rank_alive(ref)
        knn = O.rank_alive(S["knn_out_k3|rmean"]) if "knn_out_k3|rmean" in S else None
        C = dict(S)
        for k, v in S.items():
            if not k.startswith(REF):
                C[f"r({k})+r(pub)"] = O.rank_alive(v) + Rr
                if knn is not None and not k.startswith("knn_out_k3"):
                    C[f"r({k})+r(pub)+r(knn3)"] = O.rank_alive(v) + Rr + knn
        if knn is not None:
            C["[C1on] r(pub)+r(knn3)"] = Rr + knn
        rng = np.random.default_rng(0)
        G = [np.flatnonzero(ds.t == k) for k in np.unique(ds.t)]
        boots = [np.concatenate([rng.choice(g, len(g)) for g in G]) for _ in range(a.n_boot)]
        refsum = O.summary(ref)
        refb = [O.summary(ref, b) for b in boots]
        print(f"  {len(C)} candidates; pub|rmean early {refsum['early']:.3f} late {refsum['late']:.3f}", flush=True)
        for k, v in C.items():
            sm = O.summary(v)
            if not np.isfinite(sm["late"]):
                continue
            res.setdefault(k, {})[sn] = sm | {"d_late": sm["late"] - refsum["late"], "d_all": sm["all"] - refsum["all"]}
        # bootstrap CIs only for the candidates that are positive on all suites so far (cheap)
        res["__boots__" + sn] = (O, boots, refb, C)
    keys = [k for k in res if not k.startswith("__") and len(res[k]) == len(a.suites)]
    ranked = sorted(keys, key=lambda k: min(res[k][s]["d_late"] for s in a.suites), reverse=True)
    for k in ranked[:8] + [k for k in keys if k.startswith(REF) or k.startswith("[C1on]") or k in EXTRA]:
        for sn in a.suites:
            O, boots, refb, C = res["__boots__" + sn]
            d = [O.summary(C[k], b)["late"] - rb["late"] for b, rb in zip(boots, refb)]
            res[k][sn]["ci_late"] = (float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5)))
    hdr = "  ".join(f"{s:>7s}: early  late (Δpub)          all" for s in a.suites)
    print(f"\nsorted by worst-suite Δ(late AUROC) vs pub|rmean\n{'candidate':44s} {hdr}")
    pub = f"{REF}|rmean"
    fixed = [k for k in keys if k.startswith(REF)] + ["[C1on] r(pub)+r(knn3)"] + [k for k in EXTRA if k in keys]
    for k in fixed + ["---"] + ranked[: a.top]:
        if k == "---":
            print("-" * 60); continue
        if k not in res or len(res[k]) < len(a.suites):
            continue
        row = []
        for s in a.suites:
            r = res[k][s]; ci = r.get("ci_late")
            row.append(f"{r['early']:.3f} {r['late']:.3f} ({r['d_late']:+.3f}{'' if ci is None else f' [{ci[0]:+.3f},{ci[1]:+.3f}]'}) {r['all']:.3f}")
        print(f"{k[:44]:44s} " + "  ".join(row))
    print("\nper-t curves (pub|rmean, C1on, best):")
    for k in [pub, "[C1on] r(pub)+r(knn3)", ranked[0]]:
        if k in res and len(res[k]) == len(a.suites):
            print(f"  {k[:44]:44s} " + "  ".join(f"{s}:" + ",".join(f"t{t}={v:.2f}" for t, v in res[k][s]["curve"].items()) for s in a.suites))


if __name__ == "__main__":
    main()
