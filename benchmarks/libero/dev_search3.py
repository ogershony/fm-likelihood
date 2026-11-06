"""Round 3 of the dev search (exploratory, dev suites only): fixed-noise coherence (4), tracking surprise (5, proxy),
perturbation sensitivity (6). Same protocol as dev_search.py: window mean over the first W chunks, AUROC with
failure = positive, Δ vs sig_accel_pub_real with a 95% paired bootstrap CI stratified by task.

Per chunk c, from extra3.npz (rows 0-7: base obs at fixed noises z_1..8; 8-11 shift, 12-15 bright, 16-19 pixnoise
at z_1..4). d_z(c) = x_z(c) − mean_z x_z(c) is noise z's offset from the sample mean.
  fz_persist[_h]   mean_z ‖d_z(c+1) − d_z(c)‖ / mean_z ‖d_z(c)‖   (≈0: noise→mode map persists; ≈√2: reshuffled)
  fz_cos           1 − mean_z cos(d_z(c), d_z(c+1))
  fz_rsa           1 − Spearman corr of the 8×8 pairwise-distance matrices at c and c+1 (mode partition persistence)
  fz_spread[_h]    mean_z ‖d_z(c)‖ (fixed-noise sample spread)
  pert_<k>[_rel][_h]  mean_z ‖x_z^pert(c) − x_z(c)‖ (rel: / fz_spread), k ∈ shift, bright, pix, all
  track[_pos]      tracking surprise: ‖Δstate − ridge(commanded chunk sum, state)‖, ridge fit label-free on all
                   chunks of the dataset with 5-fold cross-fitting by episode
_h = only the first 10 steps of each chunk (the actions executed soonest). Pairs with c+1 are assigned to chunk c.

    python benchmarks/libero/dev_search3.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dev_search import DEV, DS, REF, evaluate, grank  # noqa: E402
from dev_search2 import detectors  # noqa: E402


def src_dir(ds: DS) -> Path:
    return ds.R.parent / "results" if ds.R.name == "results_signals_explore" else ds.R


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


def new_detectors(ds: DS) -> dict[str, np.ndarray]:
    Z = np.load(src_dir(ds) / "extra3.npz")
    n, C = len(ds.eps), ds.C
    out: dict[str, np.ndarray] = {}

    def put(name, i, c, v):
        out.setdefault(name, np.full((n, C), np.nan))[i, c] = v

    iu = np.triu_indices(8, 1)
    for i, e in enumerate(ds.eps):
        X = {c["idx"]: Z[f"t{e['task_id']}_i{e['init_state']}_c{c['idx']}"].astype(np.float32) for c in e["chunks"]}
        for c, x in X.items():
            for h, sl in (("", slice(None)), ("_h", slice(0, 10))):
                b = x[:8, sl]; d = b - b.mean(0)
                sp = np.linalg.norm(d, axis=(1, 2)).mean()
                put("fz_spread" + h, i, c, sp)
                pa = []
                for k, s in (("shift", 8), ("bright", 12), ("pix", 16)):
                    v = np.linalg.norm(x[s:s + 4, sl] - x[:4, sl], axis=(1, 2)).mean()
                    pa.append(v)
                    put(f"pert_{k}{h}", i, c, v); put(f"pert_{k}_rel{h}", i, c, v / (sp + 1e-6))
                put(f"pert_all{h}", i, c, np.mean(pa)); put(f"pert_all_rel{h}", i, c, np.mean(pa) / (sp + 1e-6))
                if c + 1 in X:
                    b2 = X[c + 1][:8, sl]; d2 = b2 - b2.mean(0)
                    put("fz_persist" + h, i, c, np.linalg.norm(d2 - d, axis=(1, 2)).mean() / (sp + 1e-6))
                    f1, f2 = d.reshape(8, -1), d2.reshape(8, -1)
                    cs = (f1 * f2).sum(1) / (np.linalg.norm(f1, axis=1) * np.linalg.norm(f2, axis=1) + 1e-9)
                    put("fz_cos" + h, i, c, 1 - cs.mean())
                    D1 = np.linalg.norm(f1[:, None] - f1[None], axis=-1)[iu]
                    D2 = np.linalg.norm(f2[:, None] - f2[None], axis=-1)[iu]
                    put("fz_rsa" + h, i, c, 1 - spearman(D1, D2))
    # tracking surprise (proxy for "realized vs intended"): obs npz holds state + executed chunk at each boundary
    feats, targ, own, cidx = [], [], [], []
    for i, e in enumerate(ds.eps):
        with np.load(src_dir(ds) / "obs" / f"t{e['task_id']}_i{e['init_state']}.npz") as z:
            st, ch = z["state"], z["chunk_norm"]
        ne = e.get("n_action_steps", 50)
        for c in range(len(st) - 1):
            feats.append(np.r_[ch[c, :ne].sum(0), ch[c, :ne].mean(0), ch[c, ne - 1], st[c], 1.0])
            targ.append(st[c + 1] - st[c]); own.append(i); cidx.append(c)
    F, Y, own, cidx = map(np.array, (feats, targ, own, cidx))
    fold = own % 5
    R = np.zeros_like(Y)
    for k in range(5):
        tr, te = fold != k, fold == k
        W = np.linalg.solve(F[tr].T @ F[tr] + 1e-3 * np.eye(F.shape[1]), F[tr].T @ Y[tr])
        R[te] = Y[te] - F[te] @ W
    R /= R.std(0) + 1e-9
    for j in range(len(R)):
        put("track", own[j], cidx[j], np.linalg.norm(R[j]))
        put("track_pos", own[j], cidx[j], np.linalg.norm(R[j, :3]))
        put("track_grip", own[j], cidx[j], np.linalg.norm(R[j, 6:]))
    # pair-based scores at chunk c use chunk c+1: keep only pairs fully inside the window, otherwise whether c+1
    # exists depends on episode length (= on the label)
    for k in list(out):
        if k.startswith("fz_persist") or k.startswith("fz_cos") or k.startswith("fz_rsa"):
            out[k][:, ds.W - 1:] = np.nan
    return out


def main():
    res = {}
    for name, R in DEV.items():
        ds = DS(R)
        rng = np.random.default_rng(0)
        G = [np.flatnonzero(ds.t == k) for k in np.unique(ds.t)]
        boots = [np.concatenate([rng.choice(g, len(g)) for g in G]) for _ in range(500)]
        fill = lambda v: np.where(np.isfinite(v), v, np.nanmedian(v))  # noqa: E731
        ref = fill(ds.agg(ds.M[REF], "mean"))
        k10 = fill(ds.agg(detectors(ds)["knn_out_k10_w1"], "mean"))
        c1 = grank(ref) + grank(k10)
        M = new_detectors(ds)
        C = {"[C1] rank(pub)+rank(knn10)": c1}
        for k, m in M.items():
            for how in ("mean", "max"):
                s = ds.agg(m, how)
                if np.isfinite(s).mean() < 0.95:
                    continue
                s = fill(s)
                C[f"{k}|{how}"] = s
                C[f"rank({k}|{how})+rank(pub)"] = grank(s) + grank(ref)
                C[f"rank({k}|{how})+C1"] = grank(s) + c1
        print(f"{name}: {len(ds.eps)} eps, W={ds.W}, {len(C)} candidates", flush=True)
        for k, s in C.items():
            r = evaluate(ds, s, ref, boots)
            r["vs_c1"] = r["auroc"] - evaluate(ds, c1, ref, boots[:1])["auroc"]
            res.setdefault(k, {})[name] = r
    both = {k: v for k, v in res.items() if len(v) == len(DEV)}
    ranked = sorted(both, key=lambda k: min(both[k][n]["diff"] for n in DEV), reverse=True)
    print(f"{'candidate':40s} " + "  ".join(f"{n:>5s} AUROC Δpub [95% CI]      ΔC1   pertask" for n in DEV))
    for k in ranked:
        print(f"{k[:40]:40s} " + "  ".join(
            f"{both[k][n]['auroc']:.3f} {both[k][n]['diff']:+.3f} [{both[k][n]['lo']:+.3f},{both[k][n]['hi']:+.3f}] "
            f"{both[k][n]['vs_c1']:+.3f} {both[k][n]['per_task']:.3f}" for n in DEV))
    print("refs: " + "  ".join(f"{n} pub {both[ranked[0]][n]['ref']:.3f} pertask {both[ranked[0]][n]['per_task_ref']:.3f}" for n in DEV))


if __name__ == "__main__":
    main()
