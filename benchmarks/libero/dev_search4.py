"""Round 4 of the dev search (exploratory, dev suites only), label-free behaviour signals from saved data:
  stag_emb      −cosine distance of the VLM embedding between consecutive chunks (high = not moving = stuck)
  loop_emb      min cosine distance of chunk c's embedding to any earlier chunk c' ≤ c−2 (low = revisiting) → negated
  stag_pos      −‖Δ eef position‖ between consecutive chunk boundaries
  revers        reversal between consecutive executed chunks: −cos(mean pos-action of chunk c, chunk c+1)
  dither        number of gripper sign flips inside the executed part of the chunk
  wiggle        path length / net displacement of the commanded pos-actions within the executed chunk
  grip_empty    closed-gripper command with an (almost) fully closed gripper: grasp missed (state dims 6,7 = fingers)
  grip_cycles   cumulative number of gripper close events up to chunk c
Episode score = mean or max over the first W chunks, plus rank-sums with pub and with C1.

    python benchmarks/libero/dev_search4.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dev_search import DEV, DS, REF, evaluate, grank  # noqa: E402
from dev_search2 import detectors  # noqa: E402
from dev_search3 import src_dir  # noqa: E402


def behav(ds: DS) -> dict[str, np.ndarray]:
    E = np.load(ds.R / "emb.npz")
    n, C = len(ds.eps), ds.C
    out: dict[str, np.ndarray] = {}

    def put(name, i, c, v):
        out.setdefault(name, np.full((n, C), np.nan))[i, c] = v

    for i, e in enumerate(ds.eps):
        with np.load(src_dir(ds) / "obs" / f"t{e['task_id']}_i{e['init_state']}.npz") as z:
            st, ch = z["state"].astype(np.float64), z["chunk_norm"].astype(np.float64)
        ne = e.get("n_action_steps", 50)
        idxs = sorted(c["idx"] for c in e["chunks"])
        em = {}
        for c in idxs:
            v = E[f"t{e['task_id']}_i{e['init_state']}_c{c}_out"].astype(np.float64)
            em[c] = v / np.linalg.norm(v)
        closes = 0
        for c in idxs:
            if c - 1 in em:
                put("stag_emb", i, c, -(1 - em[c] @ em[c - 1]))
            prev = [em[k] for k in idxs if k <= c - 2]
            if prev:
                put("loop_emb", i, c, -min(1 - em[c] @ p for p in prev))
            if c + 1 < len(st):
                put("stag_pos", i, c, -np.linalg.norm(st[c + 1, :3] - st[c, :3]))
            if c < len(ch):
                a = ch[c, :ne]
                if c + 1 < len(ch):
                    m1, m2 = a[:, :3].mean(0), ch[c + 1, :ne, :3].mean(0)
                    put("revers", i, c, -(m1 @ m2) / (np.linalg.norm(m1) * np.linalg.norm(m2) + 1e-9))
                g = np.sign(a[:, 6])
                flips = int((np.diff(g) != 0).sum())
                put("dither", i, c, flips)
                closes += int(((g[1:] > 0) & (g[:-1] <= 0)).sum())
                put("grip_cycles", i, c, closes)
                path = np.linalg.norm(a[:, :3], axis=1).sum()
                put("wiggle", i, c, path / (np.linalg.norm(a[:, :3].sum(0)) + 1e-6))
                put("grip_empty", i, c, float(a[-1, 6] > 0) * -abs(st[c, 6] - st[c, 7]))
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
        c1 = grank(ref) + grank(fill(ds.agg(detectors(ds)["knn_out_k10_w1"], "mean")))
        a_c1 = evaluate(ds, c1, ref, boots[:1])["auroc"]
        C = {"[C1]": c1}
        for k, m in behav(ds).items():
            for how in ("mean", "max"):
                s = ds.agg(m, how)
                if np.isfinite(s).mean() < 0.95:
                    continue
                s = fill(s)
                for sign, tag in ((1, ""), (-1, "-")):
                    C[f"{tag}{k}|{how}"] = sign * s
                C[f"rank({k}|{how})+rank(pub)"] = grank(s) + grank(ref)
                C[f"rank({k}|{how})+C1"] = grank(s) + c1
        print(f"{name}: {len(ds.eps)} eps, W={ds.W}, {len(C)} candidates", flush=True)
        for k, s in C.items():
            r = evaluate(ds, s, ref, boots)
            r["vs_c1"] = r["auroc"] - a_c1
            res.setdefault(k, {})[name] = r
    both = {k: v for k, v in res.items() if len(v) == len(DEV)}
    ranked = sorted(both, key=lambda k: min(both[k][n]["diff"] for n in DEV), reverse=True)
    print(f"{'candidate':36s} " + "  ".join(f"{n:>5s} AUROC Δpub [95% CI]      ΔC1   pertask" for n in DEV))
    for k in ranked:
        print(f"{k[:36]:36s} " + "  ".join(
            f"{both[k][n]['auroc']:.3f} {both[k][n]['diff']:+.3f} [{both[k][n]['lo']:+.3f},{both[k][n]['hi']:+.3f}] "
            f"{both[k][n]['vs_c1']:+.3f} {both[k][n]['per_task']:.3f}" for n in DEV))


if __name__ == "__main__":
    main()
