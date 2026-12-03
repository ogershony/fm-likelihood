#!/usr/bin/env python3
"""Reproduce every exact non-parametric p-value from episodes_all_141.csv (zero external dependencies)."""
import csv, math, pathlib, random
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "episodes_all_141.csv"
if not CSV_PATH.exists():
    CSV_PATH = pathlib.Path(__file__).resolve().parent / "episodes_all_141.csv"

rows = list(csv.DictReader(CSV_PATH.open()))
print(f"Loaded {len(rows)} episodes from {CSV_PATH.name}")


def fisher_exact(a, b, c, d):
    """Exact 1-sided (greater) and 2-sided Fisher test for [[a, b], [c, d]]."""
    r1, r2 = a + b, c + d
    c1, n = a + c, a + b + c + d
    def hyper(k):
        return math.comb(r1, k) * math.comb(r2, c1 - k) / math.comb(n, c1)
    p_obs = hyper(a)
    lo, hi = max(0, c1 - r2), min(r1, c1)
    p_1s = sum(hyper(k) for k in range(a, hi + 1))
    p_2s = sum(hyper(k) for k in range(lo, hi + 1) if hyper(k) <= p_obs + 1e-12)
    return min(1.0, p_1s), min(1.0, p_2s)


def mcnemar_exact(f_to_s, s_to_f):
    n = f_to_s + s_to_f
    if n == 0:
        return 1.0, 1.0
    p_1s = sum(math.comb(n, k) for k in range(f_to_s, n + 1)) / (2 ** n)
    m = min(f_to_s, s_to_f)
    p_2s = min(1.0, 2.0 * sum(math.comb(n, k) for k in range(0, m + 1)) / (2 ** n))
    return p_1s, p_2s


def paired_perm_p(diffs, n_perm=50000, seed=42):
    """Exact/Monte-Carlo 1-sided paired sign-flip permutation p-value (testing mean < 0)."""
    obs = sum(diffs) / len(diffs)
    if len(diffs) <= 16:
        tot = 1 << len(diffs)
        cnt = 0
        for mask in range(tot):
            s = sum(-d if (mask >> i) & 1 else d for i, d in enumerate(diffs))
            if s / len(diffs) <= obs + 1e-12:
                cnt += 1
        return obs, cnt / tot
    rng = random.Random(seed)
    cnt = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if s / len(diffs) <= obs + 1e-12:
            cnt += 1
    return obs, (cnt + 1) / (n_perm + 1)


# 1. Core Multi-Position Benchmark (Tranche 1: v19 + v27, n = 49)
t1 = [r for r in rows if r["tranche"] == "tranche1_nscale"]
print(f"\n=== CORE MULTI-POSITION BENCHMARK (Tranche 1, n = {len(t1)}) ===")
for n_val in (1, 4, 16):
    sub = [r for r in t1 if int(r["n_cand"]) == n_val]
    ok = sum(int(r["success"]) for r in sub)
    ds = [float(r["dist_to_bin_px"]) for r in sub if r["dist_to_bin_px"]]
    durs = [float(r["dur_s"]) for r in sub if r["dur_s"]]
    print(f"  N={n_val:<2d}: {ok:2d}/{len(sub):2d} ({100*ok/len(sub):5.1f}%) | mean dBin={sum(ds)/len(ds):5.1f}px | mean dur={sum(durs)/len(durs):4.2f}s")

n1 = [r for r in t1 if int(r["n_cand"]) == 1]
n4 = [r for r in t1 if int(r["n_cand"]) == 4]
n16 = [r for r in t1 if int(r["n_cand"]) == 16]
bon_t1 = [r for r in t1 if int(r["n_cand"]) >= 4]

for label, grp in [("N=4 vs N=1", n4), ("N=16 vs N=1", n16), ("Pooled BoN (4,16) vs N=1", bon_t1)]:
    a = sum(int(r["success"]) for r in grp)
    b = len(grp) - a
    c = sum(int(r["success"]) for r in n1)
    d = len(n1) - c
    p1, p2 = fisher_exact(a, b, c, d)
    print(f"  Fisher {label:26s}: {a}/{len(grp)} vs {c}/{len(n1)} | 1s p={p1:.5f} | 2s p={p2:.5f}")

# Paired block stats (Tranche 1)
by_blk = defaultdict(dict)
for r in t1:
    by_blk[(r["run_name"], int(r["block"]))][int(r["n_cand"])] = r
for n_hi in (4, 16):
    fs = sf = 0
    dd = []
    for k, d in sorted(by_blk.items()):
        if 1 in d and n_hi in d:
            s1, sh = int(d[1]["success"]), int(d[n_hi]["success"])
            if s1 == 0 and sh == 1: fs += 1
            elif s1 == 1 and sh == 0: sf += 1
            dd.append(float(d[n_hi]["dist_to_bin_px"]) - float(d[1]["dist_to_bin_px"]))
    pm1, pm2 = mcnemar_exact(fs, sf)
    md, pd = paired_perm_p(dd)
    print(f"  Paired N={n_hi:<2d} vs N=1 ({len(dd)} blocks): F->S={fs}, S->F={sf} (McNemar 1s p={pm1:.5f}, 2s p={pm2:.5f}) | dBin {md:+.1f}px (perm p={pd:.5f})")

# 2. Grand Pooled All 141 Episodes
bon_all = [r for r in rows if int(r["n_cand"]) >= 4]
n1_all  = [r for r in rows if int(r["n_cand"]) == 1]
a = sum(int(r["success"]) for r in bon_all); b = len(bon_all) - a
c = sum(int(r["success"]) for r in n1_all);  d = len(n1_all) - c
p1, p2 = fisher_exact(a, b, c, d)
print(f"\n=== GRAND POOLED ALL {len(rows)} EPISODES ===")
print(f"  All Best-of-N (N>=4): {a}/{len(bon_all)} ({100*a/len(bon_all):.1f}%) vs N=1: {c}/{len(n1_all)} ({100*c/len(n1_all):.1f}%)")
print(f"  Exact Fisher: 1s p={p1:.5f} | 2s p={p2:.5f}")
