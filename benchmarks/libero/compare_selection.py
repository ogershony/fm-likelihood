"""Does best-of-N chunk selection improve task success? Paired by (task, init state).

    python benchmarks/libero/compare_selection.py \
        --arm "N=1 (stock)=benchmarks/libero/results" \
        --arm "best-of-4 by logp=benchmarks/libero/results_bon_logp" \
        --arm "best-of-4 by accel=benchmarks/libero/results_bon_accel" \
        --out benchmarks/libero/results_selection.md
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from balance import load_episodes  # noqa: E402


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value; b, c = discordant pair counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", action="append", required=True, help="label=results_dir; the first arm is the reference")
    p.add_argument("--out", default=str(HERE / "results_selection.md"))
    a = p.parse_args()
    arms = []
    for spec in a.arm:
        label, d = spec.rsplit("=", 1)
        eps = load_episodes(Path(d))
        arms.append((label, {(e["task_id"], e["init_state"]): e for e in eps}))
    common = sorted(set.intersection(*(set(m) for _, m in arms)))
    ref_label, ref = arms[0]
    L = ["# Best-of-N chunk selection: task success\n",
         f"Policy `lerobot/smolvla_libero`, `libero_10`, {len(common)} episodes common to all arms "
         f"(same task and init state). Likelihood: K = 8, 1 probe.\n",
         "| arm | success | rate [95% CI] | vs reference: wins / losses | McNemar p | median chunk time (s) |",
         "|---|---|---|---|---|---|"]
    for label, m in arms:
        s = np.array([m[k]["success"] for k in common])
        lo, hi = wilson(int(s.sum()), len(s))
        t = np.median([c["sample_s"] + c["lik_s"] for k in common for c in m[k]["chunks"]])
        if label == ref_label:
            cmp_ = "—"; pv = "—"
        else:
            r = np.array([ref[k]["success"] for k in common])
            b, c = int((s & ~r).sum()), int((~s & r).sum())
            cmp_ = f"{b} / {c}"; pv = f"{mcnemar_exact(b, c):.3f}"
        L.append(f"| {label} | {int(s.sum())}/{len(s)} | {s.mean():.1%} [{lo:.1%}, {hi:.1%}] | {cmp_} | {pv} | {t:.2f} |")
    L.append("\n## Per task\n")
    L.append("| task | " + " | ".join(l for l, _ in arms) + " |")
    L.append("|---" * (len(arms) + 1) + "|")
    for t in sorted({k[0] for k in common}):
        ks = [k for k in common if k[0] == t]
        L.append(f"| {t} | " + " | ".join(f"{sum(m[k]['success'] for k in ks)}/{len(ks)}" for _, m in arms) + " |")
    # how often the two selectors would pick the same candidate (only within one run's logged candidates)
    for label, m in arms[1:]:
        ch = [c for k in common for c in m[k]["chunks"] if "bon_logp_all" in c]
        if ch:
            same = np.mean([int(np.argmax(c["bon_logp_all"])) == int(np.argmin(c["bon_accel_all"])) for c in ch])
            L.append(f"\n{label}: argmax-logp and argmin-accel pick the same candidate in {same:.0%} of {len(ch)} chunks "
                     f"(chance = {1 / len(ch[0]['bon_logp_all']):.0%}).")
    md = "\n".join(L) + "\n"
    Path(a.out).write_text(md)
    print(md)


if __name__ == "__main__":
    main()
