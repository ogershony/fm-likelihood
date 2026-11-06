"""Class-balance gate: analysis needs >= 20% successes AND >= 20% failures (and >= 40 of the
minority class). If not met, print the top-up command (more init states on the tasks that
produce the most minority-class episodes).

    python benchmarks/libero/balance.py [--results DIR]     # exit 0 = balanced, 1 = needs top-up
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIN_FRAC, MIN_COUNT, N_INIT = 0.20, 40, 50


def load_episodes(results: Path) -> list[dict]:
    eps = []
    for f in sorted((results / "episodes").glob("task*.jsonl")):
        eps += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return eps


def check(eps: list[dict]) -> dict:
    n = len(eps)
    ns = sum(e["success"] for e in eps)
    nf = n - ns
    per_task = {}
    for e in eps:
        t = per_task.setdefault(e["task_id"], {"n": 0, "success": 0, "inits": []})
        t["n"] += 1; t["success"] += e["success"]; t["inits"].append(e["init_state"])
    minority = "failure" if nf <= ns else "success"
    n_min = min(ns, nf)
    ok = n > 0 and n_min / n >= MIN_FRAC and n_min >= MIN_COUNT
    return {"n": n, "success": ns, "failure": nf, "success_rate": ns / n if n else float("nan"),
            "minority": minority, "minority_frac": n_min / n if n else 0.0, "balanced": ok, "per_task": per_task}


def topup_plan(rep: dict) -> dict[int, list[int]]:
    """Episodes still needed, assigned to tasks in proportion to their minority-class rate."""
    n, n_min = rep["n"], min(rep["success"], rep["failure"])
    # need n_min + x >= MIN_FRAC (n + x) and n_min + x >= MIN_COUNT, assuming new episodes come from
    # tasks with minority rate r: solve per-episode expected gain r.
    rates = {}
    for t, s in rep["per_task"].items():
        m = s["n"] - s["success"] if rep["minority"] == "failure" else s["success"]
        rates[t] = (m + 0.5) / (s["n"] + 1)  # smoothed
    plan: dict[int, list[int]] = {}
    free = {t: [i for i in range(N_INIT) if i not in s["inits"]] for t, s in rep["per_task"].items()}
    exp_min, exp_n = float(n_min), float(n)
    order = sorted(rates, key=rates.get, reverse=True)
    while exp_min < max(MIN_FRAC * exp_n, MIN_COUNT):
        cand = [t for t in order if free[t]]
        if not cand:
            break
        for t in cand:  # round-robin over the best tasks, 5 at a time
            take, free[t] = free[t][:5], free[t][5:]
            plan.setdefault(t, []).extend(take)
            exp_min += rates[t] * len(take); exp_n += len(take)
            if exp_min >= max(MIN_FRAC * exp_n, MIN_COUNT):
                break
        order = [t for t in order if rates[t] >= MIN_FRAC] or order
    return plan


def fmt_ids(ids: list[int]) -> str:
    return ",".join(map(str, sorted(ids)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(HERE / "results"))
    a = p.parse_args()
    rep = check(load_episodes(Path(a.results)))
    print(f"episodes {rep['n']}: {rep['success']} success, {rep['failure']} failure "
          f"(success rate {rep['success_rate']:.1%}); minority = {rep['minority']} at {rep['minority_frac']:.1%}")
    for t, s in sorted(rep["per_task"].items()):
        print(f"  task {t}: {s['success']}/{s['n']} success")
    if rep["balanced"]:
        print(f"BALANCED (>= {MIN_FRAC:.0%} each class, >= {MIN_COUNT} minority)")
        sys.exit(0)
    plan = topup_plan(rep)
    print(f"NOT BALANCED. Top-up plan ({sum(map(len, plan.values()))} episodes):")
    for t, ids in sorted(plan.items()):
        print(f"  INITS={fmt_ids(ids)} sbatch --array={t} benchmarks/libero/rollout.sbatch")
    if not plan:
        print("  all 50 init states used on every task: add libero_goal or use analyze.py --balanced")
    sys.exit(1)


if __name__ == "__main__":
    main()
