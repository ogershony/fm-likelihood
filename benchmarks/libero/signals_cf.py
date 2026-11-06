"""Instruction-counterfactual likelihood ratios and extra sampler-error signals, offline on saved
observations. All signals are oriented higher = more suspicious.

Counterfactual (same observation, same executed chunk, same probes; only the instruction changes):
  sig_pmi_null    −[logp(a|o,ℓ) − logp(a|o,"")]                 language does not support the action
  sig_cf_margin   −[logp(a|o,ℓ) − max_ℓ' logp(a|o,ℓ')]          some other in-scene instruction explains it better
  sig_cf_lse      −[logp(a|o,ℓ) − log mean_ℓ' exp logp(a|o,ℓ')]  soft version
  sig_cf_rank     fraction of alternatives with logp(a|o,ℓ') > logp(a|o,ℓ)
Alternatives ℓ' = libero_10 / libero_90 instructions of the same scene (2–6 per task).

Sampler error:
  sig_stepdbl     ‖x_20 − x_10‖ real dims (Euler 20 vs 10 steps from the same noise: direct discretization error)
  sig_noise_sens  ‖F(z') − F(z)‖ / ε, z' = √(1−ε²) z + ε e, ε = 0.1, mean of 2 draws (local sensitivity of noise→action)
  sig_dvac        variance of the clean-action estimate x̂0 = x_t − t v_t across the last 3 sampler steps (DVAC, 2026)

    python benchmarks/libero/signals_cf.py --src benchmarks/libero/results --out benchmarks/libero/results_signals_explore
Writes <out>/cf_rows.jsonl keyed by (task_id, init_state, idx); merge with --merge-only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("LIBERO_CONFIG_PATH", str(HERE / ".libero"))


def scene_alternatives() -> dict[str, list[str]]:
    """true instruction -> list of other instructions in the same LIBERO scene."""
    from libero.libero import benchmark

    B = benchmark.get_benchmark_dict()
    scene = lambda n: (re.match(r"^(.*SCENE\d+)_", n) or [None, None])[1]  # noqa: E731
    pool: dict[str, set[str]] = {}
    tasks = []
    for suite in ("libero_10", "libero_90"):
        s = B[suite]()
        for i in range(s.n_tasks):
            t = s.get_task(i)
            pool.setdefault(scene(t.name), set()).add(t.language)
            if suite == "libero_10":
                tasks.append(t)
    return {t.language: sorted(pool[scene(t.name)] - {t.language}) for t in tasks}


def merge(out: Path) -> None:
    rows = {}
    for l in (out / "cf_rows.jsonl").read_text().splitlines():
        r = json.loads(l)
        rows[(r["task_id"], r["init_state"], r["idx"])] = r
    n = 0
    for f in sorted((out / "episodes").glob("task*.jsonl")):
        L = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        for e in L:
            for c in e["chunks"]:
                r = rows.get((e["task_id"], e["init_state"], c["idx"]))
                if r:
                    c.update({k: v for k, v in r.items() if k.startswith("sig_") or k.startswith("cf_")})
                    n += 1
        f.write_text("".join(json.dumps(e) + "\n" for e in L))
    print(f"merged {n} chunk rows")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=str(HERE / "results"))
    p.add_argument("--out", default=str(HERE / "results_signals_explore"))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--probes", type=int, default=2)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--merge-only", action="store_true")
    a = p.parse_args()
    out = Path(a.out)
    if a.merge_only:
        merge(out)
        return

    import numpy as np
    import torch

    from balance import load_episodes
    from fm_likelihood.adapters.smolvla import DEFAULT_T_MIN, _velocity_for_batch, pad_actions, real_dim_mask
    from fm_likelihood.core import likelihood_integrate
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from rollout import POLICY_ID
    from signals import euler_path, rebuild_batch

    alts = scene_alternatives()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pol = SmolVLAPolicy.from_pretrained(POLICY_ID)
    pol.config.device = "cuda"
    pol = pol.to(dev).to(torch.float32).eval()
    cfg = pol.config
    T, D, A, K = cfg.chunk_size, cfg.max_action_dim, cfg.action_feature.shape[0], cfg.num_steps
    pre, _ = make_pre_post_processors(cfg, pretrained_path=POLICY_ID,
                                      preprocessor_overrides={"device_processor": {"device": "cuda"}})
    real = real_dim_mask(pol)
    R = lambda u: u[..., :A]  # noqa: E731
    nrm = lambda u: u.flatten(-2).norm(dim=-1)  # noqa: E731

    items = []
    src = Path(a.src)
    for e in load_episodes(src):
        with np.load(src / "obs" / f"t{e['task_id']}_i{e['init_state']}.npz") as z:
            arr = {k: z[k] for k in ("img1", "img2", "state")}
        for c in e["chunks"]:
            i = c["idx"]
            items.append(dict(task_id=e["task_id"], init_state=e["init_state"], idx=i, task=e["task"],
                              noise_seed=c["noise_seed"], img1=arr["img1"][i].copy(), img2=arr["img2"][i].copy(),
                              state=arr["state"][i].copy()))
        del arr
    items.sort(key=lambda it: (it["task_id"], it["init_state"], it["idx"]))  # same-task batches share alternatives
    items = items[: a.limit] if a.limit else items
    print(f"{len(items)} chunks", flush=True)
    f = (out / "cf_rows.jsonl").open("w")
    t0 = time.time()
    for s in range(0, len(items), a.batch):
        its = items[s : s + a.batch]
        B = len(its)
        noise = torch.stack([torch.randn(T, D, generator=torch.Generator().manual_seed(it["noise_seed"])) for it in its]).to(dev)
        b_true = rebuild_batch(pre, its, dev)
        v, _ = _velocity_for_batch(pol, b_true)
        x, vs, xs = euler_path(v, noise, K)
        sig = {}
        # --- sampler error ---
        x20, _, _ = euler_path(v, noise, 2 * K)
        sig["sig_stepdbl"] = nrm(R(x20 - x))
        g = torch.Generator().manual_seed(1234 + s)
        eps, acc = 0.1, 0
        for _ in range(2):
            e_ = torch.randn(B, T, D, generator=g).to(dev)
            xp, _, _ = euler_path(v, math.sqrt(1 - eps * eps) * noise + eps * e_, K)
            acc = acc + nrm(R(xp - x)) / eps
        sig["sig_noise_sens"] = acc / 2
        ks = list(range(K - 3, K))
        x0hat = torch.stack([xs[k] - (1.0 - k / K) * vs[k] for k in ks])  # (3, B, T, D)
        sig["sig_dvac"] = R(x0hat).var(0).flatten(1).mean(1)
        # --- instruction counterfactuals: identical x, batch shape and probe seed for every instruction ---
        xpad = pad_actions(R(x), T, D)

        def lp(batch):
            vv, _ = _velocity_for_batch(pol, batch)
            return likelihood_integrate(vv, xpad, num_steps=8, n_probes=a.probes, seed=0, t_min=DEFAULT_T_MIN,
                                        dim_mask=real)["logp"].detach()

        def with_task(texts):
            return rebuild_batch(pre, [it | {"task": t} for it, t in zip(its, texts)], dev)

        lp_true = lp(b_true)
        lp_null = lp(with_task([""] * B))
        alt_lists = [alts.get(it["task"], []) for it in its]
        M = max(len(l) for l in alt_lists)
        lp_alt = torch.full((M, B), float("nan"), device=dev)
        for m in range(M):
            texts = [l[m % len(l)] if l else "" for l in alt_lists]
            val = lp(with_task(texts))
            for j, l in enumerate(alt_lists):
                if m < len(l):
                    lp_alt[m, j] = val[j]
        sig["sig_pmi_null"] = -(lp_true - lp_null)
        best = torch.nan_to_num(lp_alt, nan=-1e30).max(0).values
        sig["sig_cf_margin"] = -(lp_true - best)
        cnt = torch.isfinite(lp_alt).sum(0).clamp_min(1)
        lse = torch.logsumexp(torch.nan_to_num(lp_alt, nan=-1e30), 0) - torch.log(cnt.float())
        sig["sig_cf_lse"] = -(lp_true - lse)
        sig["sig_cf_rank"] = ((lp_alt > lp_true[None]) & torch.isfinite(lp_alt)).sum(0).float() / cnt
        for j, it in enumerate(its):
            row = {k: it[k] for k in ("task_id", "init_state", "idx")}
            row.update({k: float(v_[j]) for k, v_ in sig.items()})
            row["cf_logp_true"] = float(lp_true[j]); row["cf_logp_null"] = float(lp_null[j])
            row["cf_logp_alt"] = [float(u) for u in lp_alt[: len(alt_lists[j]), j]]
            row["cf_alts"] = alt_lists[j]
            f.write(json.dumps(row) + "\n")
        f.flush()
        del v
        torch.cuda.empty_cache()
        print(f"{s + B}/{len(items)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
