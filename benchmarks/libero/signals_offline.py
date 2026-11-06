"""Exploration phase: compute every candidate signal (signals.py) on the saved observations of
a finished run, regenerating each executed chunk from its logged noise seed. Writes an
episodes-format results dir that analyze.py can read directly.

    python benchmarks/libero/signals_offline.py --src benchmarks/libero/results \
        --out benchmarks/libero/results_signals_explore
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("LIBERO_CONFIG_PATH", str(HERE / ".libero"))


def main():
    import numpy as np
    import torch

    from balance import load_episodes
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from rollout import POLICY_ID
    from signals import compute_signals, rebuild_batch

    p = argparse.ArgumentParser()
    p.add_argument("--src", default=str(HERE / "results"))
    p.add_argument("--out", default=str(HERE / "results_signals_explore"))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--merge-fast", action="store_true",
                   help="only compute the sampler-path signals and merge them into existing --out episodes")
    a = p.parse_args()
    src, out = Path(a.src), Path(a.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pol = SmolVLAPolicy.from_pretrained(POLICY_ID)
    pol.config.device = "cuda"
    pol = pol.to(dev).to(torch.float32).eval()
    cfg = pol.config
    T, D, A = cfg.chunk_size, cfg.max_action_dim, cfg.action_feature.shape[0]
    pre, _ = make_pre_post_processors(cfg, pretrained_path=POLICY_ID,
                                      preprocessor_overrides={"device_processor": {"device": "cuda"}})
    eps = load_episodes(src)
    items = []
    for ei, e in enumerate(eps):
        with np.load(src / "obs" / f"t{e['task_id']}_i{e['init_state']}.npz") as z:
            arr = {k: z[k] for k in ("img1", "img2", "state", "chunk_norm")}  # read each array once
        for c in e["chunks"]:
            i = c["idx"]
            items.append(dict(ei=ei, ci=i, task=e["task"], noise_seed=c["noise_seed"], img1=arr["img1"][i].copy(),
                              img2=arr["img2"][i].copy(), state=arr["state"][i].copy(), chunk=arr["chunk_norm"][i].copy()))
        del arr
    items = items[: a.limit] if a.limit else items
    print(f"{len(items)} chunks from {len(eps)} episodes", flush=True)
    sig_by = defaultdict(dict)
    t0 = time.time()
    max_err = 0.0
    for s in range(0, len(items), a.batch):
        its = items[s : s + a.batch]
        b = rebuild_batch(pre, its, dev)
        noise = torch.stack([torch.randn(T, D, generator=torch.Generator().manual_seed(it["noise_seed"])) for it in its]).to(dev)
        r = compute_signals(pol, b, noise, n_samples=a.n_samples, sample_seed=s, only_fast=a.merge_fast)
        err = (r["chunk"][..., :A].cpu() - torch.from_numpy(np.stack([it["chunk"] for it in its]))).abs().amax((1, 2))
        max_err = max(max_err, float(err.max()))
        for j, it in enumerate(its):
            sig_by[it["ei"]][it["ci"]] = {k: float(v[j]) for k, v in r["sig"].items()} | {"regen_err": float(err[j])} \
                | {f"t_{k}": v for k, v in r["timing"].items()}
        del r
        torch.cuda.empty_cache()
        print(f"{s + len(its)}/{len(items)} {time.time() - t0:.0f}s chunk regen max err {max_err:.2e} | "
              + " ".join(f"{k} {v:.2f}" for k, v in sig_by[its[-1]['ei']][its[-1]['ci']].items() if k.startswith("t_")),
              flush=True)
    if a.merge_fast:
        for f in sorted((out / "episodes").glob("task*.jsonl")):
            L = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
            for e in L:
                ei = next(i for i, x in enumerate(eps) if x["task_id"] == e["task_id"] and x["init_state"] == e["init_state"])
                for c in e["chunks"]:
                    new = sig_by.get(ei, {}).get(c["idx"])
                    if new:
                        c.update({k: v for k, v in new.items() if k.startswith("sig_")})
            f.write_text("".join(json.dumps(e) + "\n" for e in L))
        print(f"merged; max chunk regeneration error {max_err:.2e}", flush=True)
        return
    by_task = defaultdict(list)
    for ei, e in enumerate(eps):
        if ei not in sig_by:
            continue
        e = dict(e)
        e["chunks"] = [c | sig_by[ei][c["idx"]] for c in e["chunks"] if c["idx"] in sig_by[ei]]
        e["n_chunks"] = len(e["chunks"])
        by_task[e["task_id"]].append(e)
    for t, L in by_task.items():
        (out / "episodes" / f"task{t}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in L))
    print(f"done; max chunk regeneration error {max_err:.2e}", flush=True)


if __name__ == "__main__":
    main()
