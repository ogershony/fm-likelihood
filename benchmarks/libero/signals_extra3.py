"""Fourth batch of offline signals on saved observations: raw action samples for
  (4) fixed-noise coherence: 8 noises z_1..z_8 that are the SAME for every chunk of every episode; the decoded
      chunks let us measure how smoothly the noise->action map evolves over time (computed offline on CPU)
  (6) perturbation sensitivity: 3 small image perturbations (8px shift, +15% brightness, pixel noise sigma=6),
      each decoded with z_1..z_4, so the action change is paired at fixed noise
Writes <out>/extra3.npz: key t{task}_i{init}_c{idx} -> float16 (20, chunk_size, A) =
  rows 0-7 base obs z_1..8, 8-11 shift z_1..4, 12-15 bright z_1..4, 16-19 pixnoise z_1..4. Euler K (policy default).

    python benchmarks/libero/signals_extra3.py --src DIR --out DIR
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("LIBERO_CONFIG_PATH", str(HERE / ".libero"))
NF, NP = 8, 4


def perturb(img, kind, rng):
    import numpy as np
    if kind == "base":
        return img
    if kind == "shift":
        p = np.pad(img, ((8, 0), (8, 0), (0, 0)), mode="edge")
        return p[: img.shape[0], : img.shape[1]]
    if kind == "bright":
        return np.clip(img.astype(np.float32) * 1.15, 0, 255).astype(np.uint8)
    if kind == "pixnoise":
        return np.clip(img.astype(np.float32) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    raise ValueError(kind)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    out = Path(a.out)

    import numpy as np
    import torch

    from balance import load_episodes
    from fm_likelihood.adapters.smolvla import build_prefix_cache, make_velocity_fn, prepare_inputs
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from rollout import POLICY_ID
    from signals import euler_path, rebuild_batch

    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pol = SmolVLAPolicy.from_pretrained(POLICY_ID)
    pol.config.device = "cuda"
    pol = pol.to(dev).to(torch.float32).eval()
    cfg = pol.config
    T, D, A, K = cfg.chunk_size, cfg.max_action_dim, cfg.action_feature.shape[0], cfg.num_steps
    pre, _ = make_pre_post_processors(cfg, pretrained_path=POLICY_ID,
                                      preprocessor_overrides={"device_processor": {"device": "cuda"}})
    Zfix = torch.randn(NF, T, D, generator=torch.Generator().manual_seed(777))
    kinds = [("base", NF), ("shift", NP), ("bright", NP), ("pixnoise", NP)]
    zrow = torch.cat([Zfix[:n] for _, n in kinds])  # (20, T, D)
    R = zrow.shape[0]

    items = []
    src = Path(a.src)
    for e in load_episodes(src):
        with np.load(src / "obs" / f"t{e['task_id']}_i{e['init_state']}.npz") as z:
            arr = {k: z[k] for k in ("img1", "img2", "state")}
        for c in e["chunks"]:
            i = c["idx"]
            items.append(dict(task_id=e["task_id"], init_state=e["init_state"], idx=i, task=e["task"],
                              img1=arr["img1"][i].copy(), img2=arr["img2"][i].copy(), state=arr["state"][i].copy()))
        del arr
    items = items[: a.limit] if a.limit else items
    print(f"{len(items)} chunks", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    store = {}
    t0 = time.time()
    for s in range(0, len(items), a.batch):
        its = items[s: s + a.batch]
        B = len(its)
        rows = []
        for it in its:
            rng = np.random.default_rng(hash((it["task_id"], it["init_state"], it["idx"])) % 2**32)
            for kind, n in kinds:
                v = dict(it, img1=perturb(it["img1"], kind, rng), img2=perturb(it["img2"], kind, rng))
                rows += [v] * n
        with torch.no_grad():
            bn = rebuild_batch(pre, rows, dev)
            images, img_masks, lt, lm, state = prepare_inputs(pol, bn)
            ppm, pkv = build_prefix_cache(pol.model, images, img_masks, lt, lm, state)
            vn = make_velocity_fn(pol.model, ppm, pkv, B * R)
            x, _, _ = euler_path(vn, zrow.repeat(B, 1, 1).to(dev), K)
            x = x[..., :A].view(B, R, T, A).cpu().numpy().astype(np.float16)
            del vn, pkv, bn
        for j, it in enumerate(its):
            store[f"t{it['task_id']}_i{it['init_state']}_c{it['idx']}"] = x[j]
        torch.cuda.empty_cache()
        if (s // a.batch) % 20 == 0:
            print(f"{s + B}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(out / "extra3.npz", **store)
    print("done", flush=True)


if __name__ == "__main__":
    main()
