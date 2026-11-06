"""Third batch of offline signals on saved observations (exploration first). Per chunk:
  rt_fresh (N=16)   round-trip error ‖reverse_euler(euler(z)) − z‖ of 16 fresh samples at the chunk's observation;
                    all 16 values are kept (rt_fresh_all) so the N-dependence can be studied offline
  emb_in            mean of the prefix input embeddings (image + language + state tokens) over valid tokens
  emb_out           mean of the VLM's last-layer prefix hidden states over valid tokens
  emb_img_out       same, image tokens only
Writes <out>/extra2_rows.jsonl (scalars + rt_fresh_all) and <out>/emb.npz (keys t{task}_i{init}_c{idx}_{name}).

    python benchmarks/libero/signals_extra2.py --src DIR --out DIR [--n-fresh 16]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("LIBERO_CONFIG_PATH", str(HERE / ".libero"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=str(HERE / "results"))
    p.add_argument("--out", default=str(HERE / "results_signals_explore"))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--n-fresh", type=int, default=16)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    out = Path(a.out)

    import numpy as np
    import torch

    from balance import load_episodes
    from fm_likelihood.adapters.smolvla import make_velocity_fn, prepare_inputs, _require_lerobot
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from rollout import POLICY_ID
    from signals import euler_path, rebuild_batch, reverse_euler

    m = _require_lerobot()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pol = SmolVLAPolicy.from_pretrained(POLICY_ID)
    pol.config.device = "cuda"
    pol = pol.to(dev).to(torch.float32).eval()
    cfg = pol.config
    T, D, A, K = cfg.chunk_size, cfg.max_action_dim, cfg.action_feature.shape[0], cfg.num_steps
    pre, _ = make_pre_post_processors(cfg, pretrained_path=POLICY_ID,
                                      preprocessor_overrides={"device_processor": {"device": "cuda"}})
    nrm = lambda u: u.flatten(1).norm(dim=-1)  # noqa: E731

    def prefix(batch):
        """build_prefix_cache, also returning the prefix inputs, outputs and masks."""
        images, img_masks, lt, lm, state = prepare_inputs(pol, batch)
        model = pol.model
        embs, pad, att = model.embed_prefix(images, img_masks, lt, lm, state=state)
        att2d = m.make_att_2d_masks(pad, att)
        pos = torch.cumsum(pad, dim=1) - 1
        outs, kv = model.vlm_with_expert.forward(attention_mask=att2d, position_ids=pos, past_key_values=None,
                                                 inputs_embeds=[embs, None], use_cache=True)
        return embs, outs[0], pad, kv, lt.shape[1]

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
    f = (out / "extra2_rows.jsonl").open("w")
    embs_store: dict[str, np.ndarray] = {}
    t0 = time.time()
    for s in range(0, len(items), a.batch):
        its = items[s : s + a.batch]
        B, N = len(its), a.n_fresh
        with torch.no_grad():
            # SmolVLA prefix layout: image tokens (both cameras), then language tokens, then one state token
            embs, hid, pad, _, L_lang = prefix(rebuild_batch(pre, its, dev))
            w = pad.float().unsqueeze(-1)
            e_in = (embs * w).sum(1) / w.sum(1)
            e_out = (hid * w).sum(1) / w.sum(1)
            L_img = embs.shape[1] - L_lang - 1
            wi = w[:, :L_img]
            e_img = (hid[:, :L_img] * wi).sum(1) / wi.sum(1).clamp_min(1)
            del embs, hid
            # fresh samples
            bn = rebuild_batch(pre, [it for it in its for _ in range(N)], dev)
            images, img_masks, lt, lm, state = prepare_inputs(pol, bn)
            from fm_likelihood.adapters.smolvla import build_prefix_cache
            ppm, pkv = build_prefix_cache(pol.model, images, img_masks, lt, lm, state)
            vn = make_velocity_fn(pol.model, ppm, pkv, B * N)
            zn = torch.randn(B * N, T, D, generator=torch.Generator().manual_seed(20_000 + s)).to(dev)
            xn, _, _ = euler_path(vn, zn, K)
            rtn = nrm((reverse_euler(vn, xn, K) - zn)[..., :A]).view(B, N)
            del vn, pkv, bn, xn
        for j, it in enumerate(its):
            key = f"t{it['task_id']}_i{it['init_state']}_c{it['idx']}"
            embs_store[key + "_in"] = e_in[j].cpu().numpy().astype(np.float16)
            embs_store[key + "_out"] = e_out[j].cpu().numpy().astype(np.float16)
            embs_store[key + "_imgout"] = e_img[j].cpu().numpy().astype(np.float16)
            r = rtn[j].cpu().numpy()
            row = {k: it[k] for k in ("task_id", "init_state", "idx")} | {
                "sig_rt_fresh16_mean": float(r.mean()), "sig_rt_fresh16_median": float(np.median(r)),
                "sig_rt_fresh16_max": float(r.max()), "sig_rt_fresh16_std": float(r.std()),
                "rt_fresh_all": [float(u) for u in r]}
            f.write(json.dumps(row) + "\n")
        f.flush()
        torch.cuda.empty_cache()
        print(f"{s + B}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(out / "emb.npz", **embs_store)
    print("done", flush=True)


if __name__ == "__main__":
    main()
