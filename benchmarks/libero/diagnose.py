"""Diagnose why the likelihood of the executed chunk fails as a failure detector.

Re-scores the saved observations (results/obs) of the first W chunks of every episode:
  rep     K=8,P=1,probe seed 0      -> must reproduce the logged logp (reconstruction check)
  seed1   K=8,P=1,probe seed 1      -> estimator test-retest noise
  hi      K=32,P=4                  -> does a more accurate estimate help?
  arm/grip  K=8,P=4, masks on arm dims (0-5) / gripper dim (6) only
  tmin    K=8,P=4, t_min=0.1        -> removes the stiff region near t=0
  self    N fresh samples per observation, scored K=8,P=1 -> rank / z of the executed chunk
          among the policy's own samples, the policy's "entropy" (mean -logp), sample spread
  rt      endpoint x_end of the executed chunk vs the noise that generated it

    python benchmarks/libero/diagnose.py --chunks 4 --n-samples 8
Writes results/diagnose/rows.jsonl (one row per chunk).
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
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", str(HERE / ".libero"))


def main():
    import numpy as np
    import torch

    from balance import load_episodes
    from fm_likelihood.adapters.smolvla import DEFAULT_T_MIN, _velocity_for_batch, pad_actions, real_dim_mask
    from fm_likelihood.core import likelihood_integrate, log_standard_normal
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from rollout import POLICY_ID

    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(HERE / "results"))
    p.add_argument("--chunks", type=int, default=4, help="first W chunks of every episode")
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    res_dir = Path(a.results)
    out = res_dir / "diagnose"
    out.mkdir(exist_ok=True)

    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pol = SmolVLAPolicy.from_pretrained(POLICY_ID)
    pol.config.device = "cuda"
    pol = pol.to(dev).to(torch.float32).eval()
    cfg = pol.config
    T, D, A = cfg.chunk_size, cfg.max_action_dim, cfg.action_feature.shape[0]
    pre, _ = make_pre_post_processors(cfg, pretrained_path=POLICY_ID,
                                      preprocessor_overrides={"device_processor": {"device": "cuda"}})

    # items: one per (episode, chunk)
    items = []
    for e in load_episodes(res_dir):
        z = np.load(res_dir / "obs" / f"t{e['task_id']}_i{e['init_state']}.npz")
        for c in e["chunks"][: a.chunks]:
            i = c["idx"]
            items.append(dict(task_id=e["task_id"], init_state=e["init_state"], fail=not e["success"], idx=i,
                              task=e["task"], logp_logged=c["logp"], accel_mean=c["accel_mean"], noise_seed=c["noise_seed"],
                              img1=z["img1"][i], img2=z["img2"][i], state=z["state"][i], chunk=z["chunk_norm"][i]))
    items = items[: a.limit] if a.limit else items
    print(f"{len(items)} chunks", flush=True)

    def make_batch(its):
        """Rebuild the preprocessed batch: env pipeline = HWC uint8 -> CHW float/255, flip H,W;
        state was saved after normalization, so overwrite it after the preprocessor."""
        def img(key):
            x = torch.from_numpy(np.stack([it[key] for it in its])).permute(0, 3, 1, 2).float() / 255
            return torch.flip(x, dims=[2, 3])
        o = {"observation.images.image": img("img1"), "observation.images.image2": img("img2"),
             "observation.state": torch.zeros(len(its), 8), "task": [it["task"] for it in its]}
        b = pre(o)
        b["observation.state"] = torch.from_numpy(np.stack([it["state"] for it in its])).to(dev)
        return b

    def rep(b, n, B):
        return {k: (v.repeat_interleave(n, 0) if isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == B else v)
                for k, v in b.items()}

    real = real_dim_mask(pol)
    arm = torch.zeros(T, D, device=dev); arm[:, :6] = 1
    grip = torch.zeros(T, D, device=dev); grip[:, 6] = 1

    def lik(v, x, K, P, seed=0, t_min=DEFAULT_T_MIN, mask=real):
        return likelihood_integrate(v, pad_actions(x[..., :A], T, D), num_steps=K, n_probes=P, seed=seed,
                                    t_min=t_min, dim_mask=mask)

    f = (out / "rows.jsonl").open("w")
    t0 = time.time()
    for s in range(0, len(items), a.batch):
        its = items[s : s + a.batch]
        B = len(its)
        b = make_batch(its)
        x = torch.from_numpy(np.stack([it["chunk"] for it in its])).to(dev)
        v, _ = _velocity_for_batch(pol, b)
        r = {}
        o = lik(v, x, 8, 1, 0); r["rep"] = o["logp"]; r["rep_lp"] = o["log_prior"]; xend = o["x_end"]
        r["seed1"] = lik(v, x, 8, 1, 1)["logp"]
        o = lik(v, x, 32, 4, 0); r["hi"] = o["logp"]; r["hi_lp"] = o["log_prior"]; r["hi_div"] = o["int_div"]
        r["arm"] = lik(v, x, 8, 4, 0, mask=arm)["logp"]
        r["grip"] = lik(v, x, 8, 4, 0, mask=grip)["logp"]
        r["tmin"] = lik(v, x, 8, 4, 0, t_min=0.1)["logp"]
        # round trip vs the generating noise
        n0 = torch.stack([torch.randn(T, D, generator=torch.Generator().manual_seed(it["noise_seed"])) for it in its]).to(dev)
        r["noise0_lp"] = log_standard_normal(n0, real)
        r["rt_err"] = ((xend - n0) * real).flatten(1).norm(dim=1)
        # self-normalization: N fresh samples from the same observation
        N = a.n_samples
        bn = rep(b, N, B)
        vn, _ = _velocity_for_batch(pol, bn)
        g = torch.Generator().manual_seed(10_000 + s)
        noise = torch.randn(B * N, T, D, generator=g).to(dev)
        from lerobot.policies.common.flow_matching import euler_integrate
        with torch.no_grad():
            samp = euler_integrate(vn, noise, cfg.num_steps)
        ls = lik(vn, samp, 8, 1, 0)["logp"].view(B, N)
        sa = samp[..., :A].view(B, N, T, A)
        spread = (sa - sa.mean(1, keepdim=True)).flatten(2).norm(dim=2).mean(1)  # mean distance to sample mean
        dist_exec = (sa - x[:, None]).flatten(2).norm(dim=2).mean(1)
        speed_s = sa[..., 1:, :6].sub(sa[..., :-1, :6]).abs().mean((2, 3))  # (B, N)
        for j, it in enumerate(its):
            row = {k: it[k] for k in ("task_id", "init_state", "fail", "idx", "logp_logged", "accel_mean")}
            row.update({k: float(val[j]) for k, val in r.items()})
            row["self_logp"] = [float(u) for u in ls[j]]
            row["self_speed"] = [float(u) for u in speed_s[j]]
            row["spread"] = float(spread[j]); row["dist_exec"] = float(dist_exec[j])
            ch = it["chunk"]; row["speed"] = float(np.abs(np.diff(ch[:, :6], axis=0)).mean())
            f.write(json.dumps(row) + "\n")
        f.flush()
        del v, vn
        torch.cuda.empty_cache()
        print(f"{s + B}/{len(items)}  {time.time() - t0:.0f}s  rep-logged max err {max(abs(float(r['rep'][j]) - its[j]['logp_logged']) for j in range(B)):.3f}",
              flush=True)


if __name__ == "__main__":
    main()
