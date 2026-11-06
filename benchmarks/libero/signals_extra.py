"""Second batch of exploratory signals, offline on saved observations (exploration data only).
All oriented higher = more suspicious. x = executed chunk regenerated from its noise seed.

Round-trip decomposition (reverse Euler 10 on the sampler's grid, like sig_rt_euler10):
  sig_rt_rows0_10 / sig_rt_rows10_25 / sig_rt_rows25_50   ‖x_end − z‖ over chunk rows (time) only
  sig_rt_arm / sig_rt_grip                               over arm dims (0–5) / gripper dim (6)
  sig_rt_rel                                             rt / ‖x − z‖
Observation-level round trip:
  sig_rt_fresh_mean   mean rt of N fresh samples at the same observation
  sig_rt_self_pct     fraction of fresh samples with rt below the executed chunk's rt
Input sensitivity (same noise z, so only the conditioning changes; ‖Δaction‖ over real dims):
  sig_img_sens        image shift (±6 px) + brightness ×U(0.9, 1.1), mean of 2 draws
  sig_img_rt          rt of the executed chunk evaluated under the perturbed images
  sig_state_sens      proprio state + N(0, 0.05²) (normalized units), mean of 2 draws
  sig_para_sens       instruction reworded ("please " + instruction)

    python benchmarks/libero/signals_extra.py   # writes <out>/extra_rows.jsonl; --merge-only to merge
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


def merge(out: Path) -> None:
    rows = {}
    for l in (out / "extra_rows.jsonl").read_text().splitlines():
        r = json.loads(l)
        rows[(r["task_id"], r["init_state"], r["idx"])] = r
    n = 0
    for f in sorted((out / "episodes").glob("task*.jsonl")):
        L = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        for e in L:
            for c in e["chunks"]:
                r = rows.get((e["task_id"], e["init_state"], c["idx"]))
                if r:
                    c.update({k: v for k, v in r.items() if k.startswith("sig_")})
                    n += 1
        f.write_text("".join(json.dumps(e) + "\n" for e in L))
    print(f"merged {n} chunk rows")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=str(HERE / "results"))
    p.add_argument("--out", default=str(HERE / "results_signals_explore"))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--n-fresh", type=int, default=4)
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
    from fm_likelihood.adapters.smolvla import _velocity_for_batch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from rollout import POLICY_ID
    from signals import euler_path, rebuild_batch, reverse_euler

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
    R = lambda u: u[..., :A]  # noqa: E731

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
    items = items[: a.limit] if a.limit else items
    print(f"{len(items)} chunks", flush=True)
    rng = np.random.default_rng(0)

    def perturb_img(im):
        dy, dx = rng.integers(-6, 7, size=2)
        im = np.roll(im, (int(dy), int(dx)), axis=(0, 1))
        return np.clip(im.astype(np.float32) * rng.uniform(0.9, 1.1), 0, 255).astype(np.uint8)

    f = (out / "extra_rows.jsonl").open("w")
    t0 = time.time()
    for s in range(0, len(items), a.batch):
        its = items[s : s + a.batch]
        B = len(its)
        noise = torch.stack([torch.randn(T, D, generator=torch.Generator().manual_seed(it["noise_seed"])) for it in its]).to(dev)
        with torch.no_grad():
            v, _ = _velocity_for_batch(pol, rebuild_batch(pre, its, dev))
            x, _, _ = euler_path(v, noise, K)
            dz = reverse_euler(v, x, K) - noise  # (B, T, D)
            sig = {}
            rt = nrm(R(dz))
            sig["sig_rt_rows0_10"] = nrm(R(dz[:, :10])); sig["sig_rt_rows10_25"] = nrm(R(dz[:, 10:25]))
            sig["sig_rt_rows25_50"] = nrm(R(dz[:, 25:]))
            sig["sig_rt_arm"] = nrm(dz[..., : A - 1]); sig["sig_rt_grip"] = nrm(dz[..., A - 1 : A])
            sig["sig_rt_rel"] = rt / nrm(R(x - noise)).clamp_min(1e-6)
            # fresh samples at the same observation
            N = a.n_fresh
            bn = rebuild_batch(pre, [it for it in its for _ in range(N)], dev)
            vn, _ = _velocity_for_batch(pol, bn)
            zn = torch.randn(B * N, T, D, generator=torch.Generator().manual_seed(10_000 + s)).to(dev)
            xn, _, _ = euler_path(vn, zn, K)
            rtn = nrm(R(reverse_euler(vn, xn, K) - zn)).view(B, N)
            sig["sig_rt_fresh_mean"] = rtn.mean(1)
            sig["sig_rt_self_pct"] = (rtn < rt[:, None]).float().mean(1)
            del vn, bn, xn
            # image perturbation
            acc_a, acc_rt = 0, 0
            for _ in range(2):
                pits = [it | {"img1": perturb_img(it["img1"]), "img2": perturb_img(it["img2"])} for it in its]
                vp, _ = _velocity_for_batch(pol, rebuild_batch(pre, pits, dev))
                xp, _, _ = euler_path(vp, noise, K)
                acc_a = acc_a + nrm(R(xp - x))
                acc_rt = acc_rt + nrm(R(reverse_euler(vp, x, K) - noise))
                del vp
            sig["sig_img_sens"] = acc_a / 2; sig["sig_img_rt"] = acc_rt / 2
            # proprio state perturbation
            acc = 0
            for _ in range(2):
                b = rebuild_batch(pre, its, dev)
                b["observation.state"] = b["observation.state"] + 0.05 * torch.from_numpy(
                    rng.standard_normal(b["observation.state"].shape).astype(np.float32)).to(dev)
                vp, _ = _velocity_for_batch(pol, b)
                acc = acc + nrm(R(euler_path(vp, noise, K)[0] - x))
                del vp
            sig["sig_state_sens"] = acc / 2
            # trivial paraphrase
            vp, _ = _velocity_for_batch(pol, rebuild_batch(pre, [it | {"task": "please " + it["task"]} for it in its], dev))
            sig["sig_para_sens"] = nrm(R(euler_path(vp, noise, K)[0] - x))
            del vp, v
        for j, it in enumerate(its):
            row = {k: it[k] for k in ("task_id", "init_state", "idx")} | {k: float(u[j]) for k, u in sig.items()}
            f.write(json.dumps(row) + "\n")
        f.flush()
        torch.cuda.empty_cache()
        print(f"{s + B}/{len(items)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
