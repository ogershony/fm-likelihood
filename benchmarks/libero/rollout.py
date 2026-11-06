"""Roll out lerobot/smolvla_libero in LIBERO and score every executed chunk with
(a) the flow-matching action log-likelihood and (b) the denoising-acceleration baseline.

One process = one task id, a set of init states, run as batches of parallel envs.
The executed chunk IS the chunk the baseline sampler produced (same noise), so both
signals describe exactly what the robot did.

    python benchmarks/libero/rollout.py --task-id 0 --init-states 0-19
    python benchmarks/libero/rollout.py --task-id 0 --check      # equivalence + frame dump

Modes:
    plain        execute the sampled chunk (n_action_steps of it); score it.
    consistency  replan every --n-action-steps (< chunk_size). At each replan also score the
                 previous chunk's unexecuted tail under the new observation ("cons_logp") and the
                 new chunk's head under the same mask ("cons_new_logp"). Both use the same velocity
                 field, so cons_new_logp - cons_logp is "how much less likely the old plan is than
                 the new one", which removes the policy's current confidence.
    bestofn      sample --bon-n chunks per observation, execute the one with the highest logp
                 (--bon-select logp) or the lowest denoising acceleration (--bon-select accel).
    signals      plain execution, plus every candidate signal in signals.py for the executed chunk.

Outputs (under --out, default benchmarks/libero/results):
    episodes/task{T}.jsonl      one line per episode (appended; finished init states are skipped)
    obs/t{T}_i{I}.npz           raw camera frames, state, executed chunks at each chunk boundary
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", str(HERE / ".libero"))

POLICY_ID = "lerobot/smolvla_libero"
SUITE = "libero_10"


def pick_egl_device() -> None:
    """robosuite indexes EGL devices with CUDA_VISIBLE_DEVICES, but EGL enumerates every GPU on the
    node in its own order while Slurm's cgroup only grants access to ours. Use the first EGL device
    that actually initializes, which under the cgroup is the one assigned to this job."""
    if "MUJOCO_EGL_DEVICE_ID" in os.environ or os.environ.get("MUJOCO_GL") != "egl":
        return
    from mujoco.egl import egl_ext as EGL  # the same bindings robosuite uses
    from OpenGL import error

    devs = EGL.eglQueryDevicesEXT()
    for i, d in enumerate(devs):
        disp = EGL.eglGetPlatformDisplayEXT(EGL.EGL_PLATFORM_DEVICE_EXT, d, None)
        if disp == EGL.EGL_NO_DISPLAY or EGL.eglGetError() != EGL.EGL_SUCCESS:
            continue
        try:
            ok = EGL.eglInitialize(disp, None, None)
        except error.GLError:
            continue
        if ok == EGL.EGL_TRUE and EGL.eglGetError() == EGL.EGL_SUCCESS:
            EGL.eglTerminate(disp)
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(i)
            print(f"EGL device {i} of {len(devs)} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})",
                  flush=True)
            return
    print("warning: no EGL device initialized; leaving robosuite's default", flush=True)


def ensure_libero_config() -> None:
    """hf-libero asks for paths via input() on first import if config.yaml is missing."""
    cfg = Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml"
    if cfg.exists():
        return
    import yaml

    root = Path(importlib.util.find_spec("libero").submodule_search_locations[0]) / "libero"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(yaml.dump({
        "benchmark_root": str(root), "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"), "datasets": str(root.parent / "datasets"),
        "assets": str(root / "assets"),
    }))


def parse_ids(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += range(int(a), int(b) + 1)
        elif part:
            out.append(int(part))
    return out


def stack_obs(obs_list):
    import numpy as np

    if isinstance(obs_list[0], dict):
        return {k: stack_obs([o[k] for o in obs_list]) for k in obs_list[0]}
    return np.stack(obs_list)


class Runner:
    def __init__(self, args):
        import torch
        from libero.libero import benchmark
        from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
        from lerobot.envs.factory import make_env_pre_post_processors
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self.args = args
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.backends.cuda.matmul.allow_tf32 = False  # keep float32 exact, as in validation
        pol = SmolVLAPolicy.from_pretrained(POLICY_ID)
        pol.config.device = str(self.dev)
        self.policy = pol.to(self.dev).to(torch.float32).eval()
        self.cfg = pol.config
        assert self.cfg.rtc_config is None
        # Keep the checkpoint's own rename map (image -> camera1, image2 -> camera2).
        self.pre, self.post = make_pre_post_processors(
            self.cfg, pretrained_path=POLICY_ID,
            preprocessor_overrides={"device_processor": {"device": str(self.dev)}},
        )
        self.env_cfg = LiberoEnvConfig(task=SUITE, observation_height=args.obs_size, observation_width=args.obs_size)
        self.env_pre, self.env_post = make_env_pre_post_processors(env_cfg=self.env_cfg, policy_cfg=self.cfg)
        self.suite = benchmark.get_benchmark_dict()[SUITE]()
        self.action_dim = self.cfg.action_feature.shape[0]
        self.n_exec = args.n_action_steps or self.cfg.n_action_steps
        assert 0 < self.n_exec <= self.cfg.chunk_size
        if args.mode == "consistency":
            assert self.n_exec < self.cfg.chunk_size, "consistency needs --n-action-steps < chunk_size"

    def make_env(self, task_id: int, init_id: int):
        from lerobot.envs.libero import LiberoEnv

        c = self.env_cfg
        return LiberoEnv(
            task_suite=self.suite, task_id=task_id, task_suite_name=SUITE, camera_name=c.camera_name,
            init_states=True, episode_length=c.episode_length, episode_index=init_id, n_envs=1,
            control_mode=c.control_mode, camera_name_mapping=c.camera_name_mapping, **c.gym_kwargs,
        )

    def batch_from(self, raw_list, tasks):
        from lerobot.envs.utils import preprocess_observation

        o = preprocess_observation(stack_obs(raw_list))
        o["task"] = list(tasks)
        return self.pre(self.env_pre(o))

    def noise(self, seeds):
        import torch

        n = [torch.randn(self.cfg.chunk_size, self.cfg.max_action_dim, generator=torch.Generator().manual_seed(s))
             for s in seeds]
        return torch.stack(n).to(self.dev)

    @staticmethod
    def repeat_batch(batch, n: int, bsize: int):
        import torch

        return {k: (v.repeat_interleave(n, 0) if isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == bsize else v)
                for k, v in batch.items()}

    @staticmethod
    def cat_batch(batch, times: int, bsize: int):
        import torch

        return {k: (torch.cat([v] * times) if isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == bsize else v)
                for k, v in batch.items()}

    def masked_logp(self, batch, chunks_padded, mask):
        """logp of the masked elements of chunks (B, chunk, max_dim) under the policy at batch."""
        from fm_likelihood.adapters.smolvla import DEFAULT_T_MIN, _velocity_for_batch, pad_actions
        from fm_likelihood.core import likelihood_integrate

        x = pad_actions(chunks_padded[..., : self.action_dim], self.cfg.chunk_size, self.cfg.max_action_dim)
        v, _ = _velocity_for_batch(self.policy, batch)
        return likelihood_integrate(v, x, num_steps=self.args.lik_steps, n_probes=self.args.lik_probes, seed=0,
                                    t_min=DEFAULT_T_MIN, dim_mask=mask)

    def score(self, batch, noise):
        """One sampler pass (= executed chunk + baseline), then the likelihood of that chunk."""
        import torch

        from fm_likelihood.adapters.smolvla import action_log_likelihood
        from fm_likelihood.baselines import denoising_acceleration

        sync = torch.cuda.synchronize if self.dev.type == "cuda" else (lambda: None)
        t0 = time.perf_counter()
        da = denoising_acceleration(self.policy, batch, noise=noise, num_steps=self.cfg.num_steps)
        sync(); t1 = time.perf_counter()
        lik = action_log_likelihood(self.policy, batch, da["chunk"], num_steps=self.args.lik_steps,
                                    n_probes=self.args.lik_probes, seed=0)
        sync(); t2 = time.perf_counter()
        return da, lik, (t1 - t0, t2 - t1)

    def run_batch(self, task_id: int, init_ids: list[int]) -> list[dict]:
        import numpy as np
        import torch
        from lerobot.utils.constants import ACTION

        a = self.args
        envs = [self.make_env(task_id, i) for i in init_ids]
        seeds = [a.seed + 1000 * task_id + i for i in init_ids]
        obs = [e.reset(seed=s)[0] for e, s in zip(envs, seeds)]
        max_steps = envs[0]._max_episode_steps
        n = len(envs)
        recs = [{"suite": SUITE, "task_id": task_id, "task": envs[k].task_description, "init_state": init_ids[k],
                 "seed": seeds[k], "mode": a.mode, "n_action_steps": self.n_exec,
                 "bon_n": a.bon_n if a.mode == "bestofn" else 1, "bon_select": a.bon_select if a.mode == "bestofn" else None,
                 "success": False, "success_step": None, "steps": 0, "chunks": []} for k in range(n)]
        store = [{"img1": [], "img2": [], "state": [], "chunk_norm": []} for _ in range(n)]
        steps = [0] * n
        prev = [None] * n
        active = list(range(n))
        ci = 0
        while active:
            raw = [obs[k] for k in active]
            batch = self.batch_from(raw, [envs[k].task_description for k in active])
            nseeds = [seeds[k] * 100 + ci for k in active]
            B = len(active)
            extra = [{} for _ in active]
            if a.mode == "bestofn":
                N = a.bon_n
                bn = self.repeat_batch(batch, N, B)
                da, lik, (t_s, t_l) = self.score(bn, self.noise([ns * 10 + m for ns in nseeds for m in range(N)]))
                lp = lik["logp"].view(B, N)
                ac = da["accel_scalar"].view(B, N)
                pick = lp.argmax(1) if a.bon_select == "logp" else ac.argmin(1)
                sel = torch.arange(B, device=pick.device) * N + pick
                da = {"chunk": da["chunk"][sel], "accel_scalar": da["accel_scalar"][sel], "accel_max": da["accel_max"][sel],
                      "accel_norm": da["accel_norm"][:, sel]}
                lik = {key: lik[key][sel] for key in ("logp", "int_div", "log_prior")}
                for j in range(B):
                    extra[j] = {"bon_pick": int(pick[j]), "bon_logp_all": [float(x) for x in lp[j]],
                                "bon_accel_all": [float(x) for x in ac[j]]}
            elif a.mode == "signals":
                sys.path.insert(0, str(HERE))
                from signals import compute_signals

                r = compute_signals(self.policy, batch, self.noise(nseeds), n_samples=a.n_samples,
                                    sample_seed=seeds[active[0]] * 100 + ci)
                sg = r["sig"]
                da = {"chunk": r["chunk"], "accel_scalar": sg["sig_accel_all"], "accel_max": sg["_accel_all_max"],
                      "accel_norm": torch.zeros(self.cfg.num_steps - 1, B)}
                lik = {"logp": -sg["sig_neg_logp"], "int_div": sg["_int_div"], "log_prior": sg["_log_prior"]}
                t_s, t_l = r["timing"]["sample_s"], sum(r["timing"].values()) - r["timing"]["sample_s"]
                for j in range(B):
                    extra[j] = {k: float(v[j]) for k, v in sg.items()} | {f"t_{k}": v for k, v in r["timing"].items()}
            else:
                da, lik, (t_s, t_l) = self.score(batch, self.noise(nseeds))
            if a.mode == "consistency":
                n_exec, T = self.n_exec, self.cfg.chunk_size
                rem = T - n_exec
                mask = torch.zeros(T, self.cfg.max_action_dim, device=self.dev)
                mask[:rem, : self.action_dim] = 1
                have = [j for j, k in enumerate(active) if prev[k] is not None]
                if have:
                    t0 = time.perf_counter()
                    new = da["chunk"][have]
                    old = torch.cat([torch.stack([prev[active[j]][n_exec:] for j in have]), new[:, rem:]], dim=1)
                    sub = {key: (v[have] if isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == B else v)
                           for key, v in batch.items()}
                    res = self.masked_logp(self.cat_batch(sub, 2, len(have)), torch.cat([old, new]), mask)["logp"]
                    t_c = time.perf_counter() - t0
                    for i, j in enumerate(have):
                        extra[j] = {"cons_logp": float(res[i]), "cons_new_logp": float(res[len(have) + i]), "cons_s": t_c}
                for j, k in enumerate(active):
                    prev[k] = da["chunk"][j].detach()
            chunk_norm = da["chunk"][..., : self.action_dim]
            act = self.post(chunk_norm)
            act = self.env_post({ACTION: act})[ACTION].to("cpu").numpy()
            assert act.shape == (len(active), self.cfg.chunk_size, self.action_dim), act.shape
            for j, k in enumerate(active):
                recs[k]["chunks"].append({
                    "idx": ci, "start_step": steps[k], "noise_seed": nseeds[j],
                    "logp": float(lik["logp"][j]), "int_div": float(lik["int_div"][j]),
                    "log_prior": float(lik["log_prior"][j]),
                    "accel_mean": float(da["accel_scalar"][j]), "accel_max": float(da["accel_max"][j]),
                    "accel_norm": [float(x) for x in da["accel_norm"][:, j]],
                    "sample_s": t_s, "lik_s": t_l, "batch": len(active), **extra[j],
                })
                if a.save_obs:
                    store[k]["img1"].append(raw[j]["pixels"]["image"])
                    store[k]["img2"].append(raw[j]["pixels"]["image2"])
                    store[k]["state"].append(batch["observation.state"][j].cpu().numpy())
                    store[k]["chunk_norm"].append(chunk_norm[j].cpu().numpy())
            still = []
            for j, k in enumerate(active):
                done = False
                for t in range(self.n_exec):
                    obs[k], _, term, trunc, info = envs[k].step(act[j, t])
                    steps[k] += 1
                    if info.get("is_success"):
                        recs[k]["success"], recs[k]["success_step"] = True, steps[k]
                    if info.get("is_success") or term or trunc or steps[k] >= max_steps:
                        done = True
                        break
                if not done:
                    still.append(k)
            active = still
            ci += 1
            print(f"  task {task_id} chunk {ci}: active {len(active)}/{n} | sample {t_s:.2f}s lik {t_l:.2f}s",
                  flush=True)
        for k, e in enumerate(envs):
            recs[k]["steps"] = steps[k]
            recs[k]["n_chunks"] = len(recs[k]["chunks"])
            recs[k]["max_steps"] = max_steps
            e.close()
            if a.save_obs:
                p = Path(a.out) / "obs" / f"t{task_id}_i{init_ids[k]}.npz"
                p.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(p, **{key: np.stack(v) for key, v in store[k].items()})
        torch.cuda.empty_cache()
        return recs

    def check(self, task_id: int):
        """predict_action_chunk(noise) == the chunk we execute; dump a frame for orientation."""
        import numpy as np
        import torch

        env = self.make_env(task_id, 0)
        o, _ = env.reset(seed=0)
        batch = self.batch_from([o], [env.task_description])
        noise = self.noise([123])
        da, lik, (t_s, t_l) = self.score(batch, noise)
        with torch.no_grad():
            ref = self.policy.predict_action_chunk(batch, noise=noise.clone())
        err = (da["chunk"][..., : self.action_dim] - ref).abs().max().item()
        out = Path(self.args.out)
        out.mkdir(parents=True, exist_ok=True)
        try:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(1, 2, figsize=(8, 4))
            for i, key in enumerate(["observation.images.camera1", "observation.images.camera2"]):
                ax[i].imshow(batch[key][0].permute(1, 2, 0).cpu().numpy()); ax[i].set_title(key); ax[i].axis("off")
            fig.savefig(out / "check_frame.png", dpi=80); plt.close(fig)
        except ImportError:
            pass
        res = {"max_abs_err_vs_predict_action_chunk": err, "logp": float(lik["logp"][0]),
               "accel_mean": float(da["accel_scalar"][0]), "sample_s": t_s, "lik_s": t_l,
               "batch_keys": sorted(k for k in batch if isinstance(k, str)), "task": env.task_description,
               "state": batch["observation.state"][0].tolist()}
        print(json.dumps(res, indent=1))
        (out / "check.json").write_text(json.dumps(res, indent=1))
        env.close()
        assert err < 1e-4, f"executed chunk differs from predict_action_chunk by {err}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task-id", type=int, required=True)
    p.add_argument("--init-states", default="0-19", help="e.g. 0-19 or 20,21,25-30")
    p.add_argument("--batch", type=int, default=10, help="parallel envs scored in one call")
    p.add_argument("--lik-steps", type=int, default=8)
    p.add_argument("--lik-probes", type=int, default=1)
    p.add_argument("--obs-size", type=int, default=360, help="LIBERO render size (lerobot eval default 360)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-save-obs", dest="save_obs", action="store_false")
    p.add_argument("--out", default=str(HERE / "results"))
    p.add_argument("--check", action="store_true")
    p.add_argument("--mode", choices=["plain", "consistency", "bestofn", "signals"], default="plain")
    p.add_argument("--n-samples", type=int, default=8, help="signals mode: fresh samples for ensemble spread")
    p.add_argument("--n-action-steps", type=int, default=None, help="actions executed per chunk (default: checkpoint's)")
    p.add_argument("--bon-n", type=int, default=4)
    p.add_argument("--suite", default="libero_10", help="libero_10 | libero_goal | libero_spatial | libero_object")
    p.add_argument("--bon-select", choices=["logp", "accel"], default="logp")
    args = p.parse_args()
    global SUITE
    SUITE = args.suite

    ensure_libero_config()
    pick_egl_device()
    r = Runner(args)
    if args.check:
        r.check(args.task_id)
        return
    log = Path(args.out) / "episodes" / f"task{args.task_id}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if log.exists():
        done = {json.loads(l)["init_state"] for l in log.read_text().splitlines() if l.strip()}
    todo = [i for i in parse_ids(args.init_states) if i not in done]
    print(f"task {args.task_id}: {len(todo)} episodes to run ({len(done)} already logged)", flush=True)
    for b in range(0, len(todo), args.batch):
        ids = todo[b : b + args.batch]
        t0 = time.time()
        recs = r.run_batch(args.task_id, ids)
        with log.open("a") as f:
            for rec in recs:
                f.write(json.dumps(rec) + "\n")
        ns = sum(x["success"] for x in recs)
        print(f"task {args.task_id} inits {ids}: {ns}/{len(recs)} success, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
