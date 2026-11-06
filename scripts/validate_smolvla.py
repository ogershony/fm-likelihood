"""Run validation Steps 0-7 against lerobot/smolvla_base on lerobot/svla_so101_pickplace.

Each step writes results/stepN_<name>.json (and a PNG where useful). The run stops
at the first failing step, since later steps are meaningless after a failure.

Usage:
    python scripts/validate_smolvla.py [--out results] [--device cuda] [--from-step 0] [--only 3]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

POLICY_ID = "lerobot/smolvla_base"
DATASET_ID = "lerobot/svla_so101_pickplace"
# smolvla_base was pretrained with generic camera names; the dataset uses up/side.
# camera3 is absent and empty_cameras=0, so prepare_images simply drops it.
CAMERA_RENAME = {"observation.images.up": "observation.images.camera1", "observation.images.side": "observation.images.camera2"}
N_OBS = 16  # observations used in Steps 5 and 6
SIGMAS = (0.05, 0.1, 0.3, 1.0)
N_DRAWS = 3


@dataclass
class Ctx:
    """Shared state passed between steps (policy, processors, dataset, cached batches...)."""

    out: Path
    device: torch.device
    seed: int = 0
    state: dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------------- helpers


def _sync(ctx: Ctx) -> None:
    if ctx.device.type == "cuda":
        torch.cuda.synchronize(ctx.device)


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def load(ctx: Ctx) -> dict:
    """Load policy, processors and dataset once; later steps run standalone too."""
    s = ctx.state
    if "policy" in s:
        return s
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained(POLICY_ID)
    policy.config.device = str(ctx.device)
    policy = policy.to(ctx.device).to(torch.float32).eval()
    cfg = policy.config
    fps = LeRobotDatasetMetadata(DATASET_ID).fps
    ds = LeRobotDataset(DATASET_ID, delta_timestamps={"action": [i / fps for i in cfg.action_delta_indices]})
    # smolvla_base ships no processor files: build them from the config + this dataset's stats.
    pre, post = make_pre_post_processors(cfg, dataset_stats=ds.meta.stats)
    s.update(policy=policy, pre=pre, post=post, ds=ds, cfg=cfg)
    s["obs_idx"] = pick_observations(ds, N_OBS, cfg.chunk_size, ctx.seed)
    return s


def pick_observations(ds, n: int, chunk: int, seed: int) -> list[int]:
    """One frame from each of n distinct episodes, with a full (unpadded) action chunk ahead."""
    ep = np.asarray(ds.hf_dataset["episode_index"])
    rng = np.random.default_rng(seed)
    episodes = rng.permutation(np.unique(ep))[:n]
    idx = []
    for e in sorted(episodes.tolist()):
        frames = np.flatnonzero(ep == e)
        lo, hi = frames[0], frames[-1] - chunk + 1
        idx.append(int(rng.integers(lo, hi + 1)))
    return idx


def get_batch(ctx: Ctx, idxs: list[int]) -> tuple[dict, torch.Tensor]:
    """Preprocessed batch for dataset indices; returns (batch, normalized actions (B, chunk, A))."""
    s = load(ctx)
    items = []
    for i in idxs:
        it = s["ds"][i]
        assert not it["action_is_pad"].any(), f"index {i} has a padded action chunk"
        items.append({CAMERA_RENAME.get(k, k): v for k, v in it.items()})
    batch = torch.utils.data.default_collate(items)
    batch = s["pre"](batch)
    return batch, batch["action"].float()


def obs_batch(ctx: Ctx) -> tuple[dict, torch.Tensor]:
    if "obs_batch" not in ctx.state:
        ctx.state["obs_batch"] = get_batch(ctx, load(ctx)["obs_idx"])
    return ctx.state["obs_batch"]


def subbatch(batch: dict, sl: slice) -> dict:
    return {k: (v[sl] if isinstance(v, torch.Tensor) and v.ndim > 0 else v) for k, v in batch.items()}


def padded(ctx: Ctx, a: torch.Tensor) -> torch.Tensor:
    from fm_likelihood.adapters.smolvla import pad_actions

    cfg = load(ctx)["cfg"]
    return pad_actions(a, cfg.chunk_size, cfg.max_action_dim)


def gen(ctx: Ctx, offset: int) -> torch.Generator:
    return torch.Generator().manual_seed(ctx.seed * 1000 + offset)


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    ra = a.argsort().argsort().float()
    rb = b.argsort().argsort().float()
    return torch.corrcoef(torch.stack([ra, rb]))[0, 1].item()


# Each step: (ctx) -> dict with at least {"passed": bool}. Plots go to ctx.out.


def step0_stock_pipeline(ctx: Ctx) -> dict:
    """Load policy + processors + dataset, run select_action, record batch shapes."""
    s = load(ctx)
    policy, cfg, ds = s["policy"], s["cfg"], s["ds"]
    batch, actions = get_batch(ctx, s["obs_idx"][:1])
    shapes = {k: (list(v.shape), str(v.dtype)) if isinstance(v, torch.Tensor) else type(v).__name__ for k, v in batch.items()}

    policy.reset()
    act = policy.select_action(dict(batch))
    act_out = s["post"](act)
    expected = (1, cfg.action_feature.shape[0])

    # The preprocessor must MEAN_STD-normalize batch["action"] (what the training loss sees).
    raw = ds[s["obs_idx"][0]]["action"]
    st = ds.meta.stats["action"]
    mean, std = (torch.as_tensor(st[k], dtype=torch.float32) for k in ("mean", "std"))
    manual = (raw - mean) / (std + 1e-8)
    norm_err = (actions[0].cpu() - manual).abs().max().item()

    return {
        "passed": tuple(act.shape) == expected and norm_err < 1e-4 and bool(torch.isfinite(act).all()),
        "lerobot_version": __import__("lerobot").__version__,
        "device": torch.cuda.get_device_name(ctx.device) if ctx.device.type == "cuda" else "cpu",
        "select_action_shape": list(act.shape),
        "expected_shape": list(expected),
        "select_action_unnormalized": act_out.tolist(),
        "batch_shapes": shapes,
        "action_normalization": cfg.normalization_mapping["ACTION"].value,
        "action_norm_max_err_vs_manual": norm_err,
        "camera_rename": CAMERA_RENAME,
        "policy_cfg": {k: getattr(cfg, k) for k in ("chunk_size", "max_action_dim", "num_steps", "use_cache", "attention_mode", "rtc_config", "empty_cameras")},
        "dataset": {"fps": ds.meta.fps, "episodes": ds.num_episodes, "frames": len(ds)},
        "obs_idx": s["obs_idx"],
    }


def step1_cache_vs_joint(ctx: Ctx) -> dict:
    """Cached-prefix velocity == joint-pass velocity at t in {0.1, 0.5, 0.9}, max abs < 1e-4."""
    from fm_likelihood.adapters import smolvla as A
    from fm_likelihood.checks import check_velocity_match

    s = load(ctx)
    model, cfg = s["policy"].model, s["cfg"]
    m = A._require_lerobot()
    batch, actions = obs_batch(ctx)
    batch, a = subbatch(batch, slice(0, 2)), padded(ctx, actions[:2])
    B = a.shape[0]
    images, img_masks, lang_tokens, lang_masks, state = A.prepare_inputs(s["policy"], batch)
    pm, kv = A.build_prefix_cache(model, images, img_masks, lang_tokens, lang_masks, state)
    v = A.make_velocity_fn(model, pm, kv, B)
    eps = torch.randn(a.shape, generator=gen(ctx, 1)).to(ctx.device)
    per_t = {}
    for t in (0.1, 0.5, 0.9):
        x_t = t * eps + (1 - t) * a
        with torch.no_grad():
            v_a = v(x_t, torch.tensor(t, device=ctx.device))
            pe, ppm, pam = model.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
            se, spm, sam = model.embed_suffix(x_t, torch.full((B,), t, device=ctx.device))
            pad, att = torch.cat([ppm, spm], 1), torch.cat([pam, sam], 1)
            (_, suffix_out), _ = model.vlm_with_expert.forward(
                attention_mask=m.make_att_2d_masks(pad, att),
                position_ids=torch.cumsum(pad, 1) - 1,
                past_key_values=None,
                inputs_embeds=[pe, se],
                use_cache=False,
            )
            v_b = model.action_out_proj(suffix_out[:, -cfg.chunk_size :].float())
        per_t[t] = check_velocity_match(v_a, v_b)
        per_t[t]["v_abs_mean"] = v_a.abs().mean().item()

    # Coupling of real dims to padding dims (informational). Real-dims-only scoring is
    # exact if v_real does not depend on x_pad. Measure ||v_real(x_pad=0) - v_real(x_pad~N(0,t^2))||
    # relative to ||v_real||, at the start of the real-dims trajectory: x_pad at the
    # training marginal vs at zero, which is what our scoring feeds it.
    A_dim = cfg.action_feature.shape[0]
    coupling = {}
    for t in (A.DEFAULT_T_MIN, 0.1, 0.5, 0.9):
        x_t = t * eps + (1 - t) * a
        x0 = x_t.clone()
        x0[..., A_dim:] = 0
        with torch.no_grad():
            tt = torch.tensor(t, device=ctx.device)
            va, vb = v(x_t, tt)[..., :A_dim], v(x0, tt)[..., :A_dim]
        coupling[t] = ((va - vb).norm() / va.norm()).item()
    return {"passed": all(r["passed"] for r in per_t.values()), "per_t": per_t, "real_vs_pad_coupling_rel": coupling}


def step2_round_trip(ctx: Ctx) -> dict:
    """Round trip over the interval we actually score, [t_min, 1], judged on the real dims.

    Reference x_{t_min} = reverse Heun from noise with 256 steps; then likelihood_integrate
    forward with K in {32, 64} must return to the noise. The original check (stock
    Euler sampler to t=0, full padded chunk) is kept as "from_t0_full" for the record:
    it cannot pass because the padding dims collapse to a point at t=0.
    """
    from fm_likelihood import likelihood_integrate
    from fm_likelihood.adapters import smolvla as A
    from fm_likelihood.checks import check_round_trip

    s = load(ctx)
    cfg = s["cfg"]
    batch, _ = obs_batch(ctx)
    batch = subbatch(batch, slice(0, 4))
    noise = torch.randn(4, cfg.chunk_size, cfg.max_action_dim, generator=gen(ctx, 2)).to(ctx.device)
    v, _ = A._velocity_for_batch(s["policy"], batch)
    t_min, A_dim = A.DEFAULT_T_MIN, cfg.action_feature.shape[0]
    real = lambda x: x[..., :A_dim]

    # s in [t_min, 1] maps to t = 1 + t_min - s, so this runs noise from t=1 down to t_min.
    v_rev = lambda x, s_: -v(x, 1 + t_min - s_)
    x_tmin = likelihood_integrate(v_rev, noise, num_steps=256, n_probes=1, t_min=t_min)["x_end"]
    x_end, x_end_t0 = {}, {}
    for K in (32, 64):
        x_end[K] = real(likelihood_integrate(v, x_tmin, num_steps=K, n_probes=1, t_min=t_min)["x_end"])
        chunk = A.sample_chunks(s["policy"], batch, noise=noise.clone(), num_steps=K)
        x_end_t0[K] = likelihood_integrate(v, chunk, num_steps=K, n_probes=1)["x_end"]
    res = check_round_trip(x_end, real(noise), k_ref=32)
    res["t_min"] = t_min
    res["per_sample_rel_err"] = {
        K: ((x - real(noise)).flatten(1).norm(dim=1) / real(noise).flatten(1).norm(dim=1)).tolist()
        for K, x in x_end.items()
    }
    full = check_round_trip(x_end_t0, noise, k_ref=32)
    full["rel_err_real_dims"] = {K: ((real(x) - real(noise)).norm() / real(noise).norm()).item() for K, x in x_end_t0.items()}
    res["from_t0_full"] = full
    return res


def step3_hutchinson_vs_exact(ctx: Ctx) -> dict:
    """Hutchinson unbiased vs exact_trace, over the real dims (what we score); report std at 4 and 8 probes."""
    from fm_likelihood.adapters import smolvla as A
    from fm_likelihood.checks import check_hutchinson_unbiased

    s = load(ctx)
    batch, actions = obs_batch(ctx)
    batch, a = subbatch(batch, slice(0, 1)), padded(ctx, actions[:1])
    v, _ = A._velocity_for_batch(s["policy"], batch)
    eps = torch.randn(a.shape, generator=gen(ctx, 3)).to(ctx.device)
    per_t = {}
    for t in (0.1, 0.5, 0.9):
        x_t = t * eps + (1 - t) * a
        per_t[t] = check_hutchinson_unbiased(v, x_t, torch.tensor(t, device=ctx.device), dim_mask=A.real_dim_mask(s["policy"]))
        print(f"  t={t}: exact={per_t[t]['exact']:.3f}", flush=True)

    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (t, r) in zip(axes, per_t.items()):
        ns = list(r["per_probe_count"])
        means = [r["per_probe_count"][n]["mean"] for n in ns]
        stds = [r["per_probe_count"][n]["std"] for n in ns]
        ax.errorbar(range(len(ns)), means, yerr=stds, fmt="o", capsize=4, label="Hutchinson mean ± std (10 seeds)")
        ax.axhline(r["exact"], color="k", ls="--", label="exact trace")
        ax.set_xticks(range(len(ns)), [str(n) for n in ns])
        ax.set_xlabel("probes")
        ax.set_title(f"t = {t}")
    axes[0].set_ylabel("divergence")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ctx.out / "step3_hutchinson_vs_exact.png", dpi=120)
    plt.close(fig)

    std_at = {n: {t: r["per_probe_count"][n]["std"] for t, r in per_t.items()} for n in (4, 8)}
    return {"passed": all(r["passed"] for r in per_t.values()), "per_t": per_t, "std_at_probes": std_at}


def step4_step_convergence(ctx: Ctx) -> dict:
    """logp at num_steps in {16, 32, 64, 128}; |logp(64) - logp(128)|.

    Judged against the Step 5 spread; Step 5 re-writes this step's JSON once it has it.
    """
    from fm_likelihood.adapters import smolvla as A
    from fm_likelihood.checks import check_step_convergence

    s = load(ctx)
    batch, actions = obs_batch(ctx)
    batch, a = subbatch(batch, slice(0, 1)), actions[:1]
    logp, logp_full_t0 = {}, {}
    for K in (16, 32, 64, 128):
        out = A.action_log_likelihood(s["policy"], batch, a, num_steps=K, n_probes=8, seed=ctx.seed)
        logp[K] = out["logp"].item()
        old = A.action_log_likelihood(
            s["policy"], batch, a, num_steps=K, n_probes=8, seed=ctx.seed, t_min=0.0, real_dims_only=False
        )
        logp_full_t0[K] = old["logp"].item()
        print(f"  K={K}: logp={logp[K]:.2f}  (full padded chunk from t=0: {logp_full_t0[K]:.1f})", flush=True)
    ctx.state["step4_logp"] = logp

    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(list(logp), list(logp.values()), "o-")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("num_steps (Heun)")
    ax.set_ylabel("log p(a | o)")
    ax.set_title(f"Step convergence (real dims, t_min={A.DEFAULT_T_MIN}, 8 probes)")
    fig.tight_layout()
    fig.savefig(ctx.out / "step4_step_convergence.png", dpi=120)
    plt.close(fig)
    res = check_step_convergence(logp)
    res["logp_full_padded_from_t0"] = logp_full_t0
    return res


def step5_ordering(ctx: Ctx) -> dict:
    """Median logp monotonically decreasing in sigma over 16 chunks.

    Noise goes on the real action dims only; the padded dims stay zero (the model
    pins them there, so perturbing them would make the ordering trivially easy).
    """
    from fm_likelihood.adapters import smolvla as A
    from fm_likelihood.checks import check_monotone_in_sigma, check_step_convergence

    s = load(ctx)
    batch, actions = obs_batch(ctx)
    score = lambda x: A.action_log_likelihood(s["policy"], batch, x, num_steps=32, n_probes=4, seed=ctx.seed)["logp"].cpu()
    logp = {0.0: score(actions)}
    print(f"  sigma=0: median={logp[0.0].median():.1f}", flush=True)
    for j, sigma in enumerate(SIGMAS):
        draws = []
        for d in range(N_DRAWS):
            eps = torch.randn(actions.shape, generator=gen(ctx, 50 + 10 * j + d)).to(ctx.device)
            draws.append(score(actions + sigma * eps))
        logp[sigma] = torch.cat(draws)
        print(f"  sigma={sigma}: median={logp[sigma].median():.1f}", flush=True)
    ctx.state["logp_data"] = logp[0.0]
    res = check_monotone_in_sigma(logp)
    clean = logp[0.0]
    q75, q25 = clean.quantile(0.75).item(), clean.quantile(0.25).item()
    gap = res["median_by_sigma"][0.0] - res["median_by_sigma"][SIGMAS[0]]
    res["clean_iqr"] = q75 - q25
    res["gap_sigma0_to_first"] = gap
    res["spread"] = min(q75 - q25, abs(gap))
    res["logp"] = {k: v.tolist() for k, v in logp.items()}
    # Fraction of perturbed chunks scored below their own clean chunk (per observation).
    res["frac_below_clean"] = {
        sig: (logp[sig].view(N_DRAWS, -1) < clean[None]).float().mean().item() for sig in SIGMAS
    }

    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4))
    keys = list(logp)
    ax.boxplot([logp[k].numpy() for k in keys], tick_labels=[str(k) for k in keys])
    ax.set_xlabel("σ (normalized action units, real dims only)")
    ax.set_ylabel("log p(a | o)")
    ax.set_title(f"Ordering: {N_OBS} dataset chunks, {N_DRAWS} draws per σ")
    fig.tight_layout()
    fig.savefig(ctx.out / "step5_ordering.png", dpi=120)
    plt.close(fig)

    # Judge Step 4 now that the spread is known.
    p4 = ctx.out / "step4_step_convergence.json"
    if "step4_logp" not in ctx.state and p4.exists():
        ctx.state["step4_logp"] = {int(k): v for k, v in json.loads(p4.read_text())["logp_by_steps"].items()}
    if "step4_logp" in ctx.state:
        r4 = check_step_convergence(ctx.state["step4_logp"], spread=res["spread"])
        old4 = json.loads(p4.read_text()) if p4.exists() else {}
        write_json(p4, {**old4, **r4})
        res["step4_rejudged"] = {"passed": r4["passed"], "disc_err": r4["disc_err"], "spread": res["spread"]}
    return res


def step6_samples_vs_data(ctx: Ctx) -> dict:
    """Policy samples score comparably to / higher than dataset chunks.

    Samples come from denoising_acceleration (same sampler, same output as
    sample_chunks), so we also record the baseline signal for each sample and its
    rank correlation with logp.
    """
    from fm_likelihood.adapters import smolvla as A
    from fm_likelihood.baselines import denoising_acceleration
    from fm_likelihood.checks import check_samples_vs_data

    s = load(ctx)
    cfg = s["cfg"]
    batch, actions = obs_batch(ctx)
    B = actions.shape[0]
    noise = torch.randn(B, cfg.chunk_size, cfg.max_action_dim, generator=gen(ctx, 6)).to(ctx.device)
    acc = denoising_acceleration(s["policy"], batch, noise=noise, num_steps=10)
    lik = A.action_log_likelihood(s["policy"], batch, acc["chunk"], num_steps=32, n_probes=4, seed=ctx.seed)
    logp_s = lik["logp"].cpu()
    if "logp_data" in ctx.state:
        logp_d = ctx.state["logp_data"]
    else:
        logp_d = A.action_log_likelihood(s["policy"], batch, actions, num_steps=32, n_probes=4, seed=ctx.seed)["logp"].cpu()
    res = check_samples_vs_data(logp_s, logp_d)
    accel = acc["accel_scalar"].cpu()
    res.update(
        logp_samples=logp_s.tolist(),
        logp_data=logp_d.tolist(),
        sample_log_prior=lik["log_prior"].cpu().tolist(),
        sample_int_div=lik["int_div"].cpu().tolist(),
        sample_pad_dims_abs_max=acc["chunk"][..., cfg.action_feature.shape[0] :].abs().max().item(),
        accel_scalar=accel.tolist(),
        accel_max=acc["accel_max"].cpu().tolist(),
        spearman_logp_vs_accel=spearman(logp_s, accel),
    )

    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.scatter(logp_d, logp_s)
    lo, hi = min(logp_d.min(), logp_s.min()).item(), max(logp_d.max(), logp_s.max()).item()
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("log p(dataset chunk | o)")
    ax.set_ylabel("log p(policy sample | o)")
    ax.set_title("Samples vs data, paired by observation")
    fig.tight_layout()
    fig.savefig(ctx.out / "step6_samples_vs_data.png", dpi=120)
    plt.close(fig)
    return res


def _time(ctx: Ctx, fn, n: int = 3, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    _sync(ctx)
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    _sync(ctx)
    return (time.perf_counter() - t0) / n * 1000


def step7_cost(ctx: Ctx) -> dict:
    """Timing of action_log_likelihood, denoising_acceleration, select_best_of_n."""
    from fm_likelihood.adapters import smolvla as A
    from fm_likelihood.baselines import denoising_acceleration

    s = load(ctx)
    policy = s["policy"]
    batch, actions = obs_batch(ctx)
    b8, a8 = subbatch(batch, slice(0, 8)), actions[:8]
    b1 = subbatch(batch, slice(0, 1))
    ms = {
        "action_log_likelihood_B8_K32_P4": _time(ctx, lambda: A.action_log_likelihood(policy, b8, a8, num_steps=32, n_probes=4)),
        "denoising_acceleration_B8_K10": _time(ctx, lambda: denoising_acceleration(policy, b8, num_steps=10)),
        "sample_chunks_B8_K10": _time(ctx, lambda: A.sample_chunks(policy, b8, num_steps=10)),
        "sample_chunks_B1_K10": _time(ctx, lambda: A.sample_chunks(policy, b1, num_steps=10)),
    }
    for N in (1, 4, 8):
        ms[f"select_best_of_n_N{N}"] = _time(ctx, lambda: A.select_best_of_n(policy, b1, N))
    for k, v in ms.items():
        print(f"  {k}: {v:.0f} ms", flush=True)
    peak = torch.cuda.max_memory_allocated(ctx.device) / 2**30 if ctx.device.type == "cuda" else None
    return {"passed": True, "ms_per_call": ms, "peak_mem_gib": peak}


STEPS: list[tuple[str, Callable[[Ctx], dict]]] = [
    ("step0_stock_pipeline", step0_stock_pipeline),
    ("step1_cache_vs_joint", step1_cache_vs_joint),
    ("step2_round_trip", step2_round_trip),
    ("step3_hutchinson_vs_exact", step3_hutchinson_vs_exact),
    ("step4_step_convergence", step4_step_convergence),
    ("step5_ordering", step5_ordering),
    ("step6_samples_vs_data", step6_samples_vs_data),
    ("step7_cost", step7_cost),
]


def write_json(path: Path, obj: dict) -> None:
    def default(o):
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist()
        if isinstance(o, (torch.Size, tuple)):
            return list(o)
        if isinstance(o, Path):
            return str(o)
        return str(o)

    path.write_text(json.dumps(obj, indent=2, default=default))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--from-step", type=int, default=0, help="first step index to run")
    p.add_argument("--only", type=int, default=None, help="run a single step index")
    args = p.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(out=args.out, device=torch.device(args.device), seed=args.seed)
    torch.manual_seed(args.seed)

    # Earlier steps populate ctx.state (e.g. step0 loads the policy), so a later
    # step run in isolation may need step0 too. Handle that inside the steps.
    indices = [args.only] if args.only is not None else range(args.from_step, len(STEPS))
    summary_path = args.out / "summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for i in indices:
        name, fn = STEPS[i]
        print(f"[{name}] running...", flush=True)
        t0 = time.perf_counter()
        try:
            res = fn(ctx)
        except Exception as e:
            res = {"passed": False, "error": repr(e), "traceback": traceback.format_exc()}
        res["elapsed_s"] = time.perf_counter() - t0
        write_json(args.out / f"{name}.json", res)
        summary[name] = {"passed": res.get("passed", False), "elapsed_s": res["elapsed_s"]}
        if "step4_rejudged" in res:
            summary.setdefault("step4_step_convergence", {})["passed"] = res["step4_rejudged"]["passed"]
        status = "PASS" if res.get("passed") else "FAIL"
        print(f"[{name}] {status} ({res['elapsed_s']:.1f}s)", flush=True)
        if not res.get("passed"):
            if "error" in res:
                print(res["traceback"], file=sys.stderr)
            print(f"Stopping at {name}; later steps depend on it.", file=sys.stderr)
            break

    write_json(summary_path, summary)
    return 0 if all(s["passed"] for s in summary.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
