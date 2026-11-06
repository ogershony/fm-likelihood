"""Candidate failure-detection signals for one observation batch, all oriented so that
higher = more suspicious. Shared by signals_offline.py (saved observations) and
rollout.py --mode signals (online), so both compute identical quantities.

Conventions (lerobot / openpi): x_1 = noise, x_0 = action, dx/dt = v, sampling is
forward Euler from t=1 to t=0 with dt = -1/K. "real" = the first action_dim columns.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

SIGNAL_DOCS = {
    "sig_neg_logp": "−logp of the executed chunk (K=8, 1 probe, real dims, t_min=0.02)",
    "sig_accel_all": "mean ‖v_{k+1}−v_k‖ over all 32 padded dims (the original baseline)",
    "sig_accel_real": "mean ‖Δv‖ over the real action dims only",
    "sig_accel_real_early": "mean ‖Δv‖, real dims, first 3 steps (t near 1, noise end)",
    "sig_accel_real_late": "mean ‖Δv‖, real dims, last 3 steps (t near 0, action end)",
    "sig_accel_real_max": "max ‖Δv‖, real dims",
    "sig_straight": "path length / displacement − 1, real dims (0 = straight path)",
    "sig_accel_pub_real": "published accel (Rao et al. 2026): p·Σ_{t<p}‖v_t−v_{t−1}‖ / Σ_{t<p}‖v_t‖, prefix p=K−2, real dims",
    "sig_accel_pub_all": "published accel, prefix p=K−2, all 32 padded dims",
    "sig_accel_pub_full_real": "published accel normalization over the full path (p=K), real dims",
    "sig_straight_pub_real": "1 − chord/arc of the denoising path (published 'Straightness'), prefix p=K−2, real dims",
    "sig_rt_heun8_tmin": "‖x_end−z‖ real, reverse Heun 8 steps from t=0.02, padding zeroed (= likelihood pass)",
    "sig_rt_heun8": "‖x_end−z‖ real, reverse Heun 8 steps from t=0, padding as sampled",
    "sig_rt_euler10": "‖x_end−z‖ real, reverse Euler 10 steps on the sampler's grid, padding as sampled",
    "sig_rt_heun32": "‖x_end−z‖ real, reverse Heun 32 steps from t=0 (near-exact inverse)",
    "sig_cycle_act": "‖x''−x‖ real: x → Heun32 → z' → Euler10 → x'' (action-space cycle error)",
    "sig_sens_t01": "‖v(x_t+σε)−v(x_t)‖/σ, real dims, at the sampler state t=0.1",
    "sig_sens_t05": "same at t=0.5",
    "sig_spread": "mean distance of N fresh samples to their mean, real dims",
    "sig_dist_exec": "distance of the executed chunk to the mean of N fresh samples, real dims",
}


def tvec(t: float, B: int, dev) -> Tensor:
    return torch.tensor(t, dtype=torch.float32, device=dev).expand(B)


@torch.no_grad()
def euler_path(v, z: Tensor, K: int):
    """Exactly lerobot's euler_integrate, also returning velocities and states."""
    B, dev = z.shape[0], z.device
    dt = -1.0 / K
    x, vs, xs = z, [], [z]
    for k in range(K):
        vt = v(x, tvec(1.0 + k * dt, B, dev))
        vs.append(vt)
        x = x + dt * vt
        xs.append(x)
    return x, torch.stack(vs), torch.stack(xs)


@torch.no_grad()
def reverse_euler(v, x: Tensor, K: int) -> Tensor:
    """t from 0 to 1 on the sampler's grid points t_k = k/K (mirror of forward Euler)."""
    B, dev = x.shape[0], x.device
    for k in range(K):
        t = k / K
        x = x + (1.0 / K) * v(x, tvec(t, B, dev))
    return x


@torch.no_grad()
def reverse_heun(v, x: Tensor, K: int, t0: float = 0.0) -> Tensor:
    B, dev = x.shape[0], x.device
    ts = np.linspace(t0, 1.0, K + 1)
    for a, b in zip(ts[:-1], ts[1:]):
        h = float(b - a)
        k1 = v(x, tvec(float(a), B, dev))
        k2 = v(x + h * k1, tvec(float(b), B, dev))
        x = x + 0.5 * h * (k1 + k2)
    return x


def published_accel(vs: Tensor, xs: Tensor, A: int | None, p: int) -> dict:
    """Rao et al. 2026 (arXiv 2607.27933): accel_p = p * sum_{t=1}^{p-1} ||v_t - v_{t-1}|| / sum_{t=0}^{p-1} ||v_t||.
    vs: (K, B, T, D) velocities in sampling order; xs: (K+1, B, T, D) states. A = real dims (None = all)."""
    sel = (lambda u: u[..., :A]) if A else (lambda u: u)
    n = lambda u: sel(u).flatten(-2).norm(dim=-1)  # noqa: E731
    v = vs[:p]
    accel = p * n(v[1:] - v[:-1]).sum(0) / n(v).sum(0).clamp_min(1e-9)
    chord = n(xs[p] - xs[0])
    arc = (n(xs[1 : p + 1] - xs[:p])).sum(0).clamp_min(1e-9)
    return {"accel": accel, "one_minus_straight": 1 - chord / arc}


def compute_signals(policy, batch: dict, noise: Tensor, n_samples: int = 8, sample_seed: int = 0,
                    with_logp: bool = True, sigma: float = 0.01, only_fast: bool = False) -> dict:
    """Sample the executed chunk from ``noise`` (stock sampler), compute every signal.

    Returns {"chunk": (B, T, D) padded normalized chunk, "sig": {name: Tensor[B]}, "timing": {...}}.
    """
    import time

    from fm_likelihood.adapters.smolvla import DEFAULT_T_MIN, _velocity_for_batch, pad_actions, real_dim_mask
    from fm_likelihood.core import likelihood_integrate

    cfg = policy.config
    T, D, A, K = cfg.chunk_size, cfg.max_action_dim, cfg.action_feature.shape[0], cfg.num_steps
    dev = noise.device
    B = noise.shape[0]
    tm = {}
    t0 = time.perf_counter()
    with torch.no_grad():
        v, _ = _velocity_for_batch(policy, batch)
    x, vs, xs = euler_path(v, noise, K)  # x: (B,T,D); vs: (K,B,T,D); xs: (K+1,B,T,D)
    tm["sample_s"] = time.perf_counter() - t0
    R = lambda u: u[..., :A]  # noqa: E731
    nrm = lambda u: u.flatten(-2).norm(dim=-1)  # noqa: E731  norm over (T, A)
    s = {}
    dv_all = (vs[1:] - vs[:-1]).flatten(2).norm(dim=2)  # (K-1, B)
    dv = nrm(R(vs[1:] - vs[:-1]))  # (K-1, B)
    s["sig_accel_all"] = dv_all.mean(0)
    s["sig_accel_real"] = dv.mean(0)
    s["sig_accel_real_early"] = dv[:3].mean(0)
    s["sig_accel_real_late"] = dv[-3:].mean(0)
    s["sig_accel_real_max"] = dv.max(0).values
    s["_accel_all_max"] = dv_all.max(0).values
    pa = published_accel(vs, xs, A, K - 2)
    s["sig_accel_pub_real"] = pa["accel"]
    s["sig_straight_pub_real"] = pa["one_minus_straight"]
    s["sig_accel_pub_all"] = published_accel(vs, xs, None, K - 2)["accel"]
    s["sig_accel_pub_full_real"] = published_accel(vs, xs, A, K)["accel"]
    if only_fast:
        return {"chunk": x, "sig": {k: val.float() for k, val in s.items()}, "timing": tm}
    path = nrm(R(vs)).sum(0) / K
    s["sig_straight"] = path / nrm(R(x - noise)).clamp_min(1e-6) - 1

    t0 = time.perf_counter()
    xpad0 = pad_actions(R(x), T, D)
    s["sig_rt_heun8_tmin"] = nrm(R(reverse_heun(v, xpad0, 8, DEFAULT_T_MIN) - noise))
    s["sig_rt_heun8"] = nrm(R(reverse_heun(v, x, 8) - noise))
    s["sig_rt_euler10"] = nrm(R(reverse_euler(v, x, K) - noise))
    z32 = reverse_heun(v, x, 32)
    s["sig_rt_heun32"] = nrm(R(z32 - noise))
    x2, _, _ = euler_path(v, z32, K)
    s["sig_cycle_act"] = nrm(R(x2 - x))
    tm["roundtrip_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    g = torch.Generator().manual_seed(sample_seed)
    with torch.no_grad():
        for name, k in (("sig_sens_t01", K - 1), ("sig_sens_t05", K // 2)):  # xs[k] is at t = 1 - k/K
            xt, t = xs[k], 1.0 - k / K
            base = v(xt, tvec(t, B, dev))
            acc = 0
            for _ in range(2):
                eps = torch.zeros_like(xt)
                eps[..., :A] = torch.randn(B, T, A, generator=g).to(dev)
                eps = eps / nrm(R(eps))[:, None, None]
                acc = acc + nrm(R(v(xt + sigma * eps, tvec(t, B, dev)) - base)) / sigma
            s[name] = acc / 2
    tm["sens_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    N = n_samples
    if N > 1:
        bn = {k: (val.repeat_interleave(N, 0) if isinstance(val, Tensor) and val.ndim > 0 and val.shape[0] == B else val)
              for k, val in batch.items()}
        with torch.no_grad():
            vn, _ = _velocity_for_batch(policy, bn)
        zn = torch.randn(B * N, T, D, generator=g).to(dev)
        xn, _, _ = euler_path(vn, zn, K)
        xn = R(xn).view(B, N, T, A)
        mu = xn.mean(1)
        s["sig_spread"] = (xn - mu[:, None]).flatten(2).norm(dim=2).mean(1)
        s["sig_dist_exec"] = (R(x) - mu).flatten(1).norm(dim=1)
        del vn
    tm["ensemble_s"] = time.perf_counter() - t0

    if with_logp:
        t0 = time.perf_counter()
        lik = likelihood_integrate(v, xpad0, num_steps=8, n_probes=1, seed=0, t_min=DEFAULT_T_MIN,
                                   dim_mask=real_dim_mask(policy))
        s["sig_neg_logp"] = -lik["logp"].detach()
        s["_int_div"] = lik["int_div"].detach(); s["_log_prior"] = lik["log_prior"].detach()
        tm["lik_s"] = time.perf_counter() - t0
    return {"chunk": x, "sig": {k: val.float() for k, val in s.items()}, "timing": tm}


def rebuild_batch(pre, its: list[dict], dev):
    """Preprocessed batch from saved raw frames: HWC uint8 -> CHW/255, flip H,W (LiberoProcessorStep);
    state was saved after normalization, so it overwrites the preprocessor's."""
    def img(key):
        x = torch.from_numpy(np.stack([it[key] for it in its])).permute(0, 3, 1, 2).float() / 255
        return torch.flip(x, dims=[2, 3])
    o = {"observation.images.image": img("img1"), "observation.images.image2": img("img2"),
         "observation.state": torch.zeros(len(its), 8), "task": [it["task"] for it in its]}
    b = pre(o)
    b["observation.state"] = torch.from_numpy(np.stack([it["state"] for it in its])).to(dev)
    return b
