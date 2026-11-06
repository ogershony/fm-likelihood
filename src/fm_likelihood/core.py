"""Integrator and Gaussian prior.

Time convention: t=0 is data, t=1 is noise (SmolVLA / pi0). For a model with the
opposite convention, pass ``lambda x, t: -v(x, 1 - t)``.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from fm_likelihood.divergence import VelocityFn, hutchinson, make_probes  # noqa: F401


def log_standard_normal(x: Tensor, dim_mask: Tensor | None = None) -> Tensor:
    """
    log N(x; 0, I) per sample. Tensor[B, ...] -> Tensor[B].
    With ``dim_mask`` (broadcastable to x[0], 1 = keep), only the kept elements count.
    """
    if dim_mask is None:
        return -0.5 * x.pow(2).flatten(1).sum(1) - 0.5 * x[0].numel() * math.log(2 * math.pi)
    m = torch.broadcast_to(dim_mask.to(x.dtype), x.shape[1:])
    return -0.5 * (x.pow(2) * m).flatten(1).sum(1) - 0.5 * m.sum() * math.log(2 * math.pi)


def likelihood_integrate(
    v: VelocityFn,
    x_data: Tensor,
    num_steps: int = 32,
    n_probes: int = 4,
    seed: int = 0,
    t_min: float = 0.0,
    dim_mask: Tensor | None = None,
) -> dict[str, Tensor]:
    """Integrate ``x_data`` from t=t_min to t=1 (noise), accumulating the divergence integral.

    Args:
        v: velocity field, callable (x[B, ...], t[0-dim]) -> Tensor[B, ...].
        x_data: points to score, already in model space. Tensor[B, ...].
        num_steps: number of Heun steps (2 velocity evaluations each).
        n_probes: Hutchinson probes (fixed across the trajectory).
        seed: probe RNG seed.
        t_min: start time. ``x_data`` is treated as x_{t_min}. A small t_min > 0 avoids
            the stiff, unreliable region near t=0 (and the singular density of dims
            that are constant in the data); the result is then the density of the
            slightly noised action.
        dim_mask: optional {0,1} mask broadcastable to x_data[0]. Divergence and prior
            count only the kept elements, i.e. the log density of the kept dims.
            Exact when the kept dims' velocity does not depend on the dropped dims.

    Returns:
        {
          "logp": Tensor[B],       # log_prior + int_div
          "x_end": Tensor[B, ...], # endpoint at t=1 (noise)
          "int_div": Tensor[B],
          "log_prior": Tensor[B],  # log_standard_normal(x_end, dim_mask)
        }

    Float32 throughout; no autocast.
    """
    x = x_data.detach().float()
    if not 0.0 <= t_min < 1.0:
        raise ValueError(f"t_min must be in [0, 1), got {t_min}")
    dt = (1.0 - t_min) / num_steps

    # Random Rademacher probes for Hutchinson's estimator; zero on dropped dims, so
    # E[(m*eps)^T J (m*eps)] is the trace of J over the kept dims only.
    probes = make_probes(x.shape, n_probes, seed, x.device)
    if dim_mask is not None:
        probes = probes * dim_mask.to(probes)

    int_div = torch.zeros(x.shape[0], device=x.device)

    # Now run the velocity function backward using Heun's method
    with torch.autocast(device_type=x.device.type, enabled=False):
        for k in range(num_steps):
            t0 = torch.tensor(t_min + k * dt, device=x.device)
            t1 = torch.tensor(t_min + (k + 1) * dt, device=x.device)

            # Compute estimated divergence using Hutchinson's estimator for xt, xt+1
            v0, d0 = hutchinson(v, x, t0, probes)
            v1, d1 = hutchinson(v, x + dt * v0, t1, probes)
            
            x = x + dt * (v0 + v1) / 2
            int_div += dt * (d0 + d1) / 2

    # Compute standard normal probability term
    log_prior = log_standard_normal(x, dim_mask)
    return {"logp": log_prior + int_div, "x_end": x, "int_div": int_div, "log_prior": log_prior}
