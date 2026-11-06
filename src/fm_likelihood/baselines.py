"""Baseline failure-detection signals."""

from __future__ import annotations

import torch
from torch import Tensor


def denoising_acceleration(policy, batch: dict, noise: Tensor | None = None, num_steps: int = 10) -> dict[str, Tensor]:
    """Run the stock Euler sampler (RTC off), recording v_k at each step.

    The sampler is lerobot's own ``euler_integrate`` over the adapter's velocity
    function (``build_prefix_cache`` + ``make_velocity_fn``), with a wrapper that
    records each velocity, so ``chunk`` equals ``sample_chunks(policy, batch, noise, num_steps)``.

    Returns:
        {
          "chunk": Tensor[B, ...],                   # final x
          "velocities": Tensor[num_steps, B, ...],
          "accel_norm": Tensor[num_steps - 1, B],    # ||v_{k+1} - v_k||, flattened over (T, D)
          "accel_scalar": Tensor[B],                 # mean over steps
          "accel_max": Tensor[B],                    # max over steps
        }
    """
    from fm_likelihood.adapters import smolvla as A

    if num_steps < 2:
        raise ValueError(f"num_steps must be >= 2 to define an acceleration, got {num_steps}")
    m = A._require_lerobot()
    cfg = policy.config
    velocities: list[Tensor] = []
    with torch.no_grad():
        v, bsize = A._velocity_for_batch(policy, batch)
        if noise is None:
            device = next(policy.parameters()).device
            noise = policy.model.sample_noise((bsize, cfg.chunk_size, cfg.max_action_dim), device)

        def recording_v(x: Tensor, t: Tensor) -> Tensor:
            out = v(x, t)
            velocities.append(out)
            return out

        chunk = m.euler_integrate(recording_v, noise, num_steps)

    vel = torch.stack(velocities)  # [K, B, T, D]
    accel_norm = (vel[1:] - vel[:-1]).flatten(2).norm(dim=2)  # [K-1, B]
    return {
        "chunk": chunk,
        "velocities": vel,
        "accel_norm": accel_norm,
        "accel_scalar": accel_norm.mean(0),
        "accel_max": accel_norm.max(0).values,
    }
