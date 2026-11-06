"""Divergence estimators for a velocity field v(x, t)."""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

VelocityFn = Callable[[Tensor, Tensor], Tensor]
"""v(x: Tensor[B, ...], t: 0-dim Tensor) -> Tensor[B, ...]"""


def make_probes(
    shape: tuple[int, ...] | torch.Size,
    n_probes: int,
    seed: int,
    device: torch.device | str,
) -> Tensor:
    """Rademacher probes, fixed per call.

    Returns Tensor[n_probes, *shape] with entries in {-1, +1}, float32.
    Drawn on CPU so the same seed gives the same probes on any device.
    """
    g = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, (n_probes, *shape), generator=g)
    return (2 * signs - 1).to(device=device, dtype=torch.float32)


def hutchinson(v: VelocityFn, x: Tensor, t: Tensor, probes: Tensor) -> tuple[Tensor, Tensor]:
    """Hutchinson trace estimate of div_x v(x, t).

    Args:
        probes: Tensor[n_probes, *x.shape], Rademacher.

    Returns:
        (v_out detached, div_estimate[B]).

    Differentiate w.r.t. x only. Assumes v treats batch elements independently.
    """
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        v_out = v(x, t)
        div = torch.zeros(x.shape[0], device=x.device, dtype=v_out.dtype)
        for i, eps in enumerate(probes):
            (eps_J,) = torch.autograd.grad(v_out, x, eps, retain_graph=i < len(probes) - 1)
            div += (eps_J * eps).flatten(1).sum(1)
    return v_out.detach(), div / len(probes)


def exact_trace(v: VelocityFn, x: Tensor, t: Tensor, dim_mask: Tensor | None = None) -> Tensor:
    """Exact divergence: loop over D basis vectors, one VJP each.

    With ``dim_mask`` (broadcastable to x[0]), only the kept diagonal entries are summed.
    Batch size 1 only. For validation. Returns Tensor[1].
    """
    if x.shape[0] != 1:
        raise ValueError(f"exact_trace requires batch size 1, got {x.shape[0]}")
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        v_out = v(x, t)
        D = x.numel()
        if dim_mask is None:
            idx = list(range(D))
        else:
            idx = torch.broadcast_to(dim_mask.bool(), x.shape[1:]).flatten().nonzero().flatten().tolist()
        trace = torch.zeros(1, device=x.device, dtype=v_out.dtype)
        for n, i in enumerate(idx):
            e = torch.zeros(D, device=x.device, dtype=v_out.dtype)
            e[i] = 1.0
            (row,) = torch.autograd.grad(v_out, x, e.view_as(v_out), retain_graph=n < len(idx) - 1)
            trace += row.flatten()[i]
    return trace
