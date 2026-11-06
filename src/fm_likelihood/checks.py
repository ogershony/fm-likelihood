"""Validation checks, model-agnostic where possible.

Each check returns a JSON-serialisable dict with at least {"passed": bool}.
The SmolVLA-specific wiring lives in scripts/validate_smolvla.py.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor

from fm_likelihood.divergence import VelocityFn, exact_trace, hutchinson, make_probes


def check_velocity_match(v_a: Tensor, v_b: Tensor, atol: float = 1e-4) -> dict:
    """Step 1: max |vA - vB| < atol."""
    max_abs = (v_a.float() - v_b.float()).abs().max().item()
    return {"passed": max_abs < atol, "max_abs": max_abs, "atol": atol}


def check_round_trip(x_end_by_k: dict[int, Tensor], noise: Tensor, rel_tol: float = 5e-2, k_ref: int = 32) -> dict:
    """Step 2: relative L2 error below rel_tol at k_ref and decreasing as K doubles."""
    rel_err = {k: ((x - noise).norm() / noise.norm()).item() for k, x in sorted(x_end_by_k.items())}
    errs = list(rel_err.values())
    decreasing = all(b < a for a, b in zip(errs, errs[1:]))
    return {
        "passed": rel_err[k_ref] < rel_tol and decreasing,
        "rel_err": rel_err,
        "decreasing": decreasing,
        "rel_tol": rel_tol,
        "k_ref": k_ref,
    }


def check_hutchinson_unbiased(
    v: VelocityFn,
    x: Tensor,
    t: Tensor,
    probe_counts: Sequence[int] = (1, 4, 8, 32),
    n_seeds: int = 10,
    dim_mask: Tensor | None = None,
) -> dict:
    """Step 3: mean over seeds within 1 std of exact_trace for every probe count.
    Report per-probe-count mean/std. Batch size 1 (exact_trace)."""
    exact = exact_trace(v, x, t, dim_mask).item()
    mask = 1.0 if dim_mask is None else dim_mask.to(x)
    tol = 1e-4 * (1 + abs(exact))  # float slack, for Jacobians where the std is ~0
    per_count = {}
    for n in probe_counts:
        ests = torch.stack(
            [hutchinson(v, x, t, make_probes(x.shape, n, seed, x.device) * mask)[1][0] for seed in range(n_seeds)]
        )
        mean, std = ests.mean().item(), ests.std().item()
        per_count[n] = {"mean": mean, "std": std, "passed": abs(mean - exact) <= std + tol}
    return {
        "passed": all(r["passed"] for r in per_count.values()),
        "exact": exact,
        "per_probe_count": per_count,
    }


def check_step_convergence(logp_by_steps: dict[int, float], spread: float | None = None) -> dict:
    """Step 4: |logp(64) - logp(128)| as the discretization error estimate,
    compared against the Step 5 spread if available (passes unjudged if not)."""
    disc_err = abs(logp_by_steps[64] - logp_by_steps[128])
    return {
        "passed": spread is None or disc_err < spread,
        "disc_err": disc_err,
        "spread": spread,
        "judged": spread is not None,
        "logp_by_steps": dict(sorted(logp_by_steps.items())),
    }


def check_monotone_in_sigma(logp_by_sigma: dict[float, Tensor]) -> dict:
    """Step 5: median logp monotonically decreasing in sigma (sigma=0 is the clean chunk)."""
    medians = {s: lp.float().median().item() for s, lp in sorted(logp_by_sigma.items())}
    m = list(medians.values())
    return {"passed": all(b < a for a, b in zip(m, m[1:])), "median_by_sigma": medians}


def check_samples_vs_data(logp_samples: Tensor, logp_data: Tensor, max_frac_lower: float = 0.9) -> dict:
    """Step 6: policy samples score comparably to or higher than dataset chunks on average.

    Paired by observation. Fails on a consistent gap in the wrong direction (samples
    lower than data for more than ``max_frac_lower`` of observations), the signature of
    a divergence sign error. Some gap is expected since smolvla_base is not fine-tuned.
    """
    diff = logp_samples.float() - logp_data.float()
    frac_lower = (diff < 0).float().mean().item()
    return {
        "passed": frac_lower <= max_frac_lower,
        "mean_diff": diff.mean().item(),
        "median_diff": diff.median().item(),
        "frac_samples_lower": frac_lower,
        "max_frac_lower": max_frac_lower,
    }
