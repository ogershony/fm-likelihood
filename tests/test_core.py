"""Core tests on toy vector fields with analytic answers. No lerobot needed."""

import math

import torch

import fm_likelihood
from fm_likelihood import exact_trace, hutchinson, likelihood_integrate, log_standard_normal, make_probes
from fm_likelihood import checks
from fm_likelihood.adapters import smolvla  # noqa: F401  (must import without lerobot)


def linear_field(A):
    """v(x, t) = A x on flattened samples; Jacobian A everywhere."""
    return lambda x, t: (x.flatten(1) @ A.T).view_as(x)


def random_matrix(D, seed=0, scale=0.5):
    return scale * torch.randn(D, D, generator=torch.Generator().manual_seed(seed))


def zero_variance_matrix(D, seed=0, scale=0.5):
    """diag + antisymmetric: eps^T A eps == tr(A) for every Rademacher eps, so
    Hutchinson is exact and integrator tests are free of probe noise."""
    R = random_matrix(D, seed, scale)
    return torch.diag(torch.diag(R)) + (R - R.T) / 2


def test_package_imports_without_lerobot():
    assert fm_likelihood.__version__


def test_log_standard_normal_matches_torch():
    x = torch.randn(5, 7, 3)
    ref = torch.distributions.Normal(0.0, 1.0).log_prob(x).flatten(1).sum(1)
    torch.testing.assert_close(log_standard_normal(x), ref)


def test_make_probes():
    p = make_probes((3, 4, 5), 6, seed=0, device="cpu")
    assert p.shape == (6, 3, 4, 5) and p.dtype == torch.float32
    assert set(p.unique().tolist()) == {-1.0, 1.0}
    assert torch.equal(p, make_probes(torch.Size([3, 4, 5]), 6, seed=0, device="cpu"))
    assert not torch.equal(p, make_probes((3, 4, 5), 6, seed=1, device="cpu"))


def test_exact_trace_linear():
    A = random_matrix(12)
    x = torch.randn(1, 3, 4)
    torch.testing.assert_close(exact_trace(linear_field(A), x, torch.tensor(0.5)), A.trace().view(1))


def test_linear_flow_trace_and_endpoint():
    """v(x, t) = A x: int_div == tr(A), x_end == expm(A) x_0 (to solver tolerance)."""
    D = 6
    A = zero_variance_matrix(D)
    x0 = torch.randn(4, D)
    out = likelihood_integrate(linear_field(A), x0, num_steps=64, n_probes=2)
    torch.testing.assert_close(out["x_end"], x0 @ torch.linalg.matrix_exp(A).T, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(out["int_div"], A.trace().expand(4))
    torch.testing.assert_close(out["logp"], out["log_prior"] + out["int_div"])


def test_heun_second_order():
    """Endpoint error drops ~4x per doubling of num_steps on a time-dependent field."""
    x0 = torch.randn(3, 5)
    exact = x0 * math.exp((1 - math.cos(3.0)) / 3)  # dx/dt = sin(3t) x
    errs = [
        (likelihood_integrate(lambda x, t: torch.sin(3 * t) * x, x0, num_steps=n, n_probes=1)["x_end"] - exact)
        .abs()
        .max()
        .item()
        for n in (8, 16, 32)
    ]
    assert 3.0 < errs[0] / errs[1] < 5.0 and 3.0 < errs[1] / errs[2] < 5.0


def test_gaussian_to_gaussian_logp():
    """Gaussian-to-Gaussian flow: logp matches the closed-form density.

    v = A x maps x_0 to x_1 = M x_0 with M = expm(A). x_1 ~ N(0, I) iff
    x_0 ~ N(0, M^-1 M^-T).
    """
    D = 2
    A = zero_variance_matrix(D, seed=1)
    M_inv = torch.linalg.inv(torch.linalg.matrix_exp(A))
    x0 = torch.randn(8, D)
    ref = torch.distributions.MultivariateNormal(torch.zeros(D), M_inv @ M_inv.T).log_prob(x0)
    out = likelihood_integrate(linear_field(A), x0, num_steps=64, n_probes=2)
    torch.testing.assert_close(out["logp"], ref, rtol=0, atol=1e-3)


def test_hutchinson_unbiased_fixed_jacobian():
    """Hutchinson on a fixed Jacobian: mean over seeds -> tr(J)."""
    D = 24
    A = random_matrix(D, seed=2)
    v = linear_field(A)
    x = torch.randn(1, D)
    t = torch.tensor(0.5)
    ests = torch.stack([hutchinson(v, x, t, make_probes(x.shape, 4, s, "cpu"))[1][0] for s in range(2000)])
    std_err = ests.std() / math.sqrt(len(ests))
    assert abs(ests.mean() - A.trace()) < 4 * std_err


def test_hutchinson_per_sample_and_detached():
    A = random_matrix(6)
    x = torch.randn(3, 6)
    v_out, div = hutchinson(linear_field(A), x, torch.tensor(0.0), make_probes(x.shape, 2, 0, "cpu"))
    assert div.shape == (3,) and v_out.shape == x.shape
    assert not v_out.requires_grad and not div.requires_grad


def test_integrate_under_no_grad():
    with torch.no_grad():
        out = likelihood_integrate(lambda x, t: -x, torch.randn(2, 5, 3), num_steps=8)
    torch.testing.assert_close(out["int_div"], torch.full((2,), -15.0))


# checks.py


def test_check_velocity_match():
    v = torch.randn(2, 3)
    assert checks.check_velocity_match(v, v + 1e-6)["passed"]
    assert not checks.check_velocity_match(v, v + 1e-2)["passed"]


def test_check_round_trip():
    noise = torch.randn(2, 10)
    good = {32: noise * 1.01, 64: noise * 1.0025}
    assert checks.check_round_trip(good, noise)["passed"]
    assert not checks.check_round_trip({32: noise * 1.01, 64: noise * 1.02}, noise)["passed"]  # not decreasing
    assert not checks.check_round_trip({32: -noise, 64: -noise * 0.99}, noise)["passed"]  # O(1) error


def test_check_hutchinson_unbiased():
    A = random_matrix(12, seed=3)
    res = checks.check_hutchinson_unbiased(linear_field(A), torch.randn(1, 12), torch.tensor(0.5))
    assert res["passed"], res
    # Diagonal Jacobian: Rademacher estimate is exact, std == 0.
    diag = torch.diag(torch.randn(12))
    assert checks.check_hutchinson_unbiased(linear_field(diag), torch.randn(1, 12), torch.tensor(0.5))["passed"]


def test_check_step_convergence():
    lp = {16: -10.0, 32: -10.4, 64: -10.5, 128: -10.52}
    assert checks.check_step_convergence(lp)["passed"]
    assert checks.check_step_convergence(lp, spread=5.0)["passed"]
    assert not checks.check_step_convergence(lp, spread=0.01)["passed"]


def test_check_monotone_in_sigma():
    lp = {0.0: torch.tensor([-1.0, -2.0]), 0.1: torch.tensor([-3.0, -4.0]), 1.0: torch.tensor([-9.0, -8.0])}
    assert checks.check_monotone_in_sigma(lp)["passed"]
    lp[1.0] = torch.tensor([0.0, 0.0])
    assert not checks.check_monotone_in_sigma(lp)["passed"]


def test_check_samples_vs_data():
    data = torch.randn(16)
    assert checks.check_samples_vs_data(data + torch.randn(16), data)["passed"]
    assert not checks.check_samples_vs_data(data - 100.0, data)["passed"]


def test_log_standard_normal_mask():
    x = torch.randn(3, 4, 5)
    m = torch.zeros(5); m[:2] = 1
    torch.testing.assert_close(log_standard_normal(x, m), log_standard_normal(x[..., :2]))


def test_exact_trace_mask():
    A = random_matrix(12)
    m = torch.zeros(3, 4); m[:, :2] = 1
    keep = m.flatten().bool()
    tr = exact_trace(linear_field(A), torch.randn(1, 3, 4), torch.tensor(0.5), m)
    torch.testing.assert_close(tr, A.diagonal()[keep].sum().view(1))


def test_dim_mask_equals_scoring_kept_dims_alone():
    """Block-diagonal field: masked logp over the full x == logp of the kept block alone."""
    Dk, Dd = 4, 3
    Ak, Ad = zero_variance_matrix(Dk, 1), zero_variance_matrix(Dd, 2)
    A = torch.block_diag(Ak, Ad)
    x = torch.randn(5, Dk + Dd)
    m = torch.cat([torch.ones(Dk), torch.zeros(Dd)])
    full = likelihood_integrate(linear_field(A), x, num_steps=32, n_probes=2, dim_mask=m)
    kept = likelihood_integrate(linear_field(Ak), x[:, :Dk], num_steps=32, n_probes=2)
    torch.testing.assert_close(full["logp"], kept["logp"])
    torch.testing.assert_close(full["int_div"], Ak.trace().expand(5))


def test_t_min():
    """Linear flow over [t_min, 1]: int_div == (1-t_min) tr(A), x_end == expm((1-t_min)A) x."""
    A = zero_variance_matrix(5)
    x = torch.randn(3, 5)
    out = likelihood_integrate(linear_field(A), x, num_steps=64, n_probes=2, t_min=0.25)
    torch.testing.assert_close(out["int_div"], 0.75 * A.trace().expand(3))
    torch.testing.assert_close(out["x_end"], x @ torch.linalg.matrix_exp(0.75 * A).T, rtol=1e-3, atol=1e-3)
    # time-dependent field: v = t*x on 1 dim: x_end = x exp((1 - t_min^2)/2)
    out = likelihood_integrate(lambda x, t: t * x, x[:, :1], num_steps=64, n_probes=1, t_min=0.5)
    torch.testing.assert_close(out["x_end"], x[:, :1] * math.exp(0.375), rtol=1e-4, atol=1e-4)
