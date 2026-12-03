import math

import numpy as np
import pytest

from physicskit.statphys.chapters.epsilon_expansion import (
    epsilon_expansion_exponents,
    gaussian_fixed_point,
    lgw_angular_factor,
    lgw_beta_functions,
    lgw_critical_t,
    lgw_flow,
    lgw_scaling_eigenvalues,
    wilson_fisher_fixed_point,
)


@pytest.mark.parametrize("d, S_d", [(1, 2.0), (2, 2 * math.pi), (3, 4 * math.pi), (4, 2 * math.pi**2)])
def test_angular_factor_is_sphere_area_over_2pi_to_d(d, S_d):
    assert abs(lgw_angular_factor(d) - S_d / (2 * math.pi) ** d) < 1e-14


@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize("d", [3.0, 3.5, 3.9])
def test_both_fixed_points_are_zeros_of_the_flow(n, d):
    for t_star, u_star in (gaussian_fixed_point(), wilson_fisher_fixed_point(n, d)):
        dt, du = lgw_beta_functions(t_star, u_star, n, d)
        assert abs(dt) < 1e-13 and abs(du) < 1e-13


@pytest.mark.parametrize("n", [1, 2, 3])
def test_fixed_point_matches_first_order_closed_form(n):
    eps = 1e-3
    d = 4 - eps
    t_star, u_star = wilson_fisher_fixed_point(n, d)
    K_d = lgw_angular_factor(d)
    assert abs(t_star + (n + 2) * eps / (2 * (n + 8))) < eps**2
    assert abs(u_star * K_d - eps / (4 * (n + 8))) < eps**2
    t1, u1 = wilson_fisher_fixed_point(n, d, first_order=True)
    assert abs(t1 + (n + 2) * eps / (2 * (n + 8))) < 1e-15
    assert abs(u1 * K_d - eps / (4 * (n + 8))) < 1e-15


def test_wilson_fisher_coupling_is_positive_only_below_four_dimensions():
    assert wilson_fisher_fixed_point(1, 3.0)[1] > 0
    assert wilson_fisher_fixed_point(1, 4.0) == (0.0, 0.0)
    assert wilson_fisher_fixed_point(1, 4.5)[1] < 0


@pytest.mark.parametrize("d", [3.0, 4.0, 4.5])
def test_gaussian_eigenvalues_are_two_and_epsilon(d):
    y = lgw_scaling_eigenvalues(0.0, 0.0, 1, d)
    assert np.allclose(sorted(y), sorted([2.0, 4.0 - d]))


@pytest.mark.parametrize("n", [1, 2, 3, 10])
@pytest.mark.parametrize("eps", [1e-2, 1e-3])
def test_wilson_fisher_eigenvalues_to_first_order(n, eps):
    d = 4 - eps
    y_t, y_u = lgw_scaling_eigenvalues(*wilson_fisher_fixed_point(n, d), n, d)
    assert abs(y_t - (2 - (n + 2) * eps / (n + 8))) < eps**2
    assert abs(y_u + eps) < 2 * eps**2
    nu = 1 / y_t
    assert abs(nu - (0.5 + (n + 2) * eps / (4 * (n + 8)))) < eps**2


@pytest.mark.parametrize("n", [1, 2, 3])
def test_exponents_formulas(n):
    eps = 0.7
    e = epsilon_expansion_exponents(n, eps)
    assert abs(e["nu"] - (0.5 + (n + 2) * eps / (4 * (n + 8)))) < 1e-15
    assert e["eta"] == 0.0
    assert abs(e["nu"] - 1 / e["y_t"]) < eps**2


def test_ising_exponents_at_epsilon_one():
    e = epsilon_expansion_exponents(1, 1.0)
    assert abs(e["nu"] - 7 / 12) < 1e-15
    assert abs(e["gamma"] - 7 / 6) < 1e-15
    assert abs(e["alpha"] - 1 / 6) < 1e-15
    assert abs(e["beta"] - 1 / 3) < 1e-15
    assert e["delta"] == 4.0


@pytest.mark.parametrize("n", [1, 3])
def test_exponents_obey_scaling_relations_to_first_order(n):
    eps = 1e-4
    d = 4 - eps
    e = epsilon_expansion_exponents(n, eps)
    assert abs(e["alpha"] - (2 - d * e["nu"])) < 10 * eps**2  # hyperscaling
    assert abs(e["gamma"] - (2 - e["eta"]) * e["nu"]) < 10 * eps**2  # Fisher
    assert abs(e["alpha"] + 2 * e["beta"] + e["gamma"] - 2) < 1e-14  # Rushbrooke
    assert abs(e["gamma"] - e["beta"] * (e["delta"] - 1)) < 10 * eps**2  # Widom


def test_mean_field_exponents_at_four_dimensions():
    e = epsilon_expansion_exponents(1, 0.0)
    assert (e["nu"], e["gamma"], e["alpha"], e["beta"], e["delta"]) == (0.5, 1.0, 0.0, 0.5, 3.0)


def test_critical_flow_runs_from_gaussian_to_wilson_fisher_below_four_dimensions():
    n, d, u0 = 1, 3.0, 1e-3
    t_c = lgw_critical_t(u0, n, d)
    l, t, u = lgw_flow(t_c, u0, n, d, l_max=40.0, num=2000)
    t_star, u_star = wilson_fisher_fixed_point(n, d)
    # Starts next to the Gaussian point ...
    assert np.hypot(t[0], u[0]) < 0.01 * u_star
    # ... and passes within 0.1% of the Wilson-Fisher point.
    assert np.min(np.hypot(t - t_star, u - u_star)) < 1e-3 * u_star


def test_critical_t_matches_linear_order():
    n, d, u0 = 2, 3.5, 1e-5
    linear = -4 * (n + 2) * lgw_angular_factor(d) * u0 / (2 - (4 - d))
    assert abs(lgw_critical_t(u0, n, d) / linear - 1) < 1e-3


def test_off_critical_flows_leave_toward_ordered_and_disordered_phases():
    n, d, u0 = 1, 3.0, 1e-3
    t_c = lgw_critical_t(u0, n, d)
    _, t_hi, _ = lgw_flow(t_c + 1e-4, u0, n, d)
    _, t_lo, _ = lgw_flow(t_c - 1e-4, u0, n, d)
    assert t_hi[-1] == pytest.approx(1.0)
    assert t_lo[-1] == pytest.approx(-0.5)


def test_quartic_coupling_is_marginally_irrelevant_in_four_dimensions():
    # du/dl = -4(n+8) K_4 u^2 at t = 0 gives u(l) = u0 / (1 + 4(n+8) K_4 u0 l).
    n, u0 = 1, 1e-2
    t_c = lgw_critical_t(u0, n, 4.0)
    l, _, u = lgw_flow(t_c, u0, n, 4.0, l_max=10.0, num=11)
    assert np.all(np.diff(u) < 0)
    expected = u0 / (1 + 4 * (n + 8) * lgw_angular_factor(4) * u0 * l)
    assert np.allclose(u, expected, rtol=1e-3)
