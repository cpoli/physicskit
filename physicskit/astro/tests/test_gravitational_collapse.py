"""Physics-correctness tests for physicskit.astro.gravitational_collapse."""

from __future__ import annotations

import numpy as np
import pytest

from physicskit.astro.gravitational_collapse import (
    _rhs,
    free_fall_time,
    larson_penston_asymptotes,
    larson_penston_eigenvalue,
    larson_penston_profile,
    pressure_free_collapse,
)


def test_free_fall_time_formula_and_scaling():
    assert abs(free_fall_time(1.0) - np.sqrt(3 * np.pi / 32)) < 1e-12
    assert np.allclose(free_fall_time([1.0, 4.0], G=2.0), np.sqrt(3 * np.pi / (32 * 2.0 * np.array([1.0, 4.0]))))
    with pytest.raises(ValueError):
        free_fall_time(0.0)


def test_cycloid_endpoints_and_parametrization():
    rho0 = 2.5
    tff = float(free_fall_time(rho0))
    r, rdot = pressure_free_collapse(np.array([0.0, tff]), rho0)
    assert abs(r[0] - 1) < 1e-12 and abs(rdot[0]) < 1e-12
    assert r[1] < 1e-12 and rdot[1] < -1e10
    beta = np.linspace(0.1, 1.4, 7)
    t = tff * 2 / np.pi * (beta + np.sin(beta) * np.cos(beta))
    r, _ = pressure_free_collapse(t, rho0)
    assert np.allclose(r, np.cos(beta) ** 2, atol=1e-10)
    with pytest.raises(ValueError):
        pressure_free_collapse(1.1 * tff, rho0)


def test_collapse_velocity_matches_numerical_derivative():
    rho0, G = 1.3, 0.7
    tff = float(free_fall_time(rho0, G))
    t = np.linspace(0.1, 0.9, 9) * tff
    h = 1e-6 * tff
    _, rdot = pressure_free_collapse(t, rho0, G=G)
    rp, _ = pressure_free_collapse(t + h, rho0, G=G)
    rm, _ = pressure_free_collapse(t - h, rho0, G=G)
    assert np.allclose(rdot, (rp - rm) / (2 * h), rtol=1e-6)
    # Newton: r'' = -G M / r^2 with M = 4 pi r0^3 rho0 / 3 (r0 = 1).
    _, vp = pressure_free_collapse(t + h, rho0, G=G)
    _, vm = pressure_free_collapse(t - h, rho0, G=G)
    r, _ = pressure_free_collapse(t, rho0, G=G)
    assert np.allclose((vp - vm) / (2 * h), -G * 4 * np.pi * rho0 / 3 / r**2, rtol=1e-5)


def test_larson_penston_eigenvalue_matches_hunter():
    a0, xs = larson_penston_eigenvalue()
    assert abs(a0 - 1.667) < 2e-3
    assert abs(xs - 2.341) < 1e-3
    A, v_inf = larson_penston_asymptotes()
    assert abs(A - 8.86) < 1e-2 and abs(v_inf + 3.28) < 3e-3


def test_centre_is_homologous_free_fall_and_sonic_point_is_crossed():
    a0, xs = larson_penston_eigenvalue()
    alpha, v = larson_penston_profile(np.array([1e-4, 1e-3]))
    assert np.allclose(v, -2 * np.array([1e-4, 1e-3]) / 3, rtol=1e-5)
    assert np.allclose(alpha, a0, rtol=1e-5)
    x = np.array([xs - 0.05, xs, xs + 0.05])
    alpha, v = larson_penston_profile(x)
    w = x + v
    assert w[0] < 1 < w[2] and abs(w[1] - 1) < 1e-12 and abs(alpha[1] - 2 / xs) < 1e-12
    # The profile is smooth through the sonic point.
    assert abs((alpha[2] - 2 * alpha[1] + alpha[0]) / 0.05**2) < 10


def test_mass_equals_integrated_density():
    # M = c^3|t|/G x^2 alpha (x+v) must equal int 4 pi r^2 rho dr = c^3|t|/G int x^2 alpha dx.
    x = np.linspace(1e-4, 6.0, 60001)
    alpha, v = larson_penston_profile(x)
    m_int = np.concatenate([[0.0], np.cumsum(0.5 * (x[1:] ** 2 * alpha[1:] + x[:-1] ** 2 * alpha[:-1]) * np.diff(x))])
    m = x**2 * alpha * (x + v)
    assert np.allclose(m[1000:], m_int[1000:], rtol=1e-5)


def test_singular_isothermal_sphere_is_a_static_solution():
    for x in (0.5, 3.0, 20.0):
        da, dv = _rhs(x, np.array([2 / x**2, 0.0]))
        assert abs(dv) < 1e-12 and abs(da - (-4 / x**3)) < 1e-12


def test_profile_rejects_out_of_range():
    with pytest.raises(ValueError):
        larson_penston_profile([0.0])
    with pytest.raises(ValueError):
        larson_penston_profile([2e6])
