"""Radiation from accelerated charges: Larmor, Lienard, and the Lienard-Wiechert fields."""

import numpy as np
import pytest
from scipy.integrate import quad

from physicskit.fields.electrodynamics import C0, EPS0
from physicskit.fields.radiation import (
    larmor_power,
    lienard_power,
    lienard_wiechert_fields,
    linear_acceleration_pattern,
    peak_emission_angle,
    retarded_time,
)


def _total(beta, q=1.0, a=1.0):
    f = lambda th: 2 * np.pi * np.sin(th) * linear_acceleration_pattern(th, beta, q=q, a=a, c=1.0, eps=1.0)
    return quad(f, 0.0, np.pi, epsabs=0, epsrel=1e-12, limit=200)[0]


def test_larmor_closed_form():
    assert larmor_power(1.0, 1.0, c=1.0, eps=1.0) == pytest.approx(1 / (6 * np.pi), rel=1e-14)
    assert larmor_power(2.0, 3.0, c=1.0, eps=1.0) == pytest.approx(36 / (6 * np.pi), rel=1e-14)


def test_pattern_at_rest_integrates_to_larmor():
    """sin^2 theta pattern, integrated over the sphere, gives q^2 a^2 / (6 pi eps c^3)."""
    assert _total(0.0, q=2.0, a=0.5) == pytest.approx(larmor_power(2.0, 0.5, c=1.0, eps=1.0), rel=1e-10)


@pytest.mark.parametrize("beta", [0.3, 0.9, 0.99])
def test_moving_pattern_integrates_to_lienard(beta):
    """For a parallel to v the pattern integrates to the Lienard power gamma^6 q^2 a^2 / (6 pi eps c^3)."""
    P = lienard_power(1.0, [beta, 0, 0], [1.0, 0, 0], c=1.0, eps=1.0)
    assert P == pytest.approx(larmor_power(1.0, 1.0, c=1.0, eps=1.0) / (1 - beta**2) ** 3, rel=1e-12)
    assert _total(beta) == pytest.approx(P, rel=1e-8)


def test_circular_motion_power_grows_as_gamma4():
    for beta in (0.1, 0.5, 0.9, 0.999):
        gamma = 1 / np.sqrt(1 - beta**2)
        a = beta**2  # v^2 / r with r = 1, c = 1
        P = lienard_power(1.0, [0, beta, 0], [-a, 0, 0], c=1.0, eps=1.0)
        assert P / larmor_power(1.0, a, c=1.0, eps=1.0) == pytest.approx(gamma**4, rel=1e-12)


def test_peak_angle_matches_pattern_and_tends_to_one_over_two_gamma():
    for beta in (0.2, 0.7, 0.95):
        th = np.linspace(1e-4, np.pi / 2, 200_001)
        th_num = th[np.argmax(linear_acceleration_pattern(th, beta))]
        assert peak_emission_angle(beta) == pytest.approx(th_num, abs=2e-5)
    assert peak_emission_angle(0.0) == pytest.approx(np.pi / 2)
    for gamma in (100.0, 1000.0):
        beta = np.sqrt(1 - 1 / gamma**2)
        assert gamma * peak_emission_angle(beta) == pytest.approx(0.5, rel=1e-3)


def _uniform(v):
    v = np.asarray(v, dtype=float)
    return lambda tr: (v * tr, v, np.zeros(3))


def test_static_charge_is_coulomb():
    traj = lambda tr: (np.zeros(3), np.zeros(3), np.zeros(3))
    E, B = lienard_wiechert_fields(traj, [[0.0, 0.0, 2.0]], 0.0, q=1e-9)
    assert E[0] == pytest.approx([0, 0, 1e-9 / (4 * np.pi * EPS0 * 4.0)], rel=1e-12)
    assert np.all(B == 0)


def test_retarded_time_light_cone():
    beta = 0.6
    traj = _uniform([beta, 0, 0])
    obs = np.array([[3.0, 4.0, 0.0], [-2.0, 1.0, 1.0]])
    tr = retarded_time(traj, obs, 5.0, c=1.0)
    for o, t_r in zip(obs, tr):
        assert 5.0 - t_r == pytest.approx(np.linalg.norm(o - traj(t_r)[0]), rel=1e-12)


@pytest.mark.parametrize("beta", [0.5, 0.9])
def test_uniform_motion_gives_flattened_coulomb_field(beta):
    """E = q (1 - b^2) / (4 pi eps R^2 (1 - b^2 sin^2 th)^{3/2}) R_hat from the present position (Griffiths eq. 10.75)."""
    t = 1.3
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(20, 3)) * 2.0
    E, B = lienard_wiechert_fields(_uniform([beta, 0, 0]), obs, t, q=1.0, c=1.0, eps=1.0)
    R = obs - np.array([beta * t, 0, 0])
    r = np.linalg.norm(R, axis=1)
    sin2 = 1 - (R[:, 0] / r) ** 2
    E_exact = (1 - beta**2) / (4 * np.pi * r**2 * (1 - beta**2 * sin2) ** 1.5)[:, None] * R / r[:, None]
    assert np.allclose(E, E_exact, rtol=1e-9, atol=0)
    assert np.allclose(B, np.cross([beta, 0, 0], E), rtol=1e-9, atol=1e-15)
    # flattened: field along the motion is weaker, across it stronger, than Coulomb
    Ea, _ = lienard_wiechert_fields(_uniform([beta, 0, 0]), [[1.0, 0, 0], [0, 1.0, 0]], 0.0, c=1.0, eps=1.0)
    gamma = 1 / np.sqrt(1 - beta**2)
    assert Ea[0, 0] * 4 * np.pi == pytest.approx(1 / gamma**2, rel=1e-9)
    assert Ea[1, 1] * 4 * np.pi == pytest.approx(gamma, rel=1e-9)


def test_poynting_flux_of_accelerated_charge_is_larmor():
    """Integrate E x B / mu0 over a far sphere for a charge momentarily at rest: Larmor's power."""
    a = 1e-3

    def traj(tr):  # hyperbolic motion (c = 1): at rest at t_r = 0 with acceleration a, never superluminal
        s = np.sqrt(1 + (a * tr) ** 2)
        return np.array([0, 0, (s - 1) / a]), np.array([0, 0, a * tr / s]), np.array([0, 0, a / s**3])

    Rs = 1e4
    th, w = np.polynomial.legendre.leggauss(48)
    th = 0.5 * np.pi * (th + 1)
    w = 0.5 * np.pi * w
    pts = Rs * np.column_stack([np.sin(th), 0 * th, np.cos(th)])
    E, B = lienard_wiechert_fields(traj, pts, Rs, q=1.0, c=1.0, eps=1.0)
    Sr = np.sum(np.cross(E, B) * pts / Rs, axis=1)  # mu0 = 1 / (eps c^2) = 1
    P = np.sum(w * 2 * np.pi * Rs**2 * np.sin(th) * Sr)
    assert P == pytest.approx(larmor_power(1.0, a, c=1.0, eps=1.0), rel=1e-3)


def test_si_defaults():
    q, a = 1.602176634e-19, 1e18
    assert larmor_power(q, a) == pytest.approx(q**2 * a**2 / (6 * np.pi * EPS0 * C0**3), rel=1e-14)


def test_superluminal_trajectory_rejected():
    with pytest.raises(ValueError):
        lienard_power(1.0, [1.0, 0, 0], [0, 1.0, 0], c=1.0)
