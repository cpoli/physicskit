"""Faraday induction and Neumann's mutual inductance against closed forms."""

import numpy as np
import pytest

from physicskit.fields.electrodynamics import MU0
from physicskit.fields.induction import (
    coaxial_loops_mutual_inductance,
    motional_emf,
    mutual_inductance,
    rl_transient,
)
from physicskit.fields.magnetostatics import circular_loop_path, solenoid_path


def test_far_coaxial_loops_mutual_inductance():
    """M -> mu0 pi a^2 b^2 / (2 d^3) for d >> a, b (Griffiths Problem 7.22)."""
    a, b, d = 0.01, 0.02, 1.0
    M = mutual_inductance(circular_loop_path(a, 128), circular_loop_path(b, 128, center=(0, 0, d)))
    assert M == pytest.approx(MU0 * np.pi * a**2 * b**2 / (2 * d**3), rel=1e-3)


def test_small_loop_inside_long_solenoid():
    """M = mu0 n pi a^2 for a small loop at the center of a long solenoid (Griffiths Example 7.10)."""
    R, L, N, a = 0.05, 2.0, 800, 0.01
    M = mutual_inductance(solenoid_path(R, L, N, points_per_turn=48), circular_loop_path(a, 256))
    assert M == pytest.approx(MU0 * (N / L) * np.pi * a**2, rel=2e-3)


@pytest.mark.parametrize("d", [0.005, 0.02, 0.1, 0.5])
def test_neumann_matches_maxwell_elliptic_formula(d):
    """Neumann's double integral agrees with Maxwell's closed form at any separation."""
    a, b = 0.1, 0.07
    M = mutual_inductance(circular_loop_path(a, 512), circular_loop_path(b, 512, center=(0, 0, d)))
    assert M == pytest.approx(coaxial_loops_mutual_inductance(a, b, d), rel=1e-3)


def test_maxwell_formula_far_limit_and_symmetry():
    a, b = 0.03, 0.05
    assert coaxial_loops_mutual_inductance(a, b, 0.2) == pytest.approx(coaxial_loops_mutual_inductance(b, a, -0.2), rel=1e-12)
    d = 50.0
    assert coaxial_loops_mutual_inductance(a, b, d) == pytest.approx(MU0 * np.pi * a**2 * b**2 / (2 * d**3), rel=1e-5)


def test_mutual_inductance_is_symmetric():
    p1 = circular_loop_path(0.1, 200)
    p2 = solenoid_path(0.04, 0.1, 5, center=(0.02, 0.0, 0.05))
    assert mutual_inductance(p1, p2) == pytest.approx(mutual_inductance(p2, p1), rel=1e-12)


def test_rotating_loop_emf():
    """A loop spinning about x in a uniform field B z_hat has emf B A omega sin(omega t)."""
    B0, R, omega = 0.3, 0.2, 2 * np.pi * 50
    flat = circular_loop_path(R, 512)
    area = 0.5 * 512 * R**2 * np.sin(2 * np.pi / 512)  # the polygon's own area
    for t in np.linspace(0.0, 0.02, 7):
        th = omega * t
        rot = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
        path = flat @ rot.T
        vel = np.cross([omega, 0.0, 0.0], path)
        emf = motional_emf(path, vel, [0.0, 0.0, B0])
        assert emf == pytest.approx(B0 * area * omega * np.sin(th), abs=1e-10 * B0 * area * omega)


def test_sliding_bar_emf():
    """A bar of length l sliding at v across B gives emf B l v (Griffiths Example 7.4)."""
    bar = [[0.0, 0.0, 0.0], [0.0, 0.5, 0.0]]
    emf = motional_emf(bar, [[2.0, 0, 0], [2.0, 0, 0]], [0, 0, 0.1])
    assert emf == pytest.approx(-0.1 * 0.5 * 2.0, rel=1e-12)


def test_motional_emf_field_per_vertex():
    path = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    v = np.zeros((3, 3))
    v[:, 1] = 1.0
    B = np.array([[0, 0, 1.0], [0, 0, 2.0], [0, 0, 3.0]])
    # (v x B) = B_z x_hat; midpoints have B_z = 1.5, 2.5
    assert motional_emf(path, v, B) == pytest.approx(4.0)


def test_rl_transient():
    V, R, L = 12.0, 4.0, 0.2
    tau = L / R
    t = np.linspace(0.0, 5 * tau, 2001)
    i = rl_transient(V, R, L, t)
    assert i[0] == 0.0
    assert rl_transient(V, R, L, tau) == pytest.approx((1 - np.exp(-1)) * V / R, rel=1e-12)
    # L di/dt + R i = V
    di = np.gradient(i, t, edge_order=2)
    assert np.max(np.abs(L * di + R * i - V)) < 1e-4 * V
    # decay from i0 with the source off
    assert rl_transient(0.0, R, L, 2 * tau, i0=3.0) == pytest.approx(3.0 * np.exp(-2), rel=1e-12)


def test_input_validation():
    with pytest.raises(ValueError):
        mutual_inductance([[0, 0, 0]], circular_loop_path(1.0))
    with pytest.raises(ValueError):
        motional_emf([[0, 0, 0], [1, 0, 0]], np.zeros((3, 3)), [0, 0, 1])
