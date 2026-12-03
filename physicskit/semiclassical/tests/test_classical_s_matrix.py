"""Physics-correctness tests for physicskit.semiclassical.core.classical_s_matrix."""

from __future__ import annotations

import numpy as np
import pytest

from physicskit.semiclassical.core.classical_s_matrix import (
    classical_s_matrix_element,
    classical_s_matrix_probability,
    classical_s_matrix_roots,
    forced_oscillator_classical_map,
    forced_oscillator_quantum_probability,
)


@pytest.fixture(scope="module")
def forced_map():
    t = np.linspace(-8, 8, 4001)
    n1 = 20
    q1, n2, phase, lam = forced_oscillator_classical_map(n1, 2.0 * np.exp(-(t**2)), t, n_angles=8192)
    return n1, q1, n2, phase, lam


def test_lambda_matches_fourier_transform_of_gaussian_pulse():
    t = np.linspace(-10, 10, 4001)
    F0, tau, omega = 1.3, 0.8, 1.7
    *_, lam = forced_oscillator_classical_map(0, F0 * np.exp(-((t / tau) ** 2)), t, omega=omega, n_angles=16)
    exact = (F0 * tau * np.sqrt(np.pi) * np.exp(-(omega**2) * tau**2 / 4)) ** 2 / (2 * omega)
    assert abs(lam - exact) < 1e-8


def test_final_action_is_closed_form_sinusoid(forced_map):
    n1, q1, n2, _, lam = forced_map
    amp = 2 * np.sqrt((n1 + 0.5) * lam)
    assert abs(n2.mean() - (n1 + 0.5 + lam)) < 1e-8
    assert abs(n2.max() - (n1 + 0.5 + lam + amp)) < 1e-5
    assert abs(n2.min() - (n1 + 0.5 + lam - amp)) < 1e-5


def test_phase_is_a_generating_function(forced_map):
    # dPhi/dq1 = q2 dn2/dq1 (q2 mod 2 pi), checked where dn2/dq1 is not small.
    from scipy.integrate import cumulative_trapezoid

    n1, q1, n2, phase, _ = forced_map
    t = np.linspace(-8, 8, 4001)
    beta = cumulative_trapezoid(2.0 * np.exp(-(t**2)) * np.exp(1j * t) / np.sqrt(2), t, initial=0.0)
    q2 = -np.angle(np.sqrt(n1 + 0.5) * np.exp(-1j * q1) + 1j * beta[-1])
    slope = np.gradient(n2, q1)
    good = np.abs(slope) > 0.3 * np.abs(slope).max()
    good[:5] = good[-5:] = False
    ratio = np.gradient(phase, q1)[good] / slope[good]
    assert np.max(np.abs(np.angle(np.exp(1j * (ratio - q2[good]))))) < 1e-4


def test_quantum_probabilities_are_normalized_and_poisson_from_ground_state():
    lam = 2.5
    assert abs(sum(forced_oscillator_quantum_probability(7, m, lam) for m in range(80)) - 1) < 1e-12
    for m in range(6):
        poisson = np.exp(-lam) * lam**m / np.prod(np.arange(1, m + 1))
        assert abs(forced_oscillator_quantum_probability(0, m, lam) - poisson) < 1e-12
    assert forced_oscillator_quantum_probability(3, 3, 0.0) == 1.0


def test_two_roots_in_allowed_region_none_outside(forced_map):
    n1, q1, n2, phase, _ = forced_map
    assert len(classical_s_matrix_roots(q1, n2, phase, n1)) == 2
    assert classical_s_matrix_roots(q1, n2, phase, int(n2.max()) + 2) == []
    assert classical_s_matrix_element(q1, n2, phase, int(n2.max()) + 2) == 0


def test_uniform_matches_exact_quantum(forced_map):
    n1, q1, n2, phase, lam = forced_map
    ms = range(int(np.ceil(n2.min() - 0.5)), int(np.floor(n2.max() - 0.5)) + 1)
    err = [abs(classical_s_matrix_probability(q1, n2, phase, m) - forced_oscillator_quantum_probability(n1, m, lam)) for m in ms]
    assert max(err) < 2e-3


def test_primitive_matches_away_from_rainbows_and_classical_does_not(forced_map):
    n1, q1, n2, phase, lam = forced_map
    ms = range(int(n2.min()) + 4, int(n2.max()) - 4)
    exact = np.array([forced_oscillator_quantum_probability(n1, m, lam) for m in ms])
    prim = np.array([classical_s_matrix_probability(q1, n2, phase, m, "primitive") for m in ms])
    cl = np.array([classical_s_matrix_probability(q1, n2, phase, m, "classical") for m in ms])
    assert np.max(np.abs(prim - exact)) < 2e-3
    # The classical probability is the average of the quantum oscillations.
    assert np.max(np.abs(cl - exact)) > 0.01
    assert abs(cl.sum() - exact.sum()) < 0.05


def test_unknown_method_raises(forced_map):
    n1, q1, n2, phase, _ = forced_map
    with pytest.raises(ValueError):
        classical_s_matrix_probability(q1, n2, phase, n1, "bogus")
