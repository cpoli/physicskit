"""Tests for physicskit.condensed.josephson: the Josephson relations, the
RCSJ model's I-V curve with and without capacitance, Shapiro steps, and the
two-junction SQUID."""

from __future__ import annotations

import numpy as np
import pytest

from physicskit.condensed.josephson import (
    FLUX_QUANTUM,
    josephson_frequency,
    rcsj_iv_curve,
    rcsj_trajectory,
    squid_critical_current,
)


def test_flux_quantum_and_josephson_constant():
    # Phi_0 = h / 2e = 2.067833848e-15 Wb; K_J = 2e/h = 483597.8484 GHz/V (CODATA 2018, exact)
    assert FLUX_QUANTUM == pytest.approx(2.067833848e-15, rel=1e-9)
    assert josephson_frequency(1e-6) == pytest.approx(483.5978484e6, rel=1e-9)
    np.testing.assert_allclose(josephson_frequency(np.array([-2e-6, 0.0])), [-967.1956968e6, 0.0], rtol=1e-9)


def test_overdamped_junction_follows_the_square_root_law():
    # beta_c = 0: <v> = sqrt(i^2 - 1) above the critical current, 0 below
    i = np.array([0.5, 0.95, 1.2, 1.5, 2.0, 3.0])
    v = rcsj_iv_curve(i, beta_c=0.0)
    np.testing.assert_allclose(v[:2], 0.0, atol=1e-6)
    np.testing.assert_allclose(v[2:], np.sqrt(i[2:] ** 2 - 1), rtol=5e-3)


def test_supercurrent_phase_is_arcsin_of_the_bias():
    # below I_c the phase settles at sin(phi) = i and no voltage develops
    times, phase, voltage = rcsj_trajectory(0.6, beta_c=0.5, n_steps=4000)
    assert times.shape == phase.shape == voltage.shape == (4001,)
    assert np.sin(phase[-1]) == pytest.approx(0.6, abs=1e-6)
    assert abs(voltage[-1]) < 1e-6


def test_running_phase_oscillates_at_the_josephson_frequency():
    # overdamped, i = 2: the phase slips by 2 pi once every 2 pi / sqrt(3)
    times, phase, _ = rcsj_trajectory(2.0, beta_c=0.0, dt=0.01, n_steps=20000)
    slips = (phase[-1] - phase[0]) / (2 * np.pi)
    assert slips == pytest.approx(times[-1] * np.sqrt(3) / (2 * np.pi), abs=1.0)


def test_underdamped_junction_is_hysteretic():
    beta_c = 10.0
    i = np.linspace(0.1, 1.5, 15)
    up = rcsj_iv_curve(i, beta_c=beta_c)
    down = rcsj_iv_curve(i[::-1], beta_c=beta_c)[::-1]
    mid = (i > 0.6) & (i < 0.95)
    # sweeping up the junction stays superconducting up to I_c, sweeping down it stays resistive
    np.testing.assert_allclose(up[mid], 0.0, atol=1e-6)
    assert np.all(down[mid] > 0.5 * i[mid])
    # far above I_c the running state is ohmic, v -> i
    assert down[-1] == pytest.approx(i[-1], rel=0.05)
    # and it retraps between i = 0.3 and 0.4, near McCumber's large-beta_c i_r ~ 4 / (pi sqrt(beta_c)) = 0.40
    assert np.all(down[i < 0.35] < 1e-6)
    assert np.all(down[i > 0.35] > 0.2)


def test_shapiro_steps_lock_the_voltage_to_multiples_of_the_drive():
    omega = 1.0
    i = np.linspace(0.0, 3.0, 61)
    v = rcsj_iv_curve(i, beta_c=0.0, i_ac=1.0, omega=omega)
    for n in [0, 1, 2]:
        on_step = np.abs(v - n * omega) < 1e-4
        assert on_step.sum() >= 3, n
    # voltages between steps are not locked
    assert np.any(np.abs(v / omega - np.round(v / omega)) > 1e-2)


def test_squid_critical_current_modulates_with_flux():
    flux = np.array([0.0, 0.25, 0.5, 1.0, 1.5])
    np.testing.assert_allclose(squid_critical_current(flux, I_c=2.0), [4.0, 4.0 * np.cos(np.pi / 4), 0.0, 4.0, 0.0], atol=1e-12)
    # an asymmetric pair never fully cancels: I_max(Phi_0/2) = |I_1 - I_2|
    assert squid_critical_current(0.5, I_c=1.0, asymmetry=0.2) == pytest.approx(0.4)
    assert squid_critical_current(0.0, I_c=1.0, asymmetry=0.2) == pytest.approx(2.0)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        rcsj_iv_curve([1.0], beta_c=-1.0)
    with pytest.raises(ValueError):
        squid_critical_current(0.0, asymmetry=1.5)
