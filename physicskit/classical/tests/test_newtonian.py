"""Tests for physicskit.classical.systems.newtonian helpers that
test_conservation.py's energy-conservation checks never call directly:
ProjectileMotion.range_and_max_height() (a standalone closed-form
helper, not used by any trajectory check), and FoucaultPendulum's
position/velocity convenience properties and precession_period()."""

from __future__ import annotations

import numpy as np
import pytest

from physicskit.classical.systems.newtonian import DrivenDampedOscillator, FoucaultPendulum, ProjectileMotion


def test_range_and_max_height_matches_analytic_trajectory_peak_and_landing():
    """Cross-check the closed-form range/max-height formula against the
    same speed/angle's full analytic_trajectory(), by finding where that
    trajectory peaks and lands."""
    speed, angle_deg, g = 20.0, 30.0, 9.81
    rng, max_height = ProjectileMotion.range_and_max_height(speed, angle_deg, g)

    t = np.linspace(0.0, 5.0, 200_000)
    x, y = ProjectileMotion.analytic_trajectory(speed, angle_deg, g, t)
    assert max_height == pytest.approx(y.max(), abs=1e-3)
    landing_idx = np.argmax(y[1:] < 0.0) + 1
    assert rng == pytest.approx(x[landing_idx], rel=1e-3)


def test_range_and_max_height_with_initial_height_raises_both():
    rng_ground, height_ground = ProjectileMotion.range_and_max_height(15.0, 45.0, 9.81, height=0.0)
    rng_elevated, height_elevated = ProjectileMotion.range_and_max_height(15.0, 45.0, 9.81, height=10.0)
    assert rng_elevated > rng_ground
    assert height_elevated == pytest.approx(height_ground + 10.0)


def test_foucault_pendulum_position_and_velocity_properties_match_state():
    system = FoucaultPendulum(q0=[1.0, 2.0], v0=[0.3, -0.4])
    np.testing.assert_allclose(system.position, [1.0, 2.0])
    np.testing.assert_allclose(system.velocity, [0.3, -0.4])


def test_foucault_pendulum_precession_period_matches_sidereal_day_over_sin_latitude():
    system = FoucaultPendulum(q0=[1.0, 0.0], v0=[0.0, 0.0], latitude_deg=48.85)
    expected = (2.0 * np.pi / system.omega_earth) / np.sin(np.deg2rad(48.85))
    assert system.precession_period() == pytest.approx(expected)


@pytest.mark.parametrize("beta", [0.1, 2.0, 3.0])  # under-, critically and over-damped
def test_driven_oscillator_integration_matches_analytic_solution(beta):
    osc = DrivenDampedOscillator(0.3, -0.2, omega0=2.0, beta=beta, F0=1.5, omega=1.3)
    res = osc.integrate((0.0, 30.0), 1e-3, method="rk4")
    np.testing.assert_allclose(res.y[:, 0], osc.analytic_solution(res.t), atol=1e-9)


def test_driven_oscillator_late_motion_is_steady_state():
    osc = DrivenDampedOscillator(1.0, 0.0, omega0=1.0, beta=0.5, omega=0.7)
    t = np.linspace(60.0, 70.0, 50)
    np.testing.assert_allclose(osc.analytic_solution(t), osc.steady_state(t), atol=1e-10)


def test_driven_oscillator_amplitude_peak_and_phase_lag():
    osc = DrivenDampedOscillator(0.0, 0.0, omega0=2.0, beta=0.1, F0=1.0)
    w = np.linspace(0.01, 4.0, 400_001)
    assert w[np.argmax(osc.amplitude_response(w))] == pytest.approx(np.sqrt(4.0 - 2 * 0.01), abs=1e-5)
    assert osc.resonance_frequency == pytest.approx(np.sqrt(4.0 - 2 * 0.01))
    assert osc.phase_lag(2.0) == pytest.approx(np.pi / 2)
    assert osc.phase_lag(1e-6) == pytest.approx(0.0, abs=1e-6)
    assert osc.phase_lag(1e6) == pytest.approx(np.pi, abs=1e-6)
    assert osc.amplitude_response(0.0) == pytest.approx(1.0 / 4.0)  # static F0/(m w0^2)


def test_driven_oscillator_power_width_is_two_beta():
    beta = 0.15
    osc = DrivenDampedOscillator(0.0, 0.0, omega0=2.0, beta=beta)
    # exact half-power points: omega_pm = sqrt(w0^2 + beta^2) +- beta
    for w in (np.sqrt(4.0 + beta**2) + beta, np.sqrt(4.0 + beta**2) - beta):
        assert osc.mean_power(w) == pytest.approx(osc.mean_power(2.0) / 2)
    assert osc.quality_factor == pytest.approx(2.0 / (2 * beta))


def test_driven_oscillator_absorbed_power_equals_damping_loss():
    # over one steady-state period the drive's work equals the dissipated energy
    osc = DrivenDampedOscillator(0.0, 0.0, omega0=1.0, beta=0.2, F0=0.8, omega=1.4)
    t = np.linspace(0.0, 2 * np.pi / osc.omega, 20_001)
    A, d = osc.amplitude_response(), osc.phase_lag()
    v = -A * osc.omega * np.sin(osc.omega * t - d)
    drive_power = osc.F0 * np.cos(osc.omega * t) * v
    assert np.mean(drive_power[:-1]) == pytest.approx(osc.mean_power(), rel=1e-6)
