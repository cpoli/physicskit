import numpy as np
import pytest
from scipy.signal import hilbert

from physicskit.fluids.exceptions import InvalidParameterError
from physicskit.fluids.systems.shallow_water import shallow_water_1d
from physicskit.fluids.systems.water_waves import (
    WATER_SURFACE_TENSION,
    capillary_gravity_minimum,
    group_velocity,
    kelvin_wake,
    linear_wave_evolution,
    phase_velocity,
    water_wave_dispersion,
)

g = 9.81


def test_deep_water_group_velocity_is_half_phase_velocity():
    k = np.logspace(-3, 2, 50)
    np.testing.assert_allclose(group_velocity(k), 0.5 * phase_velocity(k), rtol=1e-12)
    np.testing.assert_allclose(phase_velocity(k), np.sqrt(g / k), rtol=1e-12)


def test_capillary_waves_group_velocity_is_three_halves():
    k = np.logspace(4, 6, 20)  # sub-millimetre ripples: surface tension dominates
    ratio = group_velocity(k, sigma=WATER_SURFACE_TENSION) / phase_velocity(k, sigma=WATER_SURFACE_TENSION)
    np.testing.assert_allclose(ratio, 1.5, rtol=1e-3)


def test_group_velocity_matches_finite_difference():
    k, h, dk = np.linspace(0.05, 500, 40), 0.3, 1e-6
    for sigma in (0.0, WATER_SURFACE_TENSION):
        fd = (water_wave_dispersion(k + dk, h, sigma) - water_wave_dispersion(k - dk, h, sigma)) / (2 * dk)
        np.testing.assert_allclose(group_velocity(k, h, sigma), fd, rtol=1e-6)


def test_shallow_limit_is_sqrt_gh():
    h = 2.5
    assert phase_velocity(1e-5, h) == pytest.approx(np.sqrt(g * h), rel=1e-9)
    assert group_velocity(1e-5, h) == pytest.approx(np.sqrt(g * h), rel=1e-9)
    assert phase_velocity(0.0, h) == pytest.approx(np.sqrt(g * h))


def test_long_pulse_agrees_with_shallow_water_1d():
    # a low, long hump released from rest splits into two halves moving at sqrt(gh),
    # as in the nonlinear Saint-Venant solver at small amplitude
    h0, a, t = 1.0, 1e-3, 10.0
    x = np.linspace(-200, 200, 4000, endpoint=False)
    eta0 = a * np.exp(-((x / 15) ** 2))
    eta = linear_wave_evolution(eta0, x, t, h=h0, direction="rest")
    out = shallow_water_1d(h0 + eta0, np.zeros_like(x), x, t_max=t)
    assert np.max(np.abs(eta - (out["h"] - h0))) < 0.03 * a
    right = x > 0
    assert x[right][np.argmax(eta[right])] == pytest.approx(np.sqrt(g * h0) * t, abs=0.3)


def test_slowest_ripple_on_water():
    k_m, c_min, lam = capillary_gravity_minimum()
    assert c_min == pytest.approx(0.231, abs=5e-4)
    assert lam == pytest.approx(0.0171, abs=5e-5)
    k = np.linspace(0.5 * k_m, 2 * k_m, 20001)
    c = phase_velocity(k, sigma=WATER_SURFACE_TENSION)
    assert k[np.argmin(c)] == pytest.approx(k_m, rel=1e-3)
    assert c.min() == pytest.approx(c_min, rel=1e-9)
    assert group_velocity(k_m, sigma=WATER_SURFACE_TENSION) == pytest.approx(c_min, rel=1e-12)


def _envelope_moments(x, eta):
    w = np.abs(hilbert(eta)) ** 2
    w /= w.sum()
    m = np.sum(w * x)
    return m, np.sqrt(np.sum(w * (x - m) ** 2))


def test_packet_moves_at_group_velocity_and_spreads():
    k0, s = 1.0, 25.0
    x = np.linspace(-500, 3500, 2**15, endpoint=False)
    eta0 = np.exp(-(x**2) / (4 * s**2)) * np.cos(k0 * x)
    times = np.array([0.0, 200.0, 400.0])
    eta = linear_wave_evolution(eta0, x, times)
    cg = group_velocity(k0)
    w2 = -0.25 * np.sqrt(g) * k0**-1.5  # omega'' in deep water
    for ti, e in zip(times, eta):
        m, sd = _envelope_moments(x, e)
        assert m == pytest.approx(cg * ti, abs=0.5)
        assert sd == pytest.approx(s * np.sqrt(1 + (w2 * ti / (2 * s**2)) ** 2), rel=1e-2)


def test_left_and_right_directions_mirror():
    x = np.linspace(-100, 100, 512, endpoint=False)
    eta0 = np.exp(-(x**2) / 50) * np.cos(2 * x)
    r = linear_wave_evolution(eta0, x, 3.0, direction="right")
    left = linear_wave_evolution(eta0, x, 3.0, direction="left")
    np.testing.assert_allclose(left, np.roll(r[::-1], 1), atol=1e-10)
    rest = linear_wave_evolution(eta0, x, 3.0, direction="rest")
    np.testing.assert_allclose(rest, 0.5 * (r + left), atol=1e-10)
    with pytest.raises(InvalidParameterError):
        linear_wave_evolution(eta0, x, 1.0, direction="up")


def test_kelvin_wake_half_angle_and_transverse_wavelength():
    for U in (1.0, 7.0):
        wake = kelvin_wake(U, n_crests=3, n_points=20001)
        assert wake.half_angle == pytest.approx(np.arcsin(1 / 3), abs=1e-6)
        assert np.tan(wake.half_angle) == pytest.approx(1 / (2 * np.sqrt(2)), abs=1e-6)
        assert wake.transverse_wavelength == pytest.approx(2 * np.pi * U**2 / g)
        # on the track the n-th crest sits n transverse wavelengths behind the ship
        for n, c in enumerate(wake.crests, start=1):
            on_track = c[np.argmin(np.abs(c[:, 1]))]
            assert on_track[0] == pytest.approx(-n * wake.transverse_wavelength, rel=1e-6)
    with pytest.raises(InvalidParameterError):
        kelvin_wake(0.0)


def test_kelvin_crests_are_lines_of_constant_phase():
    # along a crest the phase k(x cos t + y sin t), k = g / (U cos t)^2, equals 2 pi n
    U, n = 3.0, 2
    wake = kelvin_wake(U, n_crests=n, n_points=401)
    theta = np.linspace(-np.pi / 2, np.pi / 2, 401)[1:-1]
    xy = wake.crests[-1]
    k = g / (U * np.cos(theta)) ** 2
    phase = -k * (xy[:, 0] * np.cos(theta) + xy[:, 1] * np.sin(theta))
    np.testing.assert_allclose(phase, 2 * np.pi * n, rtol=1e-12)


def test_invalid_parameters():
    with pytest.raises(InvalidParameterError):
        water_wave_dispersion(1.0, h=0.0)
    with pytest.raises(InvalidParameterError):
        water_wave_dispersion(1.0, sigma=-1.0)
    with pytest.raises(InvalidParameterError):
        capillary_gravity_minimum(sigma=0.0)
