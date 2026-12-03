"""Pecora-Carroll synchronization and OGY control."""

import numpy as np
import pytest

from physicskit.chaos import OGYControl, PecoraCarrollLorenz, ogy_control
from physicskit.chaos.exceptions import InvalidParameterError
from physicskit.chaos.systems.maps import _henon_map_step
from physicskit.chaos.utils.metrics import benettin_lyapunov_spectrum


def test_x_drive_synchronizes_exponentially():
    system = PecoraCarrollLorenz("x")
    t, states = system.trajectory(n_steps=3000)
    err = system.synchronization_error(states)
    assert err[0] > 10
    assert err[-1] < 1e-8
    lam = system.conditional_lyapunov_exponents(n_steps=50000)
    # the error decays at the rate of the largest conditional exponent
    window = (t > 2) & (t < 12)
    slope = np.polyfit(t[window], np.log(err[window]), 1)[0]
    assert slope == pytest.approx(lam[0], abs=0.4)


def test_z_drive_does_not_synchronize():
    system = PecoraCarrollLorenz("z")
    _, states = system.trajectory(n_steps=5000)
    assert system.synchronization_error(states)[-1] > 1


def test_y_drive_exponents_are_exact():
    # with y transmitted the receiver Jacobian is triangular with diagonal (-sigma, -beta)
    lam = PecoraCarrollLorenz("y", sigma=10, beta=8 / 3).conditional_lyapunov_exponents(n_steps=5000)
    assert np.allclose(lam, [-8 / 3, -10], atol=1e-5)


def test_conditional_exponents_sum_to_trace_average():
    # x drive: trace of the receiver Jacobian is -(1 + beta) at every point
    lam = PecoraCarrollLorenz("x").conditional_lyapunov_exponents(n_steps=20000)
    assert lam.sum() == pytest.approx(-(1 + 8 / 3), abs=1e-3)
    assert np.all(lam < 0)
    # z drive: trace -(sigma + 1), largest exponent essentially zero
    lam_z = PecoraCarrollLorenz("z").conditional_lyapunov_exponents(n_steps=20000)
    assert lam_z.sum() == pytest.approx(-11.0, abs=1e-3)
    assert abs(lam_z[0]) < 0.05


def test_full_spectrum_contains_conditional_exponents():
    system = PecoraCarrollLorenz("x")
    full = benettin_lyapunov_spectrum(system, system.initial_state(), dt=0.01, n_steps=20000)
    lam = system.conditional_lyapunov_exponents(n_steps=20000)
    assert full[0] > 0.8  # the Lorenz exponent of the transmitter
    assert np.allclose(np.sort(full[2:4]), np.sort(lam), atol=0.1)


def test_rhs_matches_lorenz_on_sync_manifold():
    system = PecoraCarrollLorenz("x")
    s = np.array([1.0, 2.0, 3.0, 2.0, 3.0])
    d = system.rhs(s, 0.0)
    assert d[3] == pytest.approx(d[1])
    assert d[4] == pytest.approx(d[2])


def test_ogy_fixed_point_and_eigenvalues():
    a, b = 1.4, 0.3
    res = ogy_control(a, b, n_iter=10)
    xs, ys = res.fixed_point
    assert xs == pytest.approx((-(1 - b) + np.sqrt((1 - b) ** 2 + 4 * a)) / (2 * a))
    assert np.allclose(_henon_map_step(xs, ys, a, b), res.fixed_point)
    lu, ls = res.eigenvalues
    assert lu * ls == pytest.approx(-b)  # det J
    assert lu + ls == pytest.approx(-2 * a * xs)  # tr J
    assert abs(lu) > 1 > abs(ls)


def test_ogy_captures_with_small_kicks():
    res = ogy_control(max_kick=0.01, n_iter=3000)
    assert isinstance(res, OGYControl)
    assert res.capture_iteration is not None
    assert np.max(np.abs(res.kicks)) <= 0.01
    assert np.allclose(res.states[-1], res.fixed_point, atol=1e-12)
    assert np.all(np.abs(res.kicks[-100:]) < 1e-12)


def test_ogy_off_stays_chaotic():
    res = ogy_control(max_kick=0.0, n_iter=2000)
    assert np.all(res.kicks == 0)
    assert np.std(res.states[-500:, 0]) > 0.3


def test_invalid_parameters():
    with pytest.raises(InvalidParameterError):
        PecoraCarrollLorenz("w")
    with pytest.raises(InvalidParameterError):
        ogy_control(max_kick=-1)
    with pytest.raises(InvalidParameterError):
        PecoraCarrollLorenz().conditional_lyapunov_exponents(n_steps=10, n_transient=10)
