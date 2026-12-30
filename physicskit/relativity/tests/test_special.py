"""Closed-form tests for physicskit.relativity.chapters.special (c = 1)."""

import numpy as np
import pytest

from physicskit.relativity.chapters.special import (
    aberration_angle,
    length_contraction,
    lorentz_transform,
    michelson_morley_fringe_shift,
    proper_time,
    relativistic_doppler,
    rindler_worldline,
    spacetime_interval,
    time_dilation,
    velocity_addition,
)


def test_lorentz_transform_moves_an_event_into_the_frame_moving_at_beta():
    # beta = 0.6, gamma = 1.25: t' = gamma (t - beta x), x' = gamma (x - beta t)
    t_p, x_p = lorentz_transform([1.0, 0.0], 0.6)
    assert t_p == pytest.approx(1.25)
    assert x_p == pytest.approx(-0.75)


def test_interval_is_invariant_under_a_boost_to_1e_12():
    rng = np.random.default_rng(0)
    events = rng.uniform(-10, 10, size=(50, 4))
    s2 = spacetime_interval(events)
    s2_boosted = spacetime_interval(lorentz_transform(events, 0.87))
    assert np.max(np.abs(s2 - s2_boosted)) < 1e-12 * np.max(np.abs(s2))


def test_interval_sign_follows_the_mostly_plus_signature():
    assert spacetime_interval([1.0, 0.0]) == pytest.approx(-1.0)  # timelike
    assert spacetime_interval([0.0, 2.0], [0.0, 0.0]) == pytest.approx(4.0)  # spacelike
    assert spacetime_interval([3.0, 3.0]) == pytest.approx(0.0)  # null


def test_two_boosts_compose_to_the_velocity_addition_law():
    b1, b2 = 0.5, 0.7
    event = np.array([2.0, 0.3])
    twice = lorentz_transform(lorentz_transform(event, b1), b2)
    once = lorentz_transform(event, velocity_addition(b1, b2))
    assert np.allclose(twice, once, atol=1e-12)
    assert velocity_addition(b1, b2) == pytest.approx((b1 + b2) / (1 + b1 * b2))


def test_light_speed_is_the_same_in_every_frame():
    assert velocity_addition(1.0, 0.9) == pytest.approx(1.0)


def test_moving_clock_runs_slow_and_moving_rod_is_short_at_0_6c():
    assert time_dilation(1.0, 0.6) == pytest.approx(1.25)
    assert length_contraction(1.0, 0.6) == pytest.approx(0.8)


def test_a_rod_measured_at_equal_primed_times_is_contracted():
    # rod at rest in S' from x'=0 to x'=1; its ends' worldlines in S cross t=0 at x=0 and x=1/gamma
    beta = 0.6
    end = lorentz_transform([0.0, 1.0], -beta)  # event (t'=0, x'=1) seen from S
    # move along the end's worldline (velocity beta in S) back to t = 0
    x_at_t0 = end[1] - beta * end[0]
    assert x_at_t0 == pytest.approx(length_contraction(1.0, beta))


def test_longitudinal_doppler_factor_at_0_8c_is_3():
    assert relativistic_doppler(0.8) == pytest.approx(3.0)
    assert relativistic_doppler(0.8, np.pi) == pytest.approx(1.0 / 3.0)


def test_transverse_doppler_is_pure_time_dilation():
    # light leaving at right angles to the motion in the observer frame: f/f0 = 1/gamma
    assert relativistic_doppler(0.6, np.pi / 2) == pytest.approx(0.8)


def test_aberration_tilts_light_toward_the_direction_of_motion():
    # a ray at 90 degrees in S appears at cos(theta') = beta to the moving observer
    assert np.cos(aberration_angle(np.pi / 2, 0.5)) == pytest.approx(0.5)
    assert aberration_angle(0.0, 0.9) == pytest.approx(0.0)
    assert aberration_angle(np.pi, 0.9) == pytest.approx(np.pi)


def test_aberration_matches_boosting_a_photon_four_momentum():
    theta, beta = 1.1, 0.7
    # the source lies along n = (cos theta, sin theta); its light travels along -n
    k = np.array([1.0, -np.cos(theta), -np.sin(theta), 0.0])
    k_p = lorentz_transform(k, beta)
    theta_p = np.arctan2(-k_p[2], -k_p[1])
    assert aberration_angle(theta, beta) == pytest.approx(theta_p, abs=1e-12)


def test_travelling_twin_at_0_8c_ages_6_years_in_10():
    trip = np.array([[0.0, 0.0], [5.0, 4.0], [10.0, 0.0]])  # out 4 ly and back at 0.8 c
    home = np.array([[0.0, 0.0], [10.0, 0.0]])
    assert proper_time(trip) == pytest.approx(6.0)
    assert proper_time(home) == pytest.approx(10.0)


def test_cumulative_proper_time_starts_at_zero_and_ends_at_the_total():
    trip = np.array([[0.0, 0.0], [5.0, 4.0], [10.0, 0.0]])
    tau = proper_time(trip, cumulative=True)
    assert tau.tolist() == pytest.approx([0.0, 3.0, 6.0])


def test_proper_time_rejects_a_spacelike_step():
    with pytest.raises(ValueError, match="spacelike"):
        proper_time([[0.0, 0.0], [1.0, 2.0]])


def test_rindler_worldline_is_the_hyperbola_x2_minus_t2_equals_inverse_a_squared():
    a = 0.5
    tau = np.linspace(-3.0, 3.0, 201)
    w = rindler_worldline(a, tau)
    assert np.allclose(w[:, 1] ** 2 - w[:, 0] ** 2, 1.0 / a**2, atol=1e-12)
    # t = sinh(a tau)/a
    assert w[-1, 0] == pytest.approx(np.sinh(1.5) / 0.5)


def test_rindler_worldline_proper_time_is_its_parameter():
    a = 2.0
    tau = np.linspace(0.0, 1.5, 20001)
    assert proper_time(rindler_worldline(a, tau)) == pytest.approx(1.5, rel=1e-8)


def test_michelson_morley_expected_shift_is_0_44_fringe():
    # 11 m effective arms, 500 nm light, Earth's orbital speed 30 km/s
    assert michelson_morley_fringe_shift(11.0, 500e-9, 3.0e4) == pytest.approx(0.44, abs=0.005)


def test_michelson_morley_shift_reduces_to_2_L_v2_over_lambda_c2():
    L, lam, v = 11.0, 500e-9, 3.0e4
    c = 299_792_458.0
    assert michelson_morley_fringe_shift(L, lam, v) == pytest.approx(2 * L * v**2 / (lam * c**2), rel=1e-7)


@pytest.mark.parametrize("beta", [1.0, -1.0, 1.5])
def test_lorentz_transform_rejects_a_boost_at_or_above_light_speed(beta):
    with pytest.raises(ValueError):
        lorentz_transform([1.0, 0.0], beta)


def test_proper_time_rejects_a_worldline_of_one_event():
    with pytest.raises(ValueError, match="at least two events"):
        proper_time([[0.0, 0.0]])


def test_rindler_worldline_rejects_a_non_positive_acceleration():
    with pytest.raises(ValueError):
        rindler_worldline(0.0, np.linspace(0.0, 1.0, 3))
