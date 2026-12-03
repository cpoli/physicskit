import numpy as np
import pytest

from physicskit.nuclear.alpha_decay import alpha_half_life, gamow_factor, geiger_nuttall_fit

_YEAR = 3.15576e7


def test_point_nucleus_gamow_factor_is_pi_eta():
    # G = pi * eta, eta = z Z alpha sqrt(mu / 2Q), the e^{-2 pi eta} of a bare Coulomb field
    mu, Q, Z = 3727.379, 5.0, 82
    eta = 2 * Z / 137.035999 * np.sqrt(mu / (2 * Q))
    assert gamow_factor(Z, Q) == pytest.approx(np.pi * eta, rel=1e-6)


def test_finite_radius_lowers_the_gamow_factor():
    assert gamow_factor(82, 5.0, radius=9.0) < gamow_factor(82, 5.0)


@pytest.mark.parametrize("Q", [0.0, -1.0])
def test_non_positive_q_raises(Q):
    with pytest.raises(ValueError):
        gamow_factor(82, Q)


def test_radius_beyond_the_turning_point_raises():
    with pytest.raises(ValueError):
        gamow_factor(82, 5.0, radius=100.0)


def test_uranium_238_and_polonium_212_within_a_factor_of_100():
    t_U = alpha_half_life(92, 238, 4.2697)
    t_Po = alpha_half_life(84, 212, 8.954)
    assert abs(np.log10(t_U / (4.463e9 * _YEAR))) < 2
    assert abs(np.log10(t_Po / 0.2944e-6)) < 2
    assert 22 < np.log10(t_U / t_Po) < 26


def test_wkb_half_lives_follow_geiger_nuttall():
    # Even-even isotopes of thorium: log10 t is linear in Z / sqrt(Q)
    Q = np.array([4.08, 4.77, 5.52, 6.45, 7.0])
    t = np.array([alpha_half_life(90, A, q) for A, q in zip([232, 230, 228, 226, 224], Q)])
    slope, intercept, r = geiger_nuttall_fit(np.full(5, 88), Q, t)
    assert r > 0.999 and slope > 0


def test_geiger_nuttall_fit_recovers_a_line():
    Z = np.full(4, 90)
    Q = np.array([4.0, 5.0, 6.0, 7.0])
    t = 10 ** (1.5 * Z / np.sqrt(Q) - 50)
    slope, intercept, r = geiger_nuttall_fit(Z, Q, t)
    assert (slope, intercept, r) == pytest.approx((1.5, -50, 1.0))
