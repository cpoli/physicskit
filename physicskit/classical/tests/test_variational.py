"""Tests for physicskit.classical.systems.variational (the brachistochrone)."""

from __future__ import annotations

import numpy as np
import pytest

from physicskit.classical.systems.variational import brachistochrone_curve, descent_time, minimize_descent_time


def _cycloid_y(x: np.ndarray, R: float = 1.0) -> np.ndarray:
    from scipy.optimize import brentq

    out = np.zeros_like(x)
    for i, xi in enumerate(x):
        if xi > 0:
            th = brentq(lambda t: R * (t - np.sin(t)) - xi, 0.0, 2 * np.pi)
            out[i] = R * (1 - np.cos(th))
    return out


def test_curve_reaches_end_point_and_bottom_of_arch():
    c = brachistochrone_curve(np.pi * 1.5, 3.0, g=9.81)
    assert c.R == pytest.approx(1.5)
    assert c.theta_end == pytest.approx(np.pi)
    assert (c.x[-1], c.y[-1]) == pytest.approx((np.pi * 1.5, 3.0))
    assert c.time == pytest.approx(np.pi * np.sqrt(1.5 / 9.81))


@pytest.mark.parametrize("x_end, y_end", [(1.0, 2.0), (4.0, 1.0)])
def test_curve_hits_arbitrary_end_point_and_polygon_time_converges(x_end, y_end):
    c = brachistochrone_curve(x_end, y_end, n=20_001, g=2.0)
    assert (c.x[-1], c.y[-1]) == pytest.approx((x_end, y_end), abs=1e-12)
    assert descent_time(c.x, c.y, g=2.0) == pytest.approx(c.time, rel=1e-6)


def test_dipping_cycloid_goes_below_end_point():
    c = brachistochrone_curve(4.0, 1.0)
    assert c.theta_end > np.pi
    assert c.y.max() == pytest.approx(2 * c.R)


@pytest.mark.parametrize("theta0", [0.2, 1.0, 2.0, 3.0])
def test_tautochrone_time_independent_of_start(theta0):
    R, g = 0.7, 9.81
    th = np.linspace(theta0, np.pi, 20_001)
    t = descent_time(R * (th - np.sin(th)), R * (1 - np.cos(th)), g)
    assert t == pytest.approx(np.pi * np.sqrt(R / g), rel=2e-6)


def test_straight_line_time():
    R, g = 2.0, 9.81
    t = descent_time([0.0, np.pi * R], [0.0, 2 * R], g)
    assert t == pytest.approx(np.sqrt(np.pi**2 + 4) * np.sqrt(R / g))


def test_descent_time_rejects_climb_and_flat_start():
    with pytest.raises(ValueError):
        descent_time([0.0, 1.0, 2.0], [0.0, -0.1, 1.0])
    assert descent_time([0.0, 1.0, 2.0], [0.0, 0.0, 1.0]) == np.inf


@pytest.mark.parametrize("initial", ["line", "parabola"])
def test_minimizer_converges_to_cycloid(initial):
    best = minimize_descent_time(np.pi, 2.0, n=80, g=1.0, initial=initial)
    assert best.time == pytest.approx(np.pi, rel=3e-5)
    np.testing.assert_allclose(best.y, _cycloid_y(best.x), atol=2e-4)


def test_minimizer_error_falls_as_one_over_n_squared():
    e = [minimize_descent_time(np.pi, 2.0, n=n, g=1.0).time / np.pi - 1 for n in (40, 80)]
    assert e[0] / e[1] == pytest.approx(4.0, rel=0.05)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        brachistochrone_curve(-1.0, 1.0)
    with pytest.raises(ValueError):
        minimize_descent_time(1.0, 1.0, initial="spline")
