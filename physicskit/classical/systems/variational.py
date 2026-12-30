r"""The calculus of variations: Johann Bernoulli's brachistochrone.

A bead slides without friction from rest under gravity :math:`g` along a
wire from the origin to a lower point. Which wire shape gets it there
fastest? Johann Bernoulli posed the problem in *Acta Eruditorum* (June
1696). The answer is a cycloid, the curve traced by a point on a rolling
circle, and the same curve is Huygens's tautochrone (1673): from rest
anywhere on it the bead reaches the bottom in the same time
:math:`\pi\sqrt{R/g}`.

Coordinates have :math:`x` horizontal and :math:`y` measured *downward*
from the starting point, so the speed is :math:`v = \sqrt{2 g y}`.

- :func:`brachistochrone_curve` -- the cycloid through two given points.
- :func:`descent_time` -- the exact descent time along any polygonal wire.
- :func:`minimize_descent_time` -- the fastest polygonal wire found
  numerically, which converges to the cycloid.

References: Goldstein, Poole and Safko, *Classical Mechanics* (3rd ed.),
Sec. 2.2, Example 3; Taylor, *Classical Mechanics*, Sec. 6.2, Example 6.2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize

__all__ = ["Cycloid", "DescentPath", "brachistochrone_curve", "descent_time", "minimize_descent_time"]


@dataclass
class Cycloid:
    r"""A cycloid :math:`x = R(\theta - \sin\theta)`, :math:`y = R(1 - \cos\theta)`.

    Attributes
    ----------
    x, y : numpy.ndarray
        Points of the curve (``y`` downward).
    theta : numpy.ndarray
        Rolling angle at each point.
    R : float
        Radius of the generating circle.
    theta_end : float
        Rolling angle at the end point.
    time : float
        Descent time from rest at the origin, :math:`\theta_\mathrm{end}\sqrt{R/g}`.
    """

    x: np.ndarray
    y: np.ndarray
    theta: np.ndarray
    R: float
    theta_end: float
    time: float


@dataclass
class DescentPath:
    """A polygonal wire and its descent time.

    Attributes
    ----------
    x, y : numpy.ndarray
        Vertices (``y`` downward).
    time : float
        Descent time from rest at the first vertex.
    """

    x: np.ndarray
    y: np.ndarray
    time: float


def brachistochrone_curve(x_end: float, y_end: float, n: int = 401, g: float = 9.81) -> Cycloid:
    r"""The cycloid from the origin through ``(x_end, y_end)``, the curve of fastest descent.

    The end point fixes the rolling angle by
    :math:`(\theta - \sin\theta)/(1 - \cos\theta) = x_\mathrm{end}/y_\mathrm{end}`
    and then :math:`R = y_\mathrm{end}/(1 - \cos\theta_\mathrm{end})`. Along
    the cycloid :math:`dt = \sqrt{R/g}\,d\theta`, so the descent takes
    :math:`\theta_\mathrm{end}\sqrt{R/g}` (Goldstein, Sec. 2.2). When
    :math:`x_\mathrm{end}/y_\mathrm{end} > \pi/2` the fastest path dips
    below the end point and climbs back up to it.

    Parameters
    ----------
    x_end : float
        Horizontal distance to the end point (> 0).
    y_end : float
        Depth of the end point below the start (> 0).
    n : int, default=401
        Number of points, evenly spaced in :math:`\theta`.
    g : float, default=9.81

    Returns
    -------
    Cycloid

    Examples
    --------
    Down to the bottom of the circle's first arch, :math:`(\pi R, 2R)`:

    >>> c = brachistochrone_curve(np.pi, 2.0, g=1.0)
    >>> round(c.R, 9), round(c.theta_end / np.pi, 9), round(c.time / np.pi, 9)
    (1.0, 1.0, 1.0)
    """
    if x_end <= 0 or y_end <= 0:
        raise ValueError("the end point must lie to the right of and below the start")
    ratio = x_end / y_end

    def f(th: float) -> float:
        return (th - np.sin(th)) / (1 - np.cos(th)) - ratio

    lo, hi = 1e-3, 2 * np.pi - 1e-6  # f is monotonic; 1 - cos rounds to 0 closer to the ends
    if f(lo) > 0:
        raise ValueError("x_end / y_end is too small (the end point is almost straight below)")
    theta_end = float(brentq(f, lo, hi, xtol=1e-15))
    R = float(y_end / (1 - np.cos(theta_end)))
    theta = np.linspace(0.0, theta_end, n)
    return Cycloid(R * (theta - np.sin(theta)), R * (1 - np.cos(theta)), theta, R, theta_end, float(theta_end * np.sqrt(R / g)))


def descent_time(x, y, g: float = 9.81) -> float:
    r"""Time to slide from rest at the first vertex along a polygonal wire.

    Energy conservation gives the speed :math:`v_i = \sqrt{2 g (y_i - y_0)}`
    at each vertex. On a straight segment the acceleration is constant,
    so the mean speed is :math:`(v_i + v_{i+1})/2` and the segment takes
    exactly :math:`2 L_i/(v_i + v_{i+1})`. The total is therefore exact
    for the polygon, and it tends to
    :math:`\int ds/\sqrt{2 g y}` for a smooth curve as the vertices are
    refined.

    Parameters
    ----------
    x, y : array_like
        Vertices, ``y`` downward. No vertex may be above the first.
    g : float, default=9.81

    Returns
    -------
    float
        The descent time, or ``inf`` if a segment is never left (both its
        ends at the starting height).

    Raises
    ------
    ValueError
        If a vertex lies above the start, which the bead cannot reach.

    Examples
    --------
    The straight line to :math:`(\pi R, 2R)` takes
    :math:`\sqrt{\pi^2 + 4}\,\sqrt{R/g}`, 18 per cent longer than the
    cycloid's :math:`\pi\sqrt{R/g}`:

    >>> round(descent_time([0.0, np.pi], [0.0, 2.0], g=1.0) / float(np.sqrt(np.pi**2 + 4)), 12)
    1.0
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    depth = y - y[0]
    if np.any(depth < -1e-14 * max(1.0, float(np.max(np.abs(y))))):
        raise ValueError("a vertex lies above the starting point")
    v = np.sqrt(2 * g * np.maximum(depth, 0.0))
    L = np.hypot(np.diff(x), np.diff(y))
    vsum = v[:-1] + v[1:]
    if np.any((vsum == 0) & (L > 0)):
        return float("inf")
    with np.errstate(divide="ignore", invalid="ignore"):
        dt = np.where(L > 0, 2 * L / vsum, 0.0)
    return float(np.sum(dt))


def minimize_descent_time(
    x_end: float,
    y_end: float,
    n: int = 60,
    g: float = 9.81,
    initial: str = "line",
) -> DescentPath:
    r"""Find the fastest polygonal wire to ``(x_end, y_end)`` by direct minimization.

    The wire has ``n`` segments at fixed abscissae, crowded towards the
    start as :math:`x_i = x_\mathrm{end}(i/n)^3` because the cycloid
    leaves the origin vertically (:math:`y \propto x^{2/3}`). The ``n - 1``
    interior depths are varied by L-BFGS-B to minimize
    :func:`descent_time`, a discrete version of Bernoulli's variational
    problem :math:`\delta\int ds/\sqrt{2gy} = 0`. The result approaches
    :func:`brachistochrone_curve` as ``n`` grows.

    Parameters
    ----------
    x_end, y_end : float
        End point (``y`` downward, both > 0).
    n : int, default=60
        Number of segments.
    g : float, default=9.81
    initial : {"line", "parabola"}, default="line"
        Starting guess: the straight line, or :math:`y \propto \sqrt{x}`.

    Returns
    -------
    DescentPath

    Examples
    --------
    >>> best = minimize_descent_time(np.pi, 2.0, n=40, g=1.0)
    >>> abs(best.time / np.pi - 1) < 1e-3
    True
    """
    x = x_end * (np.arange(n + 1) / n) ** 3
    if initial == "line":
        y0 = y_end * x / x_end
    elif initial == "parabola":
        y0 = y_end * np.sqrt(x / x_end)
    else:
        raise ValueError("initial must be 'line' or 'parabola'")
    floor = 1e-12 * y_end

    dx = np.diff(x)

    def objective(yi: np.ndarray) -> tuple[float, np.ndarray]:
        # T = sum 2 L_i / (v_i + v_{i+1}) and its exact gradient in the interior depths
        y = np.concatenate([[0.0], yi, [y_end]])
        dy = np.diff(y)
        L = np.hypot(dx, dy)
        v = np.sqrt(2 * g * y)
        vs = v[:-1] + v[1:]
        T = float(np.sum(2 * L / vs))
        dv = np.zeros_like(v)
        dv[1:] = g / v[1:]
        dT_dL = 2 / vs
        dT_dvs = -2 * L / vs**2
        grad = np.zeros_like(y)
        grad[1:] += dT_dL * dy / L + dT_dvs * dv[1:]
        grad[:-1] += -dT_dL * dy / L + dT_dvs * dv[:-1]
        return T, grad[1:-1]

    bounds = [(floor, None)] * (n - 1)
    res = minimize(
        objective,
        np.maximum(y0[1:-1], floor),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 50_000, "ftol": 1e-15, "gtol": 1e-12},
    )
    y = np.concatenate([[0.0], res.x, [y_end]])
    return DescentPath(x, y, descent_time(x, y, g))
