r"""Gravitational collapse of a gas sphere: free fall and the Larson-Penston solution.

Uses **gravitational units with** :math:`G=1` by default (every function
that needs it accepts ``G`` as a keyword argument).

- :func:`free_fall_time` -- the time for a uniform, pressure-free sphere
  to collapse to a point, :math:`t_\mathrm{ff} = \sqrt{3\pi/(32G\rho_0)}`.
- :func:`pressure_free_collapse` -- the homologous collapse of that
  sphere: every shell follows the same cycloid
  :math:`r = r_0\cos^2\beta`,
  :math:`t = t_\mathrm{ff}\,(2/\pi)(\beta + \sin\beta\cos\beta)`.
- :func:`larson_penston_eigenvalue` and :func:`larson_penston_profile` --
  the self-similar collapse of an isothermal sphere (the :math:`\gamma=1`
  polytrope) before the central singularity forms, found independently by
  Larson (1969) and Penston (1969).

The Larson-Penston solution uses the similarity variable
:math:`x = r/(c_s|t|)` for :math:`t<0`, with the singularity at
:math:`t=0`, and writes

.. math::

    \rho = \frac{\alpha(x)}{4\pi G t^2}, \qquad u = c_s v(x), \qquad
    M(r) = \frac{c_s^3|t|}{G}\,x^2\alpha(x + v).

The continuity and Euler equations become

.. math::

    \frac{dv}{dx} = \frac{\alpha w^2 - 2v/x - 2}{1 - w^2}, \qquad
    \frac{d\ln\alpha}{dx} = -w\left(\frac{dv}{dx} + \alpha\right),
    \qquad w = x + v

(Hunter 1977, Eqs. 6-7, written for :math:`t<0`). The solution that is
regular at the centre, :math:`v \approx -2x/3`, and passes smoothly
through the sonic point :math:`w = 1` exists only for one central density
:math:`\alpha(0) \approx 1.667`. As :math:`t\to0^-` it leaves an envelope
with :math:`\rho \to 8.86\,c_s^2/(4\pi G r^2)`, 4.43 times the singular
isothermal sphere, falling in at :math:`u \to -3.28\,c_s`.

References
----------
R. B. Larson, "Numerical calculations of the dynamics of a collapsing
proto-star," Mon. Not. R. Astron. Soc. 145, 271-295 (1969).
M. V. Penston, "Dynamics of self-gravitating gaseous spheres - III.
Analytical results in the free-fall of isothermal cases," Mon. Not. R.
Astron. Soc. 144, 425-448 (1969).
C. Hunter, "The collapse of unstable isothermal spheres," Astrophys. J.
218, 834-845 (1977).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, fsolve

__all__ = [
    "free_fall_time",
    "pressure_free_collapse",
    "larson_penston_eigenvalue",
    "larson_penston_profile",
    "larson_penston_asymptotes",
]

_X0 = 1e-5  # start of the series expansion at the centre
_DX = 2e-5  # step off the sonic point along the regular direction
_TOL = dict(rtol=1e-12, atol=1e-14)


def free_fall_time(rho, G=1.0):
    r"""Free-fall time of a uniform, pressure-free sphere starting from rest.

    .. math::

        t_\mathrm{ff} = \sqrt{\frac{3\pi}{32 G\rho_0}}

    It is half the period of a degenerate Kepler orbit of semi-major axis
    :math:`r_0/2` about the mass :math:`M = 4\pi r_0^3\rho_0/3`, and it does
    not depend on :math:`r_0`, so all shells arrive at the centre together.

    Parameters
    ----------
    rho : float or array_like
        Initial density :math:`\rho_0 > 0`.
    G : float, default=1.0
        Gravitational constant.

    Returns
    -------
    float or ndarray
        :math:`t_\mathrm{ff}`.

    Examples
    --------
    >>> round(float(free_fall_time(3 * np.pi / 32)), 12)
    1.0
    """
    rho = np.asarray(rho, dtype=float)
    if np.any(rho <= 0):
        raise ValueError("rho must be positive")
    return np.sqrt(3 * np.pi / (32 * G * rho))


def pressure_free_collapse(t, rho0, G=1.0):
    r"""Homologous collapse of a uniform, pressure-free sphere from rest.

    Each shell starts at :math:`r_0` and follows the cycloid

    .. math::

        \frac{r}{r_0} = \cos^2\beta, \qquad
        \frac{t}{t_\mathrm{ff}} = \frac{2}{\pi}\left(\beta + \sin\beta\cos\beta\right),

    with :math:`\beta` from 0 to :math:`\pi/2`, so the ratio :math:`r/r_0`
    is the same for every shell and the sphere stays uniform with
    :math:`\rho = \rho_0 (r_0/r)^3`. Energy conservation gives the speed,

    .. math::

        \frac{d}{dt}\frac{r}{r_0} = -\sqrt{\frac{8\pi G\rho_0}{3}
            \left(\frac{r_0}{r} - 1\right)}.

    Parameters
    ----------
    t : float or array_like
        Times in :math:`[0, t_\mathrm{ff}]`.
    rho0 : float
        Initial density.
    G : float, default=1.0
        Gravitational constant.

    Returns
    -------
    ratio, ratio_dot : ndarray
        :math:`r/r_0` and its time derivative.

    Examples
    --------
    Half way through the free-fall time the sphere has shrunk only to 84%
    of its initial radius; most of the collapse happens at the end:

    >>> tff = float(free_fall_time(1.0))
    >>> r, _ = pressure_free_collapse(0.5 * tff, 1.0)
    >>> round(float(r), 4)
    0.8368
    """
    tff = float(free_fall_time(rho0, G))
    tau = np.atleast_1d(np.asarray(t, dtype=float)) / tff
    if np.any(tau < 0) or np.any(tau > 1):
        raise ValueError("t must lie in [0, free_fall_time(rho0)]")
    beta = np.array([brentq(lambda b, s=s: 2 / np.pi * (b + np.sin(b) * np.cos(b)) - s, 0.0, np.pi / 2, xtol=1e-15) for s in tau])
    ratio = np.cos(beta) ** 2
    with np.errstate(divide="ignore"):
        ratio_dot = -np.sqrt(8 * np.pi * G * rho0 / 3 * (1 / ratio - 1))
    if np.ndim(t) == 0:
        return ratio[0], ratio_dot[0]
    return ratio, ratio_dot


def _rhs(x: float, y: np.ndarray) -> list[float]:
    a, v = y
    w = x + v
    dv = (a * w * w - 2 * v / x - 2) / (1 - w * w)
    return [-a * w * (dv + a), dv]


def _sonic_point(x_s: float) -> tuple[float, float, float, float]:
    # At w = 1 the numerator must vanish too, so alpha = 2/x_s; l'Hopital
    # gives a quadratic for the slope, and the Larson-Penston branch takes
    # the larger root.
    v = 1 - x_s
    a = 2 / x_s
    B = 2 + a - 2 / x_s
    C = 2 * a - a * a + 2 * v / x_s**2
    dv = (-B + np.sqrt(B * B - 8 * C)) / 4
    return a, v, dv, -a * (dv + a)


def _centre_start(a0: float) -> list[float]:
    return [a0, -2 * _X0 / 3]


def _mismatch(z: np.ndarray, x_match: float = 1.0) -> list[float]:
    a0, x_s = z
    inner = solve_ivp(_rhs, (_X0, x_match), _centre_start(a0), **_TOL)
    a, v, dv, da = _sonic_point(x_s)
    outer = solve_ivp(_rhs, (x_s - _DX, x_match), [a - _DX * da, v - _DX * dv], **_TOL)
    return [float(np.log(inner.y[0, -1] / outer.y[0, -1])), float(inner.y[1, -1] - outer.y[1, -1])]


@lru_cache(maxsize=1)
def larson_penston_eigenvalue() -> tuple[float, float]:
    r"""Central density and sonic point of the Larson-Penston solution.

    Integrates the similarity equations outward from the regular centre and
    inward from the sonic point and matches them at :math:`x = 1`, solving
    for the central :math:`\alpha(0)` and the sonic point :math:`x_s` at
    once.

    Returns
    -------
    alpha0, x_sonic : float
        :math:`\alpha(0) \approx 1.6658` (Hunter 1977 quotes 1.667) and
        :math:`x_s \approx 2.341`, where :math:`x + v = 1`.

    Examples
    --------
    >>> a0, xs = larson_penston_eigenvalue()
    >>> round(a0, 3), round(xs, 3)
    (1.666, 2.341)
    """
    z = fsolve(_mismatch, [1.7, 2.3], xtol=1e-13)
    return float(z[0]), float(z[1])


def larson_penston_profile(x):
    r"""Self-similar density and velocity of the Larson-Penston collapse.

    Parameters
    ----------
    x : array_like
        Similarity coordinates :math:`x = r/(c_s|t|)`, in
        :math:`(0, 10^6]`.

    Returns
    -------
    alpha, v : ndarray
        :math:`\alpha(x) = 4\pi G t^2\rho` and :math:`v(x) = u/c_s`.

    Examples
    --------
    Near the centre the gas falls in homologously, :math:`v \approx -2x/3`,
    exactly as in pressure-free collapse:

    >>> alpha, v = larson_penston_profile([1e-3])
    >>> round(float(v[0] / -0.667e-3), 2)
    1.0
    """
    x = np.asarray(x, dtype=float)
    if np.any(x <= 0) or np.any(x > 1e6):
        raise ValueError("x must lie in (0, 1e6]")
    a0, x_s = larson_penston_eigenvalue()
    alpha = np.empty_like(x)
    v = np.empty_like(x)
    a, vs, dv, da = _sonic_point(x_s)
    # Within _DX of the sonic point, use the linear expansion.
    near = np.abs(x - x_s) <= _DX
    alpha[near] = a + (x[near] - x_s) * da
    v[near] = vs + (x[near] - x_s) * dv
    tiny = x < _X0
    alpha[tiny] = a0
    v[tiny] = -2 * x[tiny] / 3
    inner = (~near) & (~tiny) & (x < x_s)
    if np.any(inner):
        s = solve_ivp(_rhs, (_X0, x_s - _DX), _centre_start(a0), dense_output=True, **_TOL)
        alpha[inner], v[inner] = s.sol(x[inner])
    outer = (~near) & (x > x_s)
    if np.any(outer):
        s = solve_ivp(_rhs, (x_s + _DX, 1e6), [a + _DX * da, vs + _DX * dv], method="LSODA", dense_output=True, **_TOL)
        alpha[outer], v[outer] = s.sol(x[outer])
    return alpha, v


def larson_penston_asymptotes() -> tuple[float, float]:
    r"""The envelope left behind at the moment the centre collapses.

    As :math:`t\to0^-` at fixed :math:`r`, :math:`x\to\infty`, so the
    density and velocity tend to

    .. math::

        \rho \to \frac{A\,c_s^2}{4\pi G r^2}, \qquad u \to v_\infty c_s,

    with :math:`A = \lim x^2\alpha \approx 8.85` and
    :math:`v_\infty \approx -3.28` (Hunter 1977). The singular isothermal
    sphere in hydrostatic balance has :math:`A = 2` and :math:`v = 0`.

    Returns
    -------
    A, v_inf : float

    Examples
    --------
    >>> A, v_inf = larson_penston_asymptotes()
    >>> round(A / 2, 2), round(v_inf, 2)
    (4.43, -3.28)
    """
    alpha, v = larson_penston_profile(np.array([1e6]))
    return float(alpha[0] * 1e12), float(v[0])
