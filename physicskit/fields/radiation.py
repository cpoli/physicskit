"""Radiation from accelerated point charges: Lienard-Wiechert fields, Larmor and Lienard power.

A point charge :math:`q` on a trajectory :math:`\\mathbf w(t)` is seen at
the field point :math:`\\mathbf r` and time :math:`t` as it was at the
retarded time :math:`t_r`, the root of

.. math::

    c\\,(t - t_r) = |\\mathbf r - \\mathbf w(t_r)|.

With :math:`\\boldsymbol{\\mathscr r} = \\mathbf r - \\mathbf w(t_r)` and
:math:`\\mathbf u = c\\,\\hat{\\boldsymbol{\\mathscr r}} - \\mathbf v` its
fields are (Lienard 1898, Wiechert 1900; Griffiths, *Introduction to
Electrodynamics*, 4th ed., eqs. 10.72-10.73)

.. math::

    \\mathbf E = \\frac{q}{4\\pi\\varepsilon_0}
    \\frac{\\mathscr r}{(\\boldsymbol{\\mathscr r}\\cdot\\mathbf u)^3}
    \\left[(c^2 - v^2)\\mathbf u + \\boldsymbol{\\mathscr r}\\times(\\mathbf u\\times\\mathbf a)\\right],
    \\qquad \\mathbf B = \\frac 1c\\,\\hat{\\boldsymbol{\\mathscr r}}\\times\\mathbf E.

The first term is the generalized Coulomb field, which a charge in uniform
motion carries along flattened toward its plane of motion; the second
falls off as :math:`1/\\mathscr r` and is radiation. Its total power is
Larmor's :math:`q^2a^2/(6\\pi\\varepsilon_0c^3)` (1897) for a slow charge and
Lienard's :math:`\\gamma^6` generalization for a fast one, beamed forward
into a cone of half-angle about :math:`1/\\gamma`. Units are SI by
default; ``c`` and ``eps`` may be set to 1 for natural units.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.optimize import brentq

from physicskit.fields.electrodynamics import C0, EPS0

__all__ = [
    "retarded_time",
    "lienard_wiechert_fields",
    "larmor_power",
    "lienard_power",
    "linear_acceleration_pattern",
    "peak_emission_angle",
]

Trajectory = Callable[[float], tuple]


def _state(trajectory: Trajectory, tr: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w, v, a = trajectory(tr)
    return (np.asarray(w, dtype=np.float64), np.asarray(v, dtype=np.float64), np.asarray(a, dtype=np.float64))


def _retarded_time_one(trajectory: Trajectory, r: np.ndarray, t: float, c: float) -> float:
    def f(tr: float) -> float:
        return c * (t - tr) - float(np.linalg.norm(r - _state(trajectory, tr)[0]))

    f_hi = f(t)
    if f_hi == 0.0:
        raise ValueError("the observer sits on the charge at time t; the field is singular there")
    # f decreases in t_r for |v| < c. The light-travel time from the present
    # position, s0 = -f(t)/c, is close to t - t_r; widen it by a growing
    # fraction so the bracket stays near the root, where the trajectory is
    # known to be subluminal, rather than reaching far into the past.
    s0 = -f_hi / c
    for k in range(200):
        s = s0 * (1.0 + 1e-12 * 2.0**k)
        if f(t - s) > 0.0:
            break
    else:  # pragma: no cover - only for a trajectory that outruns light forever
        raise RuntimeError("no retarded time found; is the trajectory slower than light?")
    return float(brentq(f, t - s, t, xtol=1e-15 * max(abs(t), s), rtol=4 * np.finfo(float).eps, maxiter=500))


def retarded_time(trajectory: Trajectory, observer, t: float, c: float = C0) -> np.ndarray:
    """Retarded time at which a point charge's light cone reaches each observer.

    Solves :math:`c(t - t_r) = |\\mathbf r - \\mathbf w(t_r)|` by Brent's
    method, after stepping back from :math:`t_r = t` until the root is
    bracketed. For a trajectory slower than light the root is unique
    (Griffiths §10.3.1).

    Parameters
    ----------
    trajectory : callable
        ``trajectory(t_r) -> (position, velocity, acceleration)``, each of
        shape (3,), in SI units (or units with the given ``c``).
    observer : array_like, shape (..., 3)
        Field points.
    t : float
        Observation time.
    c : float, default=C0
        Speed of light.

    Returns
    -------
    ndarray, shape (...)
        Retarded times.

    Examples
    --------
    A charge at rest at the origin, seen from 3 light-units away:

    >>> rest = lambda tr: (np.zeros(3), np.zeros(3), np.zeros(3))
    >>> retarded_time(rest, [[0.0, 0.0, 3.0]], 5.0, c=1.0).round(12).tolist()
    [2.0]
    """
    obs = np.asarray(observer, dtype=np.float64)
    flat = obs.reshape(-1, 3)
    out = np.array([_retarded_time_one(trajectory, r, float(t), c) for r in flat])
    return out.reshape(obs.shape[:-1])


def lienard_wiechert_fields(trajectory: Trajectory, observer, t: float, q: float = 1.0, c: float = C0, eps: float = EPS0) -> tuple[np.ndarray, np.ndarray]:
    """Electric and magnetic fields of a moving point charge, from the Lienard-Wiechert potentials.

    .. math::

        \\mathbf E = \\frac{q}{4\\pi\\varepsilon}
        \\frac{\\mathscr r}{(\\boldsymbol{\\mathscr r}\\cdot\\mathbf u)^3}
        \\left[(c^2 - v^2)\\mathbf u + \\boldsymbol{\\mathscr r}\\times(\\mathbf u\\times\\mathbf a)\\right],
        \\qquad \\mathbf B = \\frac 1c\\,\\hat{\\boldsymbol{\\mathscr r}}\\times\\mathbf E,

    with position, velocity and acceleration taken at the retarded time
    (:func:`retarded_time`) and :math:`\\mathbf u = c\\hat{\\boldsymbol{\\mathscr r}}
    - \\mathbf v` (Griffiths eqs. 10.72-10.73; Jackson, *Classical
    Electrodynamics*, 3rd ed., eq. 14.14).

    Parameters
    ----------
    trajectory : callable
        ``trajectory(t_r) -> (position, velocity, acceleration)``, each of
        shape (3,).
    observer : array_like, shape (..., 3)
        Field points.
    t : float
        Observation time.
    q : float, default=1.0
        Charge in coulombs.
    c : float, default=C0
        Speed of light.
    eps : float, default=EPS0
        Permittivity.

    Returns
    -------
    E, B : ndarray, shape (..., 3)
        Fields in V/m and tesla.

    Examples
    --------
    A charge moving at :math:`0.8c` is seen with its field squeezed along
    the motion by :math:`1/\\gamma^2 = 0.36` and stretched across it by
    :math:`\\gamma = 5/3`:

    >>> move = lambda tr: (np.array([0.8 * tr, 0, 0]), np.array([0.8, 0, 0]), np.zeros(3))
    >>> E, B = lienard_wiechert_fields(move, [[1.0, 0, 0], [0, 1.0, 0]], 0.0, c=1.0, eps=1.0)
    >>> (4 * np.pi * E[0, 0]).round(9), (4 * np.pi * E[1, 1]).round(9)
    (np.float64(0.36), np.float64(1.666666667))
    """
    obs = np.asarray(observer, dtype=np.float64)
    flat = obs.reshape(-1, 3)
    E = np.empty_like(flat)
    sep_hat = np.empty_like(flat)
    for k, r in enumerate(flat):
        tr = _retarded_time_one(trajectory, r, float(t), c)
        w, v, a = _state(trajectory, tr)
        sep = r - w
        dist = float(np.linalg.norm(sep))
        sep_hat[k] = sep / dist
        u = c * sep_hat[k] - v
        su = float(sep @ u)
        E[k] = q / (4.0 * np.pi * eps) * dist / su**3 * ((c * c - v @ v) * u + np.cross(sep, np.cross(u, a)))
    B = np.cross(sep_hat, E) / c
    return E.reshape(obs.shape), B.reshape(obs.shape)


def larmor_power(q: float, a, c: float = C0, eps: float = EPS0) -> np.ndarray:
    """Total power radiated by a slow accelerated charge (Larmor's formula).

    .. math::

        P = \\frac{q^2 a^2}{6\\pi\\varepsilon c^3}

    (J. Larmor, Phil. Mag. 44, 503 (1897); Griffiths eq. 11.70), valid for
    :math:`v \\ll c`; :func:`lienard_power` is the relativistic form.

    Parameters
    ----------
    q : float
        Charge in coulombs.
    a : array_like
        Magnitude of the acceleration in m/s^2.
    c : float, default=C0
        Speed of light.
    eps : float, default=EPS0
        Permittivity.

    Returns
    -------
    ndarray
        Power in watts.

    Examples
    --------
    >>> round(float(larmor_power(1.0, 1.0, c=1.0, eps=1.0) * 6 * np.pi), 12)
    1.0
    """
    a = np.asarray(a, dtype=np.float64)
    return q * q * a * a / (6.0 * np.pi * eps * c**3)


def lienard_power(q: float, velocity, acceleration, c: float = C0, eps: float = EPS0) -> float:
    """Total power radiated by a point charge at any speed (Lienard's generalization of Larmor).

    .. math::

        P = \\frac{q^2\\gamma^6}{6\\pi\\varepsilon c^3}
        \\left(a^2 - \\frac{|\\mathbf v\\times\\mathbf a|^2}{c^2}\\right)

    (A. Liénard, L'Éclairage Électrique 16, 5 (1898); Griffiths eq. 11.75;
    Jackson eq. 14.26). For acceleration along the velocity this is
    :math:`\\gamma^6` times Larmor's power, and for circular motion
    (:math:`\\mathbf a\\perp\\mathbf v`) :math:`\\gamma^4` times it, which is why
    synchrotron losses grow so fast with energy.

    Parameters
    ----------
    q : float
        Charge in coulombs.
    velocity, acceleration : array_like, shape (3,)
        Velocity (``|v| < c``) and acceleration.
    c : float, default=C0
        Speed of light.
    eps : float, default=EPS0
        Permittivity.

    Returns
    -------
    float
        Power in watts.

    Examples
    --------
    Circular motion at :math:`\\gamma = 2`:

    >>> v = np.sqrt(0.75)
    >>> P = lienard_power(1.0, [0, v, 0], [-v * v, 0, 0], c=1.0, eps=1.0)
    >>> round(float(P / larmor_power(1.0, v * v, c=1.0, eps=1.0)), 9)
    16.0
    """
    v = np.asarray(velocity, dtype=np.float64)
    a = np.asarray(acceleration, dtype=np.float64)
    beta2 = float(v @ v) / c**2
    if beta2 >= 1.0:
        raise ValueError("the charge must move slower than light")
    gamma6 = (1.0 - beta2) ** -3
    vxa = np.cross(v, a)
    return float(q * q * gamma6 / (6.0 * np.pi * eps * c**3) * (a @ a - vxa @ vxa / c**2))


def linear_acceleration_pattern(theta, beta: float, q: float = 1.0, a: float = 1.0, c: float = C0, eps: float = EPS0) -> np.ndarray:
    """Angular distribution of radiation for acceleration along the velocity.

    .. math::

        \\frac{dP}{d\\Omega} = \\frac{q^2 a^2}{16\\pi^2\\varepsilon c^3}
        \\frac{\\sin^2\\theta}{(1 - \\beta\\cos\\theta)^5},

    the power per solid angle, per unit retarded time, at angle
    :math:`\\theta` from the velocity (Griffiths eq. 11.74; Jackson eq.
    14.39). At :math:`\\beta = 0` it is Larmor's :math:`\\sin^2\\theta` doughnut;
    as :math:`\\beta \\to 1` it folds forward into a cone of half-angle
    :func:`peak_emission_angle` :math:`\\to 1/(2\\gamma)`. Integrated over the
    sphere it gives :func:`lienard_power`.

    Parameters
    ----------
    theta : array_like
        Angle from the velocity, in radians.
    beta : float
        Speed :math:`v/c` in ``[0, 1)``.
    q : float, default=1.0
        Charge.
    a : float, default=1.0
        Acceleration magnitude.
    c : float, default=C0
        Speed of light.
    eps : float, default=EPS0
        Permittivity.

    Returns
    -------
    ndarray
        :math:`dP/d\\Omega` in watts per steradian.

    Examples
    --------
    At rest the pattern is :math:`\\sin^2\\theta`, largest broadside:

    >>> p = linear_acceleration_pattern(np.array([0.0, np.pi / 2]), 0.0, c=1.0, eps=1.0)
    >>> (p * 16 * np.pi**2).round(12).tolist()
    [0.0, 1.0]
    """
    theta = np.asarray(theta, dtype=np.float64)
    return q * q * a * a / (16.0 * np.pi**2 * eps * c**3) * np.sin(theta) ** 2 / (1.0 - beta * np.cos(theta)) ** 5


def peak_emission_angle(beta) -> np.ndarray:
    """Angle of the lobes of :func:`linear_acceleration_pattern`.

    .. math::

        \\theta_{\\max} = \\arccos\\frac{\\sqrt{1 + 15\\beta^2} - 1}{3\\beta}

    (Griffiths Problem 11.15), which is :math:`\\pi/2` at rest and tends to
    :math:`1/(2\\gamma)` as :math:`\\beta \\to 1`.

    Parameters
    ----------
    beta : array_like
        Speed :math:`v/c` in ``[0, 1)``.

    Returns
    -------
    ndarray
        Angle from the velocity, in radians.

    Examples
    --------
    >>> gamma = 1e3
    >>> round(float(gamma * peak_emission_angle(np.sqrt(1 - gamma**-2))), 4)
    0.5
    """
    beta = np.asarray(beta, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        # (sqrt(1 + 15 b^2) - 1) / (3 b) written without the cancellation at small b
        x = 5.0 * beta / (np.sqrt(1.0 + 15.0 * beta**2) + 1.0)
    return np.arccos(np.where(beta == 0.0, 0.0, x))
