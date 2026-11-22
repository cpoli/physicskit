r"""Special relativity in flat spacetime, in units with :math:`c = 1`.

Events are arrays ``(t, x)`` or ``(t, x, y, z)``; a worldline is an array of
events of shape ``(N, 2)`` or ``(N, 4)``. Boosts are along :math:`x` and
:math:`\beta` is the velocity of the primed frame relative to the unprimed
one. The metric signature is :math:`(-,+,+,+)`, as in
:mod:`physicskit.relativity.core.tensors`.

- :func:`lorentz_factor` -- :math:`\gamma = 1/\sqrt{1-\beta^2}`.
- :func:`lorentz_transform` -- the coordinates of events in a boosted frame.
- :func:`spacetime_interval` -- the invariant :math:`s^2 = -\Delta t^2 + \Delta\vec x^2`.
- :func:`velocity_addition` -- the composition of collinear velocities.
- :func:`time_dilation`, :func:`length_contraction` -- the 1905 kinematic effects.
- :func:`relativistic_doppler` -- the frequency ratio of a moving source.
- :func:`aberration_angle` -- the apparent direction of light seen by a moving observer.
- :func:`proper_time` -- the time a clock carried along a worldline records.
- :func:`rindler_worldline` -- motion at constant proper acceleration.
- :func:`michelson_morley_fringe_shift` -- the 1887 ether-wind prediction (SI units).

References: A. Einstein, "Zur Elektrodynamik bewegter Körper," *Ann. Phys.*
**17**, 891-921 (1905); H. Minkowski, "Raum und Zeit," *Phys. Z.* **10**,
104-111 (1909); W. Rindler, *Relativity: Special, General, and
Cosmological*, 2nd ed. (Oxford, 2006), chapters 2-4.
"""

from __future__ import annotations

import numpy as np

from physicskit.particle.kinematics import FourVector, boost
from physicskit.relativity.utils.constants import C_SI

__all__ = [
    "aberration_angle",
    "length_contraction",
    "lorentz_factor",
    "lorentz_transform",
    "michelson_morley_fringe_shift",
    "proper_time",
    "relativistic_doppler",
    "rindler_worldline",
    "spacetime_interval",
    "time_dilation",
    "velocity_addition",
]


def _check_beta(beta):
    beta = np.asarray(beta, dtype=float)
    if np.any(np.abs(beta) >= 1.0):
        raise ValueError(f"beta={beta} must satisfy -1 < beta < 1.")
    return beta


def lorentz_factor(beta):
    r"""The Lorentz factor :math:`\gamma = 1/\sqrt{1-\beta^2}`.

    Parameters
    ----------
    beta : float or array_like
        Speed in units of :math:`c`, :math:`|\beta| < 1`.

    Returns
    -------
    float or ndarray

    Examples
    --------
    >>> float(lorentz_factor(0.6))
    1.25
    """
    beta = _check_beta(beta)
    return 1.0 / np.sqrt(1.0 - beta**2)


def lorentz_transform(event, beta):
    r"""Transform events into the frame moving at velocity ``beta`` along :math:`x`.

    .. math::

        t' = \gamma(t - \beta x), \qquad x' = \gamma(x - \beta t), \qquad
        y' = y, \qquad z' = z

    (Einstein 1905, section 3). Each event is boosted with
    :func:`physicskit.particle.kinematics.boost` at :math:`-\beta`: moving
    the coordinates into a frame that moves at :math:`+\beta` is the same
    as boosting the four-vector by :math:`-\beta`.

    Parameters
    ----------
    event : array_like of shape (2,), (4,), (N, 2) or (N, 4)
        One event ``(t, x[, y, z])`` or an array of them.
    beta : float
        Velocity of the primed frame, :math:`-1 < \beta < 1`.

    Returns
    -------
    ndarray
        The transformed events, with the shape of ``event``.

    Examples
    --------
    >>> lorentz_transform([1.0, 0.0], 0.6).round(6)
    array([ 1.25, -0.75])
    """
    _check_beta(beta)
    ev = np.asarray(event, dtype=float)
    if ev.shape[-1] not in (2, 4):
        raise ValueError(f"an event has 2 or 4 components, got {ev.shape[-1]}.")
    flat = ev.reshape(-1, ev.shape[-1])
    out = np.empty_like(flat)
    for i, row in enumerate(flat):
        padded = np.zeros(4)
        padded[: row.size] = row
        b = boost(FourVector(*padded), -float(beta), axis="x")
        out[i] = np.array([b.E, b.px, b.py, b.pz])[: row.size]
    return out.reshape(ev.shape)


def spacetime_interval(event_a, event_b=None):
    r"""The invariant interval :math:`s^2 = -\Delta t^2 + \Delta x^2 + \Delta y^2 + \Delta z^2`.

    Negative for timelike, zero for null and positive for spacelike
    separations (signature :math:`(-,+,+,+)`; Minkowski 1908). Every
    inertial observer measures the same value.

    Parameters
    ----------
    event_a : array_like of shape (..., 2) or (..., 4)
        Events ``(t, x[, y, z])``.
    event_b : array_like, optional
        Second events; the interval is from ``event_b`` to ``event_a``.
        Defaults to the origin.

    Returns
    -------
    float or ndarray

    Examples
    --------
    >>> float(spacetime_interval([5.0, 4.0]))
    -9.0
    """
    d = np.asarray(event_a, dtype=float)
    if event_b is not None:
        d = d - np.asarray(event_b, dtype=float)
    s2 = -(d[..., 0] ** 2) + np.sum(d[..., 1:] ** 2, axis=-1)
    return s2 if np.ndim(s2) else float(s2)


def velocity_addition(u, v):
    r"""Compose two collinear velocities: :math:`w = (u + v)/(1 + uv)`.

    ``u`` is a velocity measured in a frame that itself moves at ``v``
    (Einstein 1905, section 5). The result never exceeds 1, and
    ``velocity_addition(1, v) == 1`` for every ``v``: light has the same
    speed in every frame.

    Parameters
    ----------
    u, v : float or array_like
        Velocities in units of :math:`c`, :math:`|u|, |v| \le 1`.

    Returns
    -------
    float or ndarray

    Examples
    --------
    >>> round(float(velocity_addition(0.5, 0.5)), 6)
    0.8
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    return (u + v) / (1.0 + u * v)


def time_dilation(proper_duration, beta):
    r"""The duration in the lab of a clock interval :math:`\Delta\tau` that moves at ``beta``: :math:`\gamma\,\Delta\tau`.

    Parameters
    ----------
    proper_duration : float or array_like
        Time between two ticks in the clock's rest frame.
    beta : float or array_like
        The clock's speed, :math:`|\beta| < 1`.

    Returns
    -------
    float or ndarray

    Examples
    --------
    >>> round(float(time_dilation(1.0, 0.8)), 6)
    1.666667
    """
    return proper_duration * lorentz_factor(beta)


def length_contraction(proper_length, beta):
    r"""The lab length :math:`L_0/\gamma` of a rod of rest length :math:`L_0` moving along itself at ``beta``.

    Parameters
    ----------
    proper_length : float or array_like
        The rod's length in its rest frame.
    beta : float or array_like
        The rod's speed, :math:`|\beta| < 1`.

    Returns
    -------
    float or ndarray

    Examples
    --------
    >>> round(float(length_contraction(1.0, 0.6)), 6)
    0.8
    """
    return proper_length / lorentz_factor(beta)


def relativistic_doppler(beta, theta=0.0):
    r"""The ratio :math:`f_\text{obs}/f_\text{src}` for light from a moving source.

    .. math::

        \frac{f_\text{obs}}{f_\text{src}} = \frac{1}{\gamma\,(1 - \beta\cos\theta)}

    (Einstein 1905, section 7), where :math:`\theta` is the angle, in the
    observer's frame, between the source's velocity and the direction
    from the source to the observer. :math:`\theta = 0` is a source coming
    straight at the observer, with factor :math:`\sqrt{(1+\beta)/(1-\beta)}`;
    :math:`\theta = \pi/2` gives the transverse shift :math:`1/\gamma`,
    which is time dilation alone. Ives and Stilwell (1938) first measured
    this second-order term, by averaging the forward and backward shifts.

    Parameters
    ----------
    beta : float or array_like
        Source speed, :math:`|\beta| < 1`.
    theta : float or array_like, default=0.0
        Emission angle in radians, in the observer's frame.

    Returns
    -------
    float or ndarray

    Examples
    --------
    >>> round(float(relativistic_doppler(0.8)), 6)
    3.0
    """
    gamma = lorentz_factor(beta)
    return 1.0 / (gamma * (1.0 - np.asarray(beta) * np.cos(theta)))


def aberration_angle(theta, beta):
    r"""The apparent direction :math:`\theta'` of a light source to an observer moving at ``beta`` along :math:`x`.

    .. math::

        \cos\theta' = \frac{\cos\theta + \beta}{1 + \beta\cos\theta}, \qquad
        \sin\theta' = \frac{\sin\theta}{\gamma\,(1 + \beta\cos\theta)}

    (Einstein 1905, section 7), where :math:`\theta` is the angle between
    the direction to the source and :math:`+x`, measured in the frame in
    which the observer moves at :math:`\beta`. Sources crowd toward the
    direction of motion. Computed with ``arctan2``, so it stays accurate
    near 0 and :math:`\pi`.

    Parameters
    ----------
    theta : float or array_like
        Direction to the source in the unprimed frame, in radians.
    beta : float or array_like
        Observer speed, :math:`|\beta| < 1`.

    Returns
    -------
    float or ndarray
        :math:`\theta'` in radians.

    Examples
    --------
    >>> import numpy as np
    >>> round(float(np.degrees(aberration_angle(np.pi / 2, 0.5))), 6)
    60.0
    """
    gamma = lorentz_factor(beta)
    beta = np.asarray(beta, dtype=float)
    denom = 1.0 + beta * np.cos(theta)
    return np.arctan2(np.sin(theta) / (gamma * denom), (np.cos(theta) + beta) / denom)


def proper_time(worldline, cumulative=False):
    r"""The time a clock carried along a worldline records, :math:`\tau = \int\sqrt{dt^2 - d\vec x^2}`.

    The worldline is treated as straight between successive events, so the
    result is exact for piecewise-inertial motion (the twin paradox) and
    converges as the sampling is refined for curved worldlines (a straight
    segment is the longest timelike path between its ends, so the error
    is an overestimate of order :math:`(a\,\Delta\tau)^2/24` per unit time).

    Parameters
    ----------
    worldline : array_like of shape (N, 2) or (N, 4)
        Events ``(t, x[, y, z])`` in time order.
    cumulative : bool, default=False
        Return the elapsed proper time at every event instead of the total.

    Returns
    -------
    float or ndarray of shape (N,)

    Raises
    ------
    ValueError
        If a step between successive events is spacelike, or goes back in
        time.

    Examples
    --------
    >>> proper_time([[0.0, 0.0], [5.0, 4.0], [10.0, 0.0]])  # twin paradox at 0.8 c
    6.0
    """
    w = np.asarray(worldline, dtype=float)
    if w.ndim != 2 or w.shape[0] < 2:
        raise ValueError("a worldline needs at least two events, as an (N, 2) or (N, 4) array.")
    steps = np.diff(w, axis=0)
    dtau2 = -spacetime_interval(steps)
    if np.any(dtau2 < -1e-12 * np.max(np.abs(steps)) ** 2) or np.any(steps[:, 0] < 0.0):
        raise ValueError("a step of the worldline is spacelike or goes back in time.")
    dtau = np.sqrt(np.clip(dtau2, 0.0, None))
    if cumulative:
        return np.concatenate([[0.0], np.cumsum(dtau)])
    return float(np.sum(dtau))


def rindler_worldline(a, tau):
    r"""The worldline of constant proper acceleration ``a`` (hyperbolic motion).

    .. math::

        t = \frac{\sinh(a\tau)}{a}, \qquad x = \frac{\cosh(a\tau)}{a}, \qquad
        x^2 - t^2 = \frac{1}{a^2}

    (M. Born, *Ann. Phys.* **30**, 1-56 (1909); W. Rindler, *Phys. Rev.*
    **119**, 2082 (1960)). The particle is at rest at :math:`x = 1/a` at
    :math:`\tau = 0`, and its velocity :math:`\tanh(a\tau)` approaches but
    never reaches 1.

    Parameters
    ----------
    a : float
        Proper acceleration, :math:`a > 0`.
    tau : float or array_like
        Proper time along the worldline.

    Returns
    -------
    ndarray of shape (..., 2)
        Events ``(t, x)``.

    Examples
    --------
    >>> rindler_worldline(1.0, 0.0)
    array([0., 1.])
    """
    if a <= 0.0:
        raise ValueError(f"a={a} must be positive.")
    tau = np.asarray(tau, dtype=float)
    return np.stack([np.sinh(a * tau) / a, np.cosh(a * tau) / a], axis=-1)


def michelson_morley_fringe_shift(arm_length, wavelength, v):
    r"""The fringe shift the ether theory predicts when a Michelson interferometer is turned through 90 degrees.

    In an ether wind of speed :math:`v`, light takes
    :math:`(2L/c)\,\gamma^2` to cross the arm along the wind and back and
    :math:`(2L/c)\,\gamma` for the arm across it. Turning the instrument
    swaps the arms, so the fringes should move by

    .. math::

        N = \frac{4L}{\lambda}\,\gamma(\gamma - 1) \approx \frac{2 L v^2}{\lambda c^2}

    (A. A. Michelson and E. W. Morley, *Am. J. Sci.* **34**, 333-345
    (1887)). They expected about 0.4 fringe and saw less than a twentieth
    of it. Lorentz contraction of the arm along the wind by :math:`1/\gamma`
    makes both times equal, which is why special relativity predicts
    :math:`N = 0`. This function works in SI units, not :math:`c = 1`, and
    uses the stable form :math:`\gamma - 1 = \beta^2\gamma^2/(\gamma + 1)`.

    Parameters
    ----------
    arm_length : float
        Effective arm length :math:`L` in metres (11 m in 1887, by multiple reflections).
    wavelength : float
        Wavelength :math:`\lambda` in metres.
    v : float
        Speed of the apparatus through the ether in m/s.

    Returns
    -------
    float
        The expected shift in fringes.

    Examples
    --------
    >>> round(michelson_morley_fringe_shift(11.0, 500e-9, 3.0e4), 2)
    0.44
    """
    beta = v / C_SI
    gamma = float(lorentz_factor(beta))
    gamma_minus_one = beta**2 * gamma**2 / (gamma + 1.0)
    return 4.0 * arm_length / wavelength * gamma * gamma_minus_one
