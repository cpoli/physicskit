r"""Linear surface waves on water: gravity and capillary waves, packets and the Kelvin wake.

Small-amplitude waves :math:`\eta \propto e^{i(kx - \omega t)}` on an
inviscid, irrotational layer of depth :math:`h`, with gravity :math:`g`
and surface tension :math:`\sigma`, obey Airy's dispersion relation
(Airy, "Tides and Waves", Encyclopaedia Metropolitana (1841); Lamb,
*Hydrodynamics*, 6th ed., arts. 228 and 267; Acheson, *Elementary Fluid
Dynamics*, ch. 3)

.. math::

    \omega^2 = \left(g k + \frac{\sigma k^3}{\rho}\right)\tanh(k h).

Long waves (:math:`kh \ll 1`) are non-dispersive at :math:`\sqrt{gh}`,
the speed of :mod:`~physicskit.fluids.systems.shallow_water`. Deep-water
gravity waves have :math:`\omega = \sqrt{gk}` and a group velocity half
their phase velocity. Surface tension takes over below the
capillary length :math:`\sqrt{\sigma/\rho g}`, and in between the phase
velocity has a minimum, 23.1 cm/s at a wavelength of 1.71 cm for clean
water.

- :func:`water_wave_dispersion`, :func:`phase_velocity`, :func:`group_velocity`.
- :func:`capillary_gravity_minimum` -- the slowest wave in deep water.
- :func:`linear_wave_evolution` -- exact linear evolution of a surface
  profile by Fourier modes, to watch a packet travel and spread.
- :func:`kelvin_wake` -- the crest pattern behind a ship in deep water,
  from stationary phase, with its half-angle :math:`\arcsin(1/3)`
  (Kelvin, Proc. Inst. Mech. Eng. 38, 409 (1887); Lighthill, *Waves in
  Fluids*, 1978, sec. 3.10).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from physicskit.fluids.exceptions import InvalidParameterError

__all__ = [
    "WATER_SURFACE_TENSION",
    "water_wave_dispersion",
    "phase_velocity",
    "group_velocity",
    "capillary_gravity_minimum",
    "linear_wave_evolution",
    "KelvinWake",
    "kelvin_wake",
]

WATER_SURFACE_TENSION = 0.0728
"""Surface tension of clean water against air at 20 C, in N/m."""


def _check(h: float, sigma: float, rho: float, g: float) -> None:
    if not h > 0:
        raise InvalidParameterError("depth h must be positive (np.inf for deep water)")
    if sigma < 0 or rho <= 0 or g < 0:
        raise InvalidParameterError("need sigma >= 0, rho > 0 and g >= 0")


def water_wave_dispersion(k: ArrayLike, h: float = np.inf, sigma: float = 0.0, rho: float = 1000.0, g: float = 9.81):
    r"""Angular frequency :math:`\omega(k) = \sqrt{(gk + \sigma k^3/\rho)\tanh kh}`.

    Parameters
    ----------
    k : float or array_like
        Wavenumber magnitude (rad/m, >= 0).
    h : float, default=np.inf
        Depth; ``np.inf`` for deep water.
    sigma : float, default=0.0
        Surface tension (N/m); 0 for pure gravity waves,
        :data:`WATER_SURFACE_TENSION` for water.
    rho : float, default=1000.0
        Density (kg/m^3).
    g : float, default=9.81

    Returns
    -------
    float or numpy.ndarray

    Examples
    --------
    A 100 m swell in deep water has a period of 8 s:

    >>> round(2 * np.pi / water_wave_dispersion(2 * np.pi / 100), 2)
    8.0
    """
    _check(h, sigma, rho, g)
    k = np.abs(np.asarray(k, dtype=float))
    th = np.ones_like(k) if np.isinf(h) else np.tanh(k * h)
    w = np.sqrt((g * k + sigma * k**3 / rho) * th)
    return float(w) if w.ndim == 0 else w


def phase_velocity(k: ArrayLike, h: float = np.inf, sigma: float = 0.0, rho: float = 1000.0, g: float = 9.81):
    r"""Phase velocity :math:`\omega/k`; at :math:`k = 0` the long-wave limit :math:`\sqrt{gh}`.

    Parameters
    ----------
    k : float or array_like
    h, sigma, rho, g : float
        As in :func:`water_wave_dispersion`.

    Returns
    -------
    float or numpy.ndarray

    Examples
    --------
    >>> round(phase_velocity(1e-6, h=4.0) / float(np.sqrt(9.81 * 4.0)), 9)
    1.0
    """
    k = np.abs(np.asarray(k, dtype=float))
    w = np.asarray(water_wave_dispersion(k, h, sigma, rho, g))
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(k > 0, w / np.where(k > 0, k, 1.0), np.sqrt(g * h))
    return float(c) if c.ndim == 0 else c


def group_velocity(k: ArrayLike, h: float = np.inf, sigma: float = 0.0, rho: float = 1000.0, g: float = 9.81):
    r"""Group velocity :math:`d\omega/dk`, the speed of a packet and of its energy.

    With :math:`F = gk + \sigma k^3/\rho` and :math:`T = \tanh kh`,
    :math:`d\omega/dk = (F'T + F T')/2\omega` where
    :math:`T' = h\,\mathrm{sech}^2 kh`. In deep water it is
    :math:`c/2` for gravity waves and :math:`3c/2` for capillary waves.

    Parameters
    ----------
    k : float or array_like
    h, sigma, rho, g : float
        As in :func:`water_wave_dispersion`.

    Returns
    -------
    float or numpy.ndarray

    Examples
    --------
    >>> k = 0.3
    >>> round(group_velocity(k) / phase_velocity(k), 12)
    0.5
    """
    k = np.abs(np.asarray(k, dtype=float))
    w = np.asarray(water_wave_dispersion(k, h, sigma, rho, g))
    F = g * k + sigma * k**3 / rho
    dF = g + 3 * sigma * k**2 / rho
    if np.isinf(h):
        T, dT = np.ones_like(k), np.zeros_like(k)
    else:
        T = np.tanh(k * h)
        dT = h * (1 - T**2)  # h sech^2(kh), without overflow
    with np.errstate(divide="ignore", invalid="ignore"):
        cg = np.where(w > 0, (dF * T + F * dT) / (2 * np.where(w > 0, w, 1.0)), np.sqrt(g * h))
    return float(cg) if cg.ndim == 0 else cg


def capillary_gravity_minimum(sigma: float = WATER_SURFACE_TENSION, rho: float = 1000.0, g: float = 9.81) -> tuple[float, float, float]:
    r"""The slowest deep-water wave: wavenumber, speed and wavelength.

    :math:`c^2 = g/k + \sigma k/\rho` is least at
    :math:`k_m = \sqrt{\rho g/\sigma}`, where
    :math:`c_\min = (4 g\sigma/\rho)^{1/4}` and the group and phase
    velocities are equal (Lamb, art. 267). A stone dropped in a pond makes
    no ripples slower than this; an object moving slower than
    :math:`c_\min` makes no waves at all.

    Parameters
    ----------
    sigma, rho, g : float

    Returns
    -------
    k_min, c_min, wavelength : float

    Examples
    --------
    >>> k_m, c_min, lam = capillary_gravity_minimum()
    >>> round(100 * c_min, 1), round(100 * lam, 2)
    (23.1, 1.71)
    """
    if sigma <= 0:
        raise InvalidParameterError("sigma must be positive for a capillary-gravity minimum")
    k_m = float(np.sqrt(rho * g / sigma))
    c_min = float((4 * g * sigma / rho) ** 0.25)
    return k_m, c_min, float(2 * np.pi / k_m)


def linear_wave_evolution(
    eta0: ArrayLike,
    x: ArrayLike,
    t: ArrayLike,
    h: float = np.inf,
    sigma: float = 0.0,
    rho: float = 1000.0,
    g: float = 9.81,
    direction: str = "right",
) -> NDArray[np.float64]:
    r"""Evolve a surface profile exactly under the linear dispersion relation.

    Each Fourier mode of the periodic profile :math:`\eta_0(x)` moves at
    its own phase velocity:
    :math:`\hat\eta(k, t) = \hat\eta_0(k)\,e^{-i\,\mathrm{sgn}(k)\,\omega(|k|)\,t}`
    for a profile travelling to the right, or :math:`\hat\eta_0\cos\omega t`
    for a surface released from rest, which splits into two halves going
    opposite ways. A packet's envelope then moves at the group velocity
    and spreads.

    Parameters
    ----------
    eta0 : array_like, shape (n,)
        Initial elevation on the uniform periodic grid ``x``.
    x : array_like, shape (n,)
    t : float or array_like
        Output time(s).
    h, sigma, rho, g : float
        As in :func:`water_wave_dispersion`.
    direction : {"right", "left", "rest"}, default="right"

    Returns
    -------
    numpy.ndarray
        Shape ``(n,)`` for scalar ``t``, else ``(len(t), n)``.

    Examples
    --------
    A long, shallow-water bump keeps its shape, moving at :math:`\sqrt{gh}`:

    >>> x = np.linspace(0, 2000, 1024, endpoint=False)
    >>> eta = linear_wave_evolution(np.exp(-((x - 500) / 60) ** 2), x, 10.0, h=1.0)
    >>> bool(abs(x[np.argmax(eta)] - 500 - 10 * np.sqrt(9.81)) < 2)
    True
    """
    eta0 = np.asarray(eta0, dtype=float)
    x = np.asarray(x, dtype=float)
    n = x.size
    dx = x[1] - x[0]
    k = 2 * np.pi * np.fft.fftfreq(n, d=dx)
    w = np.asarray(water_wave_dispersion(np.abs(k), h, sigma, rho, g))
    eta_hat = np.fft.fft(eta0)
    tt = np.atleast_1d(np.asarray(t, dtype=float))[:, None]
    if direction == "right":
        phase = np.exp(-1j * np.sign(k) * w * tt)
    elif direction == "left":
        phase = np.exp(1j * np.sign(k) * w * tt)
    elif direction == "rest":
        phase = np.cos(w * tt) + 0j
    else:
        raise InvalidParameterError("direction must be 'right', 'left' or 'rest'")
    out = np.fft.ifft(eta_hat * phase, axis=1).real
    return out[0] if np.ndim(t) == 0 else out


@dataclass
class KelvinWake:
    r"""Crest lines of the Kelvin ship wake (ship at the origin moving in :math:`+x`).

    Attributes
    ----------
    crests : list of numpy.ndarray
        Crest ``n = 1, 2, ...``, each of shape ``(m, 2)`` holding
        ``(x, y)`` points along both arms; ``x < 0`` behind the ship.
    half_angle : float
        Largest angle (rad) of any crest point from the track, found from
        the crest curves; :math:`\arcsin(1/3)` exactly.
    transverse_wavelength : float
        Spacing of the transverse crests on the track, :math:`2\pi U^2/g`.
    cusp_theta : float
        Wave-propagation angle at the cusps, :math:`\arcsin(1/\sqrt3)`.
    """

    crests: list[NDArray[np.float64]]
    half_angle: float
    transverse_wavelength: float
    cusp_theta: float


def kelvin_wake(U: float, n_crests: int = 5, g: float = 9.81, n_points: int = 2001) -> KelvinWake:
    r"""Crest pattern behind a point disturbance moving at speed ``U`` over deep water.

    A wave of direction :math:`\theta` to the track keeps pace with the
    ship when :math:`\omega(k) = U k\cos\theta`, so that
    :math:`k = g/(U^2\cos^2\theta)`. Its phase
    :math:`\varphi = k(x\cos\theta + y\sin\theta)` is stationary in
    :math:`\theta` along the crests (Lighthill 1978, eq. 3.10.13)

    .. math::

        x = -\frac{\varphi U^2}{g}\cos\theta\,(1 + \sin^2\theta), \qquad
        y = \frac{\varphi U^2}{g}\cos^2\theta\,\sin\theta, \qquad
        |\theta| < \frac{\pi}{2},

    with :math:`\varphi = 2\pi n`. The transverse waves
    (:math:`|\theta| < \arcsin(1/\sqrt3)`) and the diverging waves meet
    in cusps on the lines :math:`|y/x| = 1/(2\sqrt2)`: a half-angle of
    :math:`\arcsin(1/3) = 19.47^\circ`, independent of the speed.

    Parameters
    ----------
    U : float
        Ship speed (> 0).
    n_crests : int, default=5
    g : float, default=9.81
    n_points : int, default=2001
        Points per crest.

    Returns
    -------
    KelvinWake

    Examples
    --------
    >>> wake = kelvin_wake(5.0)
    >>> round(float(np.degrees(wake.half_angle)), 2)
    19.47
    """
    if U <= 0:
        raise InvalidParameterError("U must be positive")
    theta = np.linspace(-np.pi / 2, np.pi / 2, n_points)[1:-1]
    crests = []
    for n in range(1, n_crests + 1):
        a = 2 * np.pi * n * U**2 / g
        x = -a * np.cos(theta) * (1 + np.sin(theta) ** 2)
        y = a * np.cos(theta) ** 2 * np.sin(theta)
        crests.append(np.column_stack([x, y]))
    c = crests[0]
    half_angle = float(np.max(np.arctan2(np.abs(c[:, 1]), np.abs(c[:, 0]))))
    return KelvinWake(crests, half_angle, 2 * np.pi * U**2 / g, float(np.arcsin(1 / np.sqrt(3))))
