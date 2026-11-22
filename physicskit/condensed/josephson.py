"""The Josephson effect: the junction relations, the RCSJ model and the SQUID.

A weak link between two superconductors carries a supercurrent
``I = I_c sin(phi)`` set by the gauge-invariant phase difference ``phi``,
which winds at ``d phi / dt = 2 e V / hbar`` when a voltage ``V`` appears
across it (Josephson, Phys. Lett. 1, 251 (1962)). A voltage-biased junction
therefore oscillates at ``f = 2 e V / h``, 483.6 MHz per microvolt.

A real junction is shunted by a resistance ``R`` and a capacitance ``C``: the
resistively and capacitively shunted junction (RCSJ) model of Stewart
(Appl. Phys. Lett. 12, 277 (1968)) and McCumber (J. Appl. Phys. 39, 3113
(1968)). Current conservation gives, in units where time is
``hbar / (2 e R I_c)`` and voltage is ``I_c R``,

    beta_c phi'' + phi' + sin(phi) = i_dc + i_ac cos(Omega tau),

with Stewart-McCumber parameter ``beta_c = 2 e I_c R^2 C / hbar`` and the
dimensionless voltage ``v = phi'``. This is the damped, driven pendulum with a
constant torque, and is integrated here with
:class:`physicskit.chaos.systems.continuous.DrivenPendulum`. For
``beta_c = 0`` the mean voltage is ``sqrt(i^2 - 1)`` above ``I_c``; an
underdamped junction (``beta_c > 1``) is hysteretic; and a microwave drive
locks the voltage onto Shapiro steps ``v = n Omega``, i.e.
``V = n h f / 2e`` (Shapiro, Phys. Rev. Lett. 11, 80 (1963)).

Two junctions in a superconducting loop form a dc SQUID whose critical current
is modulated by the enclosed flux in units of ``Phi_0 = h / 2e``
(Jaklevic, Lambe, Silver & Mercereau, Phys. Rev. Lett. 12, 159 (1964)).

See Also
--------
physicskit.condensed.ginzburg_landau : the superconducting order parameter.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import ArrayLike, NDArray

from physicskit.chaos.systems.continuous import DrivenPendulum
from physicskit.constants import ELEMENTARY_CHARGE as e
from physicskit.constants import H as h
from physicskit.integrators.fixed_step import rk4_integrate

__all__ = [
    "FLUX_QUANTUM",
    "josephson_frequency",
    "rcsj_iv_curve",
    "rcsj_trajectory",
    "squid_critical_current",
]

FLUX_QUANTUM = h / (2 * e)
"""The superconducting flux quantum ``Phi_0 = h / 2e`` in webers."""


def josephson_frequency(V: ArrayLike) -> Any:
    """Frequency ``f = 2 e V / h`` of the ac Josephson effect.

    Parameters
    ----------
    V : array_like of float
        Voltage across the junction in volts.

    Returns
    -------
    float or ndarray
        Oscillation frequency in hertz (negative for negative ``V``).

    Notes
    -----
    From ``d phi / dt = 2 e V / hbar`` (Josephson 1962). The ratio
    ``K_J = 2e/h`` is exact in the 2019 SI.

    Examples
    --------
    >>> f"{josephson_frequency(1e-6) / 1e6:.1f} MHz"
    '483.6 MHz'
    """
    return np.asarray(V, dtype=float) / FLUX_QUANTUM


def squid_critical_current(flux: ArrayLike, I_c: float = 1.0, asymmetry: float = 0.0) -> Any:
    """Maximum supercurrent of a dc SQUID with negligible loop inductance.

    Parameters
    ----------
    flux : array_like of float
        Flux threading the loop in units of ``Phi_0``.
    I_c : float, default 1.0
        Mean critical current of the two junctions.
    asymmetry : float, default 0.0
        ``alpha`` in ``I_1,2 = I_c (1 +/- alpha)``, with ``|alpha| <= 1``.

    Returns
    -------
    float or ndarray
        ``I_max = sqrt((I_1 - I_2)^2 + 4 I_1 I_2 cos^2(pi Phi / Phi_0))``,
        which is ``2 I_c |cos(pi Phi / Phi_0)|`` for identical junctions.

    Raises
    ------
    ValueError
        If ``|asymmetry| > 1``.

    Notes
    -----
    Fluxoid quantisation fixes ``phi_1 - phi_2 = 2 pi Phi / Phi_0``; maximising
    ``I_1 sin(phi_1) + I_2 sin(phi_2)`` over the remaining phase gives the
    formula (Tinkham, *Introduction to Superconductivity*, 2nd ed., Sec. 6.4).

    Examples
    --------
    >>> round(float(squid_critical_current(0.25)), 4)
    1.4142
    """
    if abs(asymmetry) > 1:
        raise ValueError("asymmetry must satisfy |asymmetry| <= 1")
    I1, I2 = I_c * (1 + asymmetry), I_c * (1 - asymmetry)
    c = np.cos(np.pi * np.asarray(flux, dtype=float))
    return np.sqrt((I1 - I2) ** 2 + 4 * I1 * I2 * c**2)


@njit(cache=True)
def _overdamped_rhs(state: NDArray[np.float64], t: float, params: NDArray[np.float64]) -> NDArray[np.float64]:
    """``phi' = i_dc + i_ac cos(Omega t) - sin(phi)`` with ``params = (i_dc, i_ac, Omega)``."""
    out = np.empty(1)
    out[0] = params[0] + params[1] * np.cos(params[2] * t) - np.sin(state[0])
    return out


def _default_dt(beta_c: float, omega: float) -> float:
    dt = 0.05
    if beta_c > 0:
        dt = min(dt, 0.5 * beta_c)
    if omega > 0:
        dt = min(dt, 2 * np.pi / omega / 100)
    return dt


def rcsj_trajectory(
    i_dc: float,
    beta_c: float = 0.0,
    i_ac: float = 0.0,
    omega: float = 1.0,
    state0: ArrayLike | None = None,
    t0: float = 0.0,
    dt: float | None = None,
    n_steps: int = 10000,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Integrate the RCSJ equation ``beta_c phi'' + phi' + sin phi = i_dc + i_ac cos(Omega t)``.

    Parameters
    ----------
    i_dc : float
        Bias current in units of ``I_c``.
    beta_c : float, default 0.0
        Stewart-McCumber parameter ``2 e I_c R^2 C / hbar``; ``0`` is the
        overdamped (purely resistive) junction.
    i_ac : float, default 0.0
        Microwave drive amplitude in units of ``I_c``.
    omega : float, default 1.0
        Drive frequency in units of ``2 e R I_c / hbar``.
    state0 : array_like of float, shape (2,), optional
        Initial ``(phi, phi')``; defaults to ``(0, 0)``. ``phi'`` is ignored
        when ``beta_c = 0``.
    t0 : float, default 0.0
        Initial time (sets the drive phase).
    dt : float, optional
        Step size; defaults to ``min(0.05, beta_c / 2, 2 pi / (100 Omega))``.
    n_steps : int, default 10000
        Number of RK4 steps.

    Returns
    -------
    times, phase, voltage : ndarray of float, shape (n_steps + 1,)
        Time in units of ``hbar / (2 e R I_c)``, phase ``phi`` and
        instantaneous voltage ``v = phi'`` in units of ``I_c R``.

    Raises
    ------
    ValueError
        If ``beta_c < 0``.

    Notes
    -----
    For ``beta_c > 0`` this is
    :class:`~physicskit.chaos.systems.continuous.DrivenPendulum` with
    ``damping = g/l = 1/beta_c``, ``A = i_ac / beta_c`` and
    ``torque = i_dc / beta_c`` (Stewart 1968; McCumber 1968).

    Examples
    --------
    >>> t, phi, v = rcsj_trajectory(0.5, n_steps=2000)
    >>> round(float(np.sin(phi[-1])), 6)
    0.5
    """
    if beta_c < 0:
        raise ValueError("beta_c must be non-negative")
    if dt is None:
        dt = _default_dt(beta_c, omega if i_ac != 0 else 0.0)
    s0 = np.zeros(2) if state0 is None else np.asarray(state0, dtype=np.float64)
    if beta_c == 0:
        params = np.array([i_dc, i_ac, omega], dtype=np.float64)
        times, states = rk4_integrate(_overdamped_rhs, s0[:1].copy(), t0, dt, n_steps, params)
        phase = states[:, 0]
        voltage = i_dc + i_ac * np.cos(omega * times) - np.sin(phase)
        return times, phase, voltage
    pendulum = DrivenPendulum(damping=1 / beta_c, g_over_l=1 / beta_c, A=i_ac / beta_c, omega_d=omega, torque=i_dc / beta_c)
    times, states = pendulum.trajectory(s0, t0=t0, dt=dt, n_steps=n_steps)
    return times, states[:, 0], states[:, 1]


def _mean_voltage(times: NDArray[np.float64], phase: NDArray[np.float64]) -> float:
    """Mean ``phi'`` over a whole number of ``2 pi`` slips when there are any."""
    total = phase[-1] - phase[0]
    K = int(np.floor(abs(total) / (2 * np.pi)))
    if K < 1:
        return float(total / (times[-1] - times[0]))
    sign = 1.0 if total > 0 else -1.0
    target = sign * (phase - phase[0])
    j = int(np.argmax(target >= 2 * np.pi * K))
    frac = (2 * np.pi * K - target[j - 1]) / (target[j] - target[j - 1])
    t_K = times[j - 1] + frac * (times[j] - times[j - 1])
    return float(sign * 2 * np.pi * K / (t_K - times[0]))


def rcsj_iv_curve(
    i_dc: ArrayLike,
    beta_c: float = 0.0,
    i_ac: float = 0.0,
    omega: float = 1.0,
    t_settle: float = 200.0,
    t_average: float = 1000.0,
    dt: float | None = None,
) -> NDArray[np.float64]:
    """Time-averaged voltage of an RCSJ junction swept through the bias currents.

    The state at the end of each bias point seeds the next, as in a slow
    laboratory sweep, so an underdamped junction traces its hysteresis loop:
    sweep ``i_dc`` upwards and then reversed to see both branches.

    Parameters
    ----------
    i_dc : array_like of float, shape (n,)
        Bias currents in units of ``I_c``, in sweep order.
    beta_c, i_ac, omega : float
        As in :func:`rcsj_trajectory`.
    t_settle : float, default 200.0
        Time discarded at each bias point before averaging.
    t_average : float, default 1000.0
        Averaging time. With a drive it is rounded to whole drive periods,
        so phase-locked voltages come out exactly ``n Omega``; without one,
        the average is taken over whole ``2 pi`` phase slips.
    dt : float, optional
        Step size, as in :func:`rcsj_trajectory`.

    Returns
    -------
    ndarray of float, shape (n,)
        Mean voltage ``<phi'>`` in units of ``I_c R``; multiply by
        ``I_c R`` and use :func:`josephson_frequency` for physical units.

    Raises
    ------
    ValueError
        If ``beta_c < 0``.

    Notes
    -----
    For ``beta_c = 0`` and no drive, ``<v> = sqrt(i^2 - 1)`` for ``i > 1``
    (Stewart 1968; McCumber 1968); Shapiro steps sit at ``<v> = n Omega``
    (Shapiro 1963).

    Examples
    --------
    >>> v = rcsj_iv_curve([0.5, 2.0])
    >>> [round(float(x), 3) for x in v]
    [0.0, 1.732]
    """
    if beta_c < 0:
        raise ValueError("beta_c must be non-negative")
    driven = i_ac != 0
    if dt is None:
        dt = _default_dt(beta_c, omega if driven else 0.0)
    if driven:
        period = 2 * np.pi / omega
        per_period = int(np.ceil(period / dt))
        dt = period / per_period
        n_settle = per_period * max(1, round(t_settle / period))
        n_average = per_period * max(1, round(t_average / period))
    else:
        n_settle = max(1, round(t_settle / dt))
        n_average = max(1, round(t_average / dt))
    currents = np.atleast_1d(np.asarray(i_dc, dtype=float))
    out = np.empty(currents.shape)
    state = np.zeros(2)
    t = 0.0
    for idx, i in enumerate(currents):
        times, phase, voltage = rcsj_trajectory(i, beta_c, i_ac, omega, state, t, dt, n_settle + n_average)
        tail = slice(n_settle, None)
        if driven:
            out[idx] = (phase[-1] - phase[n_settle]) / (times[-1] - times[n_settle])
        else:
            out[idx] = _mean_voltage(times[tail], phase[tail])
        state = np.array([phase[-1], voltage[-1]])
        t = float(times[-1])
    return out
