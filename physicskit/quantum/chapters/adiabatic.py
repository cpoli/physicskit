r"""Adiabatic dynamics: Landau-Zener transitions and the Berry phase.

Units :math:`\hbar = 1` unless ``hbar`` is passed.

- :func:`landau_zener_probability` -- the probability of a diabatic
  (non-adiabatic) passage through an avoided crossing (Landau, Phys. Z.
  Sowjetunion 2, 46 (1932); Zener, Proc. R. Soc. A 137, 696 (1932)).
- :func:`landau_zener_sweep` -- the same two-level sweep integrated in
  time, to compare with the formula from the sudden to the adiabatic limit.
- :func:`berry_phase` -- the gauge-invariant geometric phase of a closed
  loop of states, as the discrete product of neighbouring overlaps
  (Berry, Proc. R. Soc. A 392, 45 (1984); Resta, J. Phys.: Condens.
  Matter 12, R107 (2000)).
- :func:`spin_coherent_state` -- the spin-:math:`j` state pointing along
  :math:`(\theta, \varphi)`, whose Berry phase around a cone is
  :math:`-j` times the enclosed solid angle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from physicskit.quantum.core.operators import spin_operator

__all__ = [
    "landau_zener_probability",
    "LandauZenerSweep",
    "landau_zener_sweep",
    "berry_phase",
    "spin_coherent_state",
]


def landau_zener_probability(Delta: float, v: float, hbar: float = 1.0) -> float:
    r"""Landau-Zener probability of a diabatic passage through an avoided crossing.

    For :math:`H(t) = \tfrac12 v t\,\sigma_z + \Delta\,\sigma_x`, whose
    diabatic levels :math:`\pm v t/2` cross at :math:`t = 0` and whose
    adiabatic levels are separated there by the gap :math:`2\Delta`, a
    system starting in one diabatic state at :math:`t \to -\infty` is still
    in it at :math:`t \to +\infty` (it has jumped the gap) with probability

    .. math::

        P_\mathrm{LZ} = \exp\!\left(-\frac{2\pi\Delta^2}{\hbar\,|v|}\right)

    (Zener 1932, Eq. 30; Griffiths and Schroeter, Problem 11.39 [3rd ed.]).
    Slow sweeps (:math:`v \ll \Delta^2/\hbar`) follow the adiabatic level,
    as the adiabatic theorem of Born and Fock (1928) requires; fast sweeps
    are sudden and keep the diabatic state.

    Parameters
    ----------
    Delta : float
        Half the minimum gap (the off-diagonal coupling).
    v : float
        Sweep rate of the diabatic energy difference, :math:`d(E_1 - E_2)/dt`.
    hbar : float, default=1.0

    Returns
    -------
    float

    Examples
    --------
    >>> round(landau_zener_probability(0.0, 1.0), 12)
    1.0
    >>> bool(np.isclose(landau_zener_probability(1.0, 2 * np.pi), np.exp(-1)))
    True
    """
    if v == 0:
        return 0.0
    return float(np.exp(-2 * np.pi * Delta**2 / (hbar * abs(v))))


@dataclass
class LandauZenerSweep:
    r"""Time trace of a Landau-Zener sweep.

    Attributes
    ----------
    t : numpy.ndarray
        Times.
    diabatic_population : numpy.ndarray
        Probability of the diabatic state :math:`|{\uparrow}\rangle` at each time.
    adiabatic_population : numpy.ndarray
        Probability of the instantaneous eigenstate of :math:`H(t)` that
        the initial state is connected to (the adiabatic path).
    transition_probability : float
        ``1 - adiabatic_population[-1]``, the probability of a diabatic
        passage, to compare with :func:`landau_zener_probability`.
    """

    t: np.ndarray
    diabatic_population: np.ndarray
    adiabatic_population: np.ndarray
    transition_probability: float


def landau_zener_sweep(
    Delta: float,
    v: float,
    T: float | None = None,
    n_times: int = 801,
    hbar: float = 1.0,
    rtol: float = 1e-10,
) -> LandauZenerSweep:
    r"""Integrate :math:`H(t) = \tfrac12 v t\,\sigma_z + \Delta\,\sigma_x` from :math:`-T` to :math:`T`.

    The system starts in the eigenstate of :math:`H(-T)` that is nearly
    the diabatic state :math:`|{\uparrow}\rangle` (the lower level for
    :math:`v > 0`). The probability of ending in the other eigenstate of
    :math:`H(T)`, having jumped the gap, approaches
    :func:`landau_zener_probability` as :math:`T \to \infty`. Measured in
    the adiabatic basis the finite-time error falls off as
    :math:`(\Delta/vT^2)^2`-type corrections, much faster than the
    :math:`\Delta/(vT)` ringing of the diabatic populations.

    Parameters
    ----------
    Delta, v : float
        As in :func:`landau_zener_probability`.
    T : float, optional
        Half-duration of the sweep. Defaults to
        :math:`40\,\max(\Delta, \sqrt{\hbar v})/v`, far outside the
        transition region.
    n_times : int, default=801
        Number of output times.
    hbar : float, default=1.0
    rtol : float, default=1e-10
        Relative tolerance of the ODE solver (DOP853).

    Returns
    -------
    LandauZenerSweep

    Examples
    --------
    >>> res = landau_zener_sweep(0.3, 1.0)
    >>> abs(res.transition_probability - landau_zener_probability(0.3, 1.0)) < 1e-3
    True
    """
    if T is None:
        T = 40.0 * max(abs(Delta), np.sqrt(hbar * abs(v))) / abs(v)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        c = y[:2] + 1j * y[2:]
        a = 0.5 * v * t
        dc = -1j / hbar * np.array([a * c[0] + Delta * c[1], Delta * c[0] - a * c[1]])
        return np.concatenate([dc.real, dc.imag])

    s = 1.0 if v > 0 else -1.0

    def adiabatic_state(t: np.ndarray) -> np.ndarray:
        # eigenstate of H(t) that tends to |up> as t -> -infinity:
        # the lower level for v > 0, the upper for v < 0
        a = 0.5 * v * t
        E = np.sqrt(a**2 + Delta**2)
        vec = np.array([Delta * np.ones_like(a), -(a + s * E)])
        norm = np.linalg.norm(vec, axis=0)
        return vec / np.where(norm == 0, 1.0, norm)

    psi0 = adiabatic_state(np.array([-T]))[:, 0] if Delta != 0 else np.array([1.0, 0.0])
    t_eval = np.linspace(-T, T, n_times)
    y0 = np.concatenate([psi0.real, psi0.imag])
    sol = solve_ivp(rhs, (-T, T), y0, method="DOP853", t_eval=t_eval, rtol=rtol, atol=rtol * 1e-2)
    c = sol.y[:2] + 1j * sol.y[2:]
    adiabatic = np.abs(np.sum(adiabatic_state(sol.t) * c, axis=0)) ** 2
    if Delta == 0:  # the levels cross: the adiabatic path switches to |down> at t = 0
        adiabatic = np.where(sol.t < 0, np.abs(c[0]) ** 2, np.abs(c[1]) ** 2)
    return LandauZenerSweep(sol.t, np.abs(c[0]) ** 2, adiabatic, float(1.0 - adiabatic[-1]))


def berry_phase(states: np.ndarray) -> float:
    r"""Berry phase of a closed loop of states, from the discrete overlap product.

    .. math::

        \gamma = -\arg \prod_{k=0}^{N-1} \langle\psi_k|\psi_{k+1}\rangle,
        \qquad |\psi_N\rangle \equiv |\psi_0\rangle .

    Each state's arbitrary phase cancels between its bra and its ket, so
    :math:`\gamma` is gauge invariant; as :math:`N \to \infty` it tends to
    Berry's :math:`\gamma = i\oint\langle\psi|\nabla\psi\rangle\cdot d\mathbf R`
    (Berry 1984; Resta 2000, Eq. 2.13).

    Parameters
    ----------
    states : array_like, shape (N, d)
        The loop, one state per row, without repeating the first at the end.

    Returns
    -------
    float
        :math:`\gamma` in :math:`(-\pi, \pi]`.

    Examples
    --------
    A spin 1/2 carried around the equator encloses half the sphere,
    :math:`\Omega = 2\pi`, so :math:`\gamma = -\Omega/2 = -\pi \equiv \pi`:

    >>> loop = [spin_coherent_state(np.pi / 2, phi) for phi in np.linspace(0, 2 * np.pi, 200, endpoint=False)]
    >>> round(abs(berry_phase(np.array(loop))), 6)
    3.141593
    """
    psi = np.asarray(states, dtype=complex)
    overlaps = np.sum(psi.conj() * np.roll(psi, -1, axis=0), axis=1)
    return float(-np.angle(np.prod(overlaps / np.abs(overlaps))))


def spin_coherent_state(theta: float, phi: float, j: float = 0.5) -> np.ndarray:
    r"""Spin-:math:`j` state :math:`|j, j\rangle` rotated to point along :math:`(\theta, \varphi)`.

    :math:`|\mathbf n\rangle = e^{-i\varphi J_z} e^{-i\theta J_y}|j, j\rangle`, the
    ground state of :math:`-\mathbf B\cdot\mathbf J` for a field along
    :math:`\mathbf n`. Carried around a cone of half-angle :math:`\theta`
    it acquires the Berry phase :math:`-j\,\Omega` with
    :math:`\Omega = 2\pi(1 - \cos\theta)` (Berry 1984, Eq. 59).

    Parameters
    ----------
    theta, phi : float
        Polar and azimuthal angles.
    j : float, default=0.5

    Returns
    -------
    numpy.ndarray
        The state in the basis :math:`m = j, j-1, \ldots, -j` of
        :func:`~physicskit.quantum.core.operators.spin_operator`.

    Examples
    --------
    >>> psi = spin_coherent_state(np.pi / 3, 0.4)
    >>> Sz = spin_operator("z")
    >>> bool(np.isclose((psi.conj() @ Sz @ psi).real, 0.5 * np.cos(np.pi / 3)))
    True
    """
    dim = int(round(2 * j)) + 1
    top = np.zeros(dim, dtype=complex)
    top[0] = 1.0
    return expm(-1j * phi * spin_operator("z", j)) @ expm(-1j * theta * spin_operator("y", j)) @ top
