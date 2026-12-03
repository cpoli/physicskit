r"""Dynamical tunnelling: quantum transfer between classically disconnected tori.

Davis and Heller (1981) showed that tunnelling does not need a potential
barrier. In their two-mode model of a symmetric triatomic,

.. math::

    H = \tfrac12\left(p_s^2+p_u^2\right)
        + \tfrac12\left(\omega_s^2s^2+\omega_u^2u^2\right) + \lambda s u^2,

with :math:`\omega_s=1`, :math:`\omega_u=1.1`, :math:`\lambda=-0.11` and
:math:`\hbar=1`, the symmetric-stretch periodic orbit :math:`u=p_u=0`
turns unstable near :math:`E\approx6.7`. Above that energy the
:math:`(u,p_u)` surface of section at :math:`s=0` holds two regular
islands, mirror images under :math:`u\to-u`. A classical trajectory
started in one island never reaches the other, yet the quantum
eigenstates come in even/odd pairs whose splitting :math:`\Delta E` is
far smaller than the mode frequencies. A state localized in one island
is the sum of the pair, and it moves to the mirror island in time
:math:`\pi/\Delta E`.

The quantum part diagonalizes :math:`H` in a product harmonic-oscillator
basis :math:`|n_s,n_u\rangle`. The coupling :math:`\lambda s u^2` keeps
the parity of :math:`n_u`, so every eigenstate is even or odd under
:math:`u\to-u`. The potential is unbounded beyond the saddle at
:math:`E_\mathrm{dis}=\omega_s^2\omega_u^4/(8\lambda^2)=15.125`; a
basis that is too large picks up spurious states living outside the
well, and the default :math:`30\times40` basis is converged below
:math:`E\approx12`.

References
----------
M. J. Davis and E. J. Heller, "Quantum dynamical tunneling in bound
states," J. Chem. Phys. **75**, 246-254 (1981).
S. Keshavamurthy, "Dynamical tunneling and control," in *Dynamical
Tunneling: Theory and Experiment*, S. Keshavamurthy and P. Schlagheck
(eds.), CRC Press (2011), arXiv:1107.4920 (Davis-Heller parameters,
:math:`E_\mathrm{dis}` and the instability energy).
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import mathieu_a

__all__ = [
    "davis_heller_potential",
    "davis_heller_dissociation_energy",
    "symmetric_stretch_instability_energy",
    "symmetric_stretch_monodromy_trace",
    "davis_heller_surface_of_section",
    "davis_heller_eigenstates",
    "tunnelling_doublets",
    "local_mode_asymmetry",
    "davis_heller_wavefunction",
]

_OMEGA_S = 1.0
_OMEGA_U = 1.1
_LAM = -0.11


def davis_heller_potential(s, u, omega_s: float = _OMEGA_S, omega_u: float = _OMEGA_U, lam: float = _LAM):
    r"""Davis-Heller potential :math:`V=\tfrac12(\omega_s^2s^2+\omega_u^2u^2)+\lambda su^2`.

    Parameters
    ----------
    s, u : float or array_like
        Symmetric- and unsymmetric-stretch coordinates (unit masses).
    omega_s, omega_u : float, optional
        Harmonic frequencies; Davis and Heller used 1.0 and 1.1.
    lam : float, optional
        Cubic coupling; Davis and Heller used -0.11.

    Returns
    -------
    float or numpy.ndarray
        The potential, symmetric under :math:`u\to-u`.

    Examples
    --------
    >>> from physicskit.semiclassical.systems.dynamical_tunnelling import davis_heller_potential
    >>> float(davis_heller_potential(1.0, 2.0)) == float(davis_heller_potential(1.0, -2.0))
    True
    """
    s = np.asarray(s, dtype=float)
    u = np.asarray(u, dtype=float)
    return 0.5 * (omega_s**2 * s**2 + omega_u**2 * u**2) + lam * s * u**2


def davis_heller_dissociation_energy(omega_s: float = _OMEGA_S, omega_u: float = _OMEGA_U, lam: float = _LAM) -> float:
    r"""Saddle-point energy :math:`E_\mathrm{dis}=\omega_s^2\omega_u^4/(8\lambda^2)`.

    The saddles sit at :math:`s=-\omega_u^2/(2\lambda)`,
    :math:`u^2=\omega_s^2\omega_u^2/(2\lambda^2)`; above this energy the
    motion is unbounded.

    Parameters
    ----------
    omega_s, omega_u, lam : float, optional
        Model parameters (Davis-Heller values by default).

    Returns
    -------
    float
        :math:`E_\mathrm{dis}`, 15.125 for the Davis-Heller values.

    Examples
    --------
    >>> from physicskit.semiclassical.systems.dynamical_tunnelling import davis_heller_dissociation_energy
    >>> round(davis_heller_dissociation_energy(), 10)
    15.125
    """
    return omega_s**2 * omega_u**4 / (8.0 * lam**2)


def symmetric_stretch_instability_energy(omega_s: float = _OMEGA_S, omega_u: float = _OMEGA_U, lam: float = _LAM) -> float:
    r"""Energy at which the symmetric-stretch orbit :math:`u=p_u=0` turns unstable.

    On that orbit :math:`s(t)=A\cos\omega_st` exactly, and a small
    :math:`u` obeys :math:`\ddot u+(\omega_u^2+2\lambda A\cos\omega_st)u=0`.
    With :math:`\tau=\omega_st/2` this is the Mathieu equation
    :math:`u''+(a-2q\cos2\tau)u=0` with :math:`a=4\omega_u^2/\omega_s^2`
    and :math:`q=-4\lambda A/\omega_s^2`. For :math:`a` just above 4 the
    orbit loses stability where the characteristic curve :math:`a_2(q)`
    reaches :math:`a`, so :math:`E=\tfrac12\omega_s^2A^2` with
    :math:`A=|q|\omega_s^2/(4|\lambda|)`.

    Parameters
    ----------
    omega_s, omega_u, lam : float, optional
        Model parameters; requires
        :math:`\omega_s<\omega_u<1.42\,\omega_s`, so that the orbit
        meets the edge :math:`a_2(q)` of the second Mathieu tongue.

    Returns
    -------
    float
        The instability energy, about 6.72 for the Davis-Heller values
        (Keshavamurthy quotes :math:`E\approx6.8`).

    Examples
    --------
    >>> from physicskit.semiclassical.systems.dynamical_tunnelling import symmetric_stretch_instability_energy
    >>> round(symmetric_stretch_instability_energy(), 3)
    6.718
    """
    a = 4.0 * omega_u**2 / omega_s**2
    if not 4.0 < a < 8.1:
        raise ValueError("needs omega_s < omega_u < 1.42 omega_s")
    # a_2(q) rises from 4 to a maximum of about 8.12 near q = 7.7.
    q = brentq(lambda q: mathieu_a(2, q) - a, 1e-9, 7.5, xtol=1e-14)
    A = q * omega_s**2 / (4.0 * abs(lam))
    return 0.5 * omega_s**2 * A**2


def symmetric_stretch_monodromy_trace(E: float, omega_s: float = _OMEGA_S, omega_u: float = _OMEGA_U, lam: float = _LAM) -> float:
    r"""Trace of the transverse monodromy matrix of the symmetric-stretch orbit.

    Integrates the linearized :math:`(u,p_u)` motion around
    :math:`s(t)=A\cos\omega_st`, :math:`A=\sqrt{2E}/\omega_s`, over one
    period :math:`2\pi/\omega_s`. The orbit is stable for
    :math:`|\mathrm{tr}\,M|<2` and unstable for :math:`|\mathrm{tr}\,M|>2`.

    Parameters
    ----------
    E : float
        Energy of the orbit.
    omega_s, omega_u, lam : float, optional
        Model parameters.

    Returns
    -------
    float
        :math:`\mathrm{tr}\,M`.

    Examples
    --------
    >>> from physicskit.semiclassical.systems.dynamical_tunnelling import symmetric_stretch_monodromy_trace
    >>> abs(symmetric_stretch_monodromy_trace(5.0)) < 2, abs(symmetric_stretch_monodromy_trace(9.0)) > 2
    (True, True)
    """
    A = np.sqrt(2.0 * E) / omega_s

    def rhs(t, y):
        k = omega_u**2 + 2.0 * lam * A * np.cos(omega_s * t)
        return [y[1], -k * y[0], y[3], -k * y[2]]

    T = 2.0 * np.pi / omega_s
    sol = solve_ivp(rhs, (0.0, T), [1.0, 0.0, 0.0, 1.0], method="DOP853", rtol=1e-12, atol=1e-14)
    y = sol.y[:, -1]
    return float(y[0] + y[3])


def davis_heller_surface_of_section(
    E: float,
    u0: float,
    pu0: float,
    n_crossings: int = 200,
    omega_s: float = _OMEGA_S,
    omega_u: float = _OMEGA_U,
    lam: float = _LAM,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Crossings of one trajectory with the section :math:`s=0`, :math:`p_s>0`.

    The trajectory starts on the section at :math:`(u_0,p_{u,0})` with
    :math:`p_s=\sqrt{2E-p_{u,0}^2-\omega_u^2u_0^2}`. Under :math:`u\to-u`
    the section maps to itself as :math:`(u,p_u)\to(-u,-p_u)`.

    Parameters
    ----------
    E : float
        Energy, below :func:`davis_heller_dissociation_energy`.
    u0, pu0 : float
        Starting point on the section.
    n_crossings : int, optional
        Number of section points to record.
    omega_s, omega_u, lam : float, optional
        Model parameters.

    Returns
    -------
    u, pu : numpy.ndarray
        Section points, the starting point first.

    Raises
    ------
    ValueError
        If the starting point is outside the energy shell.

    Examples
    --------
    >>> from physicskit.semiclassical.systems.dynamical_tunnelling import davis_heller_surface_of_section
    >>> u, pu = davis_heller_surface_of_section(3.0, 0.0, 0.0, n_crossings=5)
    >>> bool(np.allclose(u, 0.0, atol=1e-8) and np.allclose(pu, 0.0, atol=1e-8))
    True
    """
    ps2 = 2.0 * E - pu0**2 - omega_u**2 * u0**2
    if ps2 <= 0:
        raise ValueError("starting point lies outside the energy shell")

    def rhs(t, y):
        s, u, ps, pu = y
        return [ps, pu, -(omega_s**2) * s - lam * u**2, -(omega_u**2) * u - 2.0 * lam * s * u]

    def crossing(t, y):
        return y[0]

    crossing.direction = 1.0  # type: ignore[attr-defined]
    period = 2.0 * np.pi / min(omega_s, omega_u)
    y0 = np.array([0.0, u0, np.sqrt(ps2), pu0])
    pts = [(u0, pu0)]
    while len(pts) < n_crossings:
        # Step past the start so it is not detected as a crossing.
        sol = solve_ivp(
            rhs,
            (0.0, (n_crossings - len(pts) + 2) * 3.0 * period),
            y0,
            method="DOP853",
            rtol=1e-11,
            atol=1e-12,
            events=crossing,
        )
        ev = sol.y_events[0]
        ev = ev[sol.t_events[0] > 1e-6]
        if len(ev) == 0:
            break
        pts.extend((float(e[1]), float(e[3])) for e in ev[: n_crossings - len(pts)])
        y0 = ev[-1].copy()
        y0[0] = 0.0
    arr = np.array(pts)
    return arr[:, 0], arr[:, 1]


def _position_matrix(n: int, omega: float) -> np.ndarray:
    a = np.diag(np.sqrt(np.arange(1, n)), 1)
    return (a + a.T) / np.sqrt(2.0 * omega)


def davis_heller_eigenstates(
    n_s: int = 30,
    n_u: int = 40,
    omega_s: float = _OMEGA_S,
    omega_u: float = _OMEGA_U,
    lam: float = _LAM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Eigenstates of the Davis-Heller Hamiltonian in a harmonic product basis.

    Uses :math:`s=(a+a^\dagger)/\sqrt{2\omega_s}` and
    :math:`u=(b+b^\dagger)/\sqrt{2\omega_u}`. The :math:`u^2` matrix is
    computed in a basis two states larger and then truncated, so its
    elements are exact. Basis state :math:`|n_s,n_u\rangle` has index
    ``n_s_index * n_u + n_u_index``.

    Parameters
    ----------
    n_s, n_u : int, optional
        Number of oscillator states per mode.
    omega_s, omega_u, lam : float, optional
        Model parameters.

    Returns
    -------
    energies : numpy.ndarray
        Eigenvalues in ascending order.
    vectors : numpy.ndarray
        Eigenvectors as columns, shape ``(n_s * n_u, n_s * n_u)``.
    parity : numpy.ndarray
        +1 for states even under :math:`u\to-u`, -1 for odd ones.

    Examples
    --------
    >>> from physicskit.semiclassical.systems.dynamical_tunnelling import davis_heller_eigenstates
    >>> E, V, P = davis_heller_eigenstates(12, 12, lam=0.0)
    >>> round(float(E[0]), 12), int(P[0])
    (1.05, 1)
    """
    xs = _position_matrix(n_s, omega_s)
    xu = _position_matrix(n_u + 2, omega_u)
    xu2 = (xu @ xu)[:n_u, :n_u]
    h0 = np.add.outer(omega_s * (np.arange(n_s) + 0.5), omega_u * (np.arange(n_u) + 0.5)).ravel()
    H = np.diag(h0) + lam * np.kron(xs, xu2)
    energies, vectors = np.linalg.eigh(H)
    odd_weight = np.sum(vectors.reshape(n_s, n_u, -1)[:, 1::2, :] ** 2, axis=(0, 1))
    parity = np.where(odd_weight > 0.5, -1, 1)
    return energies, vectors, parity


def tunnelling_doublets(energies, parity) -> list[tuple[int, int, float]]:
    r"""Pair each level with its nearest level of opposite parity.

    A pair is kept when the two levels are each other's nearest
    opposite-parity neighbour, which picks out the even/odd doublets
    (and, at low energy, ordinary near-degenerate normal-mode pairs).

    Parameters
    ----------
    energies : array_like
        Eigenvalues.
    parity : array_like
        +1/-1 parity of each eigenvalue under :math:`u\to-u`.

    Returns
    -------
    list of (int, int, float)
        ``(i_even, i_odd, splitting)`` sorted by the even level's energy.

    Examples
    --------
    >>> from physicskit.semiclassical.systems.dynamical_tunnelling import tunnelling_doublets
    >>> tunnelling_doublets([0.0, 1.0, 1.01, 3.0], [1, 1, -1, -1])
    [(1, 2, 0.01)]
    """
    E = np.asarray(energies, dtype=float)
    P = np.asarray(parity)
    even = np.flatnonzero(P > 0)
    odd = np.flatnonzero(P < 0)
    if len(even) == 0 or len(odd) == 0:
        return []
    near_odd = odd[np.argmin(np.abs(E[even][:, None] - E[odd][None, :]), axis=1)]
    near_even = even[np.argmin(np.abs(E[odd][:, None] - E[even][None, :]), axis=1)]
    back = dict(zip(odd.tolist(), near_even.tolist()))
    pairs = []
    for i, j in zip(even.tolist(), near_odd.tolist()):
        if back[j] == i:
            pairs.append((i, j, round(float(abs(E[j] - E[i])), 15)))
    return pairs


def local_mode_asymmetry(vector, n_s: int, n_u: int, omega_s: float = _OMEGA_S, omega_u: float = _OMEGA_U) -> float:
    r"""Expectation value :math:`\langle su\rangle`, which flips sign under :math:`u\to-u`.

    It vanishes for every parity eigenstate. The sum
    :math:`(\psi_+ + \psi_-)/\sqrt2` of a tunnelling doublet has a
    large :math:`|\langle su\rangle|`: it sits in one of the two mirror
    regions. Under time evolution
    :math:`\langle su\rangle(t)=\langle su\rangle(0)\cos\Delta E\,t`.

    Parameters
    ----------
    vector : array_like
        State in the :func:`davis_heller_eigenstates` basis (real or complex).
    n_s, n_u : int
        Basis sizes.
    omega_s, omega_u : float, optional
        Basis frequencies.

    Returns
    -------
    float
        :math:`\langle su\rangle`.

    Examples
    --------
    >>> from physicskit.semiclassical.systems.dynamical_tunnelling import davis_heller_eigenstates, local_mode_asymmetry
    >>> E, V, P = davis_heller_eigenstates(10, 10)
    >>> abs(local_mode_asymmetry(V[:, 3], 10, 10)) < 1e-12
    True
    """
    c = np.asarray(vector).reshape(n_s, n_u)
    xs = _position_matrix(n_s, omega_s)
    xu = _position_matrix(n_u, omega_u)
    return float(np.real(np.sum(np.conj(c) * (xs @ c @ xu.T))))


def _hermite_functions(n: int, x: np.ndarray, omega: float) -> np.ndarray:
    xi = np.sqrt(omega) * x
    phi = np.zeros((n, x.size))
    phi[0] = (omega / np.pi) ** 0.25 * np.exp(-0.5 * xi**2)
    if n > 1:
        phi[1] = np.sqrt(2.0) * xi * phi[0]
    for k in range(1, n - 1):
        phi[k + 1] = np.sqrt(2.0 / (k + 1)) * xi * phi[k] - np.sqrt(k / (k + 1)) * phi[k - 1]
    return phi


def davis_heller_wavefunction(
    vector,
    s,
    u,
    n_s: int,
    n_u: int,
    omega_s: float = _OMEGA_S,
    omega_u: float = _OMEGA_U,
) -> np.ndarray:
    r"""Evaluate a basis-expanded state on an :math:`(s,u)` grid.

    :math:`\psi(s,u)=\sum c_{n_sn_u}\varphi_{n_s}(s)\varphi_{n_u}(u)`
    with normalized Hermite functions, built by their stable three-term
    recurrence.

    Parameters
    ----------
    vector : array_like
        State in the :func:`davis_heller_eigenstates` basis.
    s, u : array_like
        1D grids.
    n_s, n_u : int
        Basis sizes.
    omega_s, omega_u : float, optional
        Basis frequencies.

    Returns
    -------
    numpy.ndarray
        :math:`\psi`, shape ``(len(u), len(s))`` (rows are :math:`u`,
        ready for ``imshow``/``pcolormesh``).

    Examples
    --------
    >>> import numpy as np
    >>> from physicskit.semiclassical.systems.dynamical_tunnelling import davis_heller_wavefunction
    >>> x = np.linspace(-8, 8, 321)
    >>> c = np.zeros(16); c[0] = 1.0
    >>> psi = davis_heller_wavefunction(c, x, x, 4, 4)
    >>> round(float(np.sum(psi**2) * (x[1] - x[0]) ** 2), 8)
    1.0
    """
    s = np.asarray(s, dtype=float)
    u = np.asarray(u, dtype=float)
    c = np.asarray(vector).reshape(n_s, n_u)
    phi_s = _hermite_functions(n_s, s, omega_s)
    phi_u = _hermite_functions(n_u, u, omega_u)
    return phi_u.T @ c.T @ phi_s
