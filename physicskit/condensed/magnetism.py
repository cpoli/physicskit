r"""Magnetism of solids: dia-, para- and ferromagnetism, and spin waves.

Susceptibilities are dimensionless SI volume susceptibilities
:math:`\chi = M/H`, with densities in m\ :sup:`-3`, temperatures in K and
fields in T. The ferromagnet (Weiss mean field and spin waves) uses
:math:`k_B = 1`, with temperatures in the units of the exchange constant
:math:`J` and Kittel's sign convention for the Heisenberg exchange,
:math:`H = -2J\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j`.

- :func:`langevin_function`, :func:`brillouin_function`,
  :func:`paramagnetic_magnetization`, :func:`curie_susceptibility` --
  independent moments (Curie, Ann. Chim. Phys. 5, 289 (1895); Langevin,
  Ann. Chim. Phys. 5, 70 (1905); Brillouin, J. Phys. Radium 8, 74 (1927)).
- :func:`langevin_diamagnetic_susceptibility` -- closed-shell atoms
  (Langevin 1905).
- :func:`pauli_susceptibility`, :func:`landau_susceptibility` -- the free
  electron gas (Pauli, Z. Phys. 41, 81 (1927); Landau, Z. Phys. 64, 629
  (1930)).
- :func:`curie_temperature`, :func:`weiss_magnetization` -- the molecular
  field (Weiss, J. Phys. Theor. Appl. 6, 661 (1907)).
- :func:`magnon_dispersion`, :func:`bloch_magnetization_deficit`,
  :func:`spin_wave_magnetization_deficit` -- spin waves and Bloch's
  :math:`T^{3/2}` law (Bloch, Z. Phys. 61, 206 (1930)).

Formulas follow Kittel, *Introduction to Solid State Physics*, 8th ed.,
Chs. 11 and 12 (Chs. 14 and 15 in older editions).

See Also
--------
physicskit.statphys.chapters.ising_lattice.Ising2D :
    The exactly solvable ferromagnet, simulated by Monte Carlo.
physicskit.statphys.utils.landau_theory.landau_equilibrium_magnetization :
    The same square-root onset from Landau's free energy.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import zeta

from physicskit.constants import ELECTRON_MASS as m_e
from physicskit.constants import ELEMENTARY_CHARGE as q
from physicskit.constants import HBAR as hbar
from physicskit.constants import K_B as k
from physicskit.constants import VACUUM_PERMEABILITY as mu_0

__all__ = [
    "langevin_function",
    "brillouin_function",
    "paramagnetic_magnetization",
    "curie_susceptibility",
    "langevin_diamagnetic_susceptibility",
    "pauli_susceptibility",
    "landau_susceptibility",
    "curie_temperature",
    "weiss_magnetization",
    "magnon_dispersion",
    "bloch_magnetization_deficit",
    "spin_wave_magnetization_deficit",
]

MU_B = q * hbar / (2 * m_e)

# Q in Bloch's law: atoms per conventional cubic cell (Kittel, Ch. 12)
_ATOMS_PER_CUBIC_CELL = {"sc": 1, "bcc": 2, "fcc": 4}

# zeta(3/2) / (8 pi^(3/2)) = 0.0586..., the coefficient of Bloch's law
BLOCH_COEFFICIENT = float(zeta(1.5)) / (8 * np.pi**1.5)


def langevin_function(x: ArrayLike) -> NDArray[np.float64]:
    r"""Langevin's function :math:`L(x) = \coth x - 1/x`.

    The mean moment along the field of a classical dipole,
    :math:`\langle\cos\theta\rangle = L(\mu B/k_BT)` (Langevin 1905). Small
    arguments use the series :math:`x/3 - x^3/45 + \dots`.

    Parameters
    ----------
    x : array_like
        :math:`\mu B / k_BT`.

    Returns
    -------
    numpy.ndarray

    Examples
    --------
    >>> round(float(langevin_function(1.0)), 6)
    0.313035
    """
    x = np.asarray(x, dtype=float)
    small = np.abs(x) < 1e-2
    xs = np.where(small, 1.0, x)
    direct = 1.0 / np.tanh(xs) - 1.0 / xs
    x2 = x * x
    series = x * (1 / 3 - x2 * (1 / 45 - x2 * (2 / 945 - x2 / 4725)))
    return np.where(small, series, direct)


def brillouin_function(J: float, x: ArrayLike) -> NDArray[np.float64]:
    r"""Brillouin function :math:`B_J(x) = \frac{2J+1}{2J}\coth\frac{(2J+1)x}{2J} - \frac{1}{2J}\coth\frac{x}{2J}`.

    The mean :math:`\langle J_z\rangle / J` of a quantum moment of angular
    momentum :math:`J` at :math:`x = g\mu_BJB/k_BT` (Kittel, Ch. 11).
    :math:`B_{1/2} = \tanh`, :math:`B_J \to L` as :math:`J \to \infty`, and
    the initial slope :math:`(J+1)/3J` gives Curie's law. Evaluated as
    :math:`aL(ax) - bL(bx)` with :math:`a = (2J+1)/2J`, :math:`b = 1/2J`,
    which is exact and stable at small :math:`x`.

    Parameters
    ----------
    J : float
        Angular momentum quantum number, :math:`J > 0`.
    x : array_like
        :math:`g\mu_BJB/k_BT`.

    Returns
    -------
    numpy.ndarray

    Examples
    --------
    >>> bool(np.isclose(brillouin_function(0.5, 0.7), np.tanh(0.7)))
    True
    """
    if J <= 0:
        raise ValueError("J must be positive")
    a = (2 * J + 1) / (2 * J)
    b = 1 / (2 * J)
    x = np.asarray(x, dtype=float)
    return a * langevin_function(a * x) - b * langevin_function(b * x)


def paramagnetic_magnetization(n: float, J: float, B: ArrayLike, T: ArrayLike, g: float = 2.0) -> NDArray[np.float64]:
    r"""Magnetization :math:`M = ng\mu_BJ\,B_J(g\mu_BJB/k_BT)` of independent moments, in A/m.

    Parameters
    ----------
    n : float
        Density of moments in m\ :sup:`-3`.
    J : float
        Angular momentum quantum number.
    B : array_like
        Field in T.
    T : array_like
        Temperature in K.
    g : float, default=2.0
        Landé g-factor.

    Returns
    -------
    numpy.ndarray

    Examples
    --------
    Saturation at low temperature, :math:`M_s = ng\mu_BJ`:

    >>> f"{float(paramagnetic_magnetization(1e28, 0.5, 10.0, 0.01)):.4e}"
    '9.2740e+04'
    """
    x = g * MU_B * J * np.asarray(B, dtype=float) / (k * np.asarray(T, dtype=float))
    return n * g * MU_B * J * brillouin_function(J, x)


def curie_susceptibility(n: float, J: float, T: ArrayLike, g: float = 2.0) -> NDArray[np.float64]:
    r"""Curie's law :math:`\chi = \mu_0 n g^2\mu_B^2 J(J+1)/3k_BT` (Kittel, Ch. 11).

    Parameters
    ----------
    n : float
        Density of moments in m\ :sup:`-3`.
    J : float
        Angular momentum quantum number.
    T : array_like
        Temperature in K.
    g : float, default=2.0
        Landé g-factor.

    Returns
    -------
    numpy.ndarray
        SI volume susceptibility.

    Examples
    --------
    >>> f"{float(curie_susceptibility(1e28, 0.5, 300.0)):.3e}"
    '2.609e-04'
    """
    T = np.asarray(T, dtype=float)
    return mu_0 * n * g**2 * MU_B**2 * J * (J + 1) / (3 * k * T)


def langevin_diamagnetic_susceptibility(n: float, Z: int, r2_mean: float) -> float:
    r"""Langevin diamagnetism of closed shells, :math:`\chi = -\mu_0 n Z e^2\langle r^2\rangle / 6m`.

    Each of the :math:`Z` electrons of an atom precesses in the field at
    the Larmor frequency (Langevin 1905; Kittel, Ch. 11).

    Parameters
    ----------
    n : float
        Density of atoms in m\ :sup:`-3` (Avogadro's number gives the molar
        susceptibility in m\ :sup:`3`/mol).
    Z : int
        Electrons per atom.
    r2_mean : float
        Mean square electron distance from the nucleus, :math:`\langle r^2\rangle`, in m\ :sup:`2`.

    Returns
    -------
    float
        SI volume susceptibility (negative).

    Examples
    --------
    >>> langevin_diamagnetic_susceptibility(1e28, 2, 1e-21) < 0
    True
    """
    return float(-mu_0 * n * Z * q**2 * r2_mean / (6 * m_e))


def _free_electron_fermi_energy(n: float) -> float:
    return float(hbar**2 * (3 * np.pi**2 * n) ** (2 / 3) / (2 * m_e))


def pauli_susceptibility(n: float) -> float:
    r"""Pauli spin paramagnetism of a free electron gas, :math:`\chi_P = 3\mu_0 n\mu_B^2/2E_F`.

    Only the electrons within :math:`\mu_B B` of the Fermi level can flip
    their spins, so the susceptibility is temperature independent and
    smaller than Curie's by about :math:`T/T_F` (Pauli 1927; Kittel,
    Ch. 11), with the free-electron :math:`E_F = \hbar^2(3\pi^2n)^{2/3}/2m`.

    Parameters
    ----------
    n : float
        Conduction-electron density in m\ :sup:`-3`.

    Returns
    -------
    float
        SI volume susceptibility.

    Examples
    --------
    Sodium:

    >>> f"{pauli_susceptibility(2.65e28):.2e}"
    '8.27e-06'
    """
    return float(3 * mu_0 * n * MU_B**2 / (2 * _free_electron_fermi_energy(n)))


def landau_susceptibility(n: float) -> float:
    r"""Landau diamagnetism of a free electron gas, :math:`\chi_L = -\chi_P/3`.

    The orbital response of the conduction electrons (Landau 1930), a
    purely quantum effect, since the Bohr-van Leeuwen theorem forbids
    classical magnetism.

    Parameters
    ----------
    n : float
        Conduction-electron density in m\ :sup:`-3`.

    Returns
    -------
    float
        SI volume susceptibility.

    Examples
    --------
    >>> bool(np.isclose(landau_susceptibility(1e28), -pauli_susceptibility(1e28) / 3))
    True
    """
    return -pauli_susceptibility(n) / 3


def curie_temperature(J: float, S: float, z: int) -> float:
    r"""Mean-field Curie temperature :math:`k_BT_c = 2zJS(S+1)/3` (Kittel, Ch. 12).

    Parameters
    ----------
    J : float
        Exchange constant (energy units, :math:`k_B = 1`).
    S : float
        Spin per site.
    z : int
        Number of nearest neighbors.

    Returns
    -------
    float

    Examples
    --------
    >>> curie_temperature(1.0, 0.5, 6)
    3.0
    """
    return 2 * z * J * S * (S + 1) / 3


def _weiss_single(T: float, J: float, S: float, z: int, field: float) -> float:
    if T <= 0:
        return 1.0 if field >= 0 else -1.0
    if field < 0:
        return -_weiss_single(T, J, S, z, -field)
    exchange = 2 * z * J * S * S / T

    def residual(sigma: float) -> float:
        return float(sigma - brillouin_function(S, exchange * sigma + S * field / T))

    if field == 0.0:
        if T >= curie_temperature(J, S, z):
            return 0.0
        lower = 1e-300  # residual < 0 just above 0 when T < T_c
    else:
        lower = 0.0
    if residual(1.0) <= 0:  # saturated to machine precision
        return 1.0
    return float(brentq(residual, lower, 1.0, xtol=1e-15, rtol=4 * np.finfo(float).eps))


def weiss_magnetization(T: ArrayLike, J: float = 1.0, S: float = 0.5, z: int = 6, field: float = 0.0) -> Any:
    r"""Reduced magnetization :math:`\sigma = M/M_s` of a ferromagnet in Weiss's molecular field.

    Each spin sees its :math:`z` neighbors through their mean, an effective
    field proportional to the magnetization itself (Weiss 1907). With
    Heisenberg exchange :math:`-2J\,\mathbf S_i\cdot\mathbf S_j` this gives
    the self-consistency condition

    .. math::

        \sigma = B_S\!\left(\frac{S(2zJS\sigma + h)}{k_BT}\right),

    solved by Brent's method. Below :math:`T_c = 2zJS(S+1)/3` the nonzero
    root sets in as :math:`\sigma \propto (T_c - T)^{1/2}`; for :math:`S = 1/2`,
    :math:`\sigma \approx \sqrt{3(1 - T/T_c)}`.

    Parameters
    ----------
    T : array_like
        Temperature (:math:`k_B = 1`, units of :math:`J`).
    J : float, default=1.0
        Exchange constant.
    S : float, default=0.5
        Spin per site.
    z : int, default=6
        Number of nearest neighbors (6 for simple cubic).
    field : float, default=0.0
        Zeeman energy per unit spin :math:`h = g\mu_BB` of an applied field.

    Returns
    -------
    float or numpy.ndarray
        :math:`\sigma`, a float for scalar `T`.

    Examples
    --------
    >>> round(weiss_magnetization(1.5), 4)  # S = 1/2, T_c = 3
    0.9575
    """
    T_arr = np.asarray(T, dtype=float)
    out = np.array([_weiss_single(float(t), J, S, z, field) for t in T_arr.ravel()]).reshape(T_arr.shape)
    return float(out) if out.ndim == 0 else out


def magnon_dispersion(k_wave: ArrayLike, J: float = 1.0, S: float = 0.5, a: float = 1.0) -> NDArray[np.float64]:
    r"""Spin-wave dispersion of the ferromagnetic chain, :math:`\hbar\omega = 4JS(1 - \cos ka)`.

    A single flipped spin spread over the chain as a wave of wavenumber
    :math:`k` (Bloch 1930; Kittel, Ch. 12). The branch is quadratic at
    long wavelengths, :math:`\hbar\omega \approx 2JSa^2k^2`, and reaches
    :math:`8JS` at the zone boundary.

    Parameters
    ----------
    k_wave : array_like
        Wavenumber.
    J : float, default=1.0
        Exchange constant.
    S : float, default=0.5
        Spin per site.
    a : float, default=1.0
        Lattice constant.

    Returns
    -------
    numpy.ndarray
        :math:`\hbar\omega`, in the units of `J`.

    Examples
    --------
    >>> float(magnon_dispersion(np.pi))
    4.0
    """
    k_wave = np.asarray(k_wave, dtype=float)
    return 8 * J * S * np.sin(k_wave * a / 2) ** 2  # 4JS(1 - cos ka) without cancellation at small k


def _atoms_per_cell(lattice: str) -> int:
    try:
        return _ATOMS_PER_CUBIC_CELL[lattice]
    except KeyError:
        raise ValueError(f"lattice must be one of {sorted(_ATOMS_PER_CUBIC_CELL)}, got {lattice!r}") from None


def bloch_magnetization_deficit(T: ArrayLike, J: float = 1.0, S: float = 0.5, lattice: str = "sc") -> NDArray[np.float64]:
    r"""Bloch's :math:`T^{3/2}` law, :math:`\Delta M/M(0) = \frac{0.0587}{SQ}\left(\frac{k_BT}{2JS}\right)^{3/2}`.

    Thermally excited magnons each lower the total spin by one. Their
    number, from the quadratic dispersion :math:`\hbar\omega = 2JSa^2k^2`
    and Bose statistics, grows as :math:`T^{3/2}` (Bloch 1930; Kittel,
    Ch. 12). The coefficient is exactly :math:`\zeta(3/2)/8\pi^{3/2}
    = 0.05864`; :math:`Q` = 1, 2, 4 atoms per cubic cell of side :math:`a`
    for sc, bcc and fcc.

    Parameters
    ----------
    T : array_like
        Temperature (:math:`k_B = 1`, units of :math:`J`).
    J : float, default=1.0
        Exchange constant.
    S : float, default=0.5
        Spin per site.
    lattice : {"sc", "bcc", "fcc"}, default="sc"
        Cubic Bravais lattice.

    Returns
    -------
    numpy.ndarray

    Examples
    --------
    >>> f"{float(bloch_magnetization_deficit(0.1)):.4f}"
    '0.0037'
    """
    Q = _atoms_per_cell(lattice)
    T = np.asarray(T, dtype=float)
    return BLOCH_COEFFICIENT / (S * Q) * (T / (2 * J * S)) ** 1.5


def spin_wave_magnetization_deficit(T: float, J: float = 1.0, S: float = 0.5, n_k: int = 128) -> float:
    r"""Spin-wave :math:`\Delta M/M(0)` of the simple-cubic ferromagnet from the full Brillouin-zone sum.

    .. math::

        \frac{\Delta M}{M(0)} = \frac{1}{SN}\sum_{\mathbf k}\frac{1}{e^{\hbar\omega_{\mathbf k}/k_BT} - 1},
        \qquad \hbar\omega_{\mathbf k} = 4JS\,(3 - \cos k_xa - \cos k_ya - \cos k_za),

    on a midpoint grid of :math:`n_k^3` points in one octant of the zone
    (Kittel, Ch. 12). The integrable :math:`1/k^2` divergence of the
    Bose factor at :math:`k = 0` makes the plain midpoint sum converge only
    as :math:`1/n_k`; Richardson extrapolation against an
    :math:`n_k/2` grid removes that leading error. At low :math:`T` it reduces to
    :func:`bloch_magnetization_deficit`; at higher :math:`T` it includes
    the curvature of the band that the quadratic approximation drops (but
    not magnon interactions).

    Parameters
    ----------
    T : float
        Temperature (:math:`k_B = 1`, units of :math:`J`).
    J : float, default=1.0
        Exchange constant.
    S : float, default=0.5
        Spin per site.
    n_k : int, default=128
        Grid points per axis; the thermal wavenumber
        :math:`\sqrt{k_BT/2JS}/a` should span several of them.

    Returns
    -------
    float

    Examples
    --------
    >>> f"{spin_wave_magnetization_deficit(0.1):.4f}"
    '0.0037'
    """
    return 2 * _midpoint_bose_sum(T, J, S, n_k) - _midpoint_bose_sum(T, J, S, n_k // 2)


def _midpoint_bose_sum(T: float, J: float, S: float, n_k: int) -> float:
    c = np.cos((np.arange(n_k) + 0.5) * np.pi / n_k)
    slab = 3.0 - c[:, None] - c[None, :]
    total = 0.0
    with np.errstate(over="ignore"):  # exp overflow -> occupation 0
        for cz in c:
            total += float(np.sum(1.0 / np.expm1(4 * J * S * (slab - cz) / T)))
    return total / (S * n_k**3)
