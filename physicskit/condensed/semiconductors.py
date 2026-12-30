r"""Semiconductors: carrier statistics, doping, and the abrupt p-n junction.

SI units throughout, except that energies are in eV, measured upward
from the top of the valence band (:math:`E_v = 0`, :math:`E_c = E_g`),
and effective masses are in units of the free-electron mass. Carrier and
dopant densities are per m\ :sup:`3` (multiply cm\ :sup:`-3` values by
``1e6``). Carriers obey nondegenerate (Boltzmann) statistics, so the
results hold while the Fermi level stays a few :math:`k_BT` inside the gap.
The defaults describe silicon: :math:`E_g = 1.12` eV and density-of-states
masses :math:`m_e^* = 1.08`, :math:`m_h^* = 0.81` (Sze and Ng, *Physics of
Semiconductor Devices*, 3rd ed., Ch. 1).

- :func:`effective_density_of_states`, :func:`intrinsic_carrier_density`,
  :func:`intrinsic_fermi_level` -- the pure crystal (Wilson, Proc. R. Soc.
  Lond. A 133, 458 (1931); Kittel, *Introduction to Solid State Physics*,
  8th ed., Ch. 8).
- :func:`carrier_densities_doped` -- charge neutrality with donors and
  acceptors, through the freeze-out, extrinsic and intrinsic regimes.
- :func:`pn_junction` -- the abrupt junction in the depletion
  approximation, with Shockley's current-voltage law (Shockley, Bell Syst.
  Tech. J. 28, 435 (1949)); :func:`shockley_current` is that law alone.
- :func:`solve_pn_poisson` -- the same junction from the full nonlinear
  Poisson equation, without the depletion approximation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_banded
from scipy.optimize import brentq

from physicskit.constants import ELECTRON_MASS as m_e
from physicskit.constants import ELEMENTARY_CHARGE as q
from physicskit.constants import HBAR as hbar
from physicskit.constants import K_B as k
from physicskit.constants import VACUUM_PERMITTIVITY as epsilon_0

__all__ = [
    "effective_density_of_states",
    "intrinsic_carrier_density",
    "intrinsic_fermi_level",
    "carrier_densities_doped",
    "shockley_current",
    "PNJunction",
    "pn_junction",
    "PNPoissonSolution",
    "solve_pn_poisson",
]

SILICON_GAP = 1.12
SILICON_ELECTRON_MASS = 1.08
SILICON_HOLE_MASS = 0.81
SILICON_PERMITTIVITY = 11.7


def _thermal_voltage(T: ArrayLike) -> Any:
    return k * T / q


def effective_density_of_states(m_eff: float, T: ArrayLike) -> NDArray[np.float64]:
    r"""Effective density of states of a parabolic band, :math:`N = 2(m^* k_BT / 2\pi\hbar^2)^{3/2}`.

    A nondegenerate band holds :math:`n = N_c e^{-(E_c - E_F)/k_BT}`
    electrons (Kittel, Ch. 8). The same formula with the hole mass gives
    :math:`N_v`.

    Parameters
    ----------
    m_eff : float
        Density-of-states effective mass, in units of :math:`m_e`.
    T : array_like
        Temperature in K.

    Returns
    -------
    numpy.ndarray
        :math:`N` in m\ :sup:`-3`.

    Examples
    --------
    >>> f"{effective_density_of_states(1.0, 300.0):.3e}"
    '2.509e+25'
    """
    T = np.asarray(T, dtype=float)
    return 2.0 * (m_eff * m_e * k * T / (2 * np.pi * hbar**2)) ** 1.5


def intrinsic_carrier_density(
    T: ArrayLike, E_g: float = SILICON_GAP, m_e_eff: float = SILICON_ELECTRON_MASS, m_h_eff: float = SILICON_HOLE_MASS
) -> NDArray[np.float64]:
    r"""Intrinsic carrier density :math:`n_i = 2(k_BT/2\pi\hbar^2)^{3/2}(m_e m_h)^{3/4} e^{-E_g/2k_BT}`.

    In a pure crystal every conduction electron leaves a hole behind, so
    :math:`n = p = n_i = \sqrt{N_c N_v}\,e^{-E_g/2k_BT}` (Kittel, Ch. 8).
    The same product :math:`np = n_i^2` holds in a doped sample (the law of
    mass action).

    Parameters
    ----------
    T : array_like
        Temperature in K.
    E_g : float, default=1.12
        Band gap in eV.
    m_e_eff, m_h_eff : float, default=1.08, 0.81
        Electron and hole density-of-states masses, in units of :math:`m_e`.

    Returns
    -------
    numpy.ndarray
        :math:`n_i` in m\ :sup:`-3`.

    Examples
    --------
    Silicon at room temperature has about :math:`10^{10}` cm\ :sup:`-3`:

    >>> f"{intrinsic_carrier_density(300.0) / 1e6:.1e}"
    '8.9e+09'
    """
    T = np.asarray(T, dtype=float)
    Nc = effective_density_of_states(m_e_eff, T)
    Nv = effective_density_of_states(m_h_eff, T)
    return np.sqrt(Nc * Nv) * np.exp(-E_g / (2 * _thermal_voltage(T)))


def intrinsic_fermi_level(
    T: ArrayLike, E_g: float = SILICON_GAP, m_e_eff: float = SILICON_ELECTRON_MASS, m_h_eff: float = SILICON_HOLE_MASS
) -> NDArray[np.float64]:
    r"""Fermi level of the pure crystal, :math:`E_i = E_g/2 + \tfrac34 k_BT\ln(m_h/m_e)`.

    Setting :math:`n = p` places it at midgap, shifted toward the band with
    the lighter carriers (Kittel, Ch. 8).

    Parameters
    ----------
    T : array_like
        Temperature in K.
    E_g : float, default=1.12
        Band gap in eV.
    m_e_eff, m_h_eff : float, default=1.08, 0.81
        Density-of-states masses, in units of :math:`m_e`.

    Returns
    -------
    numpy.ndarray
        :math:`E_i` in eV above the valence-band top.

    Examples
    --------
    >>> float(intrinsic_fermi_level(300.0, E_g=1.0, m_e_eff=1.0, m_h_eff=1.0))
    0.5
    """
    T = np.asarray(T, dtype=float)
    return E_g / 2 + 0.75 * _thermal_voltage(T) * np.log(m_h_eff / m_e_eff)


def carrier_densities_doped(
    T: float,
    N_D: float,
    N_A: float,
    E_g: float = SILICON_GAP,
    m_e_eff: float = SILICON_ELECTRON_MASS,
    m_h_eff: float = SILICON_HOLE_MASS,
    E_d: float | None = 0.045,
    E_a: float | None = 0.045,
) -> tuple[float, float, float]:
    r"""Electron and hole densities and the Fermi level of a doped semiconductor.

    Solves charge neutrality :math:`n + N_A^- = p + N_D^+` for the Fermi
    level, with Boltzmann carriers and donor and acceptor levels of
    degeneracy 2 and 4 (Sze and Ng, Eq. 1.48):

    .. math::

        N_D^+ = \frac{N_D}{1 + 2e^{(E_F - E_c + E_d)/k_BT}}, \qquad
        N_A^- = \frac{N_A}{1 + 4e^{(E_a - E_F)/k_BT}}.

    This covers all three regimes of a doped sample: freeze-out at low
    :math:`T`, where :math:`n \approx \sqrt{N_c N_D/2}\,e^{-E_d/2k_BT}`;
    the extrinsic plateau :math:`n \approx N_D - N_A`; and the intrinsic
    regime :math:`n \approx p \approx n_i` at high :math:`T`. Whatever the
    doping, :math:`np = n_i^2`.

    Parameters
    ----------
    T : float
        Temperature in K. Below about 20 K the band occupations underflow.
    N_D, N_A : float
        Donor and acceptor densities in m\ :sup:`-3`.
    E_g : float, default=1.12
        Band gap in eV.
    m_e_eff, m_h_eff : float, default=1.08, 0.81
        Density-of-states masses, in units of :math:`m_e`.
    E_d, E_a : float or None, default=0.045
        Donor ionization energy below :math:`E_c` and acceptor energy above
        :math:`E_v`, in eV (0.045 eV is phosphorus and boron in silicon).
        ``None`` means complete ionization.

    Returns
    -------
    n, p : float
        Electron and hole densities in m\ :sup:`-3`.
    E_F : float
        Fermi level in eV above the valence-band top.

    Examples
    --------
    Silicon with :math:`10^{16}` donors per cm\ :sup:`3` at room temperature:

    >>> n, p, E_F = carrier_densities_doped(300.0, 1e22, 0.0)
    >>> f"{n / 1e6:.3e}", f"{E_F:.3f}"
    ('9.960e+15', '0.915')
    """
    if N_D < 0 or N_A < 0:
        raise ValueError("dopant densities must be non-negative")
    kT = _thermal_voltage(T)
    Nc = float(effective_density_of_states(m_e_eff, T))
    Nv = float(effective_density_of_states(m_h_eff, T))
    Ec = E_g / kT

    def ionized_donors(eta: float) -> float:
        if E_d is None:
            return N_D
        return N_D / (1.0 + 2.0 * np.exp(eta - Ec + E_d / kT))

    def ionized_acceptors(eta: float) -> float:
        if E_a is None:
            return N_A
        return N_A / (1.0 + 4.0 * np.exp(E_a / kT - eta))

    def net_charge(eta: float) -> float:
        n = Nc * np.exp(eta - Ec)
        p = Nv * np.exp(-eta)
        return float(n + ionized_acceptors(eta) - p - ionized_donors(eta))

    # net_charge rises monotonically with the Fermi level eta = E_F / kT
    eta = brentq(net_charge, -40.0, Ec + 40.0, xtol=1e-14, rtol=4 * np.finfo(float).eps)
    n = Nc * np.exp(eta - Ec)
    p = Nv * np.exp(-eta)
    return float(n), float(p), float(eta * kT)


def shockley_current(V: ArrayLike, I_s: float, T: float = 300.0, ideality: float = 1.0) -> NDArray[np.float64]:
    r"""Shockley's diode law, :math:`I = I_s\,(e^{qV/nk_BT} - 1)`.

    Parameters
    ----------
    V : array_like
        Applied voltage in V, positive for forward bias.
    I_s : float
        Saturation current (or current density).
    T : float, default=300.0
        Temperature in K.
    ideality : float, default=1.0
        Ideality factor :math:`n`; 1 for diffusion current alone.

    Returns
    -------
    numpy.ndarray
        Current, in the units of `I_s`.

    Examples
    --------
    >>> float(shockley_current(-5.0, 1e-12))
    -1e-12
    """
    V = np.asarray(V, dtype=float)
    return I_s * np.expm1(V / (ideality * _thermal_voltage(T)))


@dataclass(frozen=True)
class PNJunction:
    r"""An abrupt p-n junction in the depletion approximation.

    The p side fills :math:`x < 0` and the n side :math:`x > 0`. Inside
    :math:`-x_p < x < x_n` all carriers are swept out and the charge is the
    bare dopant charge; outside it the material is neutral (Shockley 1949;
    Sze and Ng, Sec. 2.2). Build one with :func:`pn_junction`.

    Attributes
    ----------
    N_A, N_D : float
        Acceptor (p side) and donor (n side) densities in m\ :sup:`-3`.
    n_i : float
        Intrinsic carrier density in m\ :sup:`-3`.
    T : float
        Temperature in K.
    eps_r : float
        Relative permittivity.
    V : float
        Applied bias in V, positive for forward bias.
    D_n, D_p : float
        Minority-carrier diffusion constants in m\ :sup:`2`/s.
    L_n, L_p : float
        Minority-carrier diffusion lengths in m.
    """

    N_A: float
    N_D: float
    n_i: float
    T: float
    eps_r: float
    V: float
    D_n: float
    D_p: float
    L_n: float
    L_p: float

    @property
    def built_in_potential(self) -> float:
        r""":math:`V_{bi} = (k_BT/q)\ln(N_A N_D / n_i^2)`, in V."""
        return float(_thermal_voltage(self.T) * np.log(self.N_A * self.N_D / self.n_i**2))

    @property
    def depletion_width(self) -> float:
        r""":math:`W = \sqrt{2\varepsilon(V_{bi} - V)(1/N_A + 1/N_D)/q}`, in m."""
        eps = self.eps_r * epsilon_0
        return float(np.sqrt(2 * eps * (self.built_in_potential - self.V) * (1 / self.N_A + 1 / self.N_D) / q))

    @property
    def x_n(self) -> float:
        r"""Depletion depth on the n side, :math:`W N_A / (N_A + N_D)`, in m."""
        return self.depletion_width * self.N_A / (self.N_A + self.N_D)

    @property
    def x_p(self) -> float:
        r"""Depletion depth on the p side, :math:`W N_D / (N_A + N_D)`, in m."""
        return self.depletion_width * self.N_D / (self.N_A + self.N_D)

    @property
    def max_field(self) -> float:
        r"""Peak field magnitude at the junction, :math:`qN_D x_n/\varepsilon`, in V/m."""
        return q * self.N_D * self.x_n / (self.eps_r * epsilon_0)

    @property
    def saturation_current_density(self) -> float:
        r"""Shockley's :math:`J_s = q n_i^2 (D_p/(L_p N_D) + D_n/(L_n N_A))`, in A/m\ :sup:`2`."""
        return float(q * self.n_i**2 * (self.D_p / (self.L_p * self.N_D) + self.D_n / (self.L_n * self.N_A)))

    def charge_density(self, x: ArrayLike) -> NDArray[np.float64]:
        r"""Space charge :math:`\rho(x)` in C/m\ :sup:`3`: :math:`-qN_A` and :math:`+qN_D` in the depleted layers.

        Parameters
        ----------
        x : array_like
            Position in m.

        Returns
        -------
        numpy.ndarray
        """
        x = np.asarray(x, dtype=float)
        return np.where((x > -self.x_p) & (x < 0), -q * self.N_A, 0.0) + np.where((x >= 0) & (x < self.x_n), q * self.N_D, 0.0)

    def electric_field(self, x: ArrayLike) -> NDArray[np.float64]:
        r"""Electric field :math:`E(x)` in V/m, triangular and pointing from n to p (negative).

        Parameters
        ----------
        x : array_like
            Position in m.

        Returns
        -------
        numpy.ndarray
        """
        x = np.asarray(x, dtype=float)
        eps = self.eps_r * epsilon_0
        p_side = -q * self.N_A * (x + self.x_p) / eps
        n_side = -q * self.N_D * (self.x_n - x) / eps
        return np.where((x > -self.x_p) & (x < 0), p_side, 0.0) + np.where((x >= 0) & (x < self.x_n), n_side, 0.0)

    def potential(self, x: ArrayLike) -> NDArray[np.float64]:
        r"""Electrostatic potential :math:`\phi(x)` in V, zero deep in the p side and :math:`V_{bi} - V` deep in the n side.

        Parameters
        ----------
        x : array_like
            Position in m.

        Returns
        -------
        numpy.ndarray
        """
        x = np.asarray(x, dtype=float)
        eps = self.eps_r * epsilon_0
        drop = self.built_in_potential - self.V
        xp = np.clip(x, -self.x_p, 0.0) + self.x_p
        xn = self.x_n - np.clip(x, 0.0, self.x_n)
        return np.where(x < 0, q * self.N_A * xp**2 / (2 * eps), drop - q * self.N_D * xn**2 / (2 * eps))

    def current_density(self, V: ArrayLike) -> NDArray[np.float64]:
        r"""Shockley's ideal-diode current density :math:`J_s(e^{qV/k_BT} - 1)` in A/m\ :sup:`2`.

        Parameters
        ----------
        V : array_like
            Applied voltage in V.

        Returns
        -------
        numpy.ndarray
        """
        return shockley_current(V, self.saturation_current_density, self.T)


def pn_junction(
    N_A: float,
    N_D: float,
    n_i: float | None = None,
    T: float = 300.0,
    eps_r: float = SILICON_PERMITTIVITY,
    V: float = 0.0,
    D_n: float = 3.5e-3,
    D_p: float = 1.2e-3,
    L_n: float = 1e-4,
    L_p: float = 1e-4,
) -> PNJunction:
    r"""An abrupt p-n junction in the depletion approximation, with Shockley's I-V law.

    The two sides line up their Fermi levels by bending the bands by the
    built-in potential :math:`V_{bi} = (k_BT/q)\ln(N_AN_D/n_i^2)`, which is
    dropped across a layer emptied of carriers, of width

    .. math::

        W = \sqrt{\frac{2\varepsilon}{q}\left(\frac{1}{N_A} + \frac{1}{N_D}\right)(V_{bi} - V)},
        \qquad N_A x_p = N_D x_n.

    Minority carriers diffusing across the neutral regions carry the
    current :math:`J = J_s(e^{qV/k_BT} - 1)` with
    :math:`J_s = qn_i^2(D_p/L_pN_D + D_n/L_nN_A)` (Shockley 1949; Sze and
    Ng, Eqs. 2.18 and 2.52). The default diffusion constants are those of
    minority carriers in silicon at this doping.

    Parameters
    ----------
    N_A, N_D : float
        Acceptor and donor densities in m\ :sup:`-3`.
    n_i : float, optional
        Intrinsic density in m\ :sup:`-3`; defaults to silicon's,
        :func:`intrinsic_carrier_density` at `T`.
    T : float, default=300.0
        Temperature in K.
    eps_r : float, default=11.7
        Relative permittivity (silicon).
    V : float, default=0.0
        Applied bias in V; must stay below :math:`V_{bi}`.
    D_n, D_p : float, default=3.5e-3, 1.2e-3
        Minority diffusion constants in m\ :sup:`2`/s.
    L_n, L_p : float, default=1e-4
        Minority diffusion lengths in m.

    Returns
    -------
    PNJunction

    Examples
    --------
    Silicon with :math:`10^{16}` cm\ :sup:`-3` on both sides and
    :math:`n_i = 10^{10}` cm\ :sup:`-3`:

    >>> jn = pn_junction(1e22, 1e22, n_i=1e16)
    >>> f"{jn.built_in_potential:.2f} V", f"{jn.depletion_width * 1e6:.2f} um"
    ('0.71 V', '0.43 um')
    """
    if N_A <= 0 or N_D <= 0:
        raise ValueError("both sides must be doped (N_A > 0 and N_D > 0)")
    n_i = float(intrinsic_carrier_density(T)) if n_i is None else float(n_i)
    jn = PNJunction(float(N_A), float(N_D), n_i, float(T), float(eps_r), float(V), D_n, D_p, L_n, L_p)
    if V >= jn.built_in_potential:
        raise ValueError(f"the depletion approximation needs V < V_bi = {jn.built_in_potential:.3f} V")
    return jn


@dataclass(frozen=True)
class PNPoissonSolution:
    r"""Numerical solution of the p-n junction Poisson equation (see :func:`solve_pn_poisson`).

    Attributes
    ----------
    x : numpy.ndarray
        Grid in m, junction at 0, p side at negative `x`.
    potential : numpy.ndarray
        Electrostatic potential in V, zero at the p-side contact.
    n, p : numpy.ndarray
        Electron and hole densities in m\ :sup:`-3`.
    charge_density : numpy.ndarray
        :math:`\rho = q(p - n + N_D - N_A)` in C/m\ :sup:`3`.
    electric_field : numpy.ndarray
        :math:`-d\phi/dx` in V/m.
    N_A, N_D : float
        Doping densities.
    """

    x: NDArray[np.float64]
    potential: NDArray[np.float64]
    n: NDArray[np.float64]
    p: NDArray[np.float64]
    charge_density: NDArray[np.float64]
    electric_field: NDArray[np.float64]
    N_A: float
    N_D: float

    @property
    def depletion_width(self) -> float:
        r"""Width :math:`Q/qN_D + Q/qN_A` of the layer that holds the depleted charge :math:`Q`, in m.

        :math:`Q` is the space charge per unit area on the n side. This is
        the width an abrupt depletion layer would need to hold the same
        charge, so it compares directly with :attr:`PNJunction.depletion_width`.
        """
        rho = np.where(self.x > 0, self.charge_density, 0.0)
        Q = float(np.sum(0.5 * (rho[1:] + rho[:-1]) * np.diff(self.x)))
        return Q / (q * self.N_D) + Q / (q * self.N_A)


def solve_pn_poisson(
    N_A: float,
    N_D: float,
    n_i: float | None = None,
    T: float = 300.0,
    eps_r: float = SILICON_PERMITTIVITY,
    V: float = 0.0,
    n_points: int = 4001,
    half_length: float | None = None,
) -> PNPoissonSolution:
    r"""Solve the abrupt p-n junction from Poisson's equation, without the depletion approximation.

    .. math::

        \frac{d^2\phi}{dx^2} = -\frac{q}{\varepsilon}\left(p - n + N_D - N_A\right),
        \qquad n = n_i e^{(\phi - \phi_n)/V_T}, \quad p = n_i e^{(\phi_p - \phi)/V_T},

    with :math:`V_T = k_BT/q`, neutral contacts, and flat quasi-Fermi
    levels :math:`\phi_p = 0`, :math:`\phi_n = -V` (equilibrium for
    :math:`V = 0`; the usual low-injection assumption under bias). Newton
    iteration on a uniform finite-difference grid. The carriers' tails at
    the edges of the depletion layer reduce the charge it holds, which to
    first order replaces :math:`V_{bi} - V` by :math:`V_{bi} - V - 2V_T`
    in the depletion width (Sze and Ng, Eq. 2.19).

    Parameters
    ----------
    N_A, N_D : float
        Acceptor (p side) and donor (n side) densities in m\ :sup:`-3`.
    n_i : float, optional
        Intrinsic density; defaults to silicon's at `T`.
    T : float, default=300.0
        Temperature in K.
    eps_r : float, default=11.7
        Relative permittivity.
    V : float, default=0.0
        Applied bias in V (reverse bias negative).
    n_points : int, default=4001
        Grid points.
    half_length : float, optional
        The grid spans ``[-half_length, half_length]``; by default three
        depletion widths plus 20 Debye lengths of the lighter side.

    Returns
    -------
    PNPoissonSolution

    Examples
    --------
    >>> sol = solve_pn_poisson(1e22, 1e22, n_i=1e16)
    >>> f"{sol.potential[-1] - sol.potential[0]:.3f} V"
    '0.714 V'
    """
    jn = pn_junction(N_A, N_D, n_i, T, eps_r, V)
    n_i = jn.n_i
    VT = _thermal_voltage(T)
    eps = eps_r * epsilon_0
    if half_length is None:
        debye = np.sqrt(eps * VT / (q * min(N_A, N_D)))
        half_length = 3 * jn.depletion_width + 20 * debye
    x = np.linspace(-half_length, half_length, n_points)
    h = x[1] - x[0]
    doping = np.where(x < 0, -N_A, N_D) / n_i  # (N_D - N_A) / n_i
    phi_n = -V / VT

    u_left = -np.arcsinh(N_A / (2 * n_i))
    u_right = phi_n + np.arcsinh(N_D / (2 * n_i))
    u = np.where(x < 0, u_left, u_right)
    c = q * n_i * h**2 / (eps * VT)  # scaled source strength

    ab = np.zeros((3, n_points - 2))
    for _ in range(200):
        ui = u[1:-1]
        n = np.exp(ui - phi_n)
        p = np.exp(-ui)
        F = u[:-2] - 2 * ui + u[2:] + c * (p - n + doping[1:-1])
        ab[0, 1:] = 1.0
        ab[1, :] = -2.0 - c * (p + n)
        ab[2, :-1] = 1.0
        du = solve_banded((1, 1), ab, -F)
        u[1:-1] += np.clip(du, -2.0, 2.0)
        if np.max(np.abs(du)) < 1e-12:
            break
    else:  # pragma: no cover - Newton converges in a few dozen steps
        raise RuntimeError("Poisson solver did not converge")

    phi = (u - u_left) * VT
    n_arr = n_i * np.exp(u - phi_n)
    p_arr = n_i * np.exp(-u)
    rho = q * (p_arr - n_arr + doping * n_i)
    return PNPoissonSolution(x, phi, n_arr, p_arr, rho, -np.gradient(phi, x), float(N_A), float(N_D))
