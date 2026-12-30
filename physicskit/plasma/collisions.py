"""Collisions, resistivity and diffusion in a plasma (Chen, chapter 5).

Every other model in :mod:`physicskit.plasma` is collisionless. This
module adds the Coulomb collisions that limit them: the Coulomb logarithm
(:func:`coulomb_logarithm`), the electron-ion collision frequency
(:func:`electron_ion_collision_frequency`), the Spitzer resistivity of a
fully ionized gas (:func:`spitzer_resistivity`), and diffusion, both along
density gradients with the ambipolar field holding electrons and ions
together (:func:`ambipolar_diffusion_coefficient`,
:func:`simulate_ambipolar_slab_decay`) and across a magnetic field, where
classical collisional diffusion (:func:`classical_cross_field_diffusion`)
falls as :math:`1/B^2` but the anomalous Bohm rate
(:func:`bohm_diffusion`) only as :math:`1/B`.

Temperatures are in eV, as in Chen and the NRL Plasma Formulary; all other
quantities are SI.

References
----------
F. F. Chen, *Introduction to Plasma Physics and Controlled Fusion*, 2nd
ed. (Plenum, 1984), chapter 5. L. Spitzer and R. Härm, "Transport
phenomena in a completely ionized gas," Phys. Rev. 89, 977-981 (1953).
S. I. Braginskii, "Transport processes in a plasma," Rev. Plasma Phys. 1,
205 (1965). J. D. Huba, *NRL Plasma Formulary* (Naval Research
Laboratory, 2019), p. 34.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_banded

from .. import constants as _const

__all__ = [
    "coulomb_logarithm",
    "electron_ion_collision_frequency",
    "spitzer_resistivity",
    "ambipolar_diffusion_coefficient",
    "classical_cross_field_diffusion",
    "bohm_diffusion",
    "simulate_ambipolar_slab_decay",
]

_E = _const.ELEMENTARY_CHARGE
_ME = _const.ELECTRON_MASS
_EPS0 = _const.VACUUM_PERMITTIVITY


def coulomb_logarithm(n_e: ArrayLike, T_e: ArrayLike, Z: float = 1.0) -> NDArray[np.float64] | float:
    """Electron-ion Coulomb logarithm :math:`\\ln\\Lambda` (NRL Plasma Formulary).

    :math:`\\Lambda` is the ratio of the Debye length to the impact
    parameter for a 90-degree deflection, so :math:`\\ln\\Lambda` counts how
    much more the many weak, distant collisions matter than the rare close
    ones. Uses the NRL forms

    .. math::

        \\ln\\Lambda = 23 - \\ln\\left(n_e^{1/2} Z T_e^{-3/2}\\right)
        \\quad (T_e < 10 Z^2\\ \\mathrm{eV}), \\qquad
        \\ln\\Lambda = 24 - \\ln\\left(n_e^{1/2} T_e^{-1}\\right)
        \\quad (T_e > 10 Z^2\\ \\mathrm{eV}),

    with :math:`n_e` in cm\\ :sup:`-3` and :math:`T_e` in eV.

    Parameters
    ----------
    n_e : array_like
        Electron density in m^-3.
    T_e : array_like
        Electron temperature in eV.
    Z : float, optional
        Ion charge number. Default 1.

    Returns
    -------
    float or ndarray
        :math:`\\ln\\Lambda` (dimensionless).

    Examples
    --------
    A tokamak core, 1e20 m^-3 at 10 keV:

    >>> round(float(coulomb_logarithm(1e20, 1e4)), 2)
    17.09
    """
    n_cm = np.asarray(n_e, dtype=float) * 1e-6
    T = np.asarray(T_e, dtype=float)
    cold = 23.0 - np.log(np.sqrt(n_cm) * Z * T**-1.5)
    hot = 24.0 - np.log(np.sqrt(n_cm) / T)
    out = np.where(T < 10.0 * Z**2, cold, hot)
    return float(out) if out.ndim == 0 else out


def electron_ion_collision_frequency(n_e: ArrayLike, T_e: ArrayLike, ln_lambda: float, Z: float = 1.0) -> NDArray[np.float64] | float:
    """Electron-ion collision frequency :math:`\\nu_{ei} = 1/\\tau_e` (Braginskii).

    .. math::

        \\nu_{ei} = \\frac{\\sqrt{2}\\, n_e Z e^4 \\ln\\Lambda}
        {12\\pi^{3/2}\\varepsilon_0^2 m_e^{1/2} (k T_e)^{3/2}},

    Braginskii's electron collision time with :math:`n_i Z^2 = n_e Z`. It
    falls as :math:`T_e^{-3/2}`: a hot plasma is nearly collisionless
    because fast electrons are barely deflected. The parallel Spitzer
    resistivity is :math:`\\eta_\\parallel = 0.51\\, m_e\\nu_{ei}/(n_e e^2)`
    for :math:`Z = 1`.

    Parameters
    ----------
    n_e : array_like
        Electron density in m^-3.
    T_e : array_like
        Electron temperature in eV.
    ln_lambda : float
        Coulomb logarithm, e.g. from :func:`coulomb_logarithm`.
    Z : float, optional
        Ion charge number. Default 1.

    Returns
    -------
    float or ndarray
        :math:`\\nu_{ei}` in s^-1.

    Examples
    --------
    The NRL Formulary's :math:`2.91\\times10^{-6} n_e[\\mathrm{cm^{-3}}]\\ln\\Lambda\\, T_e^{-3/2}`:

    >>> nu = electron_ion_collision_frequency(1e20, 100.0, 10.0)
    >>> f"{nu:.2e}"
    '2.91e+06'
    """
    kT = np.asarray(T_e, dtype=float) * _E
    nu = np.sqrt(2.0) * np.asarray(n_e, dtype=float) * Z * _E**4 * ln_lambda / (12.0 * np.pi**1.5 * _EPS0**2 * np.sqrt(_ME) * kT**1.5)
    return float(nu) if np.ndim(nu) == 0 else nu


def spitzer_resistivity(T_e: ArrayLike, ln_lambda: float, Z: float = 1.0) -> NDArray[np.float64] | float:
    """Spitzer parallel resistivity :math:`\\eta_\\parallel = 5.2\\times10^{-5} Z\\ln\\Lambda / T_e^{3/2}` ohm m.

    Chen's eq. (5.76), with :math:`T_e` in eV. The resistivity of a fully
    ionized gas is independent of density, because doubling the number of
    carriers also doubles the number of ions they collide with, and falls
    as :math:`T_e^{-3/2}`; a 10 keV fusion plasma conducts better than
    copper. The coefficient is the one Spitzer and Härm (1953) computed
    for :math:`Z = 1` by solving the Fokker-Planck equation; it is 0.51
    times the Lorentz-gas estimate :math:`m_e\\nu_{ei}/(n_e e^2)`.

    Parameters
    ----------
    T_e : array_like
        Electron temperature in eV.
    ln_lambda : float
        Coulomb logarithm.
    Z : float, optional
        Ion charge number. Default 1.

    Returns
    -------
    float or ndarray
        :math:`\\eta_\\parallel` in ohm m.

    Examples
    --------
    A 100 eV hydrogen plasma with ln(Lambda) = 10:

    >>> f"{spitzer_resistivity(100.0, 10.0):.2e}"
    '5.20e-07'
    """
    eta = 5.2e-5 * Z * ln_lambda / np.asarray(T_e, dtype=float) ** 1.5
    return float(eta) if np.ndim(eta) == 0 else eta


def ambipolar_diffusion_coefficient(D_e: float, D_i: float, mu_e: float, mu_i: float) -> float:
    """Ambipolar diffusion coefficient :math:`D_a = (\\mu_i D_e + \\mu_e D_i)/(\\mu_i + \\mu_e)`.

    Electrons diffuse faster than ions, so a plasma leaving a density
    peak charges up until an electric field slows the electrons and drags
    the ions; the two then leave together at the common rate :math:`D_a`
    (Chen, section 5.1). With the Einstein relation :math:`\\mu = eD/kT` and
    :math:`T_e = T_i`, :math:`D_a \\approx 2 D_i`: the electrons double the
    ions' diffusion rate.

    Parameters
    ----------
    D_e, D_i : float
        Electron and ion free diffusion coefficients in m^2/s.
    mu_e, mu_i : float
        Electron and ion mobility magnitudes in m^2/(V s).

    Returns
    -------
    float
        :math:`D_a` in m^2/s.

    Examples
    --------
    Equal temperatures (1 eV) and D_e = 1000 D_i:

    >>> D_i = 1e-2
    >>> D_a = ambipolar_diffusion_coefficient(1e3 * D_i, D_i, 1e3 * D_i / 1.0, D_i / 1.0)
    >>> round(D_a / D_i, 3)
    1.998
    """
    return (mu_i * D_e + mu_e * D_i) / (mu_i + mu_e)


def classical_cross_field_diffusion(n: ArrayLike, T_e: float, T_i: float, B: ArrayLike, ln_lambda: float, Z: float = 1.0) -> NDArray[np.float64] | float:
    """Classical diffusion across B in a fully ionized plasma, :math:`D_\\perp = \\eta_\\perp n k(T_e + T_i)/B^2`.

    Chen, section 5.8, with :math:`\\eta_\\perp = 2\\eta_\\parallel` from
    :func:`spitzer_resistivity`. Each electron-ion collision moves both
    guiding centers by about a Larmor radius, so the step shrinks as
    :math:`1/B` and the coefficient as :math:`1/B^2`. Unlike ambipolar
    diffusion without a field, :math:`D_\\perp` grows with density.

    Parameters
    ----------
    n : array_like
        Plasma density in m^-3.
    T_e, T_i : float
        Electron and ion temperatures in eV.
    B : array_like
        Magnetic field in T.
    ln_lambda : float
        Coulomb logarithm.
    Z : float, optional
        Ion charge number. Default 1.

    Returns
    -------
    float or ndarray
        :math:`D_\\perp` in m^2/s.

    Examples
    --------
    >>> D1 = classical_cross_field_diffusion(1e19, 100.0, 100.0, 1.0, 10.0)
    >>> D2 = classical_cross_field_diffusion(1e19, 100.0, 100.0, 2.0, 10.0)
    >>> round(float(D1 / D2), 6)
    4.0
    """
    eta_perp = 2.0 * spitzer_resistivity(T_e, ln_lambda, Z)
    D = eta_perp * np.asarray(n, dtype=float) * (T_e + T_i) * _E / np.asarray(B, dtype=float) ** 2
    return float(D) if np.ndim(D) == 0 else D


def bohm_diffusion(T_e: ArrayLike, B: ArrayLike) -> NDArray[np.float64] | float:
    """Bohm diffusion coefficient :math:`D_B = kT_e/(16 eB)`.

    The empirical rate Bohm (1949, with Burhop and Massey) found for plasma
    escaping across the field of an arc discharge, far faster than the
    classical :math:`1/B^2` value. It falls only as :math:`1/B` and does not
    depend on density or collisions; Chen (section 5.10) motivates it from
    turbulent :math:`\\mathbf{E}\\times\\mathbf{B}` convection. With
    :math:`T_e` in eV, :math:`D_B = T_e/(16B)` m^2/s.

    Parameters
    ----------
    T_e : array_like
        Electron temperature in eV.
    B : array_like
        Magnetic field in T.

    Returns
    -------
    float or ndarray
        :math:`D_B` in m^2/s.

    Examples
    --------
    >>> bohm_diffusion(100.0, 1.0)
    6.25
    """
    D = np.asarray(T_e, dtype=float) / (16.0 * np.asarray(B, dtype=float))
    return float(D) if np.ndim(D) == 0 else D


def simulate_ambipolar_slab_decay(
    profile: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    L: float,
    D_e: float,
    D_i: float,
    mu_e: float,
    mu_i: float,
    t_end: float,
    nx: int = 201,
    steps: int = 2000,
    n_save: int = 101,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Decay of a plasma slab by ambipolar diffusion to absorbing walls.

    Electron and ion fluxes :math:`\\Gamma_j = \\pm\\mu_j nE - D_j\\,\\partial_x n`
    are forced equal by quasineutrality; eliminating the ambipolar field
    :math:`E` leaves :math:`\\partial_t n = D_a\\,\\partial_x^2 n` (Chen,
    section 5.2), solved here by Crank-Nicolson on
    :math:`-L/2 \\le x \\le L/2` with :math:`n = 0` at the walls. Any initial
    profile relaxes to the lowest mode :math:`\\cos(\\pi x/L)`, which decays
    as :math:`e^{-t/\\tau}` with :math:`\\tau = (L/\\pi)^2/D_a` (Chen, section 5.2).

    Parameters
    ----------
    profile : callable
        Initial density ``profile(x)`` in m^-3; it is set to zero at the walls.
    L : float
        Slab width in m.
    D_e, D_i : float
        Electron and ion diffusion coefficients in m^2/s.
    mu_e, mu_i : float
        Electron and ion mobility magnitudes in m^2/(V s).
    t_end : float
        Final time in s.
    nx : int, optional
        Number of grid points, walls included. Default 201.
    steps : int, optional
        Number of time steps. Default 2000.
    n_save : int, optional
        Number of snapshots saved, evenly spaced from 0 to ``t_end``
        (``steps`` must be a multiple of ``n_save - 1``). Default 101.

    Returns
    -------
    x : ndarray, shape (nx,)
        Grid in m.
    t : ndarray, shape (n_save,)
        Snapshot times in s.
    n : ndarray, shape (n_save, nx)
        Density snapshots in m^-3.

    Examples
    --------
    >>> import numpy as np
    >>> x, t, n = simulate_ambipolar_slab_decay(
    ...     lambda x: np.ones_like(x), 0.1, 1.0, 1e-3, 1.0, 1e-3, 1.0, steps=1000, n_save=11)
    >>> n.shape
    (11, 201)
    """
    if steps % (n_save - 1):
        raise ValueError("steps must be a multiple of n_save - 1")
    D_a = ambipolar_diffusion_coefficient(D_e, D_i, mu_e, mu_i)
    x = np.linspace(-L / 2, L / 2, nx)
    dx = x[1] - x[0]
    dt = t_end / steps
    r = D_a * dt / dx**2
    m = nx - 2
    ab = np.zeros((3, m))
    ab[0, 1:] = -r / 2
    ab[1, :] = 1 + r
    ab[2, :-1] = -r / 2

    u = np.asarray(profile(x), dtype=float).copy()[1:-1]
    every = steps // (n_save - 1)
    out = np.zeros((n_save, nx))
    out[0, 1:-1] = u
    for k in range(1, steps + 1):
        rhs = (1 - r) * u
        rhs[1:] += r / 2 * u[:-1]
        rhs[:-1] += r / 2 * u[1:]
        u = solve_banded((1, 1), ab, rhs)
        if k % every == 0:
            out[k // every, 1:-1] = u
    return x, np.linspace(0.0, t_end, n_save), out
