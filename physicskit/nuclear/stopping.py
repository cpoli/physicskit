r"""Energy loss of fast charged particles in matter: the Bethe formula.

- :func:`bethe_stopping_power` -- the Bethe (1930) mass stopping power
  :math:`S=-\frac{1}{\rho}\frac{dE}{dx}`, in MeV cm^2/g.
- :func:`csda_range` -- the continuous-slowing-down range
  :math:`R(E)=\int dE/S`, in g/cm^2.
- :func:`bragg_curve` -- stopping power against depth, peaking just before
  the particle stops (the Bragg peak).

The formula is the one in the Particle Data Group review "Passage of
particles through matter" (R. L. Workman et al., PTEP 2022, 083C01, eq. 34.5),
without the density-effect and shell corrections, which matter only above
a few GeV and below a few MeV respectively:

.. math::

    S = K z^2\frac{Z}{A}\frac{1}{\beta^2}\left[\frac12
    \ln\frac{2m_ec^2\beta^2\gamma^2T_{\max}}{I^2} - \beta^2\right],
    \qquad
    T_{\max} = \frac{2m_ec^2\beta^2\gamma^2}{1+2\gamma m_e/M+(m_e/M)^2},

with :math:`K=4\pi N_Ar_e^2m_ec^2=0.307075` MeV mol^-1 cm^2. Energies are
kinetic energies in MeV.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid

from physicskit.nuclear.units import M_ELECTRON, M_PROTON

__all__ = ["K_BETHE", "WATER_Z_OVER_A", "WATER_I_EV", "bethe_stopping_power", "csda_range", "bragg_curve"]

K_BETHE = 0.307075
"""float: :math:`4\\pi N_Ar_e^2m_ec^2` in MeV mol^-1 cm^2 (PDG)."""
WATER_Z_OVER_A = 0.55509
"""float: :math:`\\langle Z/A\\rangle` of liquid water, mol/g (PDG)."""
WATER_I_EV = 75.0
"""float: Mean excitation energy of liquid water, eV (ICRU 73 / PDG)."""


def bethe_stopping_power(T, mass=M_PROTON, z=1, Z_over_A=WATER_Z_OVER_A, I_eV=WATER_I_EV):
    r"""Bethe mass stopping power of a heavy charged particle, in MeV cm^2/g.

    Parameters
    ----------
    T : array_like
        Kinetic energy of the projectile, MeV.
    mass : float, default=M_PROTON
        Projectile rest mass, MeV.
    z : int, default=1
        Projectile charge number.
    Z_over_A : float, default=WATER_Z_OVER_A
        Ratio of atomic number to atomic mass of the absorber, mol/g.
    I_eV : float, default=WATER_I_EV
        Mean excitation energy of the absorber, eV.

    Returns
    -------
    ndarray or float
        :math:`-\frac{1}{\rho}\frac{dE}{dx}`, MeV cm^2/g.

    Notes
    -----
    Without shell corrections the formula is reliable for protons above a
    few MeV; below roughly 0.1 MeV in water the logarithm turns negative
    and the formula no longer applies.

    Examples
    --------
    >>> S = bethe_stopping_power(100.0)  # 100 MeV proton in water
    >>> 7.0 < S < 7.5  # NIST PSTAR: 7.29 MeV cm^2/g
    True
    """
    T = np.asarray(T, dtype=float)
    gamma = 1.0 + T / mass
    beta2 = 1.0 - 1.0 / gamma**2
    bg2 = beta2 * gamma**2
    ratio = M_ELECTRON / mass
    T_max = 2 * M_ELECTRON * bg2 / (1 + 2 * gamma * ratio + ratio**2)
    I = I_eV * 1e-6
    log_term = 0.5 * np.log(2 * M_ELECTRON * bg2 * T_max / I**2)
    S = K_BETHE * z**2 * Z_over_A / beta2 * (log_term - beta2)
    return S if S.ndim else float(S)


def csda_range(T, mass=M_PROTON, z=1, Z_over_A=WATER_Z_OVER_A, I_eV=WATER_I_EV, T_min=1.0, n=2000):
    r"""Continuous-slowing-down (CSDA) range, in g/cm^2.

    .. math::

        R(T) = \int_{T_{\min}}^{T}\frac{dT'}{S(T')}

    with :math:`S` from :func:`bethe_stopping_power`, integrated by the
    trapezoid rule on a logarithmic grid. The part of the track below
    ``T_min``, where the Bethe formula without shell corrections fails, is
    left out; for a proton in water it is :math:`2.5\times10^{-3}` g/cm^2
    below 1 MeV, negligible next to a therapy-scale range.

    Parameters
    ----------
    T : float
        Initial kinetic energy, MeV. Must exceed ``T_min``.
    mass, z, Z_over_A, I_eV
        As in :func:`bethe_stopping_power`.
    T_min : float, default=1.0
        Lower energy cut-off of the integral, MeV.
    n : int, default=2000
        Number of grid points.

    Returns
    -------
    float

    Examples
    --------
    >>> R = csda_range(100.0)  # NIST PSTAR: 7.718 g/cm^2
    >>> abs(R - 7.718) / 7.718 < 0.02
    True
    """
    if T <= T_min:
        raise ValueError("T must exceed T_min")
    grid = np.geomspace(T_min, T, n)
    return float(np.trapezoid(1.0 / bethe_stopping_power(grid, mass, z, Z_over_A, I_eV), grid))


def bragg_curve(T0, mass=M_PROTON, z=1, Z_over_A=WATER_Z_OVER_A, I_eV=WATER_I_EV, T_min=1.0, n=2000):
    r"""Stopping power as a function of depth along a particle's track.

    Builds the range-energy relation :math:`R(T)` once on a logarithmic
    grid, so the depth at which the particle has kinetic energy :math:`T`
    is :math:`x = R(T_0) - R(T)`; the stopping power climbs as :math:`T`
    falls, which is the Bragg peak at the end of the track.

    Parameters
    ----------
    T0 : float
        Initial kinetic energy, MeV.
    mass, z, Z_over_A, I_eV, T_min, n
        As in :func:`csda_range`.

    Returns
    -------
    depth : ndarray
        Depth, g/cm^2, increasing from 0 to the CSDA range.
    stopping : ndarray
        Mass stopping power at that depth, MeV cm^2/g.
    energy : ndarray
        Remaining kinetic energy at that depth, MeV.

    Examples
    --------
    >>> depth, S, T = bragg_curve(100.0)
    >>> bool(S[-1] > 3 * S[0])  # the peak at the end of the track
    True
    """
    T = np.geomspace(T_min, T0, n)[::-1]
    S = bethe_stopping_power(T, mass, z, Z_over_A, I_eV)
    depth = cumulative_trapezoid(1.0 / S, -T, initial=0.0)
    return depth, S, T
