r"""The deuteron as a bound neutron-proton pair in a square well.

Bethe and Peierls (1935) showed that the deuteron's small binding energy
alone fixes most of its properties: the wavefunction outside the short-range
force is :math:`u(r)\propto e^{-\kappa r}` with
:math:`\kappa=\sqrt{2\mu B}/\hbar`, so the deuteron is far larger than the
range of the force. With an attractive square well of depth :math:`V_0` and
radius :math:`R` (Krane, *Introductory Nuclear Physics*, section 4.2),

.. math::

    u(r) = \begin{cases} A\sin kr & r<R \\ Ce^{-\kappa r} & r>R\end{cases},
    \qquad k=\frac{\sqrt{2\mu(V_0-B)}}{\hbar},
    \qquad k\cot kR = -\kappa .

- :func:`deuteron_kappa` -- the decay constant :math:`\kappa` of the tail.
- :func:`deuteron_well_depth` -- the :math:`V_0` that binds the deuteron
  at :math:`B` for a given :math:`R`.
- :func:`deuteron_binding_energy` -- the inverse: :math:`B` for given
  :math:`V_0, R`.
- :func:`deuteron_wavefunction` -- the normalised radial function
  :math:`u(r)`.

H. A. Bethe and R. Peierls, "Quantum theory of the diplon", Proc. R. Soc.
A 148, 146 (1935). Energies in MeV, lengths in fm.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from physicskit.nuclear.units import HBARC, M_NEUTRON, M_PROTON

__all__ = ["DEUTERON_BINDING", "MU_NP", "deuteron_kappa", "deuteron_well_depth", "deuteron_binding_energy", "deuteron_wavefunction"]

DEUTERON_BINDING = 2.224566
"""float: Measured deuteron binding energy, MeV."""
MU_NP = M_PROTON * M_NEUTRON / (M_PROTON + M_NEUTRON)
"""float: Neutron-proton reduced mass, MeV."""


def deuteron_kappa(B=DEUTERON_BINDING):
    r"""Decay constant :math:`\kappa=\sqrt{2\mu B}/\hbar c` of the exterior wavefunction, fm^-1.

    :math:`1/\kappa` is the deuteron's size scale.

    Examples
    --------
    >>> round(1 / deuteron_kappa(), 2)  # fm
    4.32
    """
    return float(np.sqrt(2 * MU_NP * B) / HBARC)


def deuteron_well_depth(R, B=DEUTERON_BINDING):
    r"""Square-well depth :math:`V_0` that gives binding energy ``B`` for radius ``R``, MeV.

    Solves :math:`k\cot kR=-\kappa` for the ground state, whose interior
    wavenumber lies in :math:`\pi/2<kR<\pi`.

    Parameters
    ----------
    R : float
        Well radius, fm.
    B : float, default=DEUTERON_BINDING
        Binding energy, MeV.

    Returns
    -------
    float

    Examples
    --------
    >>> round(deuteron_well_depth(2.1), 1)  # Krane quotes "about 35 MeV"
    33.7
    """
    kappa = deuteron_kappa(B)
    x = brentq(lambda kR: kR / np.tan(kR) + kappa * R, np.pi / 2, np.pi - 1e-12)
    k = x / R
    return float((HBARC * k) ** 2 / (2 * MU_NP) + B)


def deuteron_binding_energy(V0, R):
    r"""Ground-state binding energy of the n-p square well, MeV.

    Inverse of :func:`deuteron_well_depth`.

    Raises
    ------
    ValueError
        If the well is too shallow to hold a bound state,
        :math:`V_0R^2<\pi^2\hbar^2/8\mu`.

    Examples
    --------
    >>> round(deuteron_binding_energy(deuteron_well_depth(2.1), 2.1), 6)
    2.224566
    """
    if V0 * R**2 <= (np.pi * HBARC) ** 2 / (8 * MU_NP):
        raise ValueError("well too shallow to bind")

    def match(B):
        k = np.sqrt(2 * MU_NP * (V0 - B)) / HBARC
        return k / np.tan(k * R) + deuteron_kappa(B)

    return float(brentq(match, 1e-12 * V0, V0 * (1 - 1e-12), xtol=1e-14))


def deuteron_wavefunction(r, R, B=DEUTERON_BINDING):
    r"""Normalised radial wavefunction :math:`u(r)` of the square-well deuteron, fm^-1/2.

    Normalised so that :math:`\int_0^\infty u^2\,dr=1`; the radial
    probability density is :math:`u^2`.

    Parameters
    ----------
    r : array_like
        Radius, fm.
    R : float
        Well radius, fm (the depth follows from :func:`deuteron_well_depth`).
    B : float, default=DEUTERON_BINDING
        Binding energy, MeV.

    Returns
    -------
    ndarray

    Examples
    --------
    >>> r = np.linspace(0, 60, 60001)
    >>> u = deuteron_wavefunction(r, 2.1)
    >>> round(float(np.trapezoid(u**2, r)), 4)
    1.0
    """
    r = np.asarray(r, dtype=float)
    V0 = deuteron_well_depth(R, B)
    k = np.sqrt(2 * MU_NP * (V0 - B)) / HBARC
    kappa = deuteron_kappa(B)
    C_over_A = np.sin(k * R) * np.exp(kappa * R)
    # integral of u^2 with A = 1
    inside = R / 2 - np.sin(2 * k * R) / (4 * k)
    outside = C_over_A**2 * np.exp(-2 * kappa * R) / (2 * kappa)
    A = 1 / np.sqrt(inside + outside)
    return np.where(r < R, A * np.sin(k * r), A * C_over_A * np.exp(-kappa * r))
