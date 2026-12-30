r"""The liquid-drop theory of fission of Bohr and Wheeler (1939).

A charged liquid drop deformed into a spheroid with
:math:`R(\theta)=R_0[1+\alpha_2P_2(\cos\theta)]` gains surface energy and
loses Coulomb energy (Bohr and Wheeler, eq. 9):

.. math::

    E_S = E_S^0\left(1+\tfrac25\alpha_2^2\right),\qquad
    E_C = E_C^0\left(1-\tfrac15\alpha_2^2\right),

so the sphere is stable only while the *fissility*
:math:`x=E_C^0/2E_S^0<1`, i.e. while :math:`Z^2/A<2a_S/a_C\approx50`.
For :math:`x` near 1 the saddle-point height above the sphere is (their
eq. 19)

.. math::

    \frac{E_f}{E_S^0} = \frac{98}{135}(1-x)^3 - \frac{11368}{34425}(1-x)^4 + \cdots

[check] The two coefficients and the equation number were written from
memory and have not been checked against the 1939 paper.

- :func:`fissility` -- :math:`x(Z, A)`.
- :func:`critical_z2_over_a` -- the limit :math:`2a_S/a_C`.
- :func:`deformation_energy` -- :math:`\Delta E(\alpha_2)` to second order.
- :func:`fission_barrier` -- the Bohr-Wheeler barrier expansion.

N. Bohr and J. A. Wheeler, "The mechanism of nuclear fission", Phys. Rev.
56, 426 (1939). Uses the liquid-drop coefficients of
:func:`physicskit.nuclear.structure.semf_binding_energy`. Energies in MeV.
"""

from __future__ import annotations

import numpy as np

from physicskit.nuclear.structure import _A_C, _A_S

__all__ = ["surface_energy", "coulomb_energy", "fissility", "critical_z2_over_a", "deformation_energy", "fission_barrier"]


def surface_energy(A):
    r"""Surface energy of the spherical drop, :math:`E_S^0=a_SA^{2/3}`, MeV."""
    return _A_S * np.asarray(A, dtype=float) ** (2 / 3)


def coulomb_energy(Z, A):
    r"""Coulomb energy of the uniformly charged sphere, :math:`E_C^0=a_CZ^2/A^{1/3}`, MeV.

    Uses :math:`Z^2` rather than the :math:`Z(Z-1)` of the mass formula,
    as Bohr and Wheeler did for the classical charged drop.
    """
    return _A_C * np.asarray(Z, dtype=float) ** 2 / np.asarray(A, dtype=float) ** (1 / 3)


def fissility(Z, A):
    r"""Bohr-Wheeler fissility :math:`x=E_C^0/(2E_S^0)=\frac{a_C}{2a_S}\frac{Z^2}{A}`.

    Examples
    --------
    >>> round(float(fissility(92, 236)), 3)
    0.716
    """
    return coulomb_energy(Z, A) / (2 * surface_energy(A))


def critical_z2_over_a():
    r"""The :math:`Z^2/A=2a_S/a_C` at which the fission barrier vanishes (:math:`x=1`).

    Examples
    --------
    >>> round(critical_z2_over_a(), 1)
    50.1
    """
    return float(2 * _A_S / _A_C)


def deformation_energy(Z, A, alpha2):
    r"""Energy change of a quadrupole deformation, to second order, MeV.

    .. math::

        \Delta E = \tfrac25E_S^0\alpha_2^2 - \tfrac15E_C^0\alpha_2^2
        = \tfrac25E_S^0(1-x)\alpha_2^2

    Positive (the sphere is stable) for :math:`x<1`.

    Examples
    --------
    >>> bool(deformation_energy(92, 236, 0.1) > 0)
    True
    """
    a2 = np.asarray(alpha2, dtype=float) ** 2
    return 0.4 * surface_energy(A) * a2 - 0.2 * coulomb_energy(Z, A) * a2


def fission_barrier(Z, A, order=2):
    r"""Liquid-drop fission barrier from Bohr and Wheeler's expansion in :math:`1-x`, MeV.

    Parameters
    ----------
    Z, A : array_like
        Proton and mass numbers.
    order : {1, 2}, default=2
        Keep only the :math:`(1-x)^3` term, or also the :math:`(1-x)^4` one.

    Returns
    -------
    ndarray or float
        Barrier height, zero where :math:`x\ge1`.

    Notes
    -----
    The expansion is exact as :math:`x\to1` and overestimates the barrier
    for lighter nuclei. For the actinides (:math:`x\approx0.7`) it gives
    about 10 MeV against the measured 5-6 MeV; the difference is the
    shell correction Strutinsky added in 1967.

    Examples
    --------
    >>> round(float(fission_barrier(92, 236)), 1)
    9.8
    """
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    y = np.clip(1 - fissility(Z, A), 0.0, None)
    ratio = 98 / 135 * y**3
    if order == 2:
        ratio = ratio - 11368 / 34425 * y**4
    return surface_energy(A) * ratio
