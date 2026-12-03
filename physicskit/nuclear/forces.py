r"""The range of the nuclear force: Yukawa's meson-exchange potential.

- :func:`yukawa_potential` -- the static potential of a massive exchanged
  boson, :math:`V(r)=-g^2e^{-r/a}/r`.
- :func:`yukawa_range` -- the range :math:`a=\hbar/mc` set by the
  exchanged mass.
- :func:`meson_mass_from_range` -- Yukawa's (1935) inverse argument: a
  force of range :math:`a` needs a carrier of mass :math:`\hbar c/a`.

H. Yukawa, "On the interaction of elementary particles. I", Proc.
Phys.-Math. Soc. Japan 17, 48 (1935); Krane, *Introductory Nuclear
Physics*, section 4.5. Energies in MeV, lengths in fm.
"""

from __future__ import annotations

import numpy as np

from physicskit.nuclear.units import HBARC, M_PION

__all__ = ["yukawa_range", "meson_mass_from_range", "yukawa_potential"]


def yukawa_range(mass=M_PION):
    r"""Range of a Yukawa force, :math:`a=\hbar c/(mc^2)`, in fm.

    Parameters
    ----------
    mass : float or array_like, default=M_PION
        Rest energy of the exchanged boson, MeV.

    Returns
    -------
    float or ndarray

    Examples
    --------
    >>> round(yukawa_range(), 3)  # charged pion
    1.414
    """
    out = HBARC / np.asarray(mass, dtype=float)
    return float(out) if out.ndim == 0 else out


def meson_mass_from_range(range_fm):
    r"""Rest energy of the boson whose exchange gives a force of the given range, MeV.

    Inverse of :func:`yukawa_range`: :math:`mc^2=\hbar c/a`.

    Parameters
    ----------
    range_fm : float or array_like
        Range of the force, fm.

    Returns
    -------
    float or ndarray

    Examples
    --------
    >>> round(meson_mass_from_range(1.4), 1)
    140.9
    """
    out = HBARC / np.asarray(range_fm, dtype=float)
    return float(out) if out.ndim == 0 else out


def yukawa_potential(r, g2=1.0, mass=M_PION):
    r"""Yukawa potential :math:`V(r)=-g^2e^{-r/a}/r`, with :math:`a=\hbar c/mc^2`.

    Parameters
    ----------
    r : array_like
        Separation, fm (positive).
    g2 : float, default=1.0
        Coupling strength :math:`g^2`, in MeV fm. With ``g2 = E2`` and
        ``mass -> 0`` the potential becomes the (attractive) Coulomb one.
    mass : float, default=M_PION
        Rest energy of the exchanged boson, MeV.

    Returns
    -------
    ndarray or float
        Potential energy, MeV.

    Examples
    --------
    >>> a = yukawa_range()
    >>> round(float(yukawa_potential(a) * a / (-1.0 / np.e)), 12)
    1.0
    """
    r = np.asarray(r, dtype=float)
    V = -g2 * np.exp(-r * mass / HBARC) / r
    return V if V.ndim else float(V)
