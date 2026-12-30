r"""Cross-sections and Mandelstam kinematics.

Uses the same natural-unit convention (:math:`\hbar=c=1`) as
:mod:`physicskit.particle.kinematics`.

- :func:`mandelstam_s`, :func:`mandelstam_t`, :func:`mandelstam_u` -- the
  three relativistic invariants of a 2-to-2 scattering process.

Rutherford scattering (:func:`rutherford_dsigma_domega`, :func:`impact_parameter`)
now lives in :mod:`physicskit.nuclear.scattering` and is re-exported here for
backward compatibility.
"""

from __future__ import annotations

from physicskit.nuclear.scattering import impact_parameter, rutherford_dsigma_domega  # noqa: F401 -- re-exports
from physicskit.nuclear.units import ALPHA_FS

__all__ = ["ALPHA_FS", "mandelstam_s", "mandelstam_t", "mandelstam_u"]


def _dot_squared(p1, p2, sign):
    dE = p1.E + sign * p2.E
    dpx = p1.px + sign * p2.px
    dpy = p1.py + sign * p2.py
    dpz = p1.pz + sign * p2.pz
    return dE**2 - (dpx**2 + dpy**2 + dpz**2)


def mandelstam_s(p1, p2):
    r"""Mandelstam :math:`s=(p_1+p_2)^2`, the total invariant mass squared.

    Parameters
    ----------
    p1, p2 : physicskit.particle.kinematics.FourVector
        The two incoming (or, by the same formula, any two summed) particles.

    Returns
    -------
    float

    Examples
    --------
    >>> from physicskit.particle.kinematics import FourVector
    >>> p1 = FourVector(1.0, 0.0, 0.0, 0.6)
    >>> p2 = FourVector(1.0, 0.0, 0.0, -0.6)
    >>> round(mandelstam_s(p1, p2), 6)
    4.0
    """
    return float(_dot_squared(p1, p2, +1))


def mandelstam_t(p1, p3):
    r"""Mandelstam :math:`t=(p_1-p_3)^2`, the momentum-transfer invariant.

    Parameters
    ----------
    p1 : physicskit.particle.kinematics.FourVector
        An incoming particle.
    p3 : physicskit.particle.kinematics.FourVector
        The outgoing particle it is compared to.

    Returns
    -------
    float
    """
    return float(_dot_squared(p1, p3, -1))


def mandelstam_u(p1, p4):
    r"""Mandelstam :math:`u=(p_1-p_4)^2`, the other momentum-transfer invariant.

    Parameters
    ----------
    p1 : physicskit.particle.kinematics.FourVector
        An incoming particle.
    p4 : physicskit.particle.kinematics.FourVector
        The other outgoing particle.

    Returns
    -------
    float

    Notes
    -----
    For a 2-to-2 process :math:`1+2\to3+4`, :math:`s+t+u=\sum_i m_i^2`.
    """
    return float(_dot_squared(p1, p4, -1))
