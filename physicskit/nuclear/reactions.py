r"""Resonant nuclear reactions: the Breit-Wigner formula.

- :func:`spin_statistical_factor` -- :math:`g=(2J+1)/((2s_a+1)(2s_b+1))`.
- :func:`breit_wigner_cross_section` -- the single-level resonance cross
  section of Breit and Wigner (1936).

.. math::

    \sigma(E) = \frac{\pi}{k^2}\,g\,
    \frac{\Gamma_a\Gamma_b}{(E-E_R)^2+\Gamma^2/4},
    \qquad k=\frac{\sqrt{2\mu E}}{\hbar}

G. Breit and E. Wigner, "Capture of slow neutrons", Phys. Rev. 49, 519
(1936); Krane, *Introductory Nuclear Physics*, section 11.10. Energies in
MeV (centre-of-mass kinetic energy), cross sections in fm^2
(1 b = 100 fm^2).
"""

from __future__ import annotations

import numpy as np

from physicskit.nuclear.units import HBARC

__all__ = ["spin_statistical_factor", "breit_wigner_cross_section"]


def spin_statistical_factor(J, s_a, s_b):
    r"""Statistical factor :math:`g=(2J+1)/((2s_a+1)(2s_b+1))`.

    Parameters
    ----------
    J : float
        Spin of the compound-nucleus resonance.
    s_a, s_b : float
        Spins of the projectile and the target.

    Examples
    --------
    >>> spin_statistical_factor(0.5, 0.5, 0.0)  # s-wave neutron on an even-even target
    1.0
    """
    return float((2 * J + 1) / ((2 * s_a + 1) * (2 * s_b + 1)))


def breit_wigner_cross_section(E, E_R, Gamma, Gamma_a, Gamma_b, mu, g=1.0):
    r"""Single-level Breit-Wigner cross section for :math:`a+X\to C^*\to b+Y`, fm^2.

    Parameters
    ----------
    E : array_like
        Centre-of-mass kinetic energy, MeV (positive).
    E_R : float
        Resonance energy, MeV.
    Gamma : float
        Total width :math:`\Gamma`, MeV.
    Gamma_a, Gamma_b : float
        Partial widths of the entrance and exit channels, MeV.
    mu : float
        Reduced mass of the entrance channel, MeV.
    g : float, default=1.0
        Spin statistical factor, see :func:`spin_statistical_factor`.

    Returns
    -------
    ndarray or float

    Notes
    -----
    :math:`k^2\sigma` is an exact Lorentzian in :math:`E` with full width
    at half maximum :math:`\Gamma`, peaking at
    :math:`4\pi g\Gamma_a\Gamma_b/\Gamma^2`; for elastic scattering
    (:math:`\Gamma_a=\Gamma_b=\Gamma`) that is the unitarity limit
    :math:`4\pi g/k^2`.

    Examples
    --------
    >>> sig = breit_wigner_cross_section(1.0, 1.0, 0.1, 0.1, 0.1, mu=500.0)
    >>> k2 = 2 * 500.0 * 1.0 / 197.3269804**2
    >>> round(float(sig * k2 / (4 * np.pi)), 12)
    1.0
    """
    E = np.asarray(E, dtype=float)
    k2 = 2 * mu * E / HBARC**2
    sigma = np.pi / k2 * g * Gamma_a * Gamma_b / ((E - E_R) ** 2 + Gamma**2 / 4)
    return sigma if sigma.ndim else float(sigma)
