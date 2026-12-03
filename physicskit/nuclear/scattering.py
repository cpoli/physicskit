r"""Rutherford scattering off a point Coulomb charge.

- :func:`rutherford_dsigma_domega` -- the Rutherford (1911) differential
  cross section.
- :func:`impact_parameter` -- the classical impact parameter for a given
  deflection angle.

Natural units (:math:`\hbar=c=1`): the coupling is the dimensionless
fine-structure constant, and lengths come out in inverse units of ``E_kin``.
"""

from __future__ import annotations

import numpy as np

from physicskit.nuclear.units import ALPHA_FS

__all__ = ["rutherford_dsigma_domega", "impact_parameter"]


def rutherford_dsigma_domega(theta, Z1, Z2, E_kin, alpha=ALPHA_FS):
    r"""Rutherford differential cross section, in natural units.

    .. math::

        \frac{d\sigma}{d\Omega} = \left(\frac{Z_1Z_2\alpha}{4E_{\rm kin}}\right)^2
        \frac{1}{\sin^4(\theta/2)}

    Parameters
    ----------
    theta : array_like
        Scattering angle (radians). ``theta=0`` gives ``inf`` -- the
        genuine, integrable-but-divergent small-angle Rutherford behavior.
    Z1, Z2 : float
        Projectile and target charge numbers.
    E_kin : float
        Projectile kinetic energy.
    alpha : float, default=ALPHA_FS
        Coupling constant (the fine-structure constant, by default).

    Returns
    -------
    ndarray or float

    Examples
    --------
    >>> import numpy as np
    >>> theta = np.array([np.pi / 4, np.pi / 2])
    >>> vals = rutherford_dsigma_domega(theta, Z1=1, Z2=79, E_kin=5.0)
    >>> ratio = (vals[0] * np.sin(theta[0] / 2) ** 4) / (vals[1] * np.sin(theta[1] / 2) ** 4)
    >>> round(float(ratio), 6)
    1.0
    """
    theta = np.asarray(theta, dtype=float)
    prefactor = (Z1 * Z2 * alpha / (4.0 * E_kin)) ** 2
    with np.errstate(divide="ignore"):
        result = prefactor / np.sin(theta / 2.0) ** 4
    return result


def impact_parameter(theta, Z1, Z2, E_kin, alpha=ALPHA_FS):
    r"""Classical Rutherford impact parameter producing scattering angle ``theta``.

    .. math::

        b(\theta) = \frac{Z_1Z_2\alpha}{2E_{\rm kin}}\cot(\theta/2)

    Parameters
    ----------
    theta : array_like
        Scattering angle (radians).
    Z1, Z2 : float
        Projectile and target charge numbers.
    E_kin : float
        Projectile kinetic energy.
    alpha : float, default=ALPHA_FS
        Coupling constant.

    Returns
    -------
    ndarray or float

    Examples
    --------
    >>> round(float(impact_parameter(np.pi, Z1=1, Z2=79, E_kin=5.0)), 6)
    0.0
    """
    theta = np.asarray(theta, dtype=float)
    return (Z1 * Z2 * alpha / (2.0 * E_kin)) / np.tan(theta / 2.0)
