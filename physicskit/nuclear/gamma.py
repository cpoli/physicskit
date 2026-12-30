r"""Gamma decay: Weisskopf estimates, internal conversion and the Mössbauer effect.

- :func:`weisskopf_rate` -- the single-particle rate of an
  :math:`EL` or :math:`ML` gamma transition (Weisskopf, 1951).
- :func:`internal_conversion_coefficient` -- Krane's unscreened,
  non-relativistic estimate of the K-shell conversion coefficient.
- :func:`gamma_recoil_energy` -- the free-nucleus recoil energy
  :math:`E_\gamma^2/2Mc^2`.
- :func:`mossbauer_fraction` -- the Lamb-Mössbauer recoil-free fraction of
  a Debye solid (Mössbauer, 1958).

Weisskopf's estimate takes one proton in a uniform sphere of radius
:math:`R=1.2A^{1/3}` fm (Krane, *Introductory Nuclear Physics*, chapter
10):

.. math::

    \lambda(\sigma L) = \frac{2(L+1)}{L[(2L+1)!!]^2}\,\alpha c\,k^{2L+1}\times
    \begin{cases}
      \left(\frac{3}{L+3}\right)^2 R^{2L} & \sigma=E\\[4pt]
      10\left(\frac{\hbar}{m_pc}\right)^2\left(\frac{3}{L+2}\right)^2 R^{2L-2} & \sigma=M
    \end{cases}

with :math:`k=E/\hbar c`; the factor 10 stands for
:math:`(\mu_p-1/(L+1))^2`. With :math:`E` in MeV this gives Krane's table,
:math:`\lambda(E1)=1.0\times10^{14}A^{2/3}E^3` and
:math:`\lambda(M1)=5.6\times10^{13}E^3` per second.

V. F. Weisskopf, "Radiative transition probabilities in nuclei", Phys.
Rev. 83, 1073 (1951); R. L. Mössbauer, "Kernresonanzfluoreszenz von
Gammastrahlung in Ir191", Z. Phys. 151, 124 (1958); W. E. Lamb, "Capture
of neutrons by atoms in a crystal", Phys. Rev. 55, 190 (1939). Energies in
MeV, temperatures in K.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad

from physicskit.nuclear.units import ALPHA_FS, AMU, HBARC, M_ELECTRON, M_PROTON

__all__ = [
    "K_B_MEV",
    "weisskopf_rate",
    "internal_conversion_coefficient",
    "gamma_recoil_energy",
    "mossbauer_fraction",
]

K_B_MEV = 8.617333262e-11
"""float: Boltzmann constant in MeV/K."""

_C_FM_PER_S = 2.99792458e23


def _parse_multipolarity(multipolarity: str) -> tuple[str, int]:
    s = str(multipolarity).strip().upper()
    if len(s) < 2 or s[0] not in "EM" or not s[1:].isdigit() or int(s[1:]) < 1:
        raise ValueError(f"multipolarity must look like 'E1' or 'M2', got {multipolarity!r}")
    return s[0], int(s[1:])


def _double_factorial(n: int) -> int:
    out = 1
    for k in range(n, 0, -2):
        out *= k
    return out


def weisskopf_rate(multipolarity, E, A):
    r"""Weisskopf single-particle estimate of a gamma-transition rate, 1/s.

    Parameters
    ----------
    multipolarity : str
        ``"E1"``, ``"E2"``, ..., ``"M1"``, ``"M2"``, ...
    E : array_like
        Gamma-ray energy, MeV.
    A : float
        Mass number; the nuclear radius is :math:`1.2A^{1/3}` fm.

    Returns
    -------
    ndarray or float
        Decay constant :math:`\lambda` (the mean life is :math:`1/\lambda`).

    Notes
    -----
    See the module docstring for the formula. The ratio of successive
    multipoles of one type is a pure number times :math:`(kR)^2`, so each
    step up in :math:`L` costs a factor of order :math:`10^{-5}` to
    :math:`10^{-3}` for MeV gammas.

    Examples
    --------
    >>> round(weisskopf_rate("E1", 1.0, 1.0) / 1e14, 2)
    1.03
    >>> round(weisskopf_rate("M1", 1.0, 100.0) / 1e13, 2)
    5.6
    """
    sigma, L = _parse_multipolarity(multipolarity)
    E = np.asarray(E, dtype=float)
    R = 1.2 * float(A) ** (1 / 3)
    k = E / HBARC
    base = 2 * (L + 1) / (L * _double_factorial(2 * L + 1) ** 2) * ALPHA_FS * _C_FM_PER_S * k ** (2 * L + 1)
    if sigma == "E":
        rate = base * (3 / (L + 3)) ** 2 * R ** (2 * L)
    else:
        rate = base * 10 * (HBARC / M_PROTON) ** 2 * (3 / (L + 2)) ** 2 * R ** (2 * L - 2)
    return rate if rate.ndim else float(rate)


def internal_conversion_coefficient(multipolarity, E, Z):
    r"""Order-of-magnitude K-shell internal conversion coefficient :math:`\alpha_K`.

    Krane's unscreened, non-relativistic Born estimate (chapter 10,
    with :math:`n=1` for the K shell):

    .. math::

        \alpha_K(EL) \approx Z^3\,\frac{L}{L+1}\,\alpha^4
            \left(\frac{2m_ec^2}{E}\right)^{L+5/2},\qquad
        \alpha_K(ML) \approx Z^3\,\alpha^4
            \left(\frac{2m_ec^2}{E}\right)^{L+3/2}.

    Parameters
    ----------
    multipolarity : str
        ``"E1"``, ``"M1"``, ...
    E : array_like
        Transition energy, MeV (the formula assumes :math:`E\ll m_ec^2`
        but well above the K binding energy).
    Z : float
        Atomic number.

    Returns
    -------
    ndarray or float
        :math:`\alpha_K = \lambda_{e,K}/\lambda_\gamma`.

    Notes
    -----
    Screening and relativity are neglected, so for heavy atoms the
    estimate falls below the tabulated (Dirac-Fock) values by up to an
    order of magnitude. It does show the trends of the tables: conversion
    grows as :math:`Z^3`, falls steeply with energy, and grows with
    multipole order.

    Examples
    --------
    >>> a1 = internal_conversion_coefficient("E1", 0.1, 50)
    >>> a2 = internal_conversion_coefficient("E2", 0.1, 50)
    >>> bool(a2 > a1)
    True
    """
    sigma, L = _parse_multipolarity(multipolarity)
    E = np.asarray(E, dtype=float)
    x = 2 * M_ELECTRON / E
    if sigma == "E":
        alpha = float(Z) ** 3 * L / (L + 1) * ALPHA_FS**4 * x ** (L + 2.5)
    else:
        alpha = float(Z) ** 3 * ALPHA_FS**4 * x ** (L + 1.5)
    return alpha if alpha.ndim else float(alpha)


def gamma_recoil_energy(E, A):
    r"""Recoil energy :math:`E_R=E_\gamma^2/(2Mc^2)` of a free nucleus, MeV.

    Parameters
    ----------
    E : array_like
        Gamma-ray energy, MeV.
    A : float
        Mass number; :math:`Mc^2 = A\,u`.

    Examples
    --------
    >>> round(gamma_recoil_energy(14.4125e-3, 57) * 1e9, 3)  # 57Fe, in meV
    1.956
    """
    E = np.asarray(E, dtype=float)
    out = E**2 / (2 * float(A) * AMU)
    return out if out.ndim else float(out)


def _debye_phonon_integral(y: float) -> float:
    if y <= 0:
        return 0.0
    val, _ = quad(lambda x: x / np.expm1(x) if x > 0 else 1.0, 0.0, y)
    return float(val)


def mossbauer_fraction(E, A, theta_D, T):
    r"""Lamb-Mössbauer recoil-free fraction :math:`f` in a Debye solid.

    .. math::

        f = \exp\!\left\{-\frac{6E_R}{k_B\Theta_D}\left[\frac14 +
            \left(\frac{T}{\Theta_D}\right)^2\int_0^{\Theta_D/T}
            \frac{x\,dx}{e^x-1}\right]\right\}

    the Debye-Waller factor :math:`e^{-k^2\langle x^2\rangle}` of the
    emitting nucleus, with :math:`E_R` from :func:`gamma_recoil_energy`
    (Krane, chapter 10; Frauenfelder, *The Mössbauer Effect*, 1962).

    Parameters
    ----------
    E : float
        Gamma-ray energy, MeV.
    A : float
        Mass number of the emitting nucleus.
    theta_D : float
        Debye temperature of the lattice, K.
    T : array_like
        Temperature, K (non-negative).

    Returns
    -------
    ndarray or float

    Notes
    -----
    At :math:`T=0`, :math:`f=\exp(-3E_R/2k_B\Theta_D)`; for
    :math:`T\gg\Theta_D`, :math:`-\ln f\to 6E_RT/(k_B\Theta_D^2)`, the
    classical equipartition limit.

    Examples
    --------
    >>> round(mossbauer_fraction(14.4125e-3, 57, 470.0, 0.0), 3)  # 57Fe in iron
    0.93
    """
    T_arr = np.asarray(T, dtype=float)
    if np.any(T_arr < 0):
        raise ValueError("T must be non-negative")
    pref = 6 * gamma_recoil_energy(float(E), A) / (K_B_MEV * theta_D)
    flat = np.atleast_1d(T_arr).ravel()
    bracket = np.array([0.25 + ((t / theta_D) ** 2 * _debye_phonon_integral(theta_D / t) if t > 0 else 0.0) for t in flat])
    f = np.exp(-pref * bracket).reshape(T_arr.shape)
    return f if f.ndim else float(f)
