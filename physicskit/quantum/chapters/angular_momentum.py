r"""Addition of angular momentum: Clebsch-Gordan coefficients and hyperfine structure.

Units :math:`\hbar = 1` for the coupling functions; the hydrogen hyperfine
splitting is returned in SI-derived units (eV, Hz, m).

- :func:`clebsch_gordan` -- the coefficient
  :math:`\langle j_1 m_1; j_2 m_2 | J M\rangle` from Racah's closed formula
  (Racah, Phys. Rev. 62, 438 (1942); Griffiths and Schroeter,
  *Introduction to Quantum Mechanics*, 3rd ed., section 4.4.3).
- :func:`couple_spins` -- the full change of basis from the product states
  :math:`|m_1 m_2\rangle` to the coupled states :math:`|J M\rangle`, with
  the eigenvalues of :math:`\mathbf S_1\cdot\mathbf S_2`.
- :func:`hyperfine_splitting_hydrogen` -- Fermi's contact splitting of the
  hydrogen ground state, the 21 cm line (Griffiths and Schroeter, Eq. 7.98).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import factorial, sqrt

import numpy as np
import scipy.constants as _sc

from physicskit.quantum.core.operators import spin_operator

__all__ = [
    "clebsch_gordan",
    "CoupledBasis",
    "couple_spins",
    "HyperfineSplitting",
    "hyperfine_splitting_hydrogen",
]


def _twice(x: float) -> int:
    """Return ``2 x`` as an int, checking that ``x`` is integer or half-integer."""
    t = round(2 * x)
    if abs(2 * x - t) > 1e-9:
        raise ValueError(f"{x} is not an integer or half-integer")
    return int(t)


def clebsch_gordan(j1: float, m1: float, j2: float, m2: float, J: float, M: float) -> float:
    r"""Clebsch-Gordan coefficient :math:`\langle j_1 m_1; j_2 m_2 | J M\rangle`.

    Racah's formula, in the Condon-Shortley phase convention,

    .. math::

        \langle j_1 m_1; j_2 m_2 | J M\rangle = \delta_{M, m_1 + m_2}
        \sqrt{\frac{(2J+1)\,(J+j_1-j_2)!\,(J-j_1+j_2)!\,(j_1+j_2-J)!}{(j_1+j_2+J+1)!}}
        \sqrt{(J+M)!\,(J-M)!\,(j_1-m_1)!\,(j_1+m_1)!\,(j_2-m_2)!\,(j_2+m_2)!}
        \sum_k \frac{(-1)^k}{k!\,(j_1+j_2-J-k)!\,(j_1-m_1-k)!\,(j_2+m_2-k)!\,
        (J-j_2+m_1+k)!\,(J-j_1-m_2+k)!},

    where the sum runs over every integer :math:`k` for which all the
    factorial arguments are non-negative (Racah 1942). The sum is done in
    exact rational arithmetic, so the result is exact up to the final
    square root.

    Parameters
    ----------
    j1, m1, j2, m2 : float
        The two angular momenta and their projections (integers or
        half-integers).
    J, M : float
        The total angular momentum and its projection.

    Returns
    -------
    float
        The coefficient; zero when the selection rules
        (:math:`M = m_1 + m_2`, :math:`|j_1 - j_2| \le J \le j_1 + j_2`,
        :math:`|m| \le j`) are not met.

    Examples
    --------
    The triplet and singlet of two spins 1/2:

    >>> round(clebsch_gordan(0.5, 0.5, 0.5, -0.5, 1, 0) ** 2, 12)
    0.5
    >>> round(clebsch_gordan(0.5, -0.5, 0.5, 0.5, 0, 0), 12)
    -0.707106781187
    """
    tj1, tm1, tj2, tm2, tJ, tM = (_twice(x) for x in (j1, m1, j2, m2, J, M))
    if tM != tm1 + tm2:
        return 0.0
    if not (abs(tj1 - tj2) <= tJ <= tj1 + tj2) or (tj1 + tj2 + tJ) % 2:
        return 0.0
    if abs(tm1) > tj1 or abs(tm2) > tj2 or abs(tM) > tJ:
        return 0.0
    if (tj1 - tm1) % 2 or (tj2 - tm2) % 2 or (tJ - tM) % 2:
        return 0.0

    def f(two_x: int) -> int:
        # factorial of x = two_x / 2, where two_x is even here
        return factorial(two_x // 2)

    prefactor = Fraction(
        (tJ + 1) * f(tJ + tj1 - tj2) * f(tJ - tj1 + tj2) * f(tj1 + tj2 - tJ),
        f(tj1 + tj2 + tJ + 2),
    )
    prefactor *= f(tJ + tM) * f(tJ - tM) * f(tj1 - tm1) * f(tj1 + tm1) * f(tj2 - tm2) * f(tj2 + tm2)

    # k ranges over the integers keeping every factorial argument >= 0
    k_min = max(0, (tj2 - tJ - tm1) // 2, (tj1 - tJ + tm2) // 2)
    k_max = min((tj1 + tj2 - tJ) // 2, (tj1 - tm1) // 2, (tj2 + tm2) // 2)
    total = Fraction(0)
    for k in range(k_min, k_max + 1):
        denom = factorial(k) * f(tj1 + tj2 - tJ - 2 * k) * f(tj1 - tm1 - 2 * k) * f(tj2 + tm2 - 2 * k) * f(tJ - tj2 + tm1 + 2 * k) * f(tJ - tj1 - tm2 + 2 * k)
        total += Fraction((-1) ** k, denom)
    if total == 0:
        return 0.0
    sign = 1.0 if total > 0 else -1.0
    return sign * sqrt(float(prefactor * total * total))


@dataclass
class CoupledBasis:
    r"""Change of basis from product states to total-angular-momentum states.

    Attributes
    ----------
    j1, j2 : float
        The two angular momenta.
    product_labels : list of tuple
        :math:`(m_1, m_2)` for each row, with :math:`m_1` and :math:`m_2`
        descending, so the rows match ``numpy.kron`` of two
        :func:`~physicskit.quantum.core.operators.spin_operator` bases.
    coupled_labels : list of tuple
        :math:`(J, M)` for each column, with :math:`J` and then :math:`M`
        descending.
    matrix : numpy.ndarray
        Real orthogonal matrix of Clebsch-Gordan coefficients:
        column :math:`(J, M)` is :math:`|J M\rangle` in the product basis.
    s1_dot_s2 : numpy.ndarray
        Eigenvalue of :math:`\mathbf S_1\cdot\mathbf S_2 = \tfrac12[J(J+1)
        - j_1(j_1+1) - j_2(j_2+1)]` for each column.
    """

    j1: float
    j2: float
    product_labels: list[tuple[float, float]]
    coupled_labels: list[tuple[float, float]]
    matrix: np.ndarray
    s1_dot_s2: np.ndarray

    def total_operators(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""Return :math:`J_x, J_y, J_z` of the total angular momentum on the product space."""
        I1 = np.eye(_twice(self.j1) + 1)
        I2 = np.eye(_twice(self.j2) + 1)
        return tuple(  # type: ignore[return-value]
            np.kron(spin_operator(a, self.j1), I2) + np.kron(I1, spin_operator(a, self.j2)) for a in "xyz"
        )

    def s1_dot_s2_operator(self) -> np.ndarray:
        r"""Return :math:`\mathbf S_1\cdot\mathbf S_2` as a matrix on the product space."""
        return sum(np.kron(spin_operator(a, self.j1), spin_operator(a, self.j2)) for a in "xyz")  # type: ignore[return-value]


def couple_spins(j1: float, j2: float) -> CoupledBasis:
    r"""Couple two angular momenta :math:`j_1` and :math:`j_2` into states of definite :math:`J`.

    The total :math:`J` runs from :math:`|j_1 - j_2|` to :math:`j_1 + j_2`
    in integer steps, and the coefficients come from
    :func:`clebsch_gordan`. Because
    :math:`\mathbf J^2 = \mathbf S_1^2 + \mathbf S_2^2 + 2\,\mathbf S_1\cdot\mathbf S_2`,
    each :math:`|J M\rangle` is an eigenstate of :math:`\mathbf S_1\cdot\mathbf S_2`.

    Parameters
    ----------
    j1, j2 : float
        The two angular momenta.

    Returns
    -------
    CoupledBasis

    Examples
    --------
    Two spins 1/2 make a triplet (:math:`\mathbf S_1\cdot\mathbf S_2 = 1/4`)
    and a singlet (:math:`-3/4`):

    >>> basis = couple_spins(0.5, 0.5)
    >>> basis.coupled_labels
    [(1.0, 1.0), (1.0, 0.0), (1.0, -1.0), (0.0, 0.0)]
    >>> basis.s1_dot_s2.tolist()
    [0.25, 0.25, 0.25, -0.75]
    """
    m1_values = [j1 - k for k in range(_twice(j1) + 1)]
    m2_values = [j2 - k for k in range(_twice(j2) + 1)]
    product = [(float(m1), float(m2)) for m1 in m1_values for m2 in m2_values]
    J_values = [j1 + j2 - k for k in range(_twice(j1 + j2 - abs(j1 - j2)) // 2 + 1)]
    coupled = [(float(J), float(J - k)) for J in J_values for k in range(_twice(J) + 1)]
    U = np.array([[clebsch_gordan(j1, m1, j2, m2, J, M) for (J, M) in coupled] for (m1, m2) in product])
    sds = np.array([0.5 * (J * (J + 1) - j1 * (j1 + 1) - j2 * (j2 + 1)) for (J, _) in coupled])
    return CoupledBasis(float(j1), float(j2), product, coupled, U, sds)


@dataclass
class HyperfineSplitting:
    """The hyperfine splitting of the hydrogen ground state.

    Attributes
    ----------
    energy_ev : float
        Splitting between the triplet (F = 1) and singlet (F = 0), in eV.
    frequency_hz : float
        Frequency of the photon emitted in the F = 1 to F = 0 transition.
    wavelength_m : float
        Its wavelength.
    """

    energy_ev: float
    frequency_hz: float
    wavelength_m: float


def hyperfine_splitting_hydrogen(corrected: bool = False) -> HyperfineSplitting:
    r"""Hyperfine splitting of the hydrogen 1s level: the 21 cm line.

    The contact interaction between the electron and proton magnetic
    moments (Fermi, Z. Phys. 60, 320 (1930)) has
    :math:`\langle\mathbf S_p\cdot\mathbf S_e\rangle = +1/4` in the triplet
    and :math:`-3/4` in the singlet, so the two are split by

    .. math::

        \Delta E = \frac{4 g_p \hbar^4}{3 m_p m_e^2 c^2 a^4}
                 = \frac43\, g_p \frac{m_e}{m_p}\, \alpha^4 m_e c^2

    (Griffiths and Schroeter, Eq. 7.98), with :math:`g_p = 5.586` and
    :math:`a` the Bohr radius: 5.88e-6 eV, 1421 MHz, 21.1 cm. With
    ``corrected=True`` the formula is multiplied by the electron's measured
    :math:`g_e/2` (the anomalous moment) and by :math:`(1 + m_e/m_p)^{-3}`
    (the reduced mass in :math:`|\psi(0)|^2`), which brings it to within
    1e-4 of the measured 1420.405751 MHz; the remainder is the
    recoil and QED corrections.

    Parameters
    ----------
    corrected : bool, default=False
        Include the anomalous moment and the reduced-mass factor.

    Returns
    -------
    HyperfineSplitting

    Examples
    --------
    >>> hf = hyperfine_splitting_hydrogen()
    >>> round(hf.energy_ev * 1e6, 2), round(hf.wavelength_m * 100, 1)
    (5.88, 21.1)
    """
    g_p = _sc.physical_constants["proton g factor"][0]
    me, mp = _sc.m_e, _sc.m_p
    E = 4.0 / 3.0 * g_p * (me / mp) * _sc.alpha**4 * me * _sc.c**2
    if corrected:
        g_e = -_sc.physical_constants["electron g factor"][0]
        E *= (g_e / 2) * (1 + me / mp) ** -3
    nu = E / _sc.h
    return HyperfineSplitting(energy_ev=E / _sc.e, frequency_hz=nu, wavelength_m=_sc.c / nu)
