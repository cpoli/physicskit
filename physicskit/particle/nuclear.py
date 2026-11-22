r"""Nuclear binding energy and reaction Q-values.

Masses and energies here are in **MeV**, the universal convention for the
semi-empirical mass formula's fitted coefficients.

- :func:`semf_binding_energy`, :func:`binding_energy_per_nucleon` -- the
  Weizsacker (liquid-drop) semi-empirical mass formula.
- :func:`q_value` -- the energy released (or absorbed) in a nuclear reaction.
- :func:`shell_model_levels`, :func:`shell_closures`,
  :func:`last_nucleon_spin_parity` -- the single-particle shell model of
  Goeppert Mayer and of Haxel, Jensen and Suess (1949), in an oscillator or
  a Woods-Saxon well with a spin-orbit term, solved with
  :class:`~physicskit.quantum.core.eigensolvers.NumerovSolver`.
- :func:`gamow_factor`, :func:`alpha_half_life`, :func:`geiger_nuttall_fit`
  -- alpha decay as tunnelling through the Coulomb barrier, and the
  Geiger-Nuttall law (1911) it explains.

Lengths are in fm. The shell-model and alpha-decay formulas follow K. S.
Krane, *Introductory Nuclear Physics* (Wiley, 1988), chapters 5 and 8.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from physicskit.particle.scattering import ALPHA_FS

__all__ = [
    "semf_binding_energy",
    "binding_energy_per_nucleon",
    "q_value",
    "ShellLevel",
    "shell_model_levels",
    "shell_closures",
    "last_nucleon_spin_parity",
    "gamow_factor",
    "alpha_half_life",
    "geiger_nuttall_fit",
]

HBARC = 197.3269804
"""float: :math:`\\hbar c` in MeV fm."""
E2 = ALPHA_FS * HBARC
"""float: :math:`e^2/4\\pi\\varepsilon_0 = \\alpha\\hbar c` in MeV fm (1.44)."""
M_NUCLEON = 938.919
"""float: Mean nucleon mass in MeV."""
M_ALPHA = 3727.379
"""float: Alpha-particle mass in MeV."""
AMU = 931.494
"""float: Atomic mass unit in MeV."""
_C_FM_PER_S = 2.99792458e23
_SPECTROSCOPIC = "spdfghijklmno"

_A_V = 15.75
_A_S = 17.8
_A_C = 0.711
_A_A = 23.7
_A_P = 11.18


def semf_binding_energy(Z, A):
    r"""Semi-empirical (Weizsacker) total nuclear binding energy, in MeV.

    .. math::

        B(Z,A) = a_V A - a_S A^{2/3} - a_C\frac{Z(Z-1)}{A^{1/3}}
        - a_A\frac{(A-2Z)^2}{A} + \delta(A,Z)

    with the standard coefficients :math:`a_V=15.75`, :math:`a_S=17.8`,
    :math:`a_C=0.711`, :math:`a_A=23.7` MeV, and the pairing term
    :math:`\delta=+a_PA^{-1/2}` for even-even nuclei,
    :math:`\delta=-a_PA^{-1/2}` for odd-odd nuclei, and :math:`\delta=0`
    for odd-:math:`A` nuclei, with :math:`a_P\approx11.18` MeV.

    Parameters
    ----------
    Z : int
        Atomic (proton) number.
    A : int
        Mass number.

    Returns
    -------
    float
        Total binding energy, in MeV.

    Examples
    --------
    >>> B = semf_binding_energy(26, 56)  # Iron-56
    >>> 8.0 < B / 56 < 9.0
    True
    """
    N = A - Z
    if Z % 2 == 0 and N % 2 == 0:
        delta = _A_P / A**0.5
    elif Z % 2 == 1 and N % 2 == 1:
        delta = -_A_P / A**0.5
    else:
        delta = 0.0
    return _A_V * A - _A_S * A ** (2 / 3) - _A_C * Z * (Z - 1) / A ** (1 / 3) - _A_A * (A - 2 * Z) ** 2 / A + delta


def binding_energy_per_nucleon(Z, A):
    """Binding energy per nucleon, ``semf_binding_energy(Z, A) / A``, in MeV.

    Examples
    --------
    >>> bpn = binding_energy_per_nucleon(26, 56)
    >>> 8.0 < bpn < 9.0
    True
    """
    return semf_binding_energy(Z, A) / A


def q_value(reactant_masses, product_masses):
    r"""Reaction Q-value, :math:`Q=\sum m_{\rm reactants}-\sum m_{\rm products}`.

    A positive ``Q`` means the reaction is exothermic (releases energy);
    a negative ``Q`` means it is endothermic and requires that much
    additional kinetic energy to proceed. Masses (or mass-energies) may be
    in any consistent unit.

    Parameters
    ----------
    reactant_masses : iterable of float
        Masses of the reactants.
    product_masses : iterable of float
        Masses of the products.

    Returns
    -------
    float

    Examples
    --------
    >>> round(q_value([2.014102, 3.016049], [4.002602, 1.008665]), 6)  # D + T -> He4 + n
    0.018884
    """
    return sum(reactant_masses) - sum(product_masses)


# --- the nuclear shell model --------------------------------------------------


class ShellLevel(NamedTuple):
    """A single-particle level :math:`n\\ell_j` of the shell model."""

    n: int
    """int: Radial quantum number, counting from 1 for each :math:`\\ell`."""
    l: int
    """int: Orbital angular momentum."""
    j: float
    """float: Total angular momentum, :math:`\\ell \\pm 1/2`."""
    energy: float
    """float: Single-particle energy, in MeV."""

    @property
    def degeneracy(self) -> int:
        """int: Number of nucleons the level holds, :math:`2j+1`."""
        return int(round(2 * self.j + 1))

    @property
    def parity(self) -> str:
        """str: ``"+"`` or ``"-"``, from :math:`(-1)^\\ell`."""
        return "+" if self.l % 2 == 0 else "-"

    @property
    def label(self) -> str:
        """str: Spectroscopic label, e.g. ``"1d5/2"``."""
        return f"{self.n}{_SPECTROSCOPIC[self.l]}{int(round(2 * self.j))}/2"


def shell_model_levels(
    A: int,
    well: str = "woods_saxon",
    spin_orbit: bool | None = None,
    Z: int = 0,
    l_max: int = 7,
    V0: float = 51.0,
    r0: float = 1.25,
    a: float = 0.65,
    lambda_so: float = 0.44,
    n_grid: int = 500,
) -> list[ShellLevel]:
    r"""Single-particle levels of a nucleon in the mean field of a nucleus.

    The radial equation for :math:`u(r) = rR(r)`,

    .. math::

        -\frac{\hbar^2}{2m}u'' + \Big[V(r) + \frac{\hbar^2\ell(\ell+1)}{2mr^2}
        + V_{\ell s}(r)\,\langle\boldsymbol\ell\cdot\mathbf s\rangle\Big]u = Eu,
        \qquad u(0) = 0,

    is solved for each :math:`(\ell, j)` with
    :class:`~physicskit.quantum.core.eigensolvers.NumerovSolver`, where
    :math:`\langle\boldsymbol\ell\cdot\mathbf s\rangle = [j(j+1) - \ell(\ell+1) - 3/4]/2`.

    - ``"oscillator"``: :math:`V = \tfrac12 m\omega^2 r^2` with
      :math:`\hbar\omega = 41A^{-1/3}` MeV; levels :math:`(N + 3/2)\hbar\omega`
      with :math:`N = 2(n-1) + \ell \le` ``l_max``, which close shells at
      2, 8, 20, 40, 70, 112.
    - ``"woods_saxon"``: :math:`V = -V_0 f(r)`,
      :math:`f = 1/(1 + e^{(r-R)/a})`, :math:`R = r_0A^{1/3}`, with the
      Thomas-form spin-orbit term
      :math:`V_{\ell s} = \lambda V_0 r_0^2\,\frac{1}{r}\frac{df}{dr}`
      (Bohr and Mottelson, *Nuclear Structure* vol. 1, eq. 2-182). The
      surface-peaked, attractive :math:`\ell\cdot s` force lowers
      :math:`j = \ell + 1/2` and moves the closures to 2, 8, 20, 28, 50,
      82, 126 (Krane section 5.1). Only bound levels (:math:`E < 0`) are
      returned.

    Parameters
    ----------
    A : int
        Mass number, which sets the size of the well.
    well : {"woods_saxon", "oscillator"}, default="woods_saxon"
    spin_orbit : bool, optional
        Include the spin-orbit term. Defaults to True for the Woods-Saxon
        well; the oscillator has no surface for it to act on, and asking
        for it there raises.
    Z : int, default=0
        Proton number of the nucleus, for a proton. The well is deepened
        by the symmetry term :math:`33(N-Z)/A` MeV (Bohr and Mottelson,
        eq. 2-182) and the Coulomb potential of the other :math:`Z-1`
        protons, a uniformly charged sphere of radius :math:`R`, is added.
        Leave at 0 for a neutron.
    l_max : int, default=7
        Largest orbital angular momentum (and, for the oscillator, the
        largest major shell :math:`N`) included.
    V0, r0, a : float, optional
        Woods-Saxon depth (MeV), radius parameter (fm) and diffuseness (fm).
    lambda_so : float, default=0.44
        Spin-orbit strength :math:`\lambda` relative to :math:`V_0`.
    n_grid : int, default=500
        Radial grid points.

    Returns
    -------
    list of ShellLevel
        Levels sorted by energy.

    Raises
    ------
    ValueError
        If ``well`` is unknown or ``spin_orbit=True`` with the oscillator.

    Examples
    --------
    >>> levels = shell_model_levels(17)
    >>> [lv.label for lv in levels[:4]]
    ['1s1/2', '1p3/2', '1p1/2', '1d5/2']
    """
    if well not in ("woods_saxon", "oscillator"):
        raise ValueError("well must be 'woods_saxon' or 'oscillator'")
    if spin_orbit is None:
        spin_orbit = well == "woods_saxon"
    if spin_orbit and well == "oscillator":
        raise ValueError("the spin-orbit term needs the Woods-Saxon surface; use well='woods_saxon'")
    from physicskit.quantum.core.eigensolvers import NumerovSolver

    R = r0 * A ** (1 / 3)
    hw = 41.0 * A ** (-1 / 3)
    if well == "oscillator":
        b = HBARC / np.sqrt(M_NUCLEON * hw)  # oscillator length
        r_max = b * (np.sqrt(2 * l_max + 3) + 5)
    else:
        r_max = R + 12 * a / 0.65 + 4
    r = np.linspace(0.0, r_max, n_grid)
    rr = r[1:]  # r = 0 is the u(0) = 0 boundary and never enters the matrix

    if well == "oscillator":
        V_central = 0.5 * M_NUCLEON * (hw / HBARC) ** 2 * rr**2
        V_so = np.zeros_like(rr)
    else:
        f = 1.0 / (1.0 + np.exp((rr - R) / a))
        if Z:  # protons see a deeper well: the symmetry term (Bohr-Mottelson eq. 2-182)
            V0 = V0 + 33.0 * (A - 2 * Z) / A
        V_central = -V0 * f
        V_so = lambda_so * V0 * r0**2 * (-f * (1 - f) / a) / rr if spin_orbit else np.zeros_like(rr)
    if Z:  # the other Z - 1 protons, a uniformly charged sphere of radius R
        Zc = Z - 1
        V_central = V_central + np.where(rr < R, Zc * E2 / (2 * R) * (3 - (rr / R) ** 2), Zc * E2 / rr)

    levels = []
    for l in range(l_max + 1):
        js = [l + 0.5, l - 0.5] if (spin_orbit and l > 0) else [l + 0.5]
        for j in js:
            ls = (j * (j + 1) - l * (l + 1) - 0.75) / 2 if spin_orbit else 0.0
            V = np.empty_like(r)
            V[0] = 0.0
            V[1:] = V_central + ls * V_so + HBARC**2 * l * (l + 1) / (2 * M_NUCLEON * rr**2)
            n_states = (l_max - l) // 2 + 1 if well == "oscillator" else 8
            energies = NumerovSolver(r, V, hbar=HBARC, m=M_NUCLEON).solve(n_states).energies
            for k, E in enumerate(energies):
                if well == "woods_saxon" and E >= 0:
                    break
                if spin_orbit:
                    levels.append(ShellLevel(k + 1, l, j, float(E)))
                else:  # both j = l +- 1/2 are degenerate: one level of 2(2l+1) nucleons
                    levels.extend(ShellLevel(k + 1, l, jj, float(E)) for jj in ([l + 0.5, l - 0.5] if l else [0.5]))
    levels.sort(key=lambda lv: (lv.energy, -lv.j))
    return levels


def shell_closures(levels: list[ShellLevel], A: int, min_gap: float = 0.3) -> list[int]:
    r"""Nucleon numbers at which a shell closes: the magic numbers.

    A shell closes after a level when the next one is more than
    ``min_gap`` times the major-shell spacing :math:`\hbar\omega = 41A^{-1/3}`
    MeV above it. The gaps scale differently with :math:`A` from shell to
    shell, so which closures pass the threshold depends on ``A`` and
    ``min_gap``: the default was tuned for medium-heavy nuclei
    (:math:`A \approx 100`-150), and a light nucleus shows extra subshell
    gaps while a heavy one can lose the weak closure at 28.

    Parameters
    ----------
    levels : list of ShellLevel
        From :func:`shell_model_levels`.
    A : int
        Mass number the levels were computed for.
    min_gap : float, default=0.3
        Smallest gap counted as a closure, in units of :math:`\hbar\omega`.

    Returns
    -------
    list of int
        Cumulative occupation :math:`\sum(2j+1)` at each closure.

    Examples
    --------
    >>> shell_closures(shell_model_levels(100, well="oscillator"), 100)[:4]
    [2, 8, 20, 40]
    """
    threshold = min_gap * 41.0 * A ** (-1 / 3)
    closures, filled = [], 0
    for lower, upper in zip(levels[:-1], levels[1:]):
        filled += lower.degeneracy
        if upper.energy - lower.energy > threshold:
            closures.append(filled)
    return closures


def last_nucleon_spin_parity(levels: list[ShellLevel], n_nucleons: int) -> str:
    r"""Ground-state :math:`j^\pi` given by the last nucleon of an odd-:math:`A` nucleus.

    Filling the levels in order of energy with :math:`2j+1` nucleons each,
    the paired nucleons couple to zero and the odd one sets the spin and
    parity of the nucleus (the extreme single-particle model, Krane
    section 5.1).

    Parameters
    ----------
    levels : list of ShellLevel
        From :func:`shell_model_levels`.
    n_nucleons : int
        Number of nucleons of the odd kind (neutrons for oxygen-17).

    Returns
    -------
    str
        E.g. ``"5/2+"``.

    Raises
    ------
    ValueError
        If ``n_nucleons < 1``, if the levels hold fewer than ``n_nucleons``
        nucleons, or if the last nucleon's level is degenerate with its
        spin-orbit partner (levels computed without spin-orbit), so that
        :math:`j` is undetermined.

    Examples
    --------
    >>> last_nucleon_spin_parity(shell_model_levels(17), 9)  # oxygen-17
    '5/2+'
    """
    if n_nucleons < 1:
        raise ValueError("n_nucleons must be at least 1")
    filled = 0
    for lv in levels:
        filled += lv.degeneracy
        if filled >= n_nucleons:
            if any(o.n == lv.n and o.l == lv.l and o.j != lv.j and o.energy == lv.energy for o in levels):
                raise ValueError(f"j is undetermined: the {lv.label} level is degenerate with its spin-orbit partner")
            return f"{int(round(2 * lv.j))}/2{lv.parity}"
    raise ValueError(f"the levels hold only {filled} nucleons; raise l_max")


# --- alpha decay --------------------------------------------------------------


def gamow_factor(Z, Q, z: int = 2, mass: float = M_ALPHA, radius: float = 0.0):
    r"""WKB Gamow factor :math:`G` for tunnelling through a Coulomb barrier.

    The transmission probability is :math:`e^{-2G}` with

    .. math::

        G = \sqrt{\frac{2mc^2}{Q}}\;zZ\alpha
        \left[\arccos\sqrt{x} - \sqrt{x(1-x)}\right],
        \qquad x = \frac{a}{b} = \frac{aQ}{zZ\alpha\hbar c},

    the WKB integral from the nuclear radius :math:`a` to the outer
    turning point :math:`b` (Krane eq. 8.17). For a point nucleus
    (:math:`a = 0`) it is :math:`G = \pi\eta`, with the Sommerfeld
    parameter :math:`\eta = zZ\alpha\sqrt{mc^2/2Q}`.

    Parameters
    ----------
    Z : int or array_like
        Charge number of the nucleus left behind (the daughter, for alpha decay).
    Q : float or array_like
        Kinetic energy of relative motion, in MeV.
    z : int, default=2
        Charge number of the tunnelling particle.
    mass : float, default=M_ALPHA
        Reduced mass of the pair, in MeV.
    radius : float, default=0.0
        Inner turning point :math:`a`, in fm.

    Returns
    -------
    float or ndarray

    Raises
    ------
    ValueError
        If ``Q`` is not positive, or ``radius`` is at or beyond the outer
        turning point.

    Examples
    --------
    >>> round(float(gamow_factor(90, 4.27, radius=9.3)), 1)
    44.4
    """
    Q = np.asarray(Q, dtype=float)
    if np.any(Q <= 0):
        raise ValueError("Q must be positive")
    x = radius * Q / (z * np.asarray(Z) * E2)
    if np.any(x >= 1):
        raise ValueError("radius must be inside the outer turning point zZ e^2 / Q")
    G = np.sqrt(2 * mass / Q) * z * np.asarray(Z) * ALPHA_FS * (np.arccos(np.sqrt(x)) - np.sqrt(x * (1 - x)))
    return G if G.ndim else float(G)


def alpha_half_life(Z, A, Q, r0: float = 1.2, V0: float = 35.0):
    r"""Alpha-decay half-life from the Gamow-Gurney-Condon tunnelling model.

    :math:`\lambda = f\,e^{-2G}`, with :math:`G` from
    :func:`gamow_factor` for the daughter charge :math:`Z-2`, the
    alpha-daughter reduced mass, and the touching-spheres radius
    :math:`a = r_0[(A-4)^{1/3} + 4^{1/3}]`. The assault frequency
    :math:`f = v/2a` uses the alpha's speed inside a well of depth
    :math:`V_0`, :math:`\tfrac12 mv^2 = Q + V_0` (Krane section 8.4).
    The model reaches the measured half-lives to within one or two
    orders of magnitude over a range of more than twenty.

    Parameters
    ----------
    Z, A : int
        Proton and mass numbers of the parent.
    Q : float or array_like
        Alpha-decay Q value, in MeV.
    r0 : float, default=1.2
        Radius parameter, in fm.
    V0 : float, default=35.0
        Depth of the nuclear well felt by the alpha, in MeV.

    Returns
    -------
    float or ndarray
        Half-life, in seconds.

    Examples
    --------
    >>> t = alpha_half_life(92, 238, 4.2697)
    >>> 1e8 < t / 3.156e7 < 1e11  # uranium-238: measured 4.46e9 years
    True
    """
    M_d = (A - 4) * AMU
    mu = M_ALPHA * M_d / (M_ALPHA + M_d)
    a = r0 * ((A - 4) ** (1 / 3) + 4 ** (1 / 3))
    Q = np.asarray(Q, dtype=float)
    f = np.sqrt(2 * (Q + V0) / M_ALPHA) * _C_FM_PER_S / (2 * a)
    lam = f * np.exp(-2 * gamow_factor(Z - 2, Q, mass=mu, radius=a))
    t = np.log(2) / lam
    return t if np.ndim(t) else float(t)


def geiger_nuttall_fit(Z, Q, half_life):
    r"""Fit of the Geiger-Nuttall law, :math:`\log_{10} t_{1/2} = a\,Z/\sqrt{Q} + b`.

    Geiger and Nuttall (1911) found the logarithm of an alpha emitter's
    decay constant linear in the logarithm of the alpha's range; in the
    form it took once tunnelling explained it, :math:`\log_{10} t_{1/2}`
    is linear in :math:`Z/\sqrt{Q}`, the large-barrier limit of
    :math:`2G/\ln 10`.

    Parameters
    ----------
    Z : array_like
        Charge numbers (the same convention for every point).
    Q : array_like
        Q values, in MeV.
    half_life : array_like
        Half-lives, in any one unit.

    Returns
    -------
    slope, intercept, r : float
        The least-squares line and its Pearson correlation coefficient.

    Examples
    --------
    >>> Q = [4.27, 4.86, 5.41]  # uranium-238, -234, -232
    >>> t = [4.46e9, 2.46e5, 68.9]  # years
    >>> slope, intercept, r = geiger_nuttall_fit([90, 90, 90], Q, t)
    >>> r > 0.99
    True
    """
    x = np.asarray(Z, dtype=float) / np.sqrt(np.asarray(Q, dtype=float))
    y = np.log10(np.asarray(half_life, dtype=float))
    slope, intercept = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    return float(slope), float(intercept), float(r)
