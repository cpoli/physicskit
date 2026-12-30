r"""The Lieb-Liniger gas: bosons on a line with a contact interaction, solved exactly.

Lieb and Liniger (1963) solved :math:`N` bosons on a ring of length
:math:`L` with the Hamiltonian (units :math:`\hbar = 2m = 1`)

.. math::

    H = -\sum_{j=1}^{N} \frac{\partial^2}{\partial x_j^2}
        + 2c \sum_{i<j} \delta(x_i - x_j),

by Bethe's ansatz. For periodic boundary conditions the rapidities
:math:`k_j` obey the Bethe equations

.. math::

    L k_j = 2\pi I_j - 2\sum_{l\ne j}\arctan\frac{k_j - k_l}{c},
    \qquad E = \sum_j k_j^2,

with :math:`I_j` the integers (odd :math:`N`) or half-integers (even
:math:`N`) :math:`-\tfrac{N-1}{2},\dots,\tfrac{N-1}{2}` for the ground state.
In the thermodynamic limit at density :math:`n = N/L` everything depends on
the single coupling :math:`\gamma = c/n`. With rapidities rescaled to the
Fermi rapidity, :math:`x = k/q`, and :math:`\lambda = c/q`, the density of
rapidities obeys Lieb's integral equation

.. math::

    g(x) = \frac{1}{2\pi} + \frac{1}{\pi}\int_{-1}^{1}
        \frac{\lambda\, g(y)}{\lambda^2 + (x - y)^2}\,dy,

and then

.. math::

    \gamma = \frac{\lambda}{\int g\,dx}, \qquad
    e(\gamma) = \frac{E}{N n^2} = \frac{\gamma^3}{\lambda^3}\int_{-1}^{1} x^2 g(x)\,dx

(Lieb and Liniger 1963, Eqs. 3.18-3.20 in rescaled form). As
:math:`\gamma\to\infty` the bosons cannot pass each other and become the
Tonks-Girardeau gas, with the free-fermion energy :math:`e = \pi^2/3`
(Girardeau 1960). As :math:`\gamma\to0`, :math:`e \approx \gamma -
4\gamma^{3/2}/(3\pi)`, Bogoliubov's weakly interacting gas.

References
----------
E. H. Lieb and W. Liniger, "Exact Analysis of an Interacting Bose Gas. I.
The General Solution and the Ground State," Phys. Rev. 130, 1605-1616 (1963).
M. Girardeau, "Relationship between Systems of Impenetrable Bosons and
Fermions in One Dimension," J. Math. Phys. 1, 516-523 (1960).
D. M. Gangardt and G. V. Shlyapnikov, "Stability and Phase Coherence of
Trapped 1D Bose Gases," Phys. Rev. Lett. 90, 010401 (2003) (local pair
correlation :math:`g_2(0) = e'(\gamma)`).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

__all__ = [
    "lieb_liniger_rapidity_density",
    "lieb_liniger_coupling",
    "lieb_liniger_energy",
    "lieb_liniger_pair_correlation",
    "lieb_liniger_weak_coupling_energy",
    "lieb_liniger_strong_coupling_energy",
    "tonks_girardeau_energy",
    "lieb_liniger_bethe_rapidities",
]


def lieb_liniger_rapidity_density(lam: float, n_nodes: int = 400) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Solve Lieb's integral equation for the ground-state density of rapidities.

    Nyström method on Gauss-Legendre nodes, with the integral of the
    Lorentzian kernel subtracted and added back in closed form, so that the
    solution stays accurate when :math:`\lambda` is much smaller than the
    node spacing.

    Parameters
    ----------
    lam : float
        :math:`\lambda = c/q`, the coupling in units of the Fermi rapidity
        :math:`q`. Must be positive.
    n_nodes : int, default=400
        Number of Gauss-Legendre nodes on :math:`[-1, 1]`.

    Returns
    -------
    x, w, g : ndarray
        Nodes :math:`x = k/q`, quadrature weights, and :math:`g(x)`.

    Examples
    --------
    In the Tonks-Girardeau limit the rapidities fill a flat Fermi sea:

    >>> x, w, g = lieb_liniger_rapidity_density(1e6, 50)
    >>> bool(np.allclose(g, 1 / (2 * np.pi), atol=1e-6))
    True
    """
    if lam <= 0:
        raise ValueError("lam must be positive")
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    A = lam / (np.pi * (lam**2 + (x[:, None] - x[None, :]) ** 2)) * w[None, :]
    exact_row = (np.arctan((1 - x) / lam) + np.arctan((1 + x) / lam)) / np.pi
    A[np.diag_indices(n_nodes)] += exact_row - A.sum(axis=1)
    g = np.linalg.solve(np.eye(n_nodes) - A, np.full(n_nodes, 1 / (2 * np.pi)))
    return x, w, g


def _gamma_and_energy(lam: float, n_nodes: int) -> tuple[float, float]:
    x, w, g = lieb_liniger_rapidity_density(lam, n_nodes)
    gamma = lam / float(w @ g)
    return gamma, gamma**3 / lam**3 * float(w @ (g * x**2))


def lieb_liniger_coupling(gamma: float, n_nodes: int = 400) -> float:
    r"""The rescaled coupling :math:`\lambda = c/q` that gives a coupling :math:`\gamma`.

    :math:`\gamma(\lambda) = \lambda/\int g` increases monotonically from
    :math:`4\lambda^2` (weak coupling) to :math:`\lambda` (strong coupling),
    so it is inverted by bracketing in :math:`\ln\lambda`.

    Parameters
    ----------
    gamma : float
        Dimensionless coupling :math:`\gamma = c/n`, in :math:`[10^{-3}, 10^{5}]`.
    n_nodes : int, default=400
        Quadrature nodes, see :func:`lieb_liniger_rapidity_density`.

    Returns
    -------
    float
        :math:`\lambda`.

    Examples
    --------
    Weak coupling gives :math:`\lambda \approx \sqrt{\gamma}/2`:

    >>> round(lieb_liniger_coupling(1e-3) / (1e-3**0.5 / 2), 1)
    1.0
    """
    if not 1e-3 <= gamma <= 1e5:
        raise ValueError("gamma must lie in [1e-3, 1e5]")
    log_gamma = np.log(gamma)
    t = brentq(
        lambda t: np.log(_gamma_and_energy(np.exp(t), n_nodes)[0]) - log_gamma,
        np.log(1e-2),
        np.log(2e5),
        xtol=1e-14,
    )
    return float(np.exp(t))


def lieb_liniger_energy(gamma: float, n_nodes: int = 400) -> float:
    r"""Ground-state energy :math:`e(\gamma) = E/(N n^2)` of the Lieb-Liniger gas.

    The energy per unit length is :math:`n^3 e(\gamma)` in units
    :math:`\hbar = 2m = 1`.

    Parameters
    ----------
    gamma : float
        Dimensionless coupling :math:`\gamma = c/n`, in :math:`[10^{-3}, 10^{5}]`.
    n_nodes : int, default=400
        Quadrature nodes, see :func:`lieb_liniger_rapidity_density`.

    Returns
    -------
    float
        :math:`e(\gamma)`.

    Examples
    --------
    >>> round(lieb_liniger_energy(1.0), 5)
    0.63915
    >>> round(lieb_liniger_energy(1e4) / (np.pi**2 / 3), 4)
    0.9996
    """
    return _gamma_and_energy(lieb_liniger_coupling(gamma, n_nodes), n_nodes)[1]


def lieb_liniger_pair_correlation(gamma: float, n_nodes: int = 400) -> float:
    r"""Local pair correlation :math:`g_2(0) = \langle\psi^{\dagger2}\psi^2\rangle/n^2`.

    By the Hellmann-Feynman theorem :math:`g_2(0) = de/d\gamma`
    (Gangardt and Shlyapnikov 2003), evaluated here by a central difference.
    It tends to 1 (an uncorrelated condensate) as :math:`\gamma\to0` and to
    :math:`4\pi^2/(3\gamma^2)` as the bosons fermionize.

    Parameters
    ----------
    gamma : float
        Dimensionless coupling, in :math:`[1.01\times10^{-3}, 0.99\times10^{5}]`.
    n_nodes : int, default=400
        Quadrature nodes, see :func:`lieb_liniger_rapidity_density`.

    Returns
    -------
    float
        :math:`g_2(0)`.

    Examples
    --------
    >>> round(lieb_liniger_pair_correlation(1e4) / (4 * np.pi**2 / 3e8), 2)
    1.0
    """
    h = 1e-3 * gamma
    return (lieb_liniger_energy(gamma + h, n_nodes) - lieb_liniger_energy(gamma - h, n_nodes)) / (2 * h)


def lieb_liniger_weak_coupling_energy(gamma: float | np.ndarray) -> np.ndarray:
    r"""Bogoliubov weak-coupling expansion :math:`e \approx \gamma - \frac{4}{3\pi}\gamma^{3/2}`.

    The next term, :math:`(\tfrac16 - \tfrac1{\pi^2})\gamma^2`, is included;
    it is the leading beyond-Bogoliubov correction (Takahashi 1975;
    Tracy and Widom 2016).

    Parameters
    ----------
    gamma : float or array_like
        Dimensionless coupling.

    Returns
    -------
    float or ndarray
        Approximate :math:`e(\gamma)`.

    Examples
    --------
    >>> round(float(lieb_liniger_weak_coupling_energy(0.01)), 6)
    0.009582
    """
    g = np.asarray(gamma, dtype=float)
    return g - 4 / (3 * np.pi) * g**1.5 + (1 / 6 - 1 / np.pi**2) * g**2


def lieb_liniger_strong_coupling_energy(gamma: float | np.ndarray) -> np.ndarray:
    r"""Strong-coupling expansion of :math:`e(\gamma)` about the Tonks-Girardeau limit.

    .. math::

        e \approx \frac{\pi^2}{3}\left[1 - \frac{4}{\gamma} + \frac{12}{\gamma^2}
        + \frac{32}{\gamma^3}\left(\frac{\pi^2}{15} - 1\right)\right].

    The first two terms follow from replacing :math:`L` by the free length
    :math:`L - 2N/c` in the free-fermion energy (Lieb and Liniger 1963).

    Parameters
    ----------
    gamma : float or array_like
        Dimensionless coupling.

    Returns
    -------
    float or ndarray
        Approximate :math:`e(\gamma)`.

    Examples
    --------
    >>> round(float(lieb_liniger_strong_coupling_energy(1e8)), 6)
    3.289868
    """
    g = np.asarray(gamma, dtype=float)
    return np.pi**2 / 3 * (1 - 4 / g + 12 / g**2 + 32 / g**3 * (np.pi**2 / 15 - 1))


def tonks_girardeau_energy(n_particles: int | None = None) -> float:
    r"""Ground-state energy :math:`E/(N n^2)` of impenetrable bosons (:math:`c\to\infty`).

    Girardeau's mapping makes the impenetrable Bose gas a free Fermi gas, so
    on a ring the rapidities are :math:`k_j = 2\pi I_j/L` and

    .. math::

        \frac{E}{N n^2} = \frac{\pi^2}{3}\left(1 - \frac{1}{N^2}\right)
        \xrightarrow{N\to\infty} \frac{\pi^2}{3}.

    Parameters
    ----------
    n_particles : int, optional
        :math:`N`. Omit for the thermodynamic limit.

    Returns
    -------
    float

    Examples
    --------
    >>> round(tonks_girardeau_energy(), 6)
    3.289868
    >>> round(tonks_girardeau_energy(1), 12)
    0.0
    """
    if n_particles is None:
        return float(np.pi**2 / 3)
    if n_particles < 1:
        raise ValueError("n_particles must be at least 1")
    return float(np.pi**2 / 3 * (1 - 1 / n_particles**2))


def lieb_liniger_bethe_rapidities(n_particles: int, length: float, c: float, tol: float = 1e-13) -> np.ndarray:
    r"""Ground-state rapidities of :math:`N` bosons on a ring from the Bethe equations.

    Solves :math:`L k_j + 2\sum_{l\ne j}\arctan\frac{k_j-k_l}{c} = 2\pi I_j`
    by damped Newton iteration from the free-fermion rapidities. The
    left-hand side is the gradient of Yang and Yang's convex action, so the
    Jacobian is positive definite and the root is unique.

    Parameters
    ----------
    n_particles : int
        :math:`N \ge 1`.
    length : float
        Ring length :math:`L`.
    c : float
        Contact coupling, :math:`c > 0`.
    tol : float, default=1e-13
        Convergence tolerance on the residual.

    Returns
    -------
    ndarray
        Sorted rapidities; the energy is ``np.sum(k**2)`` and the momentum
        ``np.sum(k) = 0``.

    Examples
    --------
    Two bosons: :math:`k_{1,2} = \pm k` with :math:`kL = \pi - 2\arctan(2k/c)`.

    >>> k = lieb_liniger_bethe_rapidities(2, 10.0, 1.0)
    >>> bool(abs(k[1] * 10 - np.pi + 2 * np.arctan(2 * k[1])) < 1e-12)
    True
    """
    if n_particles < 1 or length <= 0 or c <= 0:
        raise ValueError("need n_particles >= 1, length > 0 and c > 0")
    I = np.arange(n_particles) - (n_particles - 1) / 2
    k = 2 * np.pi * I / length

    def residual(k: np.ndarray) -> np.ndarray:
        return length * k + 2 * np.arctan((k[:, None] - k[None, :]) / c).sum(axis=1) - 2 * np.pi * I

    F = residual(k)
    for _ in range(200):
        if np.max(np.abs(F)) < tol * max(1.0, length):
            break
        kern = 2 * c / (c**2 + (k[:, None] - k[None, :]) ** 2)
        J = -kern
        J[np.diag_indices(n_particles)] = length + kern.sum(axis=1) - 2 / c
        step = np.linalg.solve(J, F)
        t = 1.0
        while True:
            F_new = residual(k - t * step)
            if np.linalg.norm(F_new) < np.linalg.norm(F) or t < 1e-6:
                break
            t /= 2
        k, F = k - t * step, F_new
    else:
        raise RuntimeError("Bethe equations did not converge")
    return np.sort(k)
