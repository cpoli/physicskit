"""Faraday induction: Neumann's mutual inductance, motional emf, and the RL transient.

Faraday's law (1831) says a changing magnetic flux through a circuit
drives an emf around it,

.. math::

    \\mathcal E = -\\frac{d\\Phi}{dt}.

When the flux comes from a current :math:`I_1` in a second circuit,
:math:`\\Phi_2 = M I_1`, and Neumann (1845) showed that the mutual
inductance :math:`M` is a purely geometric double line integral,

.. math::

    M = \\frac{\\mu_0}{4\\pi}\\oint\\oint
    \\frac{d\\boldsymbol\\ell_1\\cdot d\\boldsymbol\\ell_2}{|\\mathbf r_1 - \\mathbf r_2|}

(Griffiths, *Introduction to Electrodynamics*, 4th ed., eq. 7.23; Jackson,
*Classical Electrodynamics*, 3rd ed., §5.17). :func:`mutual_inductance`
evaluates it over the polylines that
:func:`~physicskit.fields.magnetostatics.circular_loop_path` and
:func:`~physicskit.fields.magnetostatics.solenoid_path` build, and
:func:`coaxial_loops_mutual_inductance` is Maxwell's elliptic-integral
closed form for two coaxial circles. :func:`motional_emf` is the flux rule
seen from a moving wire, :math:`\\mathcal E = \\oint (\\mathbf v\\times\\mathbf B)
\\cdot d\\boldsymbol\\ell`, and :func:`rl_transient` the current that
self-induction lets through a series RL circuit. Units are SI.
"""

from __future__ import annotations

import numpy as np
import scipy.special
from numba import njit

from physicskit.fields.electrodynamics import MU0

__all__ = [
    "mutual_inductance",
    "coaxial_loops_mutual_inductance",
    "motional_emf",
    "rl_transient",
]


def _as_path(path, name: str) -> np.ndarray:
    verts = np.ascontiguousarray(path, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 2:
        raise ValueError(f"{name} must have shape (n_vertices >= 2, 3)")
    return verts


@njit(cache=True)
def _neumann_sum(a1, d1, a2, d2, nodes, weights):
    # sum over segment pairs of (dl1 . dl2) * <1/r>, with <1/r> the
    # tensor-product Gauss-Legendre average over both segments.
    total = 0.0
    nq = nodes.shape[0]
    for i in range(a1.shape[0]):
        for j in range(a2.shape[0]):
            dot = d1[i, 0] * d2[j, 0] + d1[i, 1] * d2[j, 1] + d1[i, 2] * d2[j, 2]
            if dot == 0.0:
                continue
            inv = 0.0
            for p in range(nq):
                x1 = a1[i, 0] + nodes[p] * d1[i, 0]
                y1 = a1[i, 1] + nodes[p] * d1[i, 1]
                z1 = a1[i, 2] + nodes[p] * d1[i, 2]
                for q in range(nq):
                    dx = x1 - a2[j, 0] - nodes[q] * d2[j, 0]
                    dy = y1 - a2[j, 1] - nodes[q] * d2[j, 1]
                    dz = z1 - a2[j, 2] - nodes[q] * d2[j, 2]
                    inv += weights[p] * weights[q] / np.sqrt(dx * dx + dy * dy + dz * dz)
            total += dot * inv
    return total


def mutual_inductance(path1, path2, mu: float = MU0, n_quad: int = 2) -> float:
    """Mutual inductance of two polyline circuits by Neumann's formula.

    .. math::

        M = \\frac{\\mu}{4\\pi}\\oint\\oint
        \\frac{d\\boldsymbol\\ell_1\\cdot d\\boldsymbol\\ell_2}{|\\mathbf r_1 - \\mathbf r_2|}

    (F. E. Neumann 1845; Griffiths eq. 7.23). Each pair of straight
    segments contributes :math:`\\mathbf s_1\\cdot\\mathbf s_2\\,\\langle 1/r\\rangle`,
    with the mean inverse distance taken by ``n_quad``-point Gauss-Legendre
    quadrature along both segments. The result is symmetric,
    :math:`M_{12} = M_{21}`. The circuits must not touch: the integrand is
    singular where they do, which is why a wire's self-inductance depends
    on its thickness and is not given by this formula.

    Parameters
    ----------
    path1, path2 : array_like, shape (n_vertices, 3)
        Circuit vertices in meters, in the direction of current flow. Close
        a loop by repeating its first vertex, as
        :func:`~physicskit.fields.magnetostatics.circular_loop_path` does.
    mu : float, default=MU0
        Permeability of the medium.
    n_quad : int, default=2
        Gauss-Legendre points per segment.

    Returns
    -------
    float
        Mutual inductance in henries.

    Examples
    --------
    Two coaxial loops far apart couple like two magnetic dipoles,
    :math:`M = \\mu_0\\pi a^2 b^2/(2d^3)`:

    >>> from physicskit.fields.magnetostatics import circular_loop_path
    >>> M = mutual_inductance(circular_loop_path(0.01, 256), circular_loop_path(0.01, 256, center=(0, 0, 1)))
    >>> round(float(M / (MU0 * np.pi * 0.01**4 / 2)), 2)
    1.0
    """
    v1 = _as_path(path1, "path1")
    v2 = _as_path(path2, "path2")
    x, w = np.polynomial.legendre.leggauss(int(n_quad))
    nodes = 0.5 * (x + 1.0)
    weights = 0.5 * w
    d1 = np.ascontiguousarray(np.diff(v1, axis=0))
    d2 = np.ascontiguousarray(np.diff(v2, axis=0))
    total = _neumann_sum(np.ascontiguousarray(v1[:-1]), d1, np.ascontiguousarray(v2[:-1]), d2, nodes, weights)
    return float(mu / (4.0 * np.pi) * total)


def coaxial_loops_mutual_inductance(a: float, b: float, d, mu: float = MU0) -> np.ndarray:
    """Maxwell's closed form for the mutual inductance of two coaxial circles.

    .. math::

        M = \\mu\\sqrt{ab}\\left[\\left(\\frac 2k - k\\right)K(k) - \\frac 2k E(k)\\right],
        \\qquad k^2 = \\frac{4ab}{(a+b)^2 + d^2},

    with :math:`K` and :math:`E` the complete elliptic integrals of the
    first and second kind (J. C. Maxwell, *A Treatise on Electricity and
    Magnetism*, 1873, vol. 2, §701; Jackson Problem 5.33; W. R. Smythe,
    *Static and Dynamic Electricity*, 3rd ed., §8.07). For :math:`d \\gg a, b`
    it tends to :math:`\\mu\\pi a^2 b^2/(2d^3)`.

    Parameters
    ----------
    a, b : float
        Loop radii in meters.
    d : array_like
        Axial separation of the loop planes, in meters.
    mu : float, default=MU0
        Permeability of the medium.

    Returns
    -------
    ndarray
        Mutual inductance in henries.

    Examples
    --------
    >>> round(float(coaxial_loops_mutual_inductance(0.1, 0.1, 0.1) * 1e9), 2)  # nH
    49.41
    """
    d = np.asarray(d, dtype=np.float64)
    k2 = 4.0 * a * b / ((a + b) ** 2 + d**2)
    k = np.sqrt(k2)
    # scipy's ellipk/ellipe take the parameter m = k^2.
    K = scipy.special.ellipk(k2)
    E = scipy.special.ellipe(k2)
    return mu * np.sqrt(a * b) * ((2.0 / k - k) * K - 2.0 / k * E)


def motional_emf(path, velocities, B) -> float:
    """Motional emf around a moving wire, :math:`\\oint(\\mathbf v\\times\\mathbf B)\\cdot d\\boldsymbol\\ell`.

    The magnetic force on the charges in a moving wire pushes them along
    it; integrated around a closed circuit this equals :math:`-d\\Phi/dt`,
    Faraday's flux rule (Griffiths §7.1.3, eq. 7.13). Each segment
    contributes :math:`(\\mathbf v\\times\\mathbf B)\\cdot\\mathbf s` evaluated
    at its midpoint, with velocity and field averaged from its two
    vertices. For an open wire (a sliding bar) the result is the emf
    between its ends.

    Parameters
    ----------
    path : array_like, shape (n_vertices, 3)
        Wire vertices in meters, in the direction the emf is measured.
    velocities : array_like, shape (n_vertices, 3)
        Velocity of each vertex in m/s.
    B : array_like, shape (3,) or (n_vertices, 3)
        A uniform magnetic field, or its value at each vertex, in tesla.

    Returns
    -------
    float
        Emf in volts.

    Examples
    --------
    A 1 m bar moving at 1 m/s across a 1 T field:

    >>> motional_emf([[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 0, 0]], [0, 0, 1])
    -1.0
    """
    verts = _as_path(path, "path")
    v = np.asarray(velocities, dtype=np.float64)
    if v.shape != verts.shape:
        raise ValueError(f"velocities shape {v.shape} does not match path shape {verts.shape}")
    Bv = np.broadcast_to(np.asarray(B, dtype=np.float64), verts.shape)
    v_mid = 0.5 * (v[1:] + v[:-1])
    B_mid = 0.5 * (Bv[1:] + Bv[:-1])
    return float(np.sum(np.cross(v_mid, B_mid) * np.diff(verts, axis=0)))


def rl_transient(V: float, R: float, L: float, t, i0: float = 0.0) -> np.ndarray:
    """Current in a series RL circuit after a constant voltage is switched on at ``t = 0``.

    Solves :math:`L\\,di/dt + R i = V` with :math:`i(0) = i_0`:

    .. math::

        i(t) = \\frac VR + \\left(i_0 - \\frac VR\\right) e^{-t/\\tau},
        \\qquad \\tau = L/R

    (Griffiths Example 7.11). The back emf :math:`-L\\,di/dt` of
    self-induction is what keeps the current from jumping.

    Parameters
    ----------
    V : float
        Source voltage in volts (0 for a free decay).
    R : float
        Resistance in ohms.
    L : float
        Inductance in henries.
    t : array_like
        Times in seconds, ``t >= 0``.
    i0 : float, default=0.0
        Current at ``t = 0``, in amperes.

    Returns
    -------
    ndarray
        Current in amperes.

    Examples
    --------
    >>> round(float(rl_transient(1.0, 1.0, 1.0, 1.0)), 6)  # 1 - 1/e
    0.632121
    """
    t = np.asarray(t, dtype=np.float64)
    i_inf = V / R
    return i_inf + (i0 - i_inf) * np.exp(-R * t / L)
