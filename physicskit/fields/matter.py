"""Fields in matter: linear dielectrics, bound charge, and magnetized bodies.

In a linear dielectric the free charge :math:`\\rho_f` alone sources the
displacement :math:`\\mathbf D = \\varepsilon_0\\varepsilon_r\\mathbf E`, so the
potential obeys the variable-coefficient Poisson equation

.. math::

    \\nabla\\cdot\\left(\\varepsilon_r\\nabla\\phi\\right) = -\\rho_f/\\varepsilon_0

(Griffiths, *Introduction to Electrodynamics*, 4th ed., §4.3-4.4;
Jackson, *Classical Electrodynamics*, 3rd ed., §4.4).
:func:`solve_poisson_dielectric` relaxes it on a grid, and
:func:`bound_charge_density` recovers the polarization charge
:math:`\\rho_b = -\\nabla\\cdot\\mathbf P`, with
:math:`\\mathbf P = \\varepsilon_0(\\varepsilon_r - 1)\\mathbf E`, that the
dielectric's molecules contribute (Faraday's specific inductive capacity,
1837; Mossotti 1850, Clausius 1879). :func:`magnetized_body_field` is the
magnetic counterpart for a permanent magnetization :math:`\\mathbf M`,
solved through the magnetic scalar potential. Units are SI.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from physicskit.fields.electrodynamics import EPS0, MU0
from physicskit.fields.electrostatics import PoissonSolution, _spacings, solve_poisson_fft

__all__ = [
    "solve_poisson_dielectric",
    "bound_charge_density",
    "magnetized_body_field",
]


@njit(cache=True)
def _relax_dielectric(phi, src, fixed, wx, wy, wz, omega, tol, max_iter):
    # SOR on sum_faces w_face (phi_nb - phi) = -src, with w the face
    # permittivity over h^2; w[i] couples nodes i and i + 1 along its axis.
    nx, ny, nz = phi.shape
    scale = max(np.max(np.abs(phi)), 1e-300)
    for it in range(1, max_iter + 1):
        max_delta = 0.0
        max_phi = scale
        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    if fixed[i, j, k]:
                        continue
                    wxm, wxp = wx[i - 1, j, k], wx[i, j, k]
                    wym, wyp = wy[i, j - 1, k], wy[i, j, k]
                    wzm, wzp = wz[i, j, k - 1], wz[i, j, k]
                    gs = (
                        wxp * phi[i + 1, j, k]
                        + wxm * phi[i - 1, j, k]
                        + wyp * phi[i, j + 1, k]
                        + wym * phi[i, j - 1, k]
                        + wzp * phi[i, j, k + 1]
                        + wzm * phi[i, j, k - 1]
                        + src[i, j, k]
                    ) / (wxp + wxm + wyp + wym + wzp + wzm)
                    new = phi[i, j, k] + omega * (gs - phi[i, j, k])
                    delta = abs(new - phi[i, j, k])
                    if delta > max_delta:
                        max_delta = delta
                    phi[i, j, k] = new
                    if abs(new) > max_phi:
                        max_phi = abs(new)
        if max_delta <= tol * max_phi:
            return it, True
    return max_iter, False


def _face_weights(eps: np.ndarray, axis: int, h: float) -> np.ndarray:
    lo = np.take(eps, np.arange(eps.shape[axis] - 1), axis=axis)
    hi = np.take(eps, np.arange(1, eps.shape[axis]), axis=axis)
    return np.ascontiguousarray(2.0 * lo * hi / (lo + hi) / h**2)


def solve_poisson_dielectric(
    rho,
    eps_r,
    spacing,
    *,
    phi0=None,
    fixed=None,
    omega: float | None = None,
    tol: float = 1e-8,
    max_iter: int = 100_000,
) -> PoissonSolution:
    """Solve :math:`\\nabla\\cdot(\\varepsilon_r\\nabla\\phi) = -\\rho_f/\\varepsilon_0` by SOR on a 2D or 3D grid.

    Discretizes the flux form of Gauss's law for :math:`\\mathbf D`
    (Griffiths eq. 4.23 with :math:`\\mathbf D = \\varepsilon\\mathbf E`,
    eq. 4.32),

    .. math::

        \\sum_{\\text{faces}} \\frac{\\varepsilon_f}{h^2}\\,
        (\\phi_{\\text{nb}} - \\phi_{ij}) = -\\frac{\\rho_{ij}}{\\varepsilon_0},

    with each face permittivity the harmonic mean
    :math:`2\\varepsilon_a\\varepsilon_b/(\\varepsilon_a + \\varepsilon_b)` of
    its two nodes, which keeps the normal component of :math:`\\mathbf D`
    continuous across a dielectric interface (the series-resistor rule;
    Patankar, *Numerical Heat Transfer and Fluid Flow*, 1980, §4.2-3). For
    :math:`\\varepsilon_r \\equiv 1` it reduces to
    :func:`~physicskit.fields.electrostatics.solve_poisson`, whose boundary
    conventions it shares: the box faces and every ``fixed`` cell are
    Dirichlet cells held at ``phi0``.

    Parameters
    ----------
    rho : array_like, shape (nx, ny) or (nx, ny, nz)
        Free charge density in C/m^3.
    eps_r : array_like, same shape as ``rho``
        Relative permittivity at each node, positive.
    spacing : float or sequence of float
        Grid spacing in meters, one value or one per axis.
    phi0 : array_like, optional
        Initial guess and Dirichlet values. Defaults to zero.
    fixed : array_like of bool, optional
        Interior cells to hold at ``phi0`` (conductors).
    omega : float, optional
        Over-relaxation factor in ``(0, 2)``; defaults to
        ``2 / (1 + sin(pi / max(shape)))``.
    tol : float, default=1e-8
        Stop once the largest single-sweep update is below ``tol`` times the
        largest ``|phi|``.
    max_iter : int, default=100000
        Maximum number of sweeps.

    Returns
    -------
    PoissonSolution
        ``(phi, n_iter, converged)``.

    Examples
    --------
    A capacitor at 1 V with its gap half filled by an :math:`\\varepsilon_r = 3`
    slab: :math:`\\mathbf D` is continuous, so the field in the slab is a
    third of the field in the vacuum half, and the slab takes a quarter of
    the voltage.

    >>> n = 41
    >>> eps = np.ones((n, 5)); eps[:20] = 3.0
    >>> phi0 = np.zeros((n, 5)); phi0[0] = 1.0
    >>> phi0[:, 0] = phi0[:, -1] = np.interp(np.arange(n), [0, 19.5, 40], [1, 0.75, 0])
    >>> sol = solve_poisson_dielectric(np.zeros((n, 5)), eps, 0.025, phi0=phi0, tol=1e-12)
    >>> round(float(sol.phi[10, 2]), 2), round(float(sol.phi[30, 2]), 2)
    (0.87, 0.37)
    """
    src = np.asarray(rho, dtype=np.float64) / EPS0
    eps = np.asarray(eps_r, dtype=np.float64)
    ndim = src.ndim
    if ndim not in (2, 3):
        raise ValueError(f"rho must be 2D or 3D, got ndim={ndim}")
    if eps.shape != src.shape:
        raise ValueError(f"eps_r shape {eps.shape} does not match rho shape {src.shape}")
    if not np.all(eps > 0):
        raise ValueError("eps_r must be positive everywhere")
    h = _spacings(spacing, ndim)
    phi = np.zeros_like(src) if phi0 is None else np.array(phi0, dtype=np.float64)
    if phi.shape != src.shape:
        raise ValueError(f"phi0 shape {phi.shape} does not match rho shape {src.shape}")
    mask = np.zeros(src.shape, dtype=np.bool_) if fixed is None else np.asarray(fixed, dtype=np.bool_)
    if omega is None:
        omega = 2.0 / (1.0 + np.sin(np.pi / max(src.shape)))
    if not 0.0 < omega < 2.0:
        raise ValueError(f"omega must lie in (0, 2), got {omega}")
    wx, wy = _face_weights(eps, 0, h[0]), _face_weights(eps, 1, h[1])
    if ndim == 3:
        wz = _face_weights(eps, 2, h[2])
        n_iter, converged = _relax_dielectric(phi, src, mask, wx, wy, wz, float(omega), float(tol), int(max_iter))
        return PoissonSolution(phi, int(n_iter), bool(converged))
    # 2D: one interior layer between two held layers, with no coupling along z
    phi3 = np.ascontiguousarray(np.repeat(phi[:, :, None], 3, axis=2))
    src3 = np.ascontiguousarray(np.repeat(src[:, :, None], 3, axis=2))
    mask3 = np.ascontiguousarray(np.repeat(mask[:, :, None], 3, axis=2))
    wx3 = np.ascontiguousarray(np.repeat(wx[:, :, None], 3, axis=2))
    wy3 = np.ascontiguousarray(np.repeat(wy[:, :, None], 3, axis=2))
    wz3 = np.zeros((*src.shape, 2))
    n_iter, converged = _relax_dielectric(phi3, src3, mask3, wx3, wy3, wz3, float(omega), float(tol), int(max_iter))
    return PoissonSolution(np.ascontiguousarray(phi3[:, :, 1]), int(n_iter), bool(converged))


def bound_charge_density(phi, eps_r, spacing) -> np.ndarray:
    """Bound (polarization) charge density :math:`\\rho_b = -\\nabla\\cdot\\mathbf P` of a linear dielectric.

    .. math::

        \\mathbf P = \\varepsilon_0(\\varepsilon_r - 1)\\mathbf E
        = -\\varepsilon_0(\\varepsilon_r - 1)\\nabla\\phi,
        \\qquad \\rho_b = -\\nabla\\cdot\\mathbf P

    (Griffiths eqs. 4.12 and 4.30), with both derivatives by second-order
    central differences (:func:`numpy.gradient`). Surface bound charge
    :math:`\\sigma_b = \\mathbf P\\cdot\\hat{\\mathbf n}` appears as a thin layer of
    volume charge where :math:`\\varepsilon_r` jumps. Away from free charge
    the total bound charge of a neutral body sums to zero, and its first
    moment is the body's dipole moment :math:`\\int\\mathbf P\\,dV`.

    Parameters
    ----------
    phi : array_like
        Potential on the grid, in volts (e.g. from
        :func:`solve_poisson_dielectric`).
    eps_r : array_like, same shape as ``phi``
        Relative permittivity.
    spacing : float or sequence of float
        Grid spacing in meters.

    Returns
    -------
    ndarray
        Bound charge density in C/m^3.

    Examples
    --------
    A uniformly polarized slab carries no bound charge inside, only on its
    faces, where the two layers are equal and opposite:

    >>> eps = np.ones(21); eps[5:16] = 4.0
    >>> rho_b = bound_charge_density(-np.linspace(0, 1, 21), eps, 0.05)
    >>> bool(np.allclose(rho_b[7:14], 0)), bool(abs(rho_b.sum()) < 1e-20)
    (True, True)
    """
    phi = np.asarray(phi, dtype=np.float64)
    chi = np.asarray(eps_r, dtype=np.float64) - 1.0
    h = _spacings(spacing, phi.ndim)
    grads = np.gradient(phi, *h)
    if phi.ndim == 1:
        grads = [grads]
    div_P = np.zeros_like(phi)
    for axis, (g, hk) in enumerate(zip(grads, h)):
        div_P += np.gradient(-EPS0 * chi * g, hk, axis=axis)
    return -div_P


def magnetized_body_field(M, spacing, mu: float = MU0) -> tuple[np.ndarray, np.ndarray]:
    """Fields :math:`\\mathbf B` and :math:`\\mathbf H` of a permanent magnetization, via the magnetic scalar potential.

    With no free current :math:`\\nabla\\times\\mathbf H = 0`, so
    :math:`\\mathbf H = -\\nabla\\phi_M`, and :math:`\\nabla\\cdot\\mathbf B = 0`
    with :math:`\\mathbf B = \\mu_0(\\mathbf H + \\mathbf M)` gives

    .. math::

        \\nabla^2\\phi_M = \\nabla\\cdot\\mathbf M,

    a Poisson equation whose source is the magnetic "pole density"
    :math:`-\\nabla\\cdot\\mathbf M` (Griffiths §6.3-6.4, Problem 6.26; Jackson
    §5.9). It is solved in one step by
    :func:`~physicskit.fields.electrostatics.solve_poisson_fft` with
    :math:`\\phi_M = 0` on the box faces, so the box should be a few times
    larger than the magnet.

    Parameters
    ----------
    M : array_like, shape (3, nx, ny, nz)
        Magnetization in A/m.
    spacing : float or sequence of float
        Grid spacing in meters.
    mu : float, default=MU0
        Permeability of free space.

    Returns
    -------
    B : ndarray, shape (3, nx, ny, nz)
        Magnetic field in tesla.
    H : ndarray, shape (3, nx, ny, nz)
        Auxiliary field in A/m.

    Examples
    --------
    Inside a uniformly magnetized sphere :math:`\\mathbf B = \\tfrac23\\mu_0\\mathbf M`
    (Griffiths Example 6.1):

    >>> x = np.linspace(-1, 1, 41)
    >>> X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    >>> M = np.zeros((3, 41, 41, 41)); M[2] = X**2 + Y**2 + Z**2 < 0.3**2
    >>> B, H = magnetized_body_field(M, x[1] - x[0])
    >>> round(float(B[2, 20, 20, 20] / MU0), 1)
    0.7
    """
    M = np.asarray(M, dtype=np.float64)
    if M.ndim != 4 or M.shape[0] != 3:
        raise ValueError(f"M must have shape (3, nx, ny, nz), got {M.shape}")
    h = _spacings(spacing, 3)
    div_M = sum(np.gradient(M[a], h[a], axis=a) for a in range(3))
    phi_M = solve_poisson_fft(-div_M, h, bc="dirichlet", eps=1.0)
    H = -np.stack(np.gradient(phi_M, *h))
    return mu * (H + M), H
