r"""Miller's classical S-matrix: quantum transition amplitudes from classical trajectories.

Miller (1970) showed that an inelastic transition amplitude
:math:`S_{n_2n_1}` can be built entirely from classical mechanics written
in action-angle variables :math:`(n,q)`. Start the internal degree of
freedom with the quantized action :math:`n_1+\tfrac12` (:math:`\hbar=1`)
and an angle :math:`q_1`, run the classical trajectory, and read off the
final action :math:`n_2(q_1)`. Every initial angle that lands on the
quantized final action :math:`n_2(q_1)=m+\tfrac12` contributes

.. math::

    S_{m n_1}=\sum_{\text{roots }q_1}
    \left[2\pi i\,\frac{\partial n_2}{\partial q_1}\right]^{-1/2}
    e^{i\Phi(q_1)},

where :math:`\Phi` is the classical generating function of the
:math:`(n_1,q_1)\to(n_2,q_2)` map (Miller 1970, eq. 3.12). Squaring the
sum gives three levels of description:

* the *classical* probability :math:`\sum 1/(2\pi|\partial n_2/\partial q_1|)`,
  which drops the interference between roots;
* the *primitive* semiclassical probability :math:`|S|^2`, which keeps it
  and oscillates like the quantum result, but diverges at the classical
  "rainbow" where two roots merge;
* the *uniform* (Airy) probability (Connor and Marcus 1971; Stine and
  Marcus 1972), which stays finite across the rainbow.

The test case is Miller's own first example, the collinear collision
modelled as a forced harmonic oscillator
:math:`H=\omega n-F(t)\,x`. There the exact quantum probabilities are
known in closed form (:func:`forced_oscillator_quantum_probability`).

Conventions: the oscillator amplitude in the interaction picture is
:math:`a=\sqrt n\,e^{-iq}`, which obeys :math:`\dot a=iG(t)` with
:math:`G=F(t)e^{i\omega t}/\sqrt{2\omega}` and Hamiltonian
:math:`H_I=-2\,\mathrm{Re}(G^*a)`. The phase is then
:math:`\Phi=\int(q\,\dot n+H_I)\,dt`, which satisfies
:math:`d\Phi/dq_1=q_2\,\partial n_2/\partial q_1` along a family of
trajectories.

References
----------
W. H. Miller, "Classical S Matrix: Numerical Application to Inelastic
Collisions," J. Chem. Phys. **53**, 3578-3587 (1970); W. H. Miller,
"Semiclassical Theory of Atom-Diatom Collisions: Path Integrals and the
Classical S Matrix," J. Chem. Phys. **53**, 1949-1959 (1970);
J. N. L. Connor and R. A. Marcus, J. Chem. Phys. **55**, 5636 (1971);
J. R. Stine and R. A. Marcus, Chem. Phys. Lett. **15**, 536 (1972).
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.special import airy, eval_genlaguerre, gammaln

__all__ = [
    "forced_oscillator_classical_map",
    "forced_oscillator_quantum_probability",
    "classical_s_matrix_roots",
    "classical_s_matrix_element",
    "classical_s_matrix_probability",
]


def forced_oscillator_classical_map(
    n1: float, F: np.ndarray, t: np.ndarray, omega: float = 1.0, n_angles: int = 2048
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    r"""Classical final action and phase of a forced oscillator, as functions of the initial angle.

    The force enters only through
    :math:`\beta(t)=\int_{t_0}^{t}G\,dt'`, so the interaction-picture
    trajectory is :math:`a(t)=\sqrt{n_1+\tfrac12}\,e^{-iq_1}+i\beta(t)`
    and the final action is

    .. math::

        n_2(q_1)=|a(t_f)|^2
        =n_1+\tfrac12+\lambda+2\sqrt{(n_1+\tfrac12)\lambda}\,
        \sin(q_1+\arg\beta_f),\qquad \lambda=|\beta(t_f)|^2 .

    :math:`\lambda` is the classical energy transfer to an oscillator at
    rest, in units of :math:`\hbar\omega`.

    Parameters
    ----------
    n1 : float
        Initial quantum number (the action is :math:`n_1+\tfrac12`).
    F : ndarray
        Force :math:`F(t)` sampled on ``t``. It should vanish at both ends.
    t : ndarray
        Increasing time grid.
    omega : float, default=1.0
        Oscillator frequency (unit mass, :math:`\hbar=1`).
    n_angles : int, default=2048
        Number of initial angles in :math:`[0,2\pi)`.

    Returns
    -------
    q1 : ndarray, shape (n_angles,)
        Initial angles.
    n2 : ndarray, shape (n_angles,)
        Final classical action :math:`n_2(q_1)`, including the
        :math:`\tfrac12`.
    phase : ndarray, shape (n_angles,)
        Classical phase :math:`\Phi(q_1)=\int(q\dot n+H_I)\,dt`.
    lam : float
        :math:`\lambda=|\beta(t_f)|^2`.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.linspace(-8, 8, 2001)
    >>> q1, n2, phase, lam = forced_oscillator_classical_map(4, np.exp(-t**2), t, n_angles=256)
    >>> bool(np.isclose(lam, np.pi * np.exp(-0.5) / 2, rtol=1e-6))
    True
    >>> bool(np.isclose(n2.mean(), 4.5 + lam))
    True
    """
    t = np.asarray(t, dtype=float)
    F = np.asarray(F, dtype=float)
    G = F * np.exp(1j * omega * t) / np.sqrt(2.0 * omega)
    beta = cumulative_trapezoid(G, t, initial=0.0)
    q1 = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False)
    a = np.sqrt(n1 + 0.5) * np.exp(-1j * q1)[:, None] + 1j * beta[None, :]
    n = np.abs(a) ** 2
    q = np.unwrap(-np.angle(a), axis=1)
    q += (q1 - q[:, 0])[:, None]  # start every angle at q1, so phase is continuous in q1
    ndot = np.gradient(n, t, axis=1)
    H = -2.0 * np.real(np.conj(G)[None, :] * a)
    phase = np.trapezoid(q * ndot + H, t, axis=1)
    return q1, n[:, -1], phase, float(np.abs(beta[-1]) ** 2)


def forced_oscillator_quantum_probability(n: int, m: int, lam: float) -> float:
    r"""Exact quantum transition probability :math:`n\to m` of a forced harmonic oscillator.

    .. math::

        P_{n\to m}=e^{-\lambda}\,\frac{n_<!}{n_>!}\,\lambda^{|m-n|}
        \left[L_{n_<}^{|m-n|}(\lambda)\right]^2,

    with :math:`n_<=\min(n,m)`, :math:`n_>=\max(n,m)` and
    :math:`L_k^{\alpha}` a generalized Laguerre polynomial (Kerner 1958;
    Treanor 1965). The final state is a displaced number state, so the
    result depends on the force only through :math:`\lambda`.

    Parameters
    ----------
    n, m : int
        Initial and final quantum numbers.
    lam : float
        Classical energy transfer :math:`\lambda` (in units of
        :math:`\hbar\omega`).

    Returns
    -------
    float
        :math:`P_{n\to m}`.

    Examples
    --------
    >>> round(forced_oscillator_quantum_probability(0, 3, 2.0), 6)  # Poisson
    0.180447
    >>> round(sum(forced_oscillator_quantum_probability(5, m, 2.0) for m in range(60)), 12)
    1.0
    """
    lo, hi = min(n, m), max(n, m)
    k = hi - lo
    if lam == 0.0:
        return 1.0 if k == 0 else 0.0
    log_pref = -lam + gammaln(lo + 1) - gammaln(hi + 1) + k * np.log(lam)
    return float(np.exp(log_pref) * eval_genlaguerre(lo, k, lam) ** 2)


def classical_s_matrix_roots(q1: np.ndarray, n2: np.ndarray, phase: np.ndarray, m: int) -> list[tuple[float, float, float]]:
    r"""Initial angles whose trajectories end on the quantized action :math:`m+\tfrac12`.

    Roots of :math:`n_2(q_1)=m+\tfrac12` are located by sign changes on the
    periodic grid ``q1`` and refined by linear interpolation.

    Parameters
    ----------
    q1, n2, phase : ndarray
        Uniform periodic angle grid on :math:`[0,2\pi)` and the classical
        final action and phase on it (as from
        :func:`forced_oscillator_classical_map`).
    m : int
        Final quantum number.

    Returns
    -------
    list of (q1, dn2/dq1, phase)
        One tuple per root.
    """
    dq = q1[1] - q1[0]
    f = np.append(n2, n2[0]) - (m + 0.5)
    deriv = np.gradient(np.concatenate([n2[-1:], n2, n2[:1]]), dq)[1:]
    ph = np.append(phase, phase[0])
    roots = []
    for i in np.nonzero(f[:-1] * f[1:] < 0)[0]:
        w = f[i] / (f[i] - f[i + 1])
        roots.append(
            (
                float(q1[i] + w * dq),
                float(deriv[i] + w * (deriv[i + 1] - deriv[i])),
                float(ph[i] + w * (ph[i + 1] - ph[i])),
            )
        )
    return roots


def classical_s_matrix_element(q1: np.ndarray, n2: np.ndarray, phase: np.ndarray, m: int) -> complex:
    r"""Primitive classical S-matrix element :math:`S_{m n_1}` (Miller 1970).

    .. math::

        S_{mn_1}=\sum_{\text{roots}}\left[2\pi i\,\partial n_2/\partial q_1\right]^{-1/2}e^{i\Phi},

    with the principal branch of the square root, which gives the
    :math:`\mp\pi/4` Maslov phases of roots with positive and negative slope.
    The result is zero for a classically forbidden :math:`m` (no real root).

    Parameters
    ----------
    q1, n2, phase : ndarray
        As in :func:`classical_s_matrix_roots`.
    m : int
        Final quantum number.

    Returns
    -------
    complex
        The S-matrix element.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.linspace(-8, 8, 2001)
    >>> q1, n2, phase, lam = forced_oscillator_classical_map(10, 1.2 * np.exp(-t**2), t, n_angles=4096)
    >>> s = classical_s_matrix_element(q1, n2, phase, 11)
    >>> p_exact = forced_oscillator_quantum_probability(10, 11, lam)
    >>> bool(abs(abs(s)**2 - p_exact) < 0.005)
    True
    """
    amp = 0.0j
    for _, d, ph in classical_s_matrix_roots(q1, n2, phase, m):
        amp += (2.0j * np.pi * d) ** -0.5 * np.exp(1j * ph)
    return complex(amp)


def classical_s_matrix_probability(q1: np.ndarray, n2: np.ndarray, phase: np.ndarray, m: int, method: str = "uniform") -> float:
    r"""Transition probability :math:`n_1\to m` from the classical S-matrix.

    Parameters
    ----------
    q1, n2, phase : ndarray
        As in :func:`classical_s_matrix_roots`.
    m : int
        Final quantum number.
    method : {"uniform", "primitive", "classical"}, default="uniform"
        ``"classical"`` sums :math:`p_k^2=1/(2\pi|\partial n_2/\partial q_1|)`
        over the roots with no interference. ``"primitive"`` is
        :math:`|S_{mn_1}|^2` from :func:`classical_s_matrix_element`.
        ``"uniform"`` is the Airy formula for a pair of roots,

        .. math::

            P=\pi\left[(p_1+p_2)^2\xi^{1/2}\mathrm{Ai}^2(-\xi)
            +(p_1-p_2)^2\xi^{-1/2}\mathrm{Ai}'^2(-\xi)\right],
            \qquad \xi=\left(\tfrac34|\Phi_1-\Phi_2|\right)^{2/3},

        where root 1 has :math:`\partial n_2/\partial q_1>0` and the phase
        difference is taken along the arc of initial angles through the
        nearer rainbow (the extremum of :math:`n_2` closest to
        :math:`m+\tfrac12`). It reduces to the primitive result far from
        the rainbow and stays finite where the two roots coalesce. With other than two roots it
        falls back to ``"primitive"``.

    Returns
    -------
    float
        The probability.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.linspace(-8, 8, 2001)
    >>> q1, n2, phase, lam = forced_oscillator_classical_map(10, 1.2 * np.exp(-t**2), t, n_angles=4096)
    >>> p_uni = classical_s_matrix_probability(q1, n2, phase, 17)
    >>> p_prim = classical_s_matrix_probability(q1, n2, phase, 17, "primitive")
    >>> p_exact = forced_oscillator_quantum_probability(10, 17, lam)
    >>> round(p_exact, 4), round(p_uni, 4), round(p_prim, 4)  # near the rainbow
    (0.1147, 0.1147, 0.1242)
    """
    roots = classical_s_matrix_roots(q1, n2, phase, m)
    if method == "classical":
        return float(sum(1.0 / (2.0 * np.pi * abs(d)) for _, d, _ in roots))
    if method == "primitive" or len(roots) != 2:
        if method not in ("primitive", "uniform"):
            raise ValueError(f"unknown method {method!r}")
        return abs(classical_s_matrix_element(q1, n2, phase, m)) ** 2
    if method != "uniform":
        raise ValueError(f"unknown method {method!r}")
    (r1, d1, _), (r2, d2, _) = roots
    # Order so that root 1 has the positive slope (Maslov phase -pi/4).
    if d1 < 0:
        r1, d1, r2, d2 = r2, d2, r1, d1
    p1 = (2.0 * np.pi * abs(d1)) ** -0.5
    p2 = (2.0 * np.pi * abs(d2)) ** -0.5
    dphi = _arc_phase_difference(q1, n2, phase, m, r1, r2)
    xi = (0.75 * abs(dphi)) ** (2.0 / 3.0)
    ai, aip, _, _ = airy(-xi)
    return float(np.pi * ((p1 + p2) ** 2 * np.sqrt(xi) * ai**2 + (p1 - p2) ** 2 * aip**2 / np.sqrt(xi)))


def _arc_phase_difference(q1: np.ndarray, n2: np.ndarray, phase: np.ndarray, m: int, r1: float, r2: float) -> float:
    """Phase difference Phi(r1) - Phi(r2) along the arc through the nearer rainbow.

    ``phase`` is continuous on the grid but jumps at the 2 pi wrap; the jump is
    removed by continuing the phase across it with its local slope.
    """
    dq = q1[1] - q1[0]
    slope = np.gradient(phase, dq)
    wrap_jump = phase[-1] + 0.5 * dq * (slope[-1] + slope[0]) - phase[0]
    n2t = m + 0.5
    # The nearer rainbow is the extremum of n2 closest to the target action.
    use_max = n2.max() - n2t < n2t - n2.min()
    lo, hi = min(r1, r2), max(r1, r2)
    inside = (q1 > lo) & (q1 < hi)
    inner_is_max = bool(np.mean(n2[inside]) > n2t) if inside.any() else False
    cross_wrap = inner_is_max != use_max

    def phi_at(r: float) -> float:
        return float(np.interp(r, q1, phase))

    d = phi_at(r1) - phi_at(r2)
    if cross_wrap:
        # Going the other way round the circle between the roots picks up the wrap jump.
        d += wrap_jump if r1 < r2 else -wrap_jump
    return d
