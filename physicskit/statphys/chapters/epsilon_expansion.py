r"""Perturbative renormalization group: the Wilson-Fisher epsilon expansion.

The Landau-Ginzburg-Wilson (LGW) Hamiltonian of an :math:`n`-component
field :math:`\vec m(\mathbf x)` in :math:`d` dimensions,

.. math::

    \beta H = \int d^d x \left[\frac{t}{2} m^2 + \frac{K}{2} (\nabla m)^2
    + u\, m^4\right],

is coarse-grained by integrating out the modes in the momentum shell
:math:`\Lambda/b < |q| < \Lambda` and rescaling. To first order in
:math:`u` this gives the differential recursion relations (Kardar,
*Statistical Physics of Fields*, eq. 5.38, in units :math:`K = \Lambda = 1`)

.. math::

    \frac{dt}{d\ell} = 2t + \frac{4u(n+2)K_d}{1+t}, \qquad
    \frac{du}{d\ell} = (4-d)\,u - \frac{4u^2(n+8)K_d}{(1+t)^2},

with :math:`K_d = S_d/(2\pi)^d` and :math:`\ell = \ln b`. They have two
fixed points: the Gaussian one, :math:`t^* = u^* = 0`, which is stable in
:math:`u` only above four dimensions, and, for :math:`\epsilon = 4-d > 0`,
the Wilson-Fisher point

.. math::

    t^* = -\frac{n+2}{2(n+8)}\epsilon, \qquad
    u^* K_d = \frac{\epsilon}{4(n+8)} \qquad (+\,O(\epsilon^2)),

whose thermal eigenvalue :math:`y_t = 2 - \frac{n+2}{n+8}\epsilon` gives
:math:`\nu = 1/y_t = \tfrac12 + \frac{n+2}{4(n+8)}\epsilon`. The anomalous
dimension enters only at second order, so :math:`\eta = 0` here.

References: K. G. Wilson and M. E. Fisher, "Critical Exponents in 3.99
Dimensions," Phys. Rev. Lett. 28, 240-243 (1972); M. Kardar, *Statistical
Physics of Fields* (Cambridge University Press, 2007), sections 5.4-5.5.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import gamma as gamma_function

__all__ = [
    "epsilon_expansion_exponents",
    "gaussian_fixed_point",
    "lgw_angular_factor",
    "lgw_beta_functions",
    "lgw_critical_t",
    "lgw_flow",
    "lgw_scaling_eigenvalues",
    "wilson_fisher_fixed_point",
]

# Flows with t below this run into the pole at t = -1 (ordered side);
# flows with t above _T_DISORDERED have left the critical region.
_T_ORDERED = -0.5
_T_DISORDERED = 1.0


def lgw_angular_factor(d):
    r"""Angular factor :math:`K_d = S_d / (2\pi)^d` of the momentum-shell integral.

    :math:`S_d = 2\pi^{d/2}/\Gamma(d/2)` is the area of the unit sphere in
    :math:`d` dimensions, continued to non-integer :math:`d`.

    Parameters
    ----------
    d : float
        Spatial dimension.

    Returns
    -------
    float

    Examples
    --------
    >>> import math
    >>> abs(lgw_angular_factor(4) - 1 / (8 * math.pi**2)) < 1e-15
    True
    >>> abs(lgw_angular_factor(3) - 1 / (2 * math.pi**2)) < 1e-15
    True
    """
    S_d = 2.0 * math.pi ** (d / 2.0) / float(gamma_function(d / 2.0))
    return S_d / (2.0 * math.pi) ** d


def lgw_beta_functions(t, u, n=1, d=3.0):
    r"""One-loop recursion relations :math:`(dt/d\ell,\; du/d\ell)` of the LGW model.

    Kardar, *Statistical Physics of Fields*, eq. 5.38, with
    :math:`K = \Lambda = 1`:

    .. math::

        \frac{dt}{d\ell} = 2t + \frac{4u(n+2)K_d}{1+t}, \qquad
        \frac{du}{d\ell} = (4-d)u - \frac{4u^2(n+8)K_d}{(1+t)^2}.

    Parameters
    ----------
    t, u : float or ndarray
        Quadratic and quartic couplings.
    n : int, default=1
        Number of order-parameter components (1 Ising, 2 XY, 3 Heisenberg).
    d : float, default=3.0
        Spatial dimension.

    Returns
    -------
    tuple of (float or ndarray, float or ndarray)
        :math:`dt/d\ell` and :math:`du/d\ell`.

    Examples
    --------
    >>> dt, du = lgw_beta_functions(0.1, 0.0, n=1, d=3.0)
    >>> round(float(dt), 12), round(float(du), 12)
    (0.2, 0.0)
    """
    K_d = lgw_angular_factor(d)
    dt = 2.0 * t + 4.0 * u * (n + 2) * K_d / (1.0 + t)
    du = (4.0 - d) * u - 4.0 * u**2 * (n + 8) * K_d / (1.0 + t) ** 2
    return dt, du


def gaussian_fixed_point():
    """The Gaussian fixed point :math:`(t^*, u^*) = (0, 0)`.

    Returns
    -------
    tuple of (float, float)
    """
    return 0.0, 0.0


def wilson_fisher_fixed_point(n=1, d=3.0, first_order=False):
    r"""The Wilson-Fisher fixed point :math:`(t^*, u^*)` of the one-loop recursions.

    Setting both lines of :func:`lgw_beta_functions` to zero with
    :math:`x = 1 + t^*` gives :math:`u^* K_d = \epsilon x^2 / (4(n+8))` and
    :math:`x = 1 / \bigl(1 + \frac{(n+2)\epsilon}{2(n+8)}\bigr)`, with
    :math:`\epsilon = 4 - d`. To first order in :math:`\epsilon` this is
    :math:`t^* = -\frac{(n+2)\epsilon}{2(n+8)}`,
    :math:`u^* K_d = \frac{\epsilon}{4(n+8)}` (Kardar, eq. 5.40).

    Parameters
    ----------
    n : int, default=1
        Number of order-parameter components.
    d : float, default=3.0
        Spatial dimension. Below four, :math:`u^* > 0`.
    first_order : bool, default=False
        Return the :math:`O(\epsilon)` truncation instead of the exact zero
        of the one-loop recursions.

    Returns
    -------
    tuple of (float, float)

    Examples
    --------
    >>> t_star, u_star = wilson_fisher_fixed_point(n=1, d=3.9)
    >>> dt, du = lgw_beta_functions(t_star, u_star, n=1, d=3.9)
    >>> abs(dt) < 1e-14 and abs(du) < 1e-14
    True
    >>> round(wilson_fisher_fixed_point(n=1, d=3.9, first_order=True)[0], 6)
    -0.016667
    """
    eps = 4.0 - d
    K_d = lgw_angular_factor(d)
    if first_order:
        return -(n + 2) * eps / (2.0 * (n + 8)), eps / (4.0 * (n + 8) * K_d)
    x = 1.0 / (1.0 + (n + 2) * eps / (2.0 * (n + 8)))
    return x - 1.0, eps * x**2 / (4.0 * (n + 8) * K_d)


def lgw_scaling_eigenvalues(t, u, n=1, d=3.0):
    r"""Eigenvalues of the recursion relations linearized at :math:`(t, u)`.

    At a fixed point these are the scaling dimensions: positive ones are
    relevant, negative ones irrelevant. At the Gaussian point they are
    :math:`(2, \epsilon)`; at the Wilson-Fisher point
    :math:`y_t = 2 - \frac{n+2}{n+8}\epsilon` and :math:`y_u = -\epsilon`,
    up to :math:`O(\epsilon^2)`.

    Parameters
    ----------
    t, u : float
        Point of linearization, usually a fixed point.
    n : int, default=1
        Number of order-parameter components.
    d : float, default=3.0
        Spatial dimension.

    Returns
    -------
    ndarray of shape (2,)
        The two eigenvalues, largest first.

    Examples
    --------
    >>> lgw_scaling_eigenvalues(0.0, 0.0, n=1, d=3.0).round(12).tolist()
    [2.0, 1.0]
    """
    K_d = lgw_angular_factor(d)
    A = 4.0 * (n + 2) * K_d
    B = 4.0 * (n + 8) * K_d
    x = 1.0 + t
    jac = np.array(
        [
            [2.0 - A * u / x**2, A / x],
            [2.0 * B * u**2 / x**3, (4.0 - d) - 2.0 * B * u / x**2],
        ]
    )
    eig = np.linalg.eigvals(jac).real
    return np.sort(eig)[::-1]


def epsilon_expansion_exponents(n=1, epsilon=1.0):
    r"""Critical exponents of the :math:`O(n)` model to first order in :math:`\epsilon = 4 - d`.

    From :math:`y_t = 2 - \frac{n+2}{n+8}\epsilon` and :math:`\eta = 0`
    (Kardar, eqs. 5.43-5.45; Wilson and Fisher 1972):

    .. math::

        \nu = \tfrac12 + \tfrac{n+2}{4(n+8)}\epsilon,\quad
        \gamma = 1 + \tfrac{n+2}{2(n+8)}\epsilon,\quad
        \alpha = \tfrac{4-n}{2(n+8)}\epsilon,\quad
        \beta = \tfrac12 - \tfrac{3}{2(n+8)}\epsilon,\quad
        \delta = 3 + \epsilon.

    Each satisfies the scaling relations to :math:`O(\epsilon)`.

    Parameters
    ----------
    n : int, default=1
        Number of order-parameter components.
    epsilon : float, default=1.0
        :math:`4 - d`.

    Returns
    -------
    dict
        Keys ``"y_t"``, ``"nu"``, ``"eta"``, ``"gamma"``, ``"alpha"``,
        ``"beta"``, ``"delta"``.

    Examples
    --------
    >>> exps = epsilon_expansion_exponents(n=1, epsilon=1.0)
    >>> round(exps["nu"], 4), exps["eta"], round(exps["gamma"], 4)
    (0.5833, 0.0, 1.1667)
    """
    eps = float(epsilon)
    return {
        "y_t": 2.0 - (n + 2) * eps / (n + 8),
        "nu": 0.5 + (n + 2) * eps / (4.0 * (n + 8)),
        "eta": 0.0,
        "gamma": 1.0 + (n + 2) * eps / (2.0 * (n + 8)),
        "alpha": (4 - n) * eps / (2.0 * (n + 8)),
        "beta": 0.5 - 3.0 * eps / (2.0 * (n + 8)),
        "delta": 3.0 + eps,
    }


def _integrate_flow(t0, u0, n, d, l_max, l_eval):
    """Run :func:`scipy.integrate.solve_ivp` on the one-loop flow with exit events."""

    def rhs(_l, y):
        return lgw_beta_functions(y[0], y[1], n=n, d=d)

    def leaves_ordered(_l, y):
        return y[0] - _T_ORDERED

    def leaves_disordered(_l, y):
        return y[0] - _T_DISORDERED

    leaves_ordered.terminal = True  # type: ignore[attr-defined]
    leaves_disordered.terminal = True  # type: ignore[attr-defined]
    return solve_ivp(
        rhs,
        (0.0, l_max),
        [t0, u0],
        t_eval=l_eval,
        events=[leaves_ordered, leaves_disordered],
        rtol=1e-10,
        atol=1e-14,
    )


def lgw_flow(t0, u0, n=1, d=3.0, l_max=20.0, num=400):
    r"""Integrate the one-loop RG flow from :math:`(t_0, u_0)`.

    Integration stops early once :math:`t` leaves the critical region,
    :math:`t < -0.5` (flow to the ordered phase, before the pole at
    :math:`t = -1`) or :math:`t > 1` (flow to the disordered phase).

    Parameters
    ----------
    t0, u0 : float
        Initial couplings.
    n : int, default=1
        Number of order-parameter components.
    d : float, default=3.0
        Spatial dimension.
    l_max : float, default=20.0
        Largest :math:`\ell = \ln b`.
    num : int, default=400
        Number of output points on :math:`[0, \ell_{\max}]`.

    Returns
    -------
    l, t, u : ndarray
        The flow, truncated where it left the critical region.

    Examples
    --------
    >>> l, t, u = lgw_flow(0.0, 1e-3, n=1, d=4.0, l_max=5.0, num=6)
    >>> bool(u[-1] < u[0])  # u is marginally irrelevant in d = 4
    True
    """

    sol = _integrate_flow(t0, u0, n, d, l_max, np.linspace(0.0, l_max, num))
    l, t, u = sol.t, sol.y[0], sol.y[1]
    for k in range(2):
        if sol.t_events[k].size:
            # Append the point where the flow left the critical region.
            l = np.append(l, sol.t_events[k][0])
            t = np.append(t, sol.y_events[k][0][0])
            u = np.append(u, sol.y_events[k][0][1])
    return l, t, u


def lgw_critical_t(u0, n=1, d=3.0, l_max=60.0, tol=1e-16):
    r"""Initial :math:`t_0` that puts :math:`(t_0, u_0)` on the critical surface.

    Bisects between initial conditions that flow to the ordered phase
    (:math:`t \to -\infty`) and to the disordered one
    (:math:`t \to +\infty`). From the critical value the flow runs into the
    Gaussian fixed point for :math:`d \geq 4` and into the Wilson-Fisher
    point for :math:`d < 4`; close to four dimensions it gets there slowly,
    since :math:`y_u = -\epsilon`. To first order in :math:`u_0`,
    :math:`t_c \approx -4(n+2)K_d u_0 / (2 - \epsilon)`: fluctuations lower
    the transition temperature below its mean-field value.

    Parameters
    ----------
    u0 : float
        Initial quartic coupling, :math:`u_0 > 0`.
    n : int, default=1
        Number of order-parameter components.
    d : float, default=3.0
        Spatial dimension.
    l_max : float, default=40.0
        Flow length used to classify each trial.
    tol : float, default=1e-16
        Bisection tolerance on :math:`t_0`.

    Returns
    -------
    float

    Examples
    --------
    >>> u0, d = 1e-4, 3.0
    >>> t_c = lgw_critical_t(u0, n=1, d=d)
    >>> linear = -4 * 3 * lgw_angular_factor(d) * u0 / (2 - (4 - d))
    >>> bool(abs(t_c / linear - 1) < 0.01)
    True
    """

    def side(t0):
        sol = _integrate_flow(t0, u0, n, d, l_max, None)
        if sol.t_events[1].size:
            return True
        if sol.t_events[0].size:
            return False
        return None

    lo, hi = _T_ORDERED + 1e-6, 0.5
    for _ in range(200):
        if hi - lo < tol:
            break
        mid = 0.5 * (lo + hi)
        s = side(mid)
        if s is None:
            # Still critical after l_max: the bisection has converged.
            return mid
        if s:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)
