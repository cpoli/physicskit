"""Synchronization and control: Kuramoto oscillators, Pecora-Carroll chaos synchronization, OGY control.

Kuramoto synchronization of coupled phase oscillators
-----------------------------------------------------

Kuramoto (1975) reduced a population of weakly coupled limit-cycle
oscillators to their phases :math:`\\theta_i`, with natural frequencies
:math:`\\omega_i` drawn from a distribution :math:`g(\\omega)` and all-to-all
coupling of strength :math:`K`,

.. math::

    \\dot\\theta_i = \\omega_i + \\frac{K}{N}\\sum_{j=1}^N \\sin(\\theta_j - \\theta_i)
                  = \\omega_i + K r \\sin(\\psi - \\theta_i),
    \\qquad r e^{i\\psi} = \\frac{1}{N}\\sum_j e^{i\\theta_j}.

As :math:`N \\to \\infty` the incoherent state :math:`r = 0` loses stability
at the critical coupling :math:`K_c = 2 / (\\pi g(0))`. For a Lorentzian
:math:`g` of half-width :math:`\\gamma`, the order parameter above onset
is exactly :math:`r = \\sqrt{1 - K_c/K}` with :math:`K_c = 2\\gamma`
(Kuramoto, *Chemical Oscillations, Waves, and Turbulence*, 1984; Strogatz,
Physica D 143, 1 (2000)).

Synchronizing and controlling chaos
-----------------------------------

:class:`PecoraCarrollLorenz` copies part of a chaotic Lorenz system into a
receiver driven by one transmitter variable; the receiver synchronizes
when both of its conditional Lyapunov exponents are negative
(Pecora and Carroll, Phys. Rev. Lett. 64, 821 (1990)).
:func:`ogy_control` stabilizes the unstable fixed point embedded in the
Henon attractor with small kicks to the parameter :math:`a` (Ott, Grebogi
and Yorke, Phys. Rev. Lett. 64, 1196 (1990)).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from numpy.typing import ArrayLike, NDArray

from physicskit.chaos.core.base_system import DynamicalSystem
from physicskit.chaos.core.integrators import rk4_integrate, rk4_step
from physicskit.chaos.exceptions import InvalidParameterError
from physicskit.chaos.systems.maps import _henon_map_step

__all__ = [
    "Kuramoto",
    "kuramoto_order_parameter_lorentzian",
    "PecoraCarrollLorenz",
    "OGYControl",
    "ogy_control",
]


@njit(cache=True)
def _kuramoto_rhs(state: NDArray[np.float64], t: float, params: NDArray[np.float64]) -> NDArray[np.float64]:
    """Kuramoto vector field; ``params = (K, omega_1, ..., omega_N)``."""
    K = params[0]
    re = np.mean(np.cos(state))
    im = np.mean(np.sin(state))
    # K r sin(psi - theta) = K (im cos(theta) - re sin(theta))
    return params[1:] + K * (im * np.cos(state) - re * np.sin(state))


@njit(cache=True)
def _kuramoto_order_parameter_run(theta, omega, K, dt, n_steps, record_every):
    """RK4 integration that stores only r(t), so N can be large."""
    params = np.empty(omega.size + 1)
    params[0] = K
    params[1:] = omega
    n_rec = n_steps // record_every + 1
    r = np.empty(n_rec)
    r[0] = np.abs(np.mean(np.exp(1j * theta)))
    t = 0.0
    for n in range(1, n_steps + 1):
        k1 = _kuramoto_rhs(theta, t, params)
        k2 = _kuramoto_rhs(theta + 0.5 * dt * k1, t, params)
        k3 = _kuramoto_rhs(theta + 0.5 * dt * k2, t, params)
        k4 = _kuramoto_rhs(theta + dt * k3, t, params)
        theta = theta + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += dt
        if n % record_every == 0:
            r[n // record_every] = np.abs(np.mean(np.exp(1j * theta)))
    return r, theta


def kuramoto_order_parameter_lorentzian(K: ArrayLike, gamma: float = 1.0) -> NDArray[np.float64]:
    """Exact steady-state order parameter for Lorentzian natural frequencies.

    .. math::

        r(K) = \\begin{cases} 0, & K \\le 2\\gamma, \\\\ \\sqrt{1 - 2\\gamma/K}, & K > 2\\gamma. \\end{cases}

    Parameters
    ----------
    K : array_like
        Coupling strength(s).
    gamma : float, default 1.0
        Half-width at half-maximum of the Lorentzian :math:`g(\\omega)`.

    Returns
    -------
    ndarray of float

    Examples
    --------
    >>> kuramoto_order_parameter_lorentzian([1.0, 4.0], gamma=1.0).tolist()
    [0.0, 0.7071067811865476]
    """
    K = np.asarray(K, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(K > 2.0 * gamma, np.sqrt(np.clip(1.0 - 2.0 * gamma / K, 0.0, None)), 0.0)


class Kuramoto(DynamicalSystem):
    """The Kuramoto model of :math:`N` all-to-all coupled phase oscillators.

    Natural frequencies are placed deterministically at the quantiles of
    :math:`g(\\omega)`, :math:`\\omega_i = G^{-1}((i - 1/2)/N)`, which removes
    the sample-to-sample scatter of a random draw and makes finite-:math:`N`
    runs follow the :math:`N \\to \\infty` theory closely.

    Parameters
    ----------
    n_oscillators : int, default 500
        Number of oscillators :math:`N`.
    K : float, default 1.0
        Coupling strength.
    gamma : float, default 0.5
        Width of :math:`g(\\omega)`: the half-width for ``"lorentzian"``, the
        standard deviation for ``"gaussian"``.
    distribution : {"lorentzian", "gaussian"}, default "lorentzian"
        Natural-frequency distribution, centred on zero.

    Attributes
    ----------
    omega : ndarray of float, shape (n_oscillators,)
        Natural frequencies.

    Examples
    --------
    >>> model = Kuramoto(n_oscillators=400, K=3.0, gamma=0.5)
    >>> model.critical_coupling
    1.0
    >>> r = model.order_parameter_series(t_max=60.0, seed=0)
    >>> bool(abs(r[-200:].mean() - kuramoto_order_parameter_lorentzian(3.0, 0.5)) < 0.03)
    True
    """

    def __init__(self, n_oscillators: int = 500, K: float = 1.0, gamma: float = 0.5, distribution: str = "lorentzian"):
        if distribution not in ("lorentzian", "gaussian"):
            raise InvalidParameterError("distribution must be 'lorentzian' or 'gaussian'")
        if gamma <= 0:
            raise InvalidParameterError("gamma must be positive")
        self.n_oscillators = int(n_oscillators)
        self.K = float(K)
        self.gamma = float(gamma)
        self.distribution = distribution
        self.dim = self.n_oscillators
        u = (np.arange(self.n_oscillators) + 0.5) / self.n_oscillators
        if distribution == "lorentzian":
            self.omega = self.gamma * np.tan(np.pi * (u - 0.5))
        else:
            from scipy.special import ndtri

            self.omega = self.gamma * ndtri(u)

    @property
    def critical_coupling(self) -> float:
        """Kuramoto's onset of synchronization, :math:`K_c = 2/(\\pi g(0))`.

        :math:`2\\gamma` for a Lorentzian and :math:`\\sqrt{8/\\pi}\\,\\sigma` for a
        Gaussian of standard deviation :math:`\\sigma`.
        """
        if self.distribution == "lorentzian":
            return 2.0 * self.gamma
        return float(np.sqrt(8.0 / np.pi) * self.gamma)

    @property
    def params(self) -> NDArray[np.float64]:
        """Parameter vector ``(K, omega_1, ..., omega_N)``."""
        return np.concatenate(([self.K], self.omega))

    def rhs(self, state: NDArray[np.float64], t: float) -> NDArray[np.float64]:
        """Evaluate :math:`\\dot\\theta_i = \\omega_i + K r \\sin(\\psi - \\theta_i)`.

        Parameters
        ----------
        state : ndarray of float, shape (N,)
            Phases.
        t : float
            Current time (unused).

        Returns
        -------
        ndarray of float, shape (N,)
        """
        return np.asarray(_kuramoto_rhs(np.asarray(state, dtype=np.float64), t, self.params))

    def initial_state(self, seed: int | None = 0) -> NDArray[np.float64]:
        """Incoherent initial phases, uniform on :math:`[0, 2\\pi)`.

        Parameters
        ----------
        seed : int or None, default 0
            Seed for the phases.

        Returns
        -------
        ndarray of float, shape (N,)
        """
        return np.random.default_rng(seed).uniform(0.0, 2.0 * np.pi, self.n_oscillators)

    @staticmethod
    def order_parameter(states: ArrayLike) -> NDArray[np.float64]:
        """Order parameter :math:`r = |\\langle e^{i\\theta_j} \\rangle_j|` of each row of phases.

        Parameters
        ----------
        states : array_like, shape (..., N)

        Returns
        -------
        ndarray of float, shape (...)
        """
        return np.abs(np.mean(np.exp(1j * np.asarray(states)), axis=-1))

    def trajectory(
        self,
        state0: NDArray[np.float64] | None = None,
        t0: float = 0.0,
        dt: float = 0.05,
        n_steps: int = 2000,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Integrate the phases with RK4, storing every step.

        Parameters
        ----------
        state0 : array_like of float, shape (N,), optional
            Initial phases; defaults to :meth:`initial_state`.
        t0 : float, default 0.0
        dt : float, default 0.05
        n_steps : int, default 2000

        Returns
        -------
        times : ndarray of float, shape (n_steps + 1,)
        states : ndarray of float, shape (n_steps + 1, N)
        """
        state0 = self.initial_state() if state0 is None else np.asarray(state0, dtype=np.float64)
        return rk4_integrate(_kuramoto_rhs, state0, t0, dt, n_steps, self.params)

    def order_parameter_series(
        self,
        t_max: float = 100.0,
        dt: float = 0.05,
        state0: NDArray[np.float64] | None = None,
        seed: int | None = 0,
        record_every: int = 1,
    ) -> NDArray[np.float64]:
        """Integrate and return only :math:`r(t)`, which keeps memory flat in :math:`N`.

        Parameters
        ----------
        t_max : float, default 100.0
            Integration time.
        dt : float, default 0.05
            RK4 step.
        state0 : array_like, optional
            Initial phases; defaults to :meth:`initial_state` with ``seed``.
        seed : int or None, default 0
            Seed for the default initial phases.
        record_every : int, default 1
            Store :math:`r` every this many steps.

        Returns
        -------
        ndarray of float
            :math:`r` at times ``0, record_every*dt, ...``.
        """
        theta = self.initial_state(seed) if state0 is None else np.asarray(state0, dtype=np.float64)
        r, _ = _kuramoto_order_parameter_run(theta.copy(), self.omega, self.K, dt, int(round(t_max / dt)), record_every)
        return r


# ---------------------------------------------------------------------------
# Pecora-Carroll synchronization of two Lorenz systems
# ---------------------------------------------------------------------------

_DRIVES = {"x": 0, "y": 1, "z": 2}
# transmitter components copied by the receiver, for each drive
_RESPONSE_INDICES = {"x": (1, 2), "y": (0, 2), "z": (0, 1)}


@njit(cache=True)
def _pc_lorenz_rhs(state: NDArray[np.float64], t: float, params: NDArray[np.float64]) -> NDArray[np.float64]:
    """Transmitter ``(x, y, z)`` and receiver ``(u, v)``; ``params = (sigma, rho, beta, drive)``."""
    sigma, rho, beta, drive = params[0], params[1], params[2], params[3]
    x, y, z, u, v = state[0], state[1], state[2], state[3], state[4]
    out = np.empty(5)
    out[0] = sigma * (y - x)
    out[1] = x * (rho - z) - y
    out[2] = x * y - beta * z
    if drive == 0:  # receiver (y', z') driven by x
        out[3] = x * (rho - v) - u
        out[4] = x * u - beta * v
    elif drive == 1:  # receiver (x', z') driven by y
        out[3] = sigma * (y - u)
        out[4] = u * y - beta * v
    else:  # receiver (x', y') driven by z
        out[3] = sigma * (v - u)
        out[4] = u * (rho - z) - v
    return out


@njit(cache=True)
def _pc_response_jacobian(state: NDArray[np.float64], params: NDArray[np.float64]) -> NDArray[np.float64]:
    """Jacobian of the receiver's vector field with respect to ``(u, v)``."""
    sigma, rho, beta, drive = params[0], params[1], params[2], params[3]
    x, y, z = state[0], state[1], state[2]
    J = np.empty((2, 2))
    if drive == 0:
        J[0, 0], J[0, 1], J[1, 0], J[1, 1] = -1.0, -x, x, -beta
    elif drive == 1:
        J[0, 0], J[0, 1], J[1, 0], J[1, 1] = -sigma, 0.0, y, -beta
    else:
        J[0, 0], J[0, 1], J[1, 0], J[1, 1] = -sigma, sigma, rho - z, -1.0
    return J


@njit(cache=True)
def _pc_tangent_rhs(ext: NDArray[np.float64], t: float, params: NDArray[np.float64]) -> NDArray[np.float64]:
    """State plus a 2x2 receiver tangent frame ``Y`` (row-major), with ``dY/dt = J_R Y``."""
    out = np.empty(9)
    out[:5] = _pc_lorenz_rhs(ext[:5], t, params)
    out[5:] = (_pc_response_jacobian(ext[:5], params) @ ext[5:].reshape(2, 2)).ravel()
    return out


@njit(nogil=True)  # not cached: it closes over the njit tangent rhs
def _pc_conditional_lyapunov(state0: NDArray[np.float64], dt: float, n_steps: int, n_transient: int, params: NDArray[np.float64]) -> NDArray[np.float64]:
    """Benettin QR (Gram-Schmidt on the 2x2 frame) restricted to the receiver."""
    ext = np.zeros(9)
    ext[:5] = state0
    ext[5] = 1.0
    ext[8] = 1.0
    sums = np.zeros(2)
    t = 0.0
    for i in range(n_steps):
        ext = rk4_step(_pc_tangent_rhs, ext, t, dt, params)
        t += dt
        a0, a1, b0, b1 = ext[5], ext[7], ext[6], ext[8]  # columns of Y
        r11 = np.sqrt(a0 * a0 + a1 * a1)
        a0, a1 = a0 / r11, a1 / r11
        proj = a0 * b0 + a1 * b1
        b0, b1 = b0 - proj * a0, b1 - proj * a1
        r22 = np.sqrt(b0 * b0 + b1 * b1)
        b0, b1 = b0 / r22, b1 / r22
        ext[5], ext[7], ext[6], ext[8] = a0, a1, b0, b1
        if i >= n_transient:
            sums[0] += np.log(r11)
            sums[1] += np.log(r22)
    return sums / ((n_steps - n_transient) * dt)


class PecoraCarrollLorenz(DynamicalSystem):
    r"""A Lorenz transmitter and a Pecora-Carroll receiver driven by one of its variables.

    The receiver is a copy of the Lorenz equations for the two variables
    that are not transmitted, with the transmitted signal substituted for
    the third. With drive ``"x"`` the receiver is

    .. math::

        \dot y' = x(\rho - z') - y', \qquad \dot z' = x y' - \beta z',

    and similarly for ``"y"`` and ``"z"``. The receiver synchronizes with the
    transmitter, :math:`(y', z') \to (y, z)` from any initial condition, when
    both conditional Lyapunov exponents of the receiver (its exponents
    along the transmitter's trajectory) are negative. For the standard
    parameters this holds for the ``x`` and ``y`` drives, with exponents
    about :math:`(-1.8, -1.9)` and exactly :math:`(-\beta, -\sigma)`, but not
    for the ``z`` drive, whose largest exponent is close to zero (Pecora and
    Carroll, Phys. Rev. Lett. 64, 821 (1990); Strogatz, *Nonlinear Dynamics
    and Chaos*, section 9.6).

    Parameters
    ----------
    drive : {"x", "y", "z"}, default "x"
        Transmitter variable sent to the receiver.
    sigma, rho, beta : float
        Lorenz parameters, defaults 10, 28 and 8/3.

    Attributes
    ----------
    response_indices : tuple of int
        Transmitter components copied by the receiver's ``(u, v)``.

    Examples
    --------
    >>> system = PecoraCarrollLorenz("x")
    >>> t, states = system.trajectory(n_steps=3000)
    >>> err = system.synchronization_error(states)
    >>> bool(err[0] > 1 and err[-1] < 1e-8)
    True
    """

    #: State dimension, always 5: ``(x, y, z, u, v)``.
    dim = 5

    def __init__(self, drive: str = "x", sigma: float = 10.0, rho: float = 28.0, beta: float = 8.0 / 3.0):
        if drive not in _DRIVES:
            raise InvalidParameterError(f"drive must be 'x', 'y' or 'z', got {drive!r}")
        self.drive = drive
        self.sigma = float(sigma)
        self.rho = float(rho)
        self.beta = float(beta)
        self.response_indices = _RESPONSE_INDICES[drive]

    @property
    def params(self) -> NDArray[np.float64]:
        """Parameter vector ``(sigma, rho, beta, drive_code)``."""
        return np.array([self.sigma, self.rho, self.beta, float(_DRIVES[self.drive])])

    def rhs(self, state: NDArray[np.float64], t: float) -> NDArray[np.float64]:
        """Evaluate the transmitter and receiver vector field.

        Parameters
        ----------
        state : ndarray of float, shape (5,)
            ``(x, y, z, u, v)``.
        t : float
            Current time (unused).

        Returns
        -------
        ndarray of float, shape (5,)
        """
        return np.asarray(_pc_lorenz_rhs(np.asarray(state, dtype=np.float64), t, self.params))

    def initial_state(self) -> NDArray[np.float64]:
        """Transmitter on the attractor at ``(1, 1, 1)``, receiver far from it at ``(-10, 30)``.

        Returns
        -------
        ndarray of float, shape (5,)
        """
        return np.array([1.0, 1.0, 1.0, -10.0, 30.0])

    def trajectory(
        self,
        state0: NDArray[np.float64] | None = None,
        t0: float = 0.0,
        dt: float = 0.01,
        n_steps: int = 5000,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Integrate transmitter and receiver together with RK4.

        Parameters
        ----------
        state0 : array_like of float, shape (5,), optional
            Defaults to :meth:`initial_state`.
        t0 : float, default 0.0
        dt : float, default 0.01
        n_steps : int, default 5000

        Returns
        -------
        times : ndarray of float, shape (n_steps + 1,)
        states : ndarray of float, shape (n_steps + 1, 5)
        """
        state0 = self.initial_state() if state0 is None else np.asarray(state0, dtype=np.float64)
        return rk4_integrate(_pc_lorenz_rhs, state0, t0, dt, n_steps, self.params)

    def synchronization_error(self, states: ArrayLike) -> NDArray[np.float64]:
        """Distance between the receiver and the transmitter components it copies.

        Parameters
        ----------
        states : array_like, shape (..., 5)

        Returns
        -------
        ndarray of float, shape (...)
        """
        s = np.asarray(states, dtype=np.float64)
        i, j = self.response_indices
        return np.hypot(s[..., 3] - s[..., i], s[..., 4] - s[..., j])

    def conditional_lyapunov_exponents(
        self,
        state0: NDArray[np.float64] | None = None,
        dt: float = 0.01,
        n_steps: int = 50000,
        n_transient: int = 2000,
    ) -> NDArray[np.float64]:
        """Lyapunov exponents of the receiver along the transmitter's trajectory.

        The Benettin QR method of
        :func:`~physicskit.chaos.utils.metrics.benettin_lyapunov_spectrum`
        restricted to the receiver: an orthonormal 2x2 frame is carried by
        the receiver's Jacobian (the transmitter is not perturbed), with RK4
        for both, and re-orthonormalized every step. Because the full
        Jacobian is block triangular, the full 5-dimensional spectrum is the
        Lorenz spectrum together with these two exponents.

        Parameters
        ----------
        state0 : array_like of float, shape (5,), optional
            Defaults to :meth:`initial_state`.
        dt : float, default 0.01
        n_steps : int, default 50000
        n_transient : int, default 2000
            Steps discarded before averaging.

        Returns
        -------
        ndarray of float, shape (2,)
            The two conditional exponents, largest first.

        Examples
        --------
        >>> lam = PecoraCarrollLorenz("y").conditional_lyapunov_exponents(n_steps=5000)
        >>> bool(np.allclose(lam, [-8 / 3, -10], atol=1e-6))
        True
        """
        state0 = self.initial_state() if state0 is None else np.asarray(state0, dtype=np.float64)
        if n_transient >= n_steps:
            raise InvalidParameterError("n_transient must be smaller than n_steps")
        lam = _pc_conditional_lyapunov(state0, float(dt), int(n_steps), int(n_transient), self.params)
        return np.sort(lam)[::-1]


# ---------------------------------------------------------------------------
# Ott-Grebogi-Yorke control of the Henon map
# ---------------------------------------------------------------------------


@dataclass
class OGYControl:
    """Result of :func:`ogy_control`.

    Attributes
    ----------
    states : ndarray, shape (n_iter + 1, 2)
        Orbit ``(x, y)`` of the controlled map.
    kicks : ndarray, shape (n_iter,)
        Parameter perturbation :math:`\\delta a_n` applied at each step (0
        when the controller is off or the orbit is too far away).
    fixed_point : ndarray, shape (2,)
        The stabilized fixed point :math:`(x^*, y^*)` of the unperturbed map.
    eigenvalues : tuple of float
        Unstable and stable eigenvalues of the Jacobian at the fixed point.
    capture_iteration : int or None
        First iteration from which the controller stays active until the
        end, or None if it never captures the orbit.
    """

    states: NDArray[np.float64]
    kicks: NDArray[np.float64]
    fixed_point: NDArray[np.float64]
    eigenvalues: tuple[float, float]
    capture_iteration: int | None


def ogy_control(
    a: float = 1.4,
    b: float = 0.3,
    max_kick: float = 0.01,
    n_iter: int = 2000,
    state0: ArrayLike = (0.0, 0.0),
    control_from: int = 0,
) -> OGYControl:
    r"""Stabilize the Henon map's unstable fixed point by small kicks to :math:`a` (OGY control).

    The map :math:`x' = 1 - a x^2 + y,\ y' = b x` has the saddle fixed point

    .. math::

        x^* = \frac{-(1 - b) + \sqrt{(1 - b)^2 + 4a}}{2a}, \qquad y^* = b x^*,

    (:math:`x^* = 0.6314` for the classic :math:`a = 1.4,\ b = 0.3`) embedded
    in the chaotic attractor. Near it,
    :math:`\delta z_{n+1} = J\,\delta z_n + \mathbf w\,\delta a_n` with
    :math:`\mathbf w = \partial F/\partial a = (-x^{*2}, 0)`. If
    :math:`\mathbf f_u` is the left eigenvector of :math:`J` for the
    unstable eigenvalue :math:`\lambda_u`, the kick

    .. math::

        \delta a_n = -\frac{\lambda_u\,\mathbf f_u\cdot\delta z_n}{\mathbf f_u\cdot\mathbf w}

    removes the unstable component of :math:`\delta z_{n+1}` and puts the
    orbit on the stable manifold. Ott, Grebogi and Yorke's point is that
    the kick is applied only when it is smaller than `max_kick`: the
    controller waits for the ergodic chaotic orbit to come close to the
    fixed point by itself, and then holds it there with arbitrarily small
    effort (Ott, Grebogi and Yorke, Phys. Rev. Lett. 64, 1196 (1990)).

    Parameters
    ----------
    a, b : float, default 1.4, 0.3
        Nominal Henon parameters.
    max_kick : float, default 0.01
        Largest allowed :math:`|\delta a|`.
    n_iter : int, default 2000
        Number of iterations.
    state0 : array_like, shape (2,), default (0, 0)
        Initial point.
    control_from : int, default 0
        Iteration at which the controller is switched on.

    Returns
    -------
    OGYControl

    Examples
    --------
    >>> res = ogy_control()
    >>> round(float(res.fixed_point[0]), 4)
    0.6314
    >>> bool(np.allclose(res.states[-1], res.fixed_point, atol=1e-12))
    True
    """
    if max_kick < 0:
        raise InvalidParameterError("max_kick must be non-negative")
    disc = (1 - b) ** 2 + 4 * a
    if a <= 0 or disc < 0:
        raise InvalidParameterError("the Henon map needs a > 0 for this fixed point")
    xs = (-(1 - b) + np.sqrt(disc)) / (2 * a)
    zs = np.array([xs, b * xs])
    J = np.array([[-2 * a * xs, 1.0], [b, 0.0]])
    w = np.array([-(xs**2), 0.0])
    lams, left = np.linalg.eig(J.T)
    iu = int(np.argmax(np.abs(lams)))
    lam_u, lam_s = float(lams[iu].real), float(lams[1 - iu].real)
    f_u = left[:, iu].real
    gain = -lam_u / float(f_u @ w)

    states = np.empty((n_iter + 1, 2))
    states[0] = np.asarray(state0, dtype=np.float64)
    kicks = np.zeros(n_iter)
    for n in range(n_iter):
        x, y = states[n]
        if n >= control_from:
            da = gain * float(f_u @ (states[n] - zs))
            if abs(da) <= max_kick:
                kicks[n] = da
        states[n + 1] = _henon_map_step(x, y, a + kicks[n], b)

    active = kicks != 0
    capture: int | None = None
    if n_iter and active[-1]:
        off = np.flatnonzero(~active)
        capture = int(off[-1] + 1) if off.size else 0
    return OGYControl(states, kicks, zs, (lam_u, lam_s), capture)
