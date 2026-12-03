"""Shear, buoyancy and rotation-driven instabilities: Kelvin-Helmholtz, Rayleigh-Taylor and Taylor-Couette.

Both instabilities turn a smooth base state (a shear layer, a stratified
interface) into vigorous mixing given only an infinitesimal perturbation --
the base state is *linearly unstable*, not just occasionally disturbed into
instability. This module pairs each initial condition with the linear
growth-rate law that predicts how fast its seeding ripple should grow, and
with a full nonlinear simulation (built on
:mod:`physicskit.fluids.systems.navier_stokes`) that grows it well past the
point where the linear theory stops applying, into the rolled-up vortices
(Kelvin-Helmholtz) or mushroom-shaped plumes (Rayleigh-Taylor) these
instabilities are named for.

Flow between rotating cylinders (:func:`circular_couette_velocity`) is
stable by Rayleigh's inviscid criterion (:func:`rayleigh_criterion`) only
if the angular momentum grows outward; otherwise viscosity holds it until
the Taylor number reaches the critical value of
:func:`taylor_couette_critical`, where axisymmetric Taylor vortices appear
(Taylor, Phil. Trans. R. Soc. A 223, 289 (1923)).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import eig
from scipy.optimize import minimize_scalar

from physicskit.fluids.core.timestepping import integrate_boussinesq, integrate_vorticity_streamfunction
from physicskit.fluids.exceptions import InvalidParameterError
from physicskit.fluids.systems.convection import _chebyshev

__all__ = [
    "kelvin_helmholtz_ic",
    "kelvin_helmholtz_growth_rate",
    "simulate_kelvin_helmholtz",
    "rayleigh_taylor_ic",
    "rayleigh_taylor_growth_rate",
    "simulate_rayleigh_taylor",
    "circular_couette_velocity",
    "rayleigh_criterion",
    "taylor_couette_marginal_taylor",
    "taylor_couette_critical",
]


def kelvin_helmholtz_ic(n: int, length: float, shear_width: float = 0.1, perturbation_amplitude: float = 0.05) -> NDArray[np.float64]:
    """Vorticity initial condition for the Kelvin-Helmholtz shear-layer instability.

    A thin vortex sheet at mid-domain, with a small sinusoidal ripple that
    seeds the instability: under
    :class:`physicskit.fluids.systems.navier_stokes.NavierStokes2D`, the
    ripple's amplitude grows -- initially at the rate predicted by
    :func:`kelvin_helmholtz_growth_rate` -- as the shear layer rolls up into
    a row of discrete "cat's eye" vortices.

    Parameters
    ----------
    n : int
        Number of grid points along each axis.
    length : float
        Physical domain size.
    shear_width : float, default 0.1
        Thickness of the vortex sheet.
    perturbation_amplitude : float, default 0.05
        Amplitude of the seeding sinusoidal ripple.

    Returns
    -------
    ndarray of float, shape (n, n)
        Vorticity field.

    Examples
    --------
    >>> omega0 = kelvin_helmholtz_ic(64, 2 * 3.141592653589793)
    >>> omega0.shape
    (64, 64)
    >>> bool(omega0.max() > 0)
    True
    """
    x = np.linspace(0, length, n, endpoint=False)
    X, Y = np.meshgrid(x, x, indexing="ij")
    y0 = length / 2
    base = (1.0 / shear_width) / np.cosh((Y - y0) / shear_width) ** 2
    ripple = perturbation_amplitude * np.sin(2 * np.pi * X / length) * np.exp(-(((Y - y0) / (length / 4)) ** 2))
    return base + ripple


def kelvin_helmholtz_growth_rate(k: float, delta_u: float) -> float:
    """Inviscid linear growth rate of a Kelvin-Helmholtz-unstable vortex sheet.

    For a vortex sheet (an infinitesimally thin shear layer with a velocity
    jump `delta_u` across it), linear stability analysis of the Euler
    equations gives a perturbation of wavenumber `k` growing as
    :math:`e^{\\sigma t}` with

    .. math::

        \\sigma(k) = \\frac{k\\,\\Delta u}{2},

    unstable at *every* wavenumber with no threshold velocity -- unlike,
    say, the Rayleigh-Taylor instability below, which is stabilized at short
    wavelength by surface tension or diffusion. A shear layer of finite
    thickness `shear_width` (as built by :func:`kelvin_helmholtz_ic`)
    instead has a fastest-growing wavelength comparable to the layer
    thickness, with growth cut off entirely for :math:`k\\,(\\text{shear
    width})` large (Michalke, 1964); this vortex-sheet limit is the
    thin-layer, small-``k`` approximation to that fuller theory, and is what
    the shear-layer roll-up in :func:`kelvin_helmholtz_ic` grows at
    initially, before finite-thickness and nonlinear effects take over.

    Parameters
    ----------
    k : float
        Perturbation wavenumber (angular, :math:`2\\pi/\\lambda`).
    delta_u : float
        Velocity jump across the shear layer.

    Returns
    -------
    float
        Growth rate :math:`\\sigma`, in units of inverse time.

    Examples
    --------
    >>> round(kelvin_helmholtz_growth_rate(k=1.0, delta_u=2.0), 6)
    1.0
    """
    return 0.5 * k * delta_u


def simulate_kelvin_helmholtz(omega0: NDArray[np.float64], nu: float, dt: float, steps: int, length: float) -> dict[str, NDArray[np.float64]]:
    """Time-step the 2D incompressible Kelvin-Helmholtz shear layer with RK4.

    A thin wrapper around
    :func:`physicskit.fluids.core.timestepping.integrate_vorticity_streamfunction`
    -- the same pseudo-spectral vorticity-streamfunction Navier-Stokes
    engine :func:`simulate_rayleigh_taylor` builds its Boussinesq extension
    on -- evolving :func:`kelvin_helmholtz_ic` through the roll-up of its
    seeded ripple into the characteristic "cat's-eye" vortex row, well past
    the point :func:`kelvin_helmholtz_growth_rate`'s linear-theory
    exponential growth stops applying.

    Parameters
    ----------
    omega0 : ndarray of float, shape (n, n)
        Initial vorticity field, as from :func:`kelvin_helmholtz_ic`.
    nu : float
        Kinematic viscosity; must be positive.
    dt : float
        Time step.
    steps : int
        Number of RK4 steps to advance.
    length : float
        Physical domain size.

    Returns
    -------
    dict
        ``{"omega": ..., "psi": ..., "u": ..., "v": ...}`` at the final time.

    Raises
    ------
    InvalidParameterError
        If `nu` is not positive.

    See Also
    --------
    kelvin_helmholtz_ic : Builds the initial condition consumed here.
    kelvin_helmholtz_growth_rate : The linear-theory prediction this simulation exceeds nonlinearly.
    simulate_rayleigh_taylor : The companion buoyancy-driven instability, built on the same engine.

    Examples
    --------
    >>> import numpy as np
    >>> n, length = 96, 2 * np.pi
    >>> omega0 = kelvin_helmholtz_ic(n, length, shear_width=0.1, perturbation_amplitude=0.05)
    >>> result = simulate_kelvin_helmholtz(omega0, nu=0.001, dt=0.0025, steps=50, length=length)
    >>> result["omega"].shape
    (96, 96)
    """
    if nu <= 0:
        raise InvalidParameterError(f"nu (kinematic viscosity) must be positive, got {nu}")
    return integrate_vorticity_streamfunction(omega0, nu, dt, steps, length)


def rayleigh_taylor_ic(
    n: int, length: float, atwood_number: float, perturbation_amplitude: float = 0.02, interface_position: float | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Vorticity and buoyancy initial condition for the Rayleigh-Taylor instability.

    A denser fluid layer sits atop a lighter one (heavy-on-top is exactly
    the unstable arrangement), separated by an interface at mid-domain with
    a small sinusoidal ripple, evolved through
    :func:`simulate_rayleigh_taylor`. Vorticity starts at exactly zero: in
    the Boussinesq system, all vorticity generation comes from the
    baroclinic torque acting on the rippled density interface once gravity
    is switched on (see :func:`physicskit.fluids.core.timestepping.buoyant_vorticity_rhs`).

    Parameters
    ----------
    n : int
        Number of grid points along each axis.
    length : float
        Physical domain size.
    atwood_number : float
        The Atwood number :math:`A=(\\rho_{heavy}-\\rho_{light})/(\\rho_{heavy}+\\rho_{light})`,
        :math:`0 < A < 1`, setting the buoyancy jump across the interface.
    perturbation_amplitude : float, default 0.02
        Amplitude of the seeding sinusoidal ripple on the interface.
    interface_position : float, optional
        Vertical position of the unperturbed interface; defaults to
        ``length / 2``.

    Returns
    -------
    omega0 : ndarray of float, shape (n, n)
        Initial vorticity field (identically zero).
    buoyancy0 : ndarray of float, shape (n, n)
        Initial buoyancy field: :math:`+A` below the interface (light fluid),
        :math:`-A` above it (heavy fluid), smoothed over one grid cell so the
        spectral derivatives it feeds resolve without ringing.

    Raises
    ------
    InvalidParameterError
        If `atwood_number` is not in ``(0, 1)``.

    Examples
    --------
    >>> omega0, buoyancy0 = rayleigh_taylor_ic(64, 2 * 3.141592653589793, atwood_number=0.3)
    >>> bool(np.all(omega0 == 0.0))
    True
    >>> bool(buoyancy0.max() > 0 > buoyancy0.min())
    True
    """
    if not 0.0 < atwood_number < 1.0:
        raise InvalidParameterError(f"atwood_number must be in (0, 1), got {atwood_number}")
    x = np.linspace(0, length, n, endpoint=False)
    X, Y = np.meshgrid(x, x, indexing="ij")
    y0 = length / 2 if interface_position is None else interface_position
    smoothing = length / n
    ripple = perturbation_amplitude * np.cos(2 * np.pi * X / length)
    buoyancy0 = -atwood_number * np.tanh((Y - y0 - ripple) / smoothing)
    omega0 = np.zeros_like(X)
    return omega0, buoyancy0


def rayleigh_taylor_growth_rate(k: float, atwood_number: float, g: float = 1.0) -> float:
    """Linear growth rate of the Rayleigh-Taylor instability.

    For two inviscid, semi-infinite fluid layers (heavy density
    :math:`\\rho_2` on top of light density :math:`\\rho_1`, gravity `g`
    pointing from the heavy into the light layer), a perturbation of
    wavenumber `k` on the interface grows as :math:`e^{\\sigma t}` with

    .. math::

        \\sigma(k) = \\sqrt{A\\,g\\,k}, \\qquad
        A = \\frac{\\rho_2-\\rho_1}{\\rho_2+\\rho_1}

    (Rayleigh, 1883; Taylor, 1950), unstable at every wavenumber in the
    idealized inviscid limit -- real fluids are cut off at short wavelength
    by viscosity and surface tension, which :func:`simulate_rayleigh_taylor`
    supplies dynamically via its buoyancy diffusivity.

    Parameters
    ----------
    k : float
        Perturbation wavenumber (angular, :math:`2\\pi/\\lambda`).
    atwood_number : float
        The Atwood number :math:`A`, :math:`0 < A < 1`.
    g : float, default 1.0
        Gravitational acceleration, pointing from the heavy layer into the light one.

    Returns
    -------
    float
        Growth rate :math:`\\sigma`, in units of inverse time.

    Raises
    ------
    InvalidParameterError
        If `atwood_number` is not in ``(0, 1)`` or `k` is negative.

    Examples
    --------
    >>> round(rayleigh_taylor_growth_rate(k=2.0, atwood_number=0.5, g=1.0), 6)
    1.0
    """
    if not 0.0 < atwood_number < 1.0:
        raise InvalidParameterError(f"atwood_number must be in (0, 1), got {atwood_number}")
    if k < 0:
        raise InvalidParameterError(f"k must be non-negative, got {k}")
    return float(np.sqrt(atwood_number * g * k))


def simulate_rayleigh_taylor(
    omega0: NDArray[np.float64],
    buoyancy0: NDArray[np.float64],
    nu: float,
    kappa: float,
    g: float,
    dt: float,
    steps: int,
    length: float,
) -> dict[str, NDArray[np.float64]]:
    """Time-step the Boussinesq Rayleigh-Taylor system with RK4.

    Evolves the coupled vorticity-buoyancy equations of
    :func:`physicskit.fluids.core.timestepping.buoyant_vorticity_rhs`
    (scaled by the gravitational acceleration `g`) starting from
    :func:`rayleigh_taylor_ic`, through the roll-up of the rippled interface
    into the characteristic Rayleigh-Taylor mushroom plumes.

    Parameters
    ----------
    omega0 : ndarray of float, shape (n, n)
        Initial vorticity field, as from :func:`rayleigh_taylor_ic`.
    buoyancy0 : ndarray of float, shape (n, n)
        Initial buoyancy field, as from :func:`rayleigh_taylor_ic`.
    nu : float
        Kinematic viscosity; must be positive.
    kappa : float
        Buoyancy (density) diffusivity; must be positive.
    g : float
        Gravitational acceleration; must be positive.
    dt : float
        Time step.
    steps : int
        Number of RK4 steps to advance.
    length : float
        Physical domain size.

    Returns
    -------
    dict
        ``{"omega": ..., "buoyancy": ..., "psi": ..., "u": ..., "v": ...}`` at
        the final time.

    Raises
    ------
    InvalidParameterError
        If `nu`, `kappa`, or `g` is not positive.

    See Also
    --------
    rayleigh_taylor_ic : Builds the initial condition consumed here.
    rayleigh_taylor_growth_rate : The linear-theory prediction this simulation exceeds nonlinearly.
    """
    if nu <= 0:
        raise InvalidParameterError(f"nu (kinematic viscosity) must be positive, got {nu}")
    if kappa <= 0:
        raise InvalidParameterError(f"kappa (buoyancy diffusivity) must be positive, got {kappa}")
    if g <= 0:
        raise InvalidParameterError(f"g (gravitational acceleration) must be positive, got {g}")
    return integrate_boussinesq(omega0, buoyancy0, nu, kappa, g, dt, steps, length)


# --- Taylor-Couette flow ------------------------------------------------------


def circular_couette_velocity(r: ArrayLike, R1: float, R2: float, Omega1: float, Omega2: float = 0.0):
    r"""Azimuthal velocity of circular Couette flow between rotating cylinders.

    The steady viscous flow between an inner cylinder of radius
    :math:`R_1` turning at :math:`\Omega_1` and an outer one of radius
    :math:`R_2` turning at :math:`\Omega_2` is
    :math:`v(r) = A r + B/r` with

    .. math::

        A = \frac{\Omega_2 R_2^2 - \Omega_1 R_1^2}{R_2^2 - R_1^2}, \qquad
        B = \frac{(\Omega_1 - \Omega_2) R_1^2 R_2^2}{R_2^2 - R_1^2}

    (Chandrasekhar, *Hydrodynamic and Hydromagnetic Stability*, 1961,
    sec. 66). The :math:`B/r` part is an irrotational vortex and the
    :math:`Ar` part a solid-body rotation.

    Parameters
    ----------
    r : float or array_like
        Radius, :math:`R_1 \le r \le R_2`.
    R1, R2 : float
        Inner and outer radii, :math:`0 < R_1 < R_2`.
    Omega1, Omega2 : float
        Angular velocities of the inner and outer cylinders.

    Returns
    -------
    float or numpy.ndarray

    Examples
    --------
    >>> round(circular_couette_velocity(1.0, 1.0, 2.0, 3.0), 12), round(circular_couette_velocity(2.0, 1.0, 2.0, 3.0), 12)
    (3.0, 0.0)
    """
    if not 0 < R1 < R2:
        raise InvalidParameterError(f"need 0 < R1 < R2, got R1={R1}, R2={R2}")
    A = (Omega2 * R2**2 - Omega1 * R1**2) / (R2**2 - R1**2)
    B = (Omega1 - Omega2) * R1**2 * R2**2 / (R2**2 - R1**2)
    r = np.asarray(r, dtype=float)
    v = A * r + B / r
    return float(v) if v.ndim == 0 else v


def rayleigh_criterion(R1: float, R2: float, Omega1: float, Omega2: float = 0.0) -> bool:
    r"""Rayleigh's inviscid criterion for circular Couette flow: is it stable?

    A rotating inviscid flow is stable to axisymmetric disturbances when the
    angular momentum :math:`(r^2\Omega)^2` grows outward everywhere
    (Rayleigh, Proc. R. Soc. A 93, 148 (1917)). For Couette flow
    :math:`r^2\Omega = Ar^2 + B`, and with :math:`\Omega_1 > 0` the
    criterion reduces to :math:`\Omega_2 R_2^2 \ge \Omega_1 R_1^2`, i.e.
    :math:`\mu \ge \eta^2` with :math:`\mu = \Omega_2/\Omega_1` and
    :math:`\eta = R_1/R_2`. Counter-rotating cylinders are always
    unstable near the inner wall.

    Parameters
    ----------
    R1, R2, Omega1, Omega2 : float
        As in :func:`circular_couette_velocity`.

    Returns
    -------
    bool
        ``True`` if the Rayleigh discriminant
        :math:`\Phi = r^{-3}\,d(r^2\Omega)^2/dr` is non-negative on the
        whole gap.

    Examples
    --------
    Outer cylinder at rest: unstable; outer only: stable.

    >>> rayleigh_criterion(1.0, 2.0, 1.0, 0.0), rayleigh_criterion(1.0, 2.0, 0.0, 1.0)
    (False, True)
    """
    if not 0 < R1 < R2:
        raise InvalidParameterError(f"need 0 < R1 < R2, got R1={R1}, R2={R2}")
    A = (Omega2 * R2**2 - Omega1 * R1**2) / (R2**2 - R1**2)
    B = (Omega1 - Omega2) * R1**2 * R2**2 / (R2**2 - R1**2)
    # Phi = 4 A (A r^2 + B) / r^2 = 4 A Omega(r), and Omega(r) is monotonic, so check the walls
    return bool(A * (A * R1**2 + B) >= 0 and A * (A * R2**2 + B) >= 0)


def _taylor_operators(n: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    # Chebyshev points on 0 <= zeta <= 1 (zeta = (1 - x)/2) and d/dzeta
    x, D = _chebyshev(n)
    return (1 - x) / 2, -2.0 * D


def taylor_couette_marginal_taylor(a: float, mu: float = 0.0, n: int = 24) -> float:
    r"""Taylor number at which axisymmetric vortices of wavenumber ``a`` are marginal, narrow gap.

    In the narrow-gap limit :math:`d = R_2 - R_1 \ll R_1`, onset is
    stationary and the radial and azimuthal velocity perturbations
    :math:`u(\zeta)`, :math:`v(\zeta)` on :math:`0 \le \zeta \le 1` satisfy
    (Chandrasekhar 1961, sec. 71; Drazin and Reid, *Hydrodynamic
    Stability*, sec. 17)

    .. math::

        (D^2 - a^2)^2 u = (1 + \alpha\zeta)\, v, \qquad
        (D^2 - a^2)\, v = -T a^2 u, \qquad \alpha = \mu - 1,

    with :math:`u = Du = v = 0` on both walls, and
    :math:`T = -4A\Omega_1 d^4/\nu^2 \approx 2(1 - \mu)\Omega_1^2 R_1 d^3/\nu^2`.
    For :math:`\mu \to 1` this is exactly the rigid-walled Rayleigh-Bénard
    problem, :math:`u \leftrightarrow W` and :math:`v \leftrightarrow T a^2\theta`.
    The problem is solved by Chebyshev collocation, with the differentiation
    matrix of :class:`~physicskit.fluids.systems.convection.RayleighBenardWalls2D`.

    Parameters
    ----------
    a : float
        Axial wavenumber in units of :math:`1/d`.
    mu : float, default=0.0
        :math:`\Omega_2/\Omega_1`; 0 for a fixed outer cylinder.
    n : int, default=24
        Chebyshev polynomial degree; 20 already gives 12 digits.

    Returns
    -------
    float
        Smallest positive marginal :math:`T`.

    Examples
    --------
    >>> round(taylor_couette_marginal_taylor(3.117, mu=1.0), 1)
    1707.8
    """
    if a <= 0:
        raise InvalidParameterError(f"a must be positive, got {a}")
    zeta, D = _taylor_operators(n)
    m = n + 1
    eye = np.eye(m)
    L2 = D @ D - a**2 * eye
    L4 = L2 @ L2
    A = np.zeros((2 * m, 2 * m))
    B = np.zeros((2 * m, 2 * m))
    A[:m, :m] = L4
    A[:m, m:] = -np.diag(1 + (mu - 1) * zeta)
    A[m:, m:] = L2
    B[m:, :m] = eye  # L2 v = lam u with lam = -T a^2
    # boundary rows: u = 0 and Du = 0 at both walls, v = 0 at both walls
    for row, op in [(0, eye[0]), (m - 1, eye[-1]), (1, D[0]), (m - 2, D[-1])]:
        A[row] = 0.0
        B[row] = 0.0
        A[row, :m] = op
    for row in (m, 2 * m - 1):
        A[row] = 0.0
        B[row] = 0.0
        A[row, row] = 1.0
    lam = eig(A, B, right=False)
    lam = lam[np.isfinite(lam)]
    T = -lam.real[np.abs(lam.imag) < 1e-6 * np.abs(lam)] / a**2
    T = T[T > 0]
    if T.size == 0:
        raise InvalidParameterError(f"no positive marginal Taylor number for a={a}, mu={mu}")
    return float(T.min())


def taylor_couette_critical(mu: float = 0.0, n: int = 24) -> tuple[float, float]:
    r"""Critical Taylor number and axial wavenumber for the onset of Taylor vortices, narrow gap.

    Minimizes :func:`taylor_couette_marginal_taylor` over :math:`a`. As
    :math:`\mu \to 1` the result is the rigid Rayleigh-Bénard
    :math:`(1707.76, 3.117)`; with the outer cylinder at rest it is
    :math:`(3389.9, 3.127)`, within 1% of the averaged estimate
    :math:`2 \times 1708/(1 + \mu)` (Chandrasekhar 1961, secs. 71-72;
    Drazin and Reid, sec. 17).

    Parameters
    ----------
    mu : float, default=0.0
        :math:`\Omega_2/\Omega_1`. In the narrow gap the flow is
        Rayleigh-unstable for :math:`\mu < 1`; for counter-rotation
        (:math:`\mu < 0`) the outer part of the gap is stable and the
        estimate above fails.
    n : int, default=24

    Returns
    -------
    T_c, a_c : float

    Examples
    --------
    >>> T_c, a_c = taylor_couette_critical(mu=0.0)
    >>> round(T_c, 1), round(a_c, 3)
    (3389.9, 3.127)
    """
    res = minimize_scalar(lambda a: taylor_couette_marginal_taylor(a, mu, n), bounds=(1.5, 6.0), method="bounded", options={"xatol": 1e-7})
    return float(res.fun), float(res.x)
