r"""Polytropic stellar models via the Lane-Emden equation.

Uses **gravitational units with** :math:`G=1` by default -- every function
that needs it accepts ``G`` as a keyword argument, the same convention
:mod:`physicskit.relativity` uses for its own geometrized units.

- :func:`lane_emden` -- the dimensionless hydrostatic-equilibrium profile
  of a self-gravitating polytropic sphere.
- :class:`PolytropicStar` -- a physical star (radius, mass) built from one
  Lane-Emden solution.
- :func:`chandrasekhar_mass` -- the white-dwarf mass limit.
- :func:`main_sequence_luminosity` -- the empirical mass-luminosity relation.
- :func:`main_sequence_lifetime` -- the nuclear time scale, :math:`\tau\propto M/L`.
- :func:`isothermal_core_pressure` -- the surface pressure of an
  isothermal gas sphere.
- :func:`isothermal_core_max_pressure` -- the largest surface pressure an
  isothermal gas sphere of given mass can hold.
- :func:`schonberg_chandrasekhar_limit` -- the largest isothermal helium
  core a main-sequence envelope can support.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

from physicskit.constants import SOLAR_LUMINOSITY_W, SOLAR_MASS_KG, C

__all__ = [
    "lane_emden",
    "PolytropicStar",
    "chandrasekhar_mass",
    "main_sequence_luminosity",
    "main_sequence_lifetime",
    "isothermal_core_pressure",
    "isothermal_core_max_pressure",
    "schonberg_chandrasekhar_limit",
]

_JULIAN_YEAR_S = 365.25 * 86400.0


def lane_emden(n, xi_max=1000.0, n_points=2000):
    r"""Integrate the Lane-Emden equation for a polytrope of index ``n``.

    .. math::

        \frac{1}{\xi^2}\frac{d}{d\xi}\left(\xi^2\frac{d\theta}{d\xi}\right)
        + \theta^n = 0, \qquad \theta(0)=1,\ \theta'(0)=0

    the dimensionless hydrostatic-equilibrium profile of a self-gravitating
    sphere with equation of state :math:`P=K\rho^{1+1/n}`.

    Parameters
    ----------
    n : float
        Polytropic index.
    xi_max : float, default=1000.0
        Upper integration bound. Integration normally stops earlier, at the
        surface; the default is large enough to reach it for every
        :math:`n \le 4.9` (:math:`\xi_1 \approx 171` there, diverging as
        :math:`n \to 5`). For :math:`n \ge 5` there is no surface and the
        profile is returned out to ``xi_max``.
    n_points : int, default=2000
        Number of points to sample the returned arrays at.

    Returns
    -------
    xi : ndarray
        Dimensionless radius, from just above 0 to the surface (the first
        zero of :math:`\theta`) or, if none was found, to ``xi_max``.
    theta : ndarray
        The Lane-Emden function :math:`\theta(\xi)`. ``theta[-1] == 0``
        exactly when the surface was reached.

    Examples
    --------
    >>> xi, theta = lane_emden(0.0)
    >>> round(float(xi[-1]), 3)  # exact analytic surface is sqrt(6)
    2.449
    >>> xi, theta = lane_emden(4.0)
    >>> round(float(xi[-1]), 3)  # tabulated xi_1 for n=4
    14.972
    """
    xi0 = 1e-6
    theta0 = 1.0 - xi0**2 / 6.0
    dtheta0 = -xi0 / 3.0

    def rhs(xi, y):
        theta, dtheta = y
        theta_pos = max(theta, 0.0)
        d2theta = -(theta_pos**n) - (2.0 / xi) * dtheta
        return [dtheta, d2theta]

    def surface_event(xi, y):
        return y[0]

    surface_event.terminal = True  # type: ignore[attr-defined]  # solve_ivp event attribute
    surface_event.direction = -1  # type: ignore[attr-defined]

    sol = solve_ivp(
        rhs,
        [xi0, xi_max],
        [theta0, dtheta0],
        events=surface_event,
        dense_output=True,
        rtol=1e-9,
        atol=1e-11,
    )
    xi_surface = sol.t[-1]
    xi = np.linspace(xi0, xi_surface, n_points)
    theta = sol.sol(xi)[0]
    theta = np.clip(theta, 0.0, None)
    if sol.status == 1:  # stopped at the surface event
        theta[-1] = 0.0
    return xi, theta


class PolytropicStar:
    r"""A physical polytropic star built from one Lane-Emden solution.

    Parameters
    ----------
    n : float
        Polytropic index, :math:`P=K\rho^{1+1/n}`.
    K : float
        Polytropic constant.
    rho_c : float
        Central density.
    G : float, default=1.0
        Gravitational constant.

    Raises
    ------
    ValueError
        If the Lane-Emden solution has no surface (:math:`n \ge 5`, where
        the polytrope's radius is infinite).

    Examples
    --------
    >>> star = PolytropicStar(n=0.0, K=1.0, rho_c=1.0)
    >>> round(star.mass / (4 / 3 * np.pi * star.radius**3 * star.rho_c), 3)
    1.0
    """

    def __init__(self, n, K, rho_c, G=1.0):
        self.n = n
        self.K = K
        self.rho_c = rho_c
        self.G = G
        self._xi, self._theta = lane_emden(n)
        if self._theta[-1] > 0.0:
            raise ValueError(f"the n={n} Lane-Emden solution has no surface by xi={self._xi[-1]:g}; polytropes with n >= 5 have infinite radius")

    @property
    def xi1(self):
        r"""The dimensionless surface radius :math:`\xi_1`, the first zero of the Lane-Emden solution."""
        return float(self._xi[-1])

    @property
    def alpha(self):
        r"""Physical length scale, :math:`\alpha=\sqrt{(n+1)K\rho_c^{1/n-1}/(4\pi G)}`."""
        if self.n == 0:
            exponent = -1.0
        else:
            exponent = 1.0 / self.n - 1.0
        return float(np.sqrt((self.n + 1) * self.K * self.rho_c**exponent / (4.0 * np.pi * self.G)))

    @property
    def radius(self):
        r"""Physical stellar radius, :math:`R=\alpha\xi_1`."""
        return self.alpha * self.xi1

    @property
    def mass(self):
        r"""Physical stellar mass, :math:`M=4\pi\alpha^3\rho_c\left[-\xi_1^2\theta'(\xi_1)\right]`."""
        # Second-order one-sided difference on the uniform xi grid.
        h = self._xi[-1] - self._xi[-2]
        dtheta_surface = (3.0 * self._theta[-1] - 4.0 * self._theta[-2] + self._theta[-3]) / (2.0 * h)
        return float(4.0 * np.pi * self.alpha**3 * self.rho_c * (-(self.xi1**2) * dtheta_surface))


def chandrasekhar_mass(mu_e=2.0):
    r"""The Chandrasekhar mass limit, in solar masses.

    .. math::

        M_{\rm Ch} \approx \frac{5.83}{\mu_e^2}\ M_\odot

    (the standard numerical prefactor from the n=3 polytrope /
    relativistic-electron-degeneracy treatment; see e.g. Kippenhahn,
    Weigert & Weiss, *Stellar Structure and Evolution*).

    Parameters
    ----------
    mu_e : float, default=2.0
        Mean molecular weight per electron (2.0 for carbon/oxygen white
        dwarfs).

    Returns
    -------
    float
        Mass limit, in solar masses.

    Examples
    --------
    >>> M = chandrasekhar_mass(2.0)
    >>> 1.2 < M < 1.5
    True
    """
    return 5.83 / mu_e**2


def main_sequence_luminosity(mass_solar):
    r"""Empirical main-sequence mass-luminosity relation, :math:`L/L_\odot\approx(M/M_\odot)^{3.5}`.

    Valid roughly for main-sequence stars in the 0.5-10 solar mass range;
    this is a pure empirical power law, not derived from first-principles
    stellar structure.

    Parameters
    ----------
    mass_solar : float
        Mass, in solar masses.

    Returns
    -------
    float
        Luminosity, in solar luminosities.

    Examples
    --------
    >>> round(main_sequence_luminosity(1.0), 6)
    1.0
    """
    return mass_solar**3.5


def main_sequence_lifetime(mass_solar, core_fraction=0.1, efficiency=0.007):
    r"""Main-sequence lifetime, in years: the nuclear time scale.

    .. math::

        \tau_{\rm MS} = \frac{f_{\rm core}\,\epsilon\,Mc^2}{L(M)}
        \approx 10^{10}\ {\rm yr}\left(\frac{M}{M_\odot}\right)^{-2.5}

    A star leaves the main sequence once the hydrogen in its core, a
    fraction :math:`f_{\rm core}\approx 0.1` of its mass (about the
    Schönberg-Chandrasekhar limit, :func:`schonberg_chandrasekhar_limit`),
    has fused to helium, releasing :math:`\epsilon\approx 0.007` of its
    rest energy. :math:`L(M)` is :func:`main_sequence_luminosity`, so the
    lifetime scales as :math:`M/M^{3.5}=M^{-2.5}` (Carroll and Ostlie,
    *An Introduction to Modern Astrophysics*, 2nd ed., section 10.3, and
    chapter 13).

    Parameters
    ----------
    mass_solar : float or array_like
        Mass, in solar masses.
    core_fraction : float, default=0.1
        Fraction of the mass burnt before the star leaves the main sequence.
    efficiency : float, default=0.007
        Fraction of the rest energy released by hydrogen burning,
        :math:`(4m_p - m_{\rm He})/(4m_p)`.

    Returns
    -------
    float or ndarray
        Lifetime, in years.

    Examples
    --------
    >>> round(main_sequence_lifetime(1.0) / 1e9, 1)  # the Sun, in Gyr
    10.4
    >>> round(main_sequence_lifetime(1.0) / main_sequence_lifetime(10.0))  # 10**2.5
    316
    """
    mass_solar = np.asarray(mass_solar, dtype=float)
    luminosity_w = main_sequence_luminosity(mass_solar) * SOLAR_LUMINOSITY_W
    tau = core_fraction * efficiency * mass_solar * SOLAR_MASS_KG * C**2 / luminosity_w / _JULIAN_YEAR_S
    return float(tau) if tau.ndim == 0 else tau


def _isothermal_sphere(xi_max=50.0):
    """Dense solution of Emden's isothermal equation, psi(0) = psi'(0) = 0."""
    xi0 = 1e-6

    def rhs(xi, y):
        return [y[1], np.exp(-y[0]) - 2.0 * y[1] / xi]

    return solve_ivp(rhs, [xi0, xi_max], [xi0**2 / 6.0, xi0 / 3.0], dense_output=True, rtol=1e-11, atol=1e-13)


_ISOTHERMAL_SPHERE = None


def _isothermal_solution():
    global _ISOTHERMAL_SPHERE
    if _ISOTHERMAL_SPHERE is None:
        _ISOTHERMAL_SPHERE = _isothermal_sphere()
    return _ISOTHERMAL_SPHERE


def isothermal_core_pressure(xi0, core_mass=1.0, sound_speed=1.0, G=1.0):
    r"""Surface pressure of an isothermal gas sphere of given mass cut at radius ``xi0``.

    .. math::

        P(\xi_0) = \frac{c_s^8}{G^3 M^2}\,
        \frac{\xi_0^4\,\psi'(\xi_0)^2\,e^{-\psi(\xi_0)}}{4\pi},

    with :math:`\psi` the solution of Emden's isothermal equation (see
    :func:`isothermal_core_max_pressure`).

    Parameters
    ----------
    xi0 : float or array_like
        Dimensionless radius of the surface, between 1e-6 and 50.
    core_mass : float, default=1.0
        Mass of the sphere.
    sound_speed : float, default=1.0
        Isothermal sound speed.
    G : float, default=1.0
        Gravitational constant.

    Returns
    -------
    float or ndarray
        Surface pressure.

    Examples
    --------
    >>> round(float(isothermal_core_pressure(6.451)), 3)
    1.398
    """
    psi, dpsi = _isothermal_solution().sol(np.asarray(xi0, dtype=float))
    coefficient = xi0**4 * dpsi**2 * np.exp(-psi) / (4.0 * np.pi)
    return coefficient * sound_speed**8 / (G**3 * core_mass**2)


def isothermal_core_max_pressure(core_mass, sound_speed, G=1.0, return_details=False):
    r"""The largest surface pressure an isothermal gas sphere of given mass can hold.

    An isothermal sphere, :math:`\rho=\rho_c e^{-\psi(\xi)}` with
    :math:`r=\xi\, c_s/\sqrt{4\pi G\rho_c}`, solves Emden's equation

    .. math::

        \frac{1}{\xi^2}\frac{d}{d\xi}\left(\xi^2\frac{d\psi}{d\xi}\right)
        = e^{-\psi}, \qquad \psi(0)=\psi'(0)=0.

    Cut at :math:`\xi_0` and holding mass :math:`M`, its surface pressure is

    .. math::

        P(\xi_0) = \frac{c_s^8}{G^3 M^2}\,
        \frac{\xi_0^4\,\psi'(\xi_0)^2\,e^{-\psi(\xi_0)}}{4\pi},

    which rises to a maximum of :math:`1.40\,c_s^8/(G^3M^2)` at
    :math:`\xi_0=6.45` and then falls. A helium core at the temperature
    of the hydrogen-burning shell around it is such a sphere: it cannot
    push back with more than this pressure, so above some mass the
    envelope crushes it -- the Schönberg-Chandrasekhar limit. The same
    maximum bounds a pressure-confined cloud (Ebert 1955; Bonnor 1956).

    Parameters
    ----------
    core_mass : float
        Mass of the isothermal sphere.
    sound_speed : float
        Isothermal sound speed, :math:`c_s^2=kT/(\mu m_H)`.
    G : float, default=1.0
        Gravitational constant.
    return_details : bool, default=False
        If True, also return the dimensionless coefficient and :math:`\xi_0`.

    Returns
    -------
    float or tuple of float
        The maximum pressure, or ``(pressure, coefficient, xi0)`` if
        ``return_details``.

    Examples
    --------
    >>> P, coefficient, xi0 = isothermal_core_max_pressure(1.0, 1.0, return_details=True)
    >>> round(coefficient, 3), round(xi0, 2)
    (1.398, 6.45)
    >>> round(isothermal_core_max_pressure(2.0, 1.0) / P, 6)  # P_max scales as M^-2
    0.25
    """
    res = minimize_scalar(lambda x: -float(isothermal_core_pressure(x)), bounds=(3.0, 10.0), method="bounded", options={"xatol": 1e-10})
    coefficient = float(-res.fun)
    pressure = coefficient * sound_speed**8 / (G**3 * core_mass**2)
    if return_details:
        return pressure, coefficient, float(res.x)
    return pressure


def schonberg_chandrasekhar_limit(mu_env=0.6, mu_core=1.3):
    r"""The Schönberg-Chandrasekhar limit: the largest isothermal core, as a fraction of the stellar mass.

    .. math::

        \left(\frac{M_{\rm core}}{M}\right)_{\rm SC}
        \approx 0.37\left(\frac{\mu_{\rm env}}{\mu_{\rm core}}\right)^2

    Matching the largest pressure an isothermal core can hold,
    :math:`P\propto T^4/(\mu_{\rm core}^4 M_{\rm core}^2)`
    (:func:`isothermal_core_max_pressure`), to the pressure an envelope of
    temperature :math:`T\propto\mu_{\rm env}M/R` exerts on it,
    :math:`P\propto M^2/R^4`, gives the :math:`(\mu_{\rm env}/\mu_{\rm
    core})^2` scaling; the coefficient 0.37 is from fits to envelope models
    (M. Schönberg and S. Chandrasekhar, *Astrophys. J.* **96**, 161 (1942);
    Carroll and Ostlie, eq. 13.1). A core grown past the limit contracts,
    ending the main sequence.

    Parameters
    ----------
    mu_env : float, default=0.6
        Mean molecular weight of the envelope (ionized solar mix).
    mu_core : float, default=1.3
        Mean molecular weight of the core (ionized helium, 4/3).

    Returns
    -------
    float
        Largest core mass, as a fraction of the stellar mass.

    Examples
    --------
    >>> round(schonberg_chandrasekhar_limit(), 2)  # about 8% for a helium core
    0.08
    """
    return 0.37 * (mu_env / mu_core) ** 2
