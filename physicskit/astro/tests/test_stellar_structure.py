import numpy as np
import pytest

from physicskit.astro.stellar_structure import (
    PolytropicStar,
    chandrasekhar_mass,
    isothermal_core_max_pressure,
    isothermal_core_pressure,
    lane_emden,
    main_sequence_lifetime,
    main_sequence_luminosity,
    schonberg_chandrasekhar_limit,
)


def test_lane_emden_n0_matches_analytic_solution():
    xi, theta = lane_emden(0.0)
    assert xi[-1] == pytest.approx(np.sqrt(6.0), rel=1e-3)
    # analytic: theta(xi) = 1 - xi^2/6
    analytic = 1.0 - xi**2 / 6.0
    assert theta == pytest.approx(analytic, abs=2e-3)


def test_lane_emden_n1_matches_analytic_solution():
    xi, theta = lane_emden(1.0)
    assert xi[-1] == pytest.approx(np.pi, rel=1e-3)
    # analytic: theta(xi) = sin(xi)/xi
    analytic = np.sin(xi) / xi
    assert theta == pytest.approx(analytic, abs=2e-3)


def test_polytropic_star_n0_matches_uniform_sphere_mass():
    star = PolytropicStar(n=0.0, K=2.5, rho_c=3.0)
    uniform_mass = 4.0 / 3.0 * np.pi * star.radius**3 * star.rho_c
    assert star.mass == pytest.approx(uniform_mass, rel=1e-2)


def test_polytropic_star_positive_physical_quantities():
    star = PolytropicStar(n=1.5, K=1.0, rho_c=1.0)
    assert star.radius > 0
    assert star.mass > 0
    assert star.xi1 > 0


# Tabulated (xi_1, -xi_1^2 theta'(xi_1)), Chandrasekhar (1939) Table 4.
@pytest.mark.parametrize(
    ("n", "xi1", "mass_factor"),
    [(1.5, 3.65375, 2.71406), (3.0, 6.89685, 2.01824), (4.0, 14.97155, 1.79723), (4.5, 31.83646, 1.73780)],
)
def test_polytropic_star_matches_tabulated_surface_and_mass(n, xi1, mass_factor):
    # n >= 4 has its surface beyond xi = 10, which the old xi_max default silently truncated at.
    star = PolytropicStar(n=n, K=1.0, rho_c=1.0)
    assert star.xi1 == pytest.approx(xi1, rel=1e-5)
    assert star.mass / (4.0 * np.pi * star.alpha**3) == pytest.approx(mass_factor, rel=1e-4)


def test_polytropic_star_rejects_n5_infinite_radius():
    with pytest.raises(ValueError, match="infinite radius"):
        PolytropicStar(n=5.0, K=1.0, rho_c=1.0)


def test_chandrasekhar_mass_near_known_value():
    M = chandrasekhar_mass(2.0)
    assert 1.2 < M < 1.5


def test_chandrasekhar_mass_scales_as_inverse_mu_e_squared():
    assert chandrasekhar_mass(4.0) == pytest.approx(chandrasekhar_mass(2.0) / 4.0)


def test_main_sequence_luminosity_power_law():
    assert main_sequence_luminosity(2.0) == pytest.approx(2.0**3.5)
    assert main_sequence_luminosity(1.0) == pytest.approx(1.0)


def test_sun_main_sequence_lifetime_about_ten_gyr():
    # 0.1 * 0.007 * M_sun c^2 / L_sun
    assert main_sequence_lifetime(1.0) == pytest.approx(1.0356e10, rel=1e-3)


def test_main_sequence_lifetime_scales_as_mass_to_minus_2_5():
    masses = np.array([0.5, 1.0, 3.0, 10.0])
    tau = main_sequence_lifetime(masses)
    np.testing.assert_allclose(tau / main_sequence_lifetime(1.0), masses**-2.5, rtol=1e-12)
    slope = np.polyfit(np.log(masses), np.log(tau), 1)[0]
    assert abs(slope - (-2.5)) < 1e-10


def test_main_sequence_lifetime_is_linear_in_core_fraction_and_efficiency():
    assert main_sequence_lifetime(2.0, core_fraction=0.2, efficiency=0.0035) == pytest.approx(main_sequence_lifetime(2.0))


def test_isothermal_core_max_pressure_matches_bonnor_ebert():
    P, coefficient, xi0 = isothermal_core_max_pressure(1.0, 1.0, return_details=True)
    assert coefficient == pytest.approx(1.398, abs=1e-3)
    assert xi0 == pytest.approx(6.451, abs=1e-3)
    assert P == pytest.approx(coefficient)


def test_isothermal_core_max_pressure_scaling():
    base = isothermal_core_max_pressure(1.0, 1.0)
    assert isothermal_core_max_pressure(3.0, 2.0, G=0.5) == pytest.approx(base * 2.0**8 / (0.5**3 * 9.0))


def test_isothermal_core_max_pressure_with_mu_gives_sc_scaling():
    # P_max ~ T^4 / (mu_core^4 M_c^2); setting it equal to an envelope
    # pressure ~ (mu_env M)^4 / M^2 at fixed structure gives M_c / M ~ (mu_env / mu_core)^2.
    def core_fraction(mu_env, mu_core):
        T = mu_env  # envelope temperature at the core, T ~ mu_env G M / R
        P_env = 1.0
        c_s = np.sqrt(T / mu_core)
        return np.sqrt(isothermal_core_max_pressure(1.0, c_s) / P_env)

    ratio = core_fraction(0.6, 1.3) / core_fraction(0.6, 2.6)
    assert ratio == pytest.approx(4.0, rel=1e-10)


def test_schonberg_chandrasekhar_limit_formula():
    assert schonberg_chandrasekhar_limit(1.0, 1.0) == pytest.approx(0.37)
    assert schonberg_chandrasekhar_limit(0.6, 1.3) == pytest.approx(0.37 * (0.6 / 1.3) ** 2)
    assert 0.07 < schonberg_chandrasekhar_limit() < 0.09


def test_isothermal_core_pressure_peaks_at_max():
    xi = np.linspace(0.1, 30.0, 3000)
    P = isothermal_core_pressure(xi, core_mass=2.0, sound_speed=1.5)
    assert P.max() <= isothermal_core_max_pressure(2.0, 1.5) * (1 + 1e-12)
    assert xi[np.argmax(P)] == pytest.approx(6.451, abs=0.02)
