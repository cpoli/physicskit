"""Tests for physicskit.condensed.semiconductors: the law of mass action,
the intrinsic Fermi level, the three doping regimes, and the abrupt p-n
junction in the depletion approximation against a numerical Poisson
solution."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import e, k
from scipy.integrate import trapezoid

from physicskit.condensed.semiconductors import (
    carrier_densities_doped,
    effective_density_of_states,
    intrinsic_carrier_density,
    intrinsic_fermi_level,
    pn_junction,
    shockley_current,
    solve_pn_poisson,
)

SI_N_I = 1e16  # 1e10 cm^-3, the textbook silicon value at 300 K, in m^-3
SI_DOPING = 1e22  # 1e16 cm^-3


def test_effective_density_of_states_free_electron_value():
    # N_c = 2.51e19 cm^-3 for m* = m_e at 300 K (Sze, Physics of Semiconductor Devices, Eq. 1.18)
    assert effective_density_of_states(1.0, 300.0) == pytest.approx(2.51e25, rel=2e-3)
    assert effective_density_of_states(1.0, 600.0) == pytest.approx(2**1.5 * effective_density_of_states(1.0, 300.0))


def test_intrinsic_density_of_silicon_and_its_activation_energy():
    n300 = intrinsic_carrier_density(300.0)
    assert 5e15 < n300 < 2e16  # ~1e10 cm^-3
    # Arrhenius slope of n_i / T^(3/2) is E_g / 2
    T1, T2 = 300.0, 400.0
    slope = np.log(intrinsic_carrier_density(T2) / T2**1.5 / (intrinsic_carrier_density(T1) / T1**1.5)) / (1 / T1 - 1 / T2)
    assert slope * k / e == pytest.approx(1.12 / 2, rel=1e-12)


def test_intrinsic_fermi_level_sits_at_midgap_plus_mass_correction():
    T, Eg, me, mh = 300.0, 1.12, 1.08, 0.81
    expected = Eg / 2 + 0.75 * k * T / e * np.log(mh / me)
    assert intrinsic_fermi_level(T, Eg, me, mh) == pytest.approx(expected, abs=1e-14)
    assert intrinsic_fermi_level(T, Eg, 1.0, 1.0) == pytest.approx(Eg / 2, abs=1e-14)
    # and the doped solver with no doping lands on it
    assert carrier_densities_doped(T, 0.0, 0.0, Eg, me, mh)[2] == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("T", [60.0, 150.0, 300.0, 600.0, 900.0])
@pytest.mark.parametrize(("N_D", "N_A"), [(1e22, 0.0), (0.0, 3e21), (1e23, 2e22), (0.0, 0.0)])
def test_mass_action_whatever_the_doping(T, N_D, N_A):
    n, p, _ = carrier_densities_doped(T, N_D, N_A)
    assert n * p == pytest.approx(intrinsic_carrier_density(T) ** 2, rel=1e-9)
    # charge neutrality including the un-ionized fraction: n <= p + N_D
    assert n <= (p + N_D) * (1 + 1e-9)


def test_three_regimes_of_an_n_type_sample():
    N_D = 1e22
    n_ext, _, _ = carrier_densities_doped(300.0, N_D, 0.0)
    assert n_ext == pytest.approx(N_D, rel=1e-2)  # extrinsic: nearly all donors ionized
    n_hot, p_hot, _ = carrier_densities_doped(1000.0, N_D, 0.0)
    assert n_hot / p_hot < 1.5 and n_hot > 5 * N_D  # intrinsic: n ~ p >> N_D
    # freeze-out: n ~ sqrt(N_c N_D / 2) exp(-E_d / 2kT)
    T, E_d = 30.0, 0.045
    n_cold, _, _ = carrier_densities_doped(T, N_D, 0.0, E_d=E_d)
    Nc = effective_density_of_states(1.08, T)
    assert n_cold == pytest.approx(np.sqrt(Nc * N_D / 2) * np.exp(-E_d * e / (2 * k * T)), rel=0.02)


def test_complete_ionization_matches_the_quadratic():
    T, N_D, N_A = 300.0, 5e22, 1e22
    n, p, _ = carrier_densities_doped(T, N_D, N_A, E_d=None, E_a=None)
    ni = intrinsic_carrier_density(T)
    d = (N_D - N_A) / 2
    assert n == pytest.approx(d + np.sqrt(d**2 + ni**2), rel=1e-10)
    assert p == pytest.approx(ni**2 / n, rel=1e-9)


def test_silicon_junction_built_in_potential_and_depletion_width():
    jn = pn_junction(SI_DOPING, SI_DOPING, n_i=SI_N_I, T=300.0)
    assert jn.built_in_potential == pytest.approx(0.714, abs=0.002)
    assert jn.depletion_width == pytest.approx(0.43e-6, rel=0.01)
    assert jn.x_n * SI_DOPING == pytest.approx(jn.x_p * SI_DOPING)  # charge balance
    assert jn.x_n + jn.x_p == pytest.approx(jn.depletion_width)
    # integrating the field across the junction gives the potential drop
    x = np.linspace(-2 * jn.x_p, 2 * jn.x_n, 4001)
    assert trapezoid(-jn.electric_field(x), x) == pytest.approx(jn.built_in_potential, rel=1e-5)
    assert jn.potential(x[-1]) - jn.potential(x[0]) == pytest.approx(jn.built_in_potential)
    # reverse bias widens as sqrt(V_bi - V)
    rev = pn_junction(SI_DOPING, SI_DOPING, n_i=SI_N_I, T=300.0, V=-5.0)
    assert rev.depletion_width / jn.depletion_width == pytest.approx(np.sqrt((jn.built_in_potential + 5) / jn.built_in_potential))


def test_one_sided_junction_depletes_into_the_light_side():
    jn = pn_junction(1e25, 1e21, n_i=SI_N_I, T=300.0)
    assert jn.x_n / jn.depletion_width > 0.999


def test_numerical_poisson_reproduces_the_depletion_approximation():
    T = 300.0
    jn = pn_junction(SI_DOPING, SI_DOPING, n_i=SI_N_I, T=T)
    sol = solve_pn_poisson(SI_DOPING, SI_DOPING, n_i=SI_N_I, T=T)
    VT = k * T / e
    # the total band bending is exactly V_bi
    assert sol.potential[-1] - sol.potential[0] == pytest.approx(jn.built_in_potential, rel=1e-6)
    # the numerical depletion width (depleted charge / qN) is W up to the
    # majority-carrier tails, which replace V_bi by V_bi - 2 kT/q
    assert sol.depletion_width == pytest.approx(jn.depletion_width, rel=0.05)
    corrected = jn.depletion_width * np.sqrt((jn.built_in_potential - 2 * VT) / jn.built_in_potential)
    assert sol.depletion_width == pytest.approx(corrected, rel=0.01)
    # law of mass action holds pointwise in equilibrium
    np.testing.assert_allclose(sol.n * sol.p, SI_N_I**2, rtol=1e-9)
    # under 2 V reverse bias the tail correction is relatively smaller
    sol_r = solve_pn_poisson(SI_DOPING, SI_DOPING, n_i=SI_N_I, T=T, V=-2.0)
    jn_r = pn_junction(SI_DOPING, SI_DOPING, n_i=SI_N_I, T=T, V=-2.0)
    assert sol_r.depletion_width == pytest.approx(jn_r.depletion_width, rel=0.02)


def test_shockley_diode_law():
    T, I_s = 300.0, 1e-12
    VT = k * T / e
    assert shockley_current(0.0, I_s, T) == 0.0
    assert shockley_current(-1.0, I_s, T) == pytest.approx(-I_s, rel=1e-12)
    # one decade of current per ln(10) kT/q, about 59.5 mV at 300 K
    ratio = shockley_current(0.6 + np.log(10) * VT, I_s, T) / shockley_current(0.6, I_s, T)
    assert ratio == pytest.approx(10.0, rel=1e-6)
    jn = pn_junction(SI_DOPING, SI_DOPING, n_i=SI_N_I, T=T, D_n=3.5e-3, D_p=1.2e-3, L_n=1e-4, L_p=1e-4)
    expected = e * SI_N_I**2 * (1.2e-3 / (1e-4 * SI_DOPING) + 3.5e-3 / (1e-4 * SI_DOPING))
    assert jn.saturation_current_density == pytest.approx(expected)
    assert jn.current_density(0.3) == pytest.approx(expected * np.expm1(0.3 / VT))


def test_invalid_inputs():
    with pytest.raises(ValueError):
        pn_junction(0.0, 1e22, n_i=SI_N_I)
    with pytest.raises(ValueError):
        pn_junction(1e22, 1e22, n_i=SI_N_I, V=1.0)  # forward bias beyond V_bi
    with pytest.raises(ValueError):
        carrier_densities_doped(300.0, -1.0, 0.0)
