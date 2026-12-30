"""Tests for physicskit.condensed.magnetism: Brillouin and Langevin functions,
Curie, Pauli, Landau and Langevin susceptibilities, the Weiss mean field,
and Bloch's spin waves."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import N_A, physical_constants

from physicskit.condensed.magnetism import (
    bloch_magnetization_deficit,
    brillouin_function,
    curie_susceptibility,
    curie_temperature,
    landau_susceptibility,
    langevin_diamagnetic_susceptibility,
    langevin_function,
    magnon_dispersion,
    paramagnetic_magnetization,
    pauli_susceptibility,
    spin_wave_magnetization_deficit,
    weiss_magnetization,
)

A0 = physical_constants["Bohr radius"][0]
MU_B = physical_constants["Bohr magneton"][0]
K_B = physical_constants["Boltzmann constant"][0]


def test_brillouin_spin_half_is_tanh():
    x = np.linspace(-5, 5, 41)
    np.testing.assert_allclose(brillouin_function(0.5, x), np.tanh(x), atol=1e-14)


def test_brillouin_tends_to_langevin_for_large_J():
    x = np.linspace(0.1, 10, 50)
    assert np.max(np.abs(brillouin_function(2000.0, x) - langevin_function(x))) < 1e-3
    # Langevin's function itself: coth x - 1/x, slope 1/3 at the origin
    assert langevin_function(1.0) == pytest.approx(1 / np.tanh(1.0) - 1.0)
    assert float(langevin_function(1e-9)) / 1e-9 == pytest.approx(1 / 3)


@pytest.mark.parametrize("J", [0.5, 1.0, 3.5])
def test_brillouin_slope_and_saturation(J):
    assert float(brillouin_function(J, 1e-7)) / 1e-7 == pytest.approx((J + 1) / (3 * J), rel=1e-9)
    assert brillouin_function(J, 60.0) == pytest.approx(1.0)
    assert brillouin_function(J, 0.0) == 0.0


def test_curie_law_from_the_small_field_magnetization():
    # M = n g mu_B J B_J(g mu_B J B / kT); its slope dM/dH gives Curie's law
    n, J, g, T, B = 1e28, 3.5, 2.0, 10.0, 1e-4
    chi_from_M = 4e-7 * np.pi * paramagnetic_magnetization(n, J, B, T, g=g) / B
    assert curie_susceptibility(n, J, T, g=g) == pytest.approx(chi_from_M, rel=1e-6)
    assert curie_susceptibility(n, J, 2 * T, g=g) == pytest.approx(curie_susceptibility(n, J, T, g=g) / 2)


def test_pauli_against_curie_at_the_fermi_temperature_and_landau_third():
    n = 2.65e28  # sodium
    chi_p = pauli_susceptibility(n)
    hbar = physical_constants["reduced Planck constant"][0]
    m_e = physical_constants["electron mass"][0]
    E_F = hbar**2 * (3 * np.pi**2 * n) ** (2 / 3) / (2 * m_e)
    # chi_P = (3/2) mu0 n mu_B^2 / E_F, i.e. 3/2 of a spin-1/2 Curie law evaluated at T_F
    assert chi_p / curie_susceptibility(n, 0.5, E_F / K_B, g=2.0) == pytest.approx(1.5, rel=1e-6)
    assert 5e-6 < chi_p < 1.5e-5
    assert landau_susceptibility(n) == pytest.approx(-chi_p / 3)


def test_langevin_diamagnetism_of_atomic_hydrogen():
    # <r^2> = 3 a0^2 gives chi_molar = -2.36e-6 cm^3/mol in CGS (Kittel, Ch. 11 problems)
    chi_mol_si = langevin_diamagnetic_susceptibility(N_A, Z=1, r2_mean=3 * A0**2)
    assert chi_mol_si / (4 * np.pi * 1e-6) == pytest.approx(-2.36e-6, rel=0.01)


@pytest.mark.parametrize(("S", "z"), [(0.5, 6), (1.0, 8), (2.5, 12)])
def test_weiss_mean_field_curie_temperature(S, z):
    J = 1.3
    Tc = curie_temperature(J, S, z)
    assert Tc == pytest.approx(2 * z * J * S * (S + 1) / 3)
    assert weiss_magnetization(1.0001 * Tc, J, S, z) == 0.0
    assert weiss_magnetization(1e-3 * Tc, J, S, z) == pytest.approx(1.0)
    sigma = weiss_magnetization(0.6 * Tc, J, S, z)
    # self-consistency sigma = B_S(3 S/(S+1) sigma Tc/T)
    assert sigma == pytest.approx(float(brillouin_function(S, 3 * S / (S + 1) * sigma / 0.6)), rel=1e-12)


def test_weiss_square_root_onset_spin_half():
    # for S = 1/2, sigma = tanh(sigma Tc/T) gives sigma ~ sqrt(3 (1 - T/Tc))
    Tc = curie_temperature(1.0, 0.5, 6)
    for t in [0.9999, 0.99999]:
        assert weiss_magnetization(t * Tc, 1.0, 0.5, 6) == pytest.approx(np.sqrt(3 * (1 - t)), rel=3 * (1 - t))
    T = np.array([0.5, 0.99, 1.5]) * Tc
    sigma = weiss_magnetization(T, 1.0, 0.5, 6)
    assert sigma.shape == (3,) and sigma[0] > sigma[1] > sigma[2] == 0.0


def test_magnon_dispersion_is_quadratic_at_small_k():
    J, S, a = 1.0, 0.5, 2.0
    k = np.array([1e-5, 2e-5])
    np.testing.assert_allclose(magnon_dispersion(k, J, S, a) / k**2, 2 * J * S * a**2, rtol=1e-8)
    assert magnon_dispersion(np.pi / a, J, S, a) == pytest.approx(8 * J * S)
    assert magnon_dispersion(0.0, J, S, a) == 0.0


def test_bloch_three_halves_law_with_kittels_coefficient():
    J, S = 1.0, 0.5
    # Kittel Ch. 12: Delta M / M(0) = 0.0587 / (S Q) (kT / 2JS)^(3/2), Q = 1 for sc
    T = 0.02 * 2 * J * S
    assert bloch_magnetization_deficit(T, J, S) == pytest.approx(0.0587 / S * 0.02**1.5, rel=2e-3)
    assert bloch_magnetization_deficit(T, J, S, lattice="fcc") == pytest.approx(bloch_magnetization_deficit(T, J, S) / 4)
    # the Brillouin-zone sum of Bose factors reproduces it at low T
    # (to Dyson's T^(5/2) correction, ~0.2% here)
    numeric = spin_wave_magnetization_deficit(T, J, S, n_k=80)
    assert numeric == pytest.approx(bloch_magnetization_deficit(T, J, S), rel=5e-3)
    # and scales as T^(3/2)
    ratio = spin_wave_magnetization_deficit(T / 2, J, S, n_k=80) / numeric
    assert ratio == pytest.approx(2**-1.5, rel=5e-3)


def test_invalid_lattice_and_spin():
    with pytest.raises(ValueError):
        bloch_magnetization_deficit(0.1, 1.0, 0.5, lattice="hcp")
    with pytest.raises(ValueError):
        brillouin_function(0.0, 1.0)
