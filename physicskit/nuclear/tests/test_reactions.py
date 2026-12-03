import numpy as np
import pytest

from physicskit.nuclear.reactions import breit_wigner_cross_section, spin_statistical_factor
from physicskit.nuclear.units import HBARC

_MU = 900.0


def _k2(E):
    return 2 * _MU * E / HBARC**2


def test_k2_sigma_is_a_lorentzian_with_fwhm_gamma():
    E_R, G = 2.0, 0.05
    peak = breit_wigner_cross_section(E_R, E_R, G, 0.02, 0.03, _MU) * _k2(E_R)
    for E in (E_R - G / 2, E_R + G / 2):
        assert abs(breit_wigner_cross_section(E, E_R, G, 0.02, 0.03, _MU) * _k2(E) / peak - 0.5) < 1e-10


def test_peak_value():
    E_R, G, Ga, Gb, g = 1.0, 0.1, 0.04, 0.06, 0.75
    sigma = breit_wigner_cross_section(E_R, E_R, G, Ga, Gb, _MU, g=g)
    assert abs(sigma - 4 * np.pi * g * Ga * Gb / (_k2(E_R) * G**2)) < 1e-10 * sigma


def test_elastic_peak_is_the_unitarity_limit():
    sigma = breit_wigner_cross_section(1.0, 1.0, 0.2, 0.2, 0.2, _MU)
    assert sigma == pytest.approx(4 * np.pi / _k2(1.0))


def test_spin_statistical_factor():
    assert spin_statistical_factor(1, 0.5, 0.5) == pytest.approx(0.75)
    assert spin_statistical_factor(0, 0.5, 0.5) == pytest.approx(0.25)


def test_u238_capture_resonance_peak_is_about_22_kilobarns():
    # 6.67 eV s-wave resonance: Gamma_n = 1.5 meV, Gamma_gamma = 23 meV (Krane fig. 11.20 scale)
    mu = 939.565 * 238 / 239
    sigma_fm2 = breit_wigner_cross_section(6.67e-6, 6.67e-6, 24.5e-9, 1.5e-9, 23e-9, mu)
    assert 1.8e4 < sigma_fm2 / 100 < 2.6e4
