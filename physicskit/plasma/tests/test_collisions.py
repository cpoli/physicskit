"""Tests for physicskit.plasma.collisions (Chen, chapter 5)."""

from __future__ import annotations

import numpy as np
import pytest

from physicskit.constants import ELECTRON_MASS, ELEMENTARY_CHARGE
from physicskit.plasma.collisions import (
    ambipolar_diffusion_coefficient,
    bohm_diffusion,
    classical_cross_field_diffusion,
    coulomb_logarithm,
    electron_ion_collision_frequency,
    simulate_ambipolar_slab_decay,
    spitzer_resistivity,
)


def test_spitzer_resistivity_100_eV_hydrogen():
    assert spitzer_resistivity(100.0, 10.0) == pytest.approx(5.2e-7, rel=1e-12)


def test_spitzer_resistivity_scalings():
    T = np.array([10.0, 40.0])
    eta = spitzer_resistivity(T, 10.0)
    assert eta[0] / eta[1] == pytest.approx(8.0)
    assert spitzer_resistivity(100.0, 10.0, Z=2) == pytest.approx(2 * spitzer_resistivity(100.0, 10.0))


def test_spitzer_matches_braginskii_collision_frequency():
    n = 1e20
    nu = electron_ion_collision_frequency(n, 100.0, 10.0)
    eta_lorentz = 0.51 * ELECTRON_MASS * nu / (n * ELEMENTARY_CHARGE**2)
    assert eta_lorentz == pytest.approx(spitzer_resistivity(100.0, 10.0), rel=0.02)


def test_collision_frequency_nrl_and_scaling():
    nu = electron_ion_collision_frequency(1e20, 100.0, 10.0)
    assert nu == pytest.approx(2.91e-6 * 1e14 * 10.0 / 100.0**1.5, rel=0.01)
    assert electron_ion_collision_frequency(1e20, 400.0, 10.0) == pytest.approx(nu / 8)


def test_coulomb_logarithm_branches():
    assert coulomb_logarithm(1e20, 1e4) == pytest.approx(24 - np.log(1e7 / 1e4))
    assert coulomb_logarithm(1e18, 1.0) == pytest.approx(23 - np.log(1e6))
    assert coulomb_logarithm(np.array([1e18, 1e20]), np.array([1.0, 1e4])).shape == (2,)


def test_ambipolar_equal_temperatures_is_twice_ion():
    T = 2.0  # eV; Einstein relation mu = D / T
    D_i = 0.01
    for ratio in (1e3, 1e5):
        D_e = ratio * D_i
        D_a = ambipolar_diffusion_coefficient(D_e, D_i, D_e / T, D_i / T)
        assert D_a == pytest.approx(2 * D_i * ratio / (1 + ratio), rel=1e-12)
    assert D_a == pytest.approx(2 * D_i, rel=1e-4)


def test_classical_cross_field_inverse_square_and_bohm_inverse():
    B = np.array([0.5, 1.0, 2.0])
    D_cl = classical_cross_field_diffusion(1e19, 100.0, 100.0, B, 10.0)
    D_B = bohm_diffusion(100.0, B)
    assert np.allclose(D_cl * B**2, D_cl[0] * B[0] ** 2)
    assert np.allclose(D_B * B, D_B[0] * B[0])
    assert bohm_diffusion(100.0, 1.0) == pytest.approx(6.25)
    expected = 2 * 5.2e-7 * 1e19 * 200.0 * ELEMENTARY_CHARGE
    assert D_cl[1] == pytest.approx(expected)


def test_slab_lowest_mode_decay_time():
    L, D_e, D_i = 0.1, 10.0, 0.01
    mu_e, mu_i = D_e, D_i  # T = 1 eV
    D_a = ambipolar_diffusion_coefficient(D_e, D_i, mu_e, mu_i)
    tau = (L / np.pi) ** 2 / D_a
    x, t, n = simulate_ambipolar_slab_decay(lambda x: np.ones_like(x), L, D_e, D_i, mu_e, mu_i, 3 * tau, steps=3000, n_save=31)
    late = n[:, n.shape[1] // 2]
    rate = -np.polyfit(t[10:], np.log(late[10:]), 1)[0]
    assert rate * tau == pytest.approx(1.0, rel=1e-3)
    shape = n[-1] / n[-1].max()
    assert np.allclose(shape, np.cos(np.pi * x / L), atol=2e-3)
    assert n[:, 0].max() == 0.0 and n[:, -1].max() == 0.0


def test_slab_rejects_bad_snapshot_count():
    with pytest.raises(ValueError):
        simulate_ambipolar_slab_decay(np.ones_like, 0.1, 1.0, 1.0, 1.0, 1.0, 1.0, steps=100, n_save=7)
