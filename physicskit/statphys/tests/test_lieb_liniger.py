"""Physics-correctness tests for physicskit.statphys.chapters.lieb_liniger."""

from __future__ import annotations

import numpy as np
import pytest

from physicskit.statphys.chapters.lieb_liniger import (
    lieb_liniger_bethe_rapidities,
    lieb_liniger_coupling,
    lieb_liniger_energy,
    lieb_liniger_pair_correlation,
    lieb_liniger_rapidity_density,
    lieb_liniger_strong_coupling_energy,
    lieb_liniger_weak_coupling_energy,
    tonks_girardeau_energy,
)


def test_tonks_girardeau_limit_is_a_flat_fermi_sea():
    x, w, g = lieb_liniger_rapidity_density(1e8, 60)
    assert np.allclose(g, 1 / (2 * np.pi), atol=1e-8)
    assert abs(lieb_liniger_energy(1e5) - lieb_liniger_strong_coupling_energy(1e5)) < 1e-10
    assert abs(tonks_girardeau_energy() - np.pi**2 / 3) < 1e-12


def test_strong_coupling_series():
    for gamma in (100.0, 1000.0):
        assert abs(lieb_liniger_energy(gamma) - lieb_liniger_strong_coupling_energy(gamma)) < 1e-5 * (100 / gamma) ** 3


def test_bogoliubov_weak_coupling():
    assert abs(lieb_liniger_energy(1e-3) - lieb_liniger_weak_coupling_energy(1e-3)) < 1e-9
    # Weak coupling: semicircular rapidity density of radius q = 2 sqrt(gamma) n.
    lam = lieb_liniger_coupling(1e-3)
    x, w, g = lieb_liniger_rapidity_density(lam)
    semicircle = np.sqrt(1 - x**2) / (2 * np.pi * lam)
    # The deviation is a boundary layer near |x| = 1 that shrinks as gamma -> 0.
    assert w @ np.abs(g - semicircle) / (w @ semicircle) < 0.05
    assert abs(lam / (np.sqrt(1e-3) / 2) - 1) < 0.03


def test_energy_converged_in_quadrature():
    assert abs(lieb_liniger_energy(1.0, 200) - lieb_liniger_energy(1.0, 400)) < 1e-12
    assert abs(lieb_liniger_energy(1.0) - 0.63915128527) < 1e-10


def test_finite_n_tonks_girardeau_closed_form():
    for N in (1, 2, 5, 10):
        k = lieb_liniger_bethe_rapidities(N, float(N), 1e12)
        assert abs(np.sum(k**2) / N - tonks_girardeau_energy(N)) < 1e-9


def test_two_bosons_bethe_equation():
    L, c = 7.0, 2.5
    k = lieb_liniger_bethe_rapidities(2, L, c)
    assert abs(k[0] + k[1]) < 1e-13
    assert abs(k[1] * L - np.pi + 2 * np.arctan(2 * k[1] / c)) < 1e-12


def test_small_c_first_order_energy():
    N, L, c = 8, 10.0, 1e-6
    E = np.sum(lieb_liniger_bethe_rapidities(N, L, c) ** 2)
    assert abs(E - c * N * (N - 1) / L) < 1e-10


def test_finite_n_converges_to_thermodynamic_limit():
    e = lieb_liniger_energy(1.0)
    errs = [abs(np.sum(lieb_liniger_bethe_rapidities(N, float(N), 1.0) ** 2) / N - e) for N in (20, 40, 80)]
    # 1/N^2 finite-size correction
    assert errs[2] < 1e-3 and abs(errs[0] / errs[1] - 4) < 0.1 and abs(errs[1] / errs[2] - 4) < 0.1


def test_pair_correlation_limits():
    assert abs(lieb_liniger_pair_correlation(2e-3) - (1 - 2 * np.sqrt(2e-3) / np.pi)) < 1e-3
    g = 1e4
    assert abs(lieb_liniger_pair_correlation(g) / (4 * np.pi**2 / (3 * g**2)) - 1) < 1e-3
    vals = [lieb_liniger_pair_correlation(g) for g in (0.01, 0.1, 1.0, 10.0, 100.0)]
    assert all(b < a for a, b in zip(vals, vals[1:]))


def test_invalid_input():
    with pytest.raises(ValueError):
        lieb_liniger_rapidity_density(0.0)
    with pytest.raises(ValueError):
        lieb_liniger_energy(1e-5)
    with pytest.raises(ValueError):
        lieb_liniger_bethe_rapidities(3, 1.0, -1.0)
    with pytest.raises(ValueError):
        tonks_girardeau_energy(0)
