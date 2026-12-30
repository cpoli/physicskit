import numpy as np
import pytest

from physicskit.nuclear.fission import (
    coulomb_energy,
    critical_z2_over_a,
    deformation_energy,
    fissility,
    fission_barrier,
    surface_energy,
)
from physicskit.nuclear.structure import _A_C, _A_S


def test_fissility_is_z2_over_a_over_critical():
    for Z, A in [(92, 236), (82, 208), (50, 120)]:
        assert abs(fissility(Z, A) - Z**2 / A / critical_z2_over_a()) < 1e-12


def test_critical_z2_over_a_is_about_50():
    assert abs(critical_z2_over_a() - 2 * _A_S / _A_C) < 1e-12
    assert 45 < critical_z2_over_a() < 52


def test_deformation_energy_is_two_fifths_surface_times_one_minus_x():
    Z, A, a = 92, 236, np.array([0.0, 0.05, 0.1])
    expected = 0.4 * surface_energy(A) * (1 - fissility(Z, A)) * a**2
    assert np.allclose(deformation_energy(Z, A, a), expected)
    assert np.allclose(0.4 * surface_energy(A) - 0.2 * coulomb_energy(Z, A), 0.4 * surface_energy(A) * (1 - fissility(Z, A)))


def test_sphere_unstable_above_critical_fissility():
    Z = 130
    A = Z**2 / (1.1 * critical_z2_over_a())
    assert deformation_energy(Z, A, 0.1) < 0
    assert fission_barrier(Z, A) == 0.0


def test_barrier_vanishes_as_one_minus_x_cubed():
    A = 250.0
    x = np.array([0.98, 0.99])
    Z = np.sqrt(x * critical_z2_over_a() * A)
    Ef = fission_barrier(Z, A, order=1)
    assert Ef[0] / Ef[1] == pytest.approx(8.0, rel=1e-9)


def test_barrier_decreases_with_fissility_and_order_two_is_lower():
    A = 240.0
    Z = np.array([80.0, 90.0, 100.0])
    assert np.all(np.diff(fission_barrier(Z, A)) < 0)
    assert np.all(fission_barrier(Z, A, order=2) < fission_barrier(Z, A, order=1))


def test_bad_order_raises():
    with pytest.raises(ValueError):
        fission_barrier(92, 236, order=3)
