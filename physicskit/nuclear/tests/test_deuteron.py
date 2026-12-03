import numpy as np
import pytest

from physicskit.nuclear.deuteron import (
    DEUTERON_BINDING,
    MU_NP,
    deuteron_binding_energy,
    deuteron_kappa,
    deuteron_wavefunction,
    deuteron_well_depth,
)
from physicskit.nuclear.units import HBARC


def test_size_scale_is_about_4_3_fm():
    assert 1 / deuteron_kappa() == pytest.approx(4.32, abs=0.01)


def test_well_depth_satisfies_the_matching_condition():
    R = 2.1
    V0 = deuteron_well_depth(R)
    k = np.sqrt(2 * MU_NP * (V0 - DEUTERON_BINDING)) / HBARC
    assert abs(k / np.tan(k * R) + deuteron_kappa()) < 1e-10
    assert np.pi / 2 < k * R < np.pi
    assert 30 < V0 < 37  # Krane: "about 35 MeV"


def test_binding_energy_inverts_well_depth():
    for R in (1.5, 2.1, 2.8):
        assert abs(deuteron_binding_energy(deuteron_well_depth(R), R) - DEUTERON_BINDING) < 1e-9


def test_zero_range_limit_v0_r2():
    # as R -> 0, kR -> pi/2 and V0 R^2 -> pi^2 (hbar c)^2 / (8 mu)
    R = 0.01
    assert deuteron_well_depth(R) * R**2 == pytest.approx(np.pi**2 * HBARC**2 / (8 * MU_NP), rel=5e-3)


def test_too_shallow_well_does_not_bind():
    with pytest.raises(ValueError):
        deuteron_binding_energy(10.0, 2.1)


def test_wavefunction_normalised_continuous_and_mostly_outside():
    R = 2.1
    r = np.linspace(0, 80, 160001)
    u = deuteron_wavefunction(r, R)
    assert np.trapezoid(u**2, r) == pytest.approx(1.0, abs=1e-6)
    eps = 1e-9
    inside, outside = deuteron_wavefunction(np.array([R - eps, R + eps]), R)
    assert abs(inside - outside) < 1e-6
    # Bethe-Peierls: the deuteron spends most of its time outside the force range
    assert np.trapezoid(np.where(r > R, u**2, 0.0), r) > 0.5
