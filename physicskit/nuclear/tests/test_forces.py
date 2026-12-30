import numpy as np
import pytest

from physicskit.nuclear.forces import meson_mass_from_range, yukawa_potential, yukawa_range
from physicskit.nuclear.units import E2, HBARC


def test_pion_range_is_hbarc_over_mpi():
    assert abs(yukawa_range(139.57039) - HBARC / 139.57039) < 1e-10
    assert yukawa_range() == pytest.approx(1.414, abs=1e-3)


def test_range_and_mass_are_inverse():
    assert abs(meson_mass_from_range(yukawa_range(500.0)) - 500.0) < 1e-10


def test_yukawa_falls_by_e_per_range_beyond_the_coulomb_factor():
    a = yukawa_range()
    r = np.array([1.0, 1.0 + a])
    V = yukawa_potential(r)
    assert abs(V[1] * r[1] / (V[0] * r[0]) - np.exp(-1)) < 1e-12


def test_massless_limit_is_coulomb():
    r = np.linspace(0.5, 10, 5)
    assert np.allclose(yukawa_potential(r, g2=E2, mass=1e-12), -E2 / r)
