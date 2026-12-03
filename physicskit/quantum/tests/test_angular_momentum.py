"""Tests for physicskit.quantum.chapters.angular_momentum."""

import numpy as np
import pytest
from sympy import S
from sympy.physics.quantum.cg import CG

from physicskit.quantum.chapters.angular_momentum import (
    clebsch_gordan,
    couple_spins,
    hyperfine_splitting_hydrogen,
)


def _all_labels(max_two_j=4):
    for tj1 in range(max_two_j + 1):
        for tj2 in range(max_two_j + 1):
            for tJ in range(abs(tj1 - tj2), tj1 + tj2 + 1, 2):
                for tm1 in range(-tj1, tj1 + 1, 2):
                    for tm2 in range(-tj2, tj2 + 1, 2):
                        if abs(tm1 + tm2) <= tJ:
                            yield tj1, tm1, tj2, tm2, tJ, tm1 + tm2


def test_clebsch_gordan_matches_sympy():
    for tj1, tm1, tj2, tm2, tJ, tM in _all_labels():
        ours = clebsch_gordan(tj1 / 2, tm1 / 2, tj2 / 2, tm2 / 2, tJ / 2, tM / 2)
        ref = float(CG(S(tj1) / 2, S(tm1) / 2, S(tj2) / 2, S(tm2) / 2, S(tJ) / 2, S(tM) / 2).doit())
        assert abs(ours - ref) < 1e-12


def test_clebsch_gordan_selection_rules():
    assert clebsch_gordan(1, 1, 1, 0, 2, 0) == 0.0  # M != m1 + m2
    assert clebsch_gordan(1, 0, 1, 0, 3, 0) == 0.0  # J > j1 + j2
    assert clebsch_gordan(1, 0, 1, 0, 1, 0) == 0.0  # vanishes by symmetry
    with pytest.raises(ValueError):
        clebsch_gordan(0.3, 0.3, 0.5, 0.5, 0.8, 0.8)


def test_two_spins_half_singlet_and_triplet():
    basis = couple_spins(0.5, 0.5)
    assert basis.s1_dot_s2.tolist() == [0.25, 0.25, 0.25, -0.75]
    singlet = basis.matrix[:, 3]
    assert np.allclose(singlet, [0, 1 / np.sqrt(2), -1 / np.sqrt(2), 0])
    assert np.allclose(basis.s1_dot_s2_operator() @ singlet, -0.75 * singlet)


@pytest.mark.parametrize("j1, j2", [(0.5, 0.5), (1, 0.5), (1.5, 1), (2, 2), (0.5, 3)])
def test_coupled_basis_is_orthogonal_and_diagonalizes_J(j1, j2):
    basis = couple_spins(j1, j2)
    U = basis.matrix
    assert U.shape == (int(2 * j1 + 1) * int(2 * j2 + 1),) * 2
    assert np.allclose(U.T @ U, np.eye(len(U)))
    Jx, Jy, Jz = basis.total_operators()
    J2 = Jx @ Jx + Jy @ Jy + Jz @ Jz
    assert np.allclose(U.T @ J2 @ U, np.diag([J * (J + 1) for J, _ in basis.coupled_labels]))
    assert np.allclose(U.T @ Jz @ U, np.diag([M for _, M in basis.coupled_labels]))
    assert np.allclose(U.T @ basis.s1_dot_s2_operator() @ U, np.diag(basis.s1_dot_s2))


def test_hydrogen_hyperfine_21cm():
    hf = hyperfine_splitting_hydrogen()
    assert hf.energy_ev == pytest.approx(5.88e-6, rel=1e-3)
    assert hf.frequency_hz == pytest.approx(1421.16e6, rel=1e-5)
    assert hf.wavelength_m == pytest.approx(0.211, rel=1e-3)
    corrected = hyperfine_splitting_hydrogen(corrected=True)
    assert corrected.frequency_hz == pytest.approx(1420.405751e6, rel=1e-4)
