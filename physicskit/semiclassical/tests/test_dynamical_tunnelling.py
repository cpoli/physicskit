"""Physics-correctness tests for physicskit.semiclassical.systems.dynamical_tunnelling."""

from __future__ import annotations

import numpy as np
import pytest

from physicskit.semiclassical.systems.dynamical_tunnelling import (
    davis_heller_dissociation_energy,
    davis_heller_eigenstates,
    davis_heller_potential,
    davis_heller_surface_of_section,
    davis_heller_wavefunction,
    local_mode_asymmetry,
    symmetric_stretch_instability_energy,
    symmetric_stretch_monodromy_trace,
    tunnelling_doublets,
)


@pytest.fixture(scope="module")
def spectrum():
    return davis_heller_eigenstates(30, 40)


def test_dissociation_energy_is_the_saddle():
    ws, wu, lam = 1.0, 1.1, -0.11
    E = davis_heller_dissociation_energy(ws, wu, lam)
    assert abs(E - 15.125) < 1e-12
    s = -(wu**2) / (2 * lam)
    u = np.sqrt(ws**2 * wu**2 / (2 * lam**2))
    assert abs(davis_heller_potential(s, u) - E) < 1e-12
    assert abs(ws**2 * s + lam * u**2) < 1e-12
    assert abs(wu**2 * u + 2 * lam * s * u) < 1e-12


def test_uncoupled_spectrum_is_harmonic():
    E, _, P = davis_heller_eigenstates(8, 9, omega_s=1.0, omega_u=1.3, lam=0.0)
    exact = np.add.outer(np.arange(8) + 0.5, 1.3 * (np.arange(9) + 0.5)).ravel()
    assert np.allclose(E, np.sort(exact), atol=1e-12)
    odd = np.add.outer(np.zeros(8), np.arange(9) % 2).ravel()[np.argsort(exact, kind="stable")]
    assert np.all((P < 0) == (odd == 1))


def test_ground_state_second_order_shift():
    # <s>=0, so the first-order shift vanishes; second order through |1,0> and |1,2>.
    ws, wu, lam = 1.0, 1.1, 1e-3
    E, _, _ = davis_heller_eigenstates(8, 10, ws, wu, lam)
    shift = -(lam**2) / (8 * ws * wu**2) * (1 / ws + 2 / (ws + 2 * wu))
    assert abs(E[0] - (0.5 * ws + 0.5 * wu) - shift) < 1e-10


def test_low_spectrum_converged_in_default_basis(spectrum):
    E, _, _ = spectrum
    E2, _, _ = davis_heller_eigenstates(36, 48)
    assert np.max(np.abs(E[:68] - E2[:68])) < 1e-9


def test_mathieu_threshold_matches_monodromy():
    Ei = symmetric_stretch_instability_energy()
    assert abs(symmetric_stretch_monodromy_trace(Ei) - 2.0) < 1e-8
    assert abs(symmetric_stretch_monodromy_trace(Ei - 0.05)) < 2.0
    assert abs(symmetric_stretch_monodromy_trace(Ei + 0.05)) > 2.0
    with pytest.raises(ValueError):
        symmetric_stretch_instability_energy(omega_u=0.9)


def test_symmetric_stretch_is_a_fixed_point_and_islands_are_disjoint():
    u, pu = davis_heller_surface_of_section(9.0, 0.0, 0.0, n_crossings=10)
    assert np.allclose(u, 0, atol=1e-8) and np.allclose(pu, 0, atol=1e-8)
    # Above the instability a trajectory in one island never reaches its mirror image.
    u, pu = davis_heller_surface_of_section(9.0, 0.85, 2.2, n_crossings=150)
    assert len(u) == 150 and np.all(pu > 0.5)
    with pytest.raises(ValueError):
        davis_heller_surface_of_section(9.0, 0.0, 5.0)


def test_section_points_lie_on_the_energy_shell():
    u, pu = davis_heller_surface_of_section(9.0, 1.0, -1.0, n_crossings=50)
    # On s=0 the kinetic p_s^2/2 must stay non-negative.
    assert np.all(0.5 * pu**2 + 0.5 * 1.21 * u**2 < 9.0)


def test_doublet_splittings_shrink_above_the_instability(spectrum):
    E, _, P = spectrum
    pairs = tunnelling_doublets(E[:68], P[:68])
    # Lowest pair of each polyad from n = 6 (E ~ 7) to n = 11 (E ~ 11.8).
    lowest = [d for i, _, d in pairs if any(abs(E[i] - e) < 0.01 for e in (7.018, 8.007, 8.990, 9.960, 10.908, 11.830))]
    assert len(lowest) == 6
    # The splitting falls ever faster once the symmetric stretch is unstable.
    ratios = [b / a for a, b in zip(lowest, lowest[1:])]
    assert all(r < 0.85 for r in ratios) and all(b < a for a, b in zip(ratios, ratios[1:]))
    assert lowest[-1] < 1e-3
    # 1-based states 37 and 38 of Davis and Heller form a doublet.
    split = {i: (j, d) for i, j, d in pairs}
    assert split[36][0] == 37 and abs(split[36][1] - 0.0208533) < 1e-6


def test_local_state_tunnels_to_its_mirror_image(spectrum):
    E, V, _ = spectrum
    i, j = 36, 37
    psi0 = (V[:, i] + V[:, j]) / np.sqrt(2)
    a0 = local_mode_asymmetry(psi0, 30, 40)
    assert abs(local_mode_asymmetry(V[:, i], 30, 40)) < 1e-10
    assert abs(a0) > 1.0
    T = np.pi / (E[j] - E[i])
    c = V.T @ psi0
    for t in (0.3 * T, T):
        psi_t = V @ (c * np.exp(-1j * E * t))
        assert abs(local_mode_asymmetry(psi_t, 30, 40) - a0 * np.cos((E[j] - E[i]) * t)) < 1e-10


def test_wavefunction_normalized_with_definite_parity(spectrum):
    _, V, P = spectrum
    x = np.linspace(-6, 6, 241)
    k = 37
    psi = davis_heller_wavefunction(V[:, k], np.linspace(-6, 12, 361), x, 30, 40)
    assert abs(np.sum(psi**2) * (x[1] - x[0]) * 0.05 - 1) < 1e-3
    assert np.allclose(psi[::-1], P[k] * psi, atol=1e-10)


def test_tunnelling_doublets_mutual_nearest():
    assert tunnelling_doublets([0.0, 1.0], [1, 1]) == []
    assert tunnelling_doublets([0.0, 0.1, 0.15, 2.0], [1, -1, 1, -1]) == [(2, 1, 0.05)]
