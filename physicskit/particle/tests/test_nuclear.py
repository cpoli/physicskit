import numpy as np
import pytest

from physicskit.particle.nuclear import (
    alpha_half_life,
    binding_energy_per_nucleon,
    gamow_factor,
    geiger_nuttall_fit,
    last_nucleon_spin_parity,
    q_value,
    semf_binding_energy,
    shell_closures,
    shell_model_levels,
)


def test_iron_56_binding_energy_per_nucleon_near_known_maximum():
    bpn = binding_energy_per_nucleon(26, 56)
    assert 8.0 < bpn < 9.0


def test_binding_energy_per_nucleon_lower_for_heavy_nucleus():
    # Heavy nuclei (large Coulomb repulsion) are less tightly bound per
    # nucleon than the iron-group peak.
    bpn_fe = binding_energy_per_nucleon(26, 56)
    bpn_u = binding_energy_per_nucleon(92, 238)
    assert bpn_u < bpn_fe


def test_binding_energy_per_nucleon_lower_for_very_light_nucleus():
    bpn_fe = binding_energy_per_nucleon(26, 56)
    bpn_he = binding_energy_per_nucleon(2, 4)
    assert bpn_he < bpn_fe


def test_pairing_term_sign():
    # Even-even vs. odd-odd nuclei at the same A=14 differ only by the
    # pairing term: Z=6 (N=8, even-even) should be more bound than
    # Z=7 (N=7, odd-odd).
    even_even = semf_binding_energy(6, 14)
    odd_odd = semf_binding_energy(7, 14)
    assert even_even > odd_odd


def test_pairing_term_is_zero_for_odd_mass_number():
    # A odd (mixed Z/N parity) takes the "no pairing correction" branch,
    # unlike the even-even/odd-odd cases above.
    N15 = semf_binding_energy(7, 15)  # Z=7 odd, N=8 even
    O15 = semf_binding_energy(8, 15)  # Z=8 even, N=7 odd
    assert N15 > 0 and O15 > 0


def test_q_value_positive_for_dt_fusion():
    Q = q_value([2.014102, 3.016049], [4.002602, 1.008665])
    assert Q == pytest.approx(0.018884, abs=1e-6)
    assert Q > 0


# --- nuclear shell model ------------------------------------------------------


def test_oscillator_closes_shells_at_the_oscillator_numbers():
    levels = shell_model_levels(100, well="oscillator")
    assert shell_closures(levels, 100)[:6] == [2, 8, 20, 40, 70, 112]


def test_oscillator_levels_are_spaced_by_hbar_omega():
    levels = shell_model_levels(100, well="oscillator")
    hw = 41.0 * 100 ** (-1 / 3)
    E = sorted({round(lv.energy / hw, 2) for lv in levels})
    assert E[:4] == pytest.approx([1.5, 2.5, 3.5, 4.5], abs=0.01)


def test_spin_orbit_moves_closures_to_the_magic_numbers():
    levels = shell_model_levels(140)
    assert shell_closures(levels, 140)[:7] == [2, 8, 20, 28, 50, 82, 126]


def test_woods_saxon_without_spin_orbit_misses_28_50_82_126():
    closures = shell_closures(shell_model_levels(140, spin_orbit=False), 140)
    assert not {28, 50, 82, 126} & set(closures)


def test_spin_orbit_lowers_the_stretched_level():
    lv = {lv.label: lv.energy for lv in shell_model_levels(40)}
    assert lv["1f7/2"] < lv["1f5/2"] and lv["1p3/2"] < lv["1p1/2"]


@pytest.mark.parametrize(("A", "N", "expected"), [(17, 9, "5/2+"), (209, 127, "9/2+"), (15, 7, "1/2-")])
def test_last_nucleon_spin_parity(A, N, expected):
    assert last_nucleon_spin_parity(shell_model_levels(A), N) == expected


def test_proton_coulomb_raises_the_levels():
    neutron = shell_model_levels(208)[0].energy
    proton = shell_model_levels(208, Z=82)[0].energy
    assert proton > neutron + 10


def test_bismuth_209_last_proton_is_h9_2():
    # 83rd proton above the Z = 82 closure sits in 1h9/2
    assert last_nucleon_spin_parity(shell_model_levels(209, Z=82), 83) == "9/2-"


def test_oscillator_with_spin_orbit_raises():
    with pytest.raises(ValueError):
        shell_model_levels(40, well="oscillator", spin_orbit=True)


def test_too_many_nucleons_raises():
    with pytest.raises(ValueError):
        last_nucleon_spin_parity(shell_model_levels(16), 10_000)


def test_zero_nucleons_raises():
    with pytest.raises(ValueError):
        last_nucleon_spin_parity(shell_model_levels(16), 0)


def test_spin_parity_without_spin_orbit_raises():
    # without spin-orbit the j = l +- 1/2 partners are degenerate, so j is undetermined
    with pytest.raises(ValueError):
        last_nucleon_spin_parity(shell_model_levels(15, spin_orbit=False), 7)


# --- alpha decay --------------------------------------------------------------

_YEAR = 3.15576e7


def test_point_nucleus_gamow_factor_is_pi_eta():
    # G = pi * eta, eta = z Z alpha sqrt(mu / 2Q), the e^{-2 pi eta} of a bare Coulomb field
    mu, Q, Z = 3727.379, 5.0, 82
    eta = 2 * Z / 137.035999 * np.sqrt(mu / (2 * Q))
    assert gamow_factor(Z, Q) == pytest.approx(np.pi * eta, rel=1e-6)


def test_finite_radius_lowers_the_gamow_factor():
    assert gamow_factor(82, 5.0, radius=9.0) < gamow_factor(82, 5.0)


@pytest.mark.parametrize("Q", [0.0, -1.0])
def test_non_positive_q_raises(Q):
    with pytest.raises(ValueError):
        gamow_factor(82, Q)


def test_radius_beyond_the_turning_point_raises():
    with pytest.raises(ValueError):
        gamow_factor(82, 5.0, radius=100.0)


def test_uranium_238_and_polonium_212_within_a_factor_of_100():
    t_U = alpha_half_life(92, 238, 4.2697)
    t_Po = alpha_half_life(84, 212, 8.954)
    assert abs(np.log10(t_U / (4.463e9 * _YEAR))) < 2
    assert abs(np.log10(t_Po / 0.2944e-6)) < 2
    assert 22 < np.log10(t_U / t_Po) < 26


def test_wkb_half_lives_follow_geiger_nuttall():
    # Even-even isotopes of thorium: log10 t is linear in Z / sqrt(Q)
    Q = np.array([4.08, 4.77, 5.52, 6.45, 7.0])
    t = np.array([alpha_half_life(90, A, q) for A, q in zip([232, 230, 228, 226, 224], Q)])
    slope, intercept, r = geiger_nuttall_fit(np.full(5, 88), Q, t)
    assert r > 0.999 and slope > 0


def test_geiger_nuttall_fit_recovers_a_line():
    Z = np.full(4, 90)
    Q = np.array([4.0, 5.0, 6.0, 7.0])
    t = 10 ** (1.5 * Z / np.sqrt(Q) - 50)
    slope, intercept, r = geiger_nuttall_fit(Z, Q, t)
    assert (slope, intercept, r) == pytest.approx((1.5, -50, 1.0))
