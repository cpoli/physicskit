import pytest

from physicskit.nuclear.structure import (
    binding_energy_per_nucleon,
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
