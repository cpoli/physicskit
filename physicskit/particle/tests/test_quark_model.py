import numpy as np
import pytest

from physicskit.particle.quark_model import (
    BARYON_DECUPLET,
    BARYON_OCTET,
    MESON_NONET,
    baryon_magnetic_moment,
    decuplet_equal_spacing,
    gell_mann_okubo,
    quark_quantum_numbers,
    weight_diagram,
)


def _isospin_average(multiplet, names):
    return np.mean([multiplet[n].mass for n in names])


def test_proton_quantum_numbers():
    qn = quark_quantum_numbers("uud")
    assert qn == {"charge": 1.0, "I3": 0.5, "S": 0, "B": 1.0, "Y": 1.0}


def test_antiquarks_are_upper_case():
    # K+ = u sbar: strangeness +1, a meson (B = 0)
    qn = quark_quantum_numbers("uS")
    assert qn["charge"] == 1.0 and qn["S"] == 1 and qn["B"] == 0.0


def test_unknown_quark_raises():
    with pytest.raises(ValueError):
        quark_quantum_numbers("uux")


@pytest.mark.parametrize("multiplet", ["baryon_octet", "baryon_decuplet", "meson_nonet"])
def test_gell_mann_nishijima_holds_for_every_member(multiplet):
    table = {"baryon_octet": BARYON_OCTET, "baryon_decuplet": BARYON_DECUPLET, "meson_nonet": MESON_NONET}[multiplet]
    for name, (I3, Y) in weight_diagram(multiplet).items():
        assert quark_quantum_numbers(table[name].quarks)["charge"] == pytest.approx(I3 + Y / 2)


def test_octet_is_a_hexagon_with_a_doubly_occupied_centre():
    w = weight_diagram("baryon_octet")
    assert len(w) == 8
    points = list(w.values())
    assert points.count((0.0, 0.0)) == 2
    assert {p for p in points if p != (0.0, 0.0)} == {(-0.5, 1), (0.5, 1), (-1, 0), (1, 0), (-0.5, -1), (0.5, -1)}


def test_decuplet_is_a_triangle():
    w = weight_diagram("baryon_decuplet")
    rows = sorted({Y for _, Y in w.values()}, reverse=True)
    assert rows == [1, 0, -1, -2]
    assert [sum(1 for _, Y in w.values() if Y == row) for row in rows] == [4, 3, 2, 1]


def test_meson_nonet_has_three_states_at_the_centre():
    w = weight_diagram("meson_nonet")
    assert len(w) == 9 and list(w.values()).count((0.0, 0.0)) == 3


def test_unknown_multiplet_raises():
    with pytest.raises(ValueError):
        weight_diagram("baryon_sextet")


def test_gell_mann_okubo_within_one_percent():
    m_N = _isospin_average(BARYON_OCTET, ["p", "n"])
    m_Sigma = _isospin_average(BARYON_OCTET, ["Sigma+", "Sigma0", "Sigma-"])
    m_Xi = _isospin_average(BARYON_OCTET, ["Xi0", "Xi-"])
    m_Lambda = gell_mann_okubo(m_N, m_Sigma, m_Xi)
    assert abs(m_Lambda / BARYON_OCTET["Lambda"].mass - 1) < 0.01
    # The relation itself, 2 (m_N + m_Xi) = 3 m_Lambda + m_Sigma, is exact for the prediction.
    assert 2 * (m_N + m_Xi) == pytest.approx(3 * m_Lambda + m_Sigma)


def test_decuplet_spacing_predicts_omega_minus():
    m_D = _isospin_average(BARYON_DECUPLET, ["Delta++", "Delta+", "Delta0", "Delta-"])
    m_S = _isospin_average(BARYON_DECUPLET, ["Sigma*+", "Sigma*0", "Sigma*-"])
    m_X = _isospin_average(BARYON_DECUPLET, ["Xi*0", "Xi*-"])
    spacing, m_Omega = decuplet_equal_spacing(m_D, m_S, m_X)
    assert 140 < spacing < 160
    assert abs(m_Omega / 1672.45 - 1) < 0.01


def test_decuplet_spacing_is_exact_for_equally_spaced_input():
    assert decuplet_equal_spacing(1.0, 2.0, 3.0) == pytest.approx((1.0, 4.0))


def test_neutron_to_proton_moment_ratio_is_minus_two_thirds():
    ratio = baryon_magnetic_moment("n") / baryon_magnetic_moment("p")
    assert ratio == pytest.approx(-2 / 3)
    assert abs(ratio - (-1.9130 / 2.7928)) < 0.03


def test_proton_moment_close_to_measured():
    assert baryon_magnetic_moment("p") == pytest.approx(2.79, abs=0.01)


def test_lambda_moment_is_the_strange_quark_moment():
    m_p = 938.272
    assert baryon_magnetic_moment("Lambda", m_s=509.0) == pytest.approx(-m_p / (3 * 509.0))


def test_sigma0_moment_is_average_of_sigma_plus_and_minus():
    mu = baryon_magnetic_moment
    assert mu("Sigma0") == pytest.approx((mu("Sigma+") + mu("Sigma-")) / 2)


def test_decuplet_moment_sums_aligned_quarks():
    assert baryon_magnetic_moment("Delta++") == pytest.approx(2 * baryon_magnetic_moment("p"))
    assert baryon_magnetic_moment("Omega-") == pytest.approx(3 * baryon_magnetic_moment("Lambda"))


def test_magnetic_moment_of_a_meson_raises():
    with pytest.raises(ValueError):
        baryon_magnetic_moment("pi+")
