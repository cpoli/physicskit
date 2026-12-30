import numpy as np
import pytest

from physicskit.nuclear.gamma import (
    K_B_MEV,
    gamma_recoil_energy,
    internal_conversion_coefficient,
    mossbauer_fraction,
    weisskopf_rate,
)
from physicskit.nuclear.units import ALPHA_FS, AMU, HBARC, M_ELECTRON

# Krane's table of Weisskopf estimates: lambda = C A^p E^(2L+1), E in MeV, 1/s.
KRANE_TABLE = [
    ("E1", 1.0e14, 2 / 3),
    ("E2", 7.3e7, 4 / 3),
    ("E3", 34.0, 2.0),
    ("E4", 1.1e-5, 8 / 3),
    ("M1", 5.6e13, 0.0),
    ("M2", 3.5e7, 2 / 3),
    ("M3", 16.0, 4 / 3),
    ("M4", 4.5e-6, 2.0),
]


@pytest.mark.parametrize(("mult", "C", "p"), KRANE_TABLE)
def test_weisskopf_matches_krane_table(mult, C, p):
    L = int(mult[1])
    for E, A in ((0.5, 27.0), (1.0, 125.0), (2.0, 208.0)):
        ref = C * A**p * E ** (2 * L + 1)
        assert weisskopf_rate(mult, E, A) == pytest.approx(ref, rel=0.07)


def test_e1_coefficient_is_one_e14():
    assert weisskopf_rate("E1", 1.0, 1.0) == pytest.approx(1.0e14, rel=0.05)


@pytest.mark.parametrize("sigma", ["E", "M"])
def test_each_higher_multipole_is_slower_by_kr_squared(sigma):
    def ff(n):
        return float(np.prod(np.arange(n, 0, -2)))

    for L in (1, 2, 3):
        prefactor = (L + 2) / (L + 1) * L / (L + 1) * (ff(2 * L + 1) / ff(2 * L + 3)) ** 2
        shift = 3 if sigma == "E" else 2
        prefactor *= ((L + shift) / (L + 1 + shift)) ** 2
        for E, A in ((0.3, 60.0), (1.5, 200.0)):
            kR = E / HBARC * 1.2 * A ** (1 / 3)
            ratio = weisskopf_rate(f"{sigma}{L + 1}", E, A) / weisskopf_rate(f"{sigma}{L}", E, A)
            assert abs(ratio / (prefactor * kR**2) - 1) < 1e-10
            assert ratio < kR**2


def test_weisskopf_vectorises_and_rejects_bad_labels():
    E = np.array([0.1, 1.0])
    assert weisskopf_rate("e2", E, 100).shape == (2,)
    for bad in ("X1", "E0", "E", "M-1"):
        with pytest.raises(ValueError):
            weisskopf_rate(bad, 1.0, 100)


def test_internal_conversion_closed_forms():
    E, Z = 0.2, 40
    x = 2 * M_ELECTRON / E
    assert abs(internal_conversion_coefficient("E2", E, Z) - Z**3 * (2 / 3) * ALPHA_FS**4 * x**4.5) < 1e-14
    assert abs(internal_conversion_coefficient("M1", E, Z) - Z**3 * ALPHA_FS**4 * x**2.5) < 1e-14


def test_internal_conversion_trends():
    E = np.geomspace(0.05, 0.5, 5)
    a = internal_conversion_coefficient("E2", E, 50)
    assert np.all(np.diff(a) < 0)
    assert internal_conversion_coefficient("M2", 0.2, 60) / internal_conversion_coefficient("M2", 0.2, 30) == pytest.approx(8.0)
    assert internal_conversion_coefficient("E3", 0.2, 50) > internal_conversion_coefficient("E2", 0.2, 50)


def test_internal_conversion_ba137_m4_is_an_underestimate_of_the_table():
    # 661.7 keV M4 in 137Ba: tabulated alpha_K = 0.0915 (BrIcc, Dirac-Fock).
    est = internal_conversion_coefficient("M4", 0.6617, 56)
    assert 0.0915 / 30 < est < 0.0915


def test_recoil_energy():
    assert gamma_recoil_energy(0.1, 100) == pytest.approx(0.01 / (200 * AMU))


def test_mossbauer_zero_temperature_limit():
    ER = gamma_recoil_energy(14.4125e-3, 57)
    assert abs(mossbauer_fraction(14.4125e-3, 57, 470.0, 0.0) - np.exp(-1.5 * ER / (K_B_MEV * 470.0))) < 1e-12


def test_mossbauer_high_temperature_debye_waller_limit():
    E, A, th = 14.4125e-3, 57, 470.0
    ER = gamma_recoil_energy(E, A)
    for T in (5000.0, 20000.0):
        # -ln f = 6 E_R/(k th) * (T/th + th/(36 T)) + O((th/T)^3)
        expected = 6 * ER / (K_B_MEV * th) * (T / th + th / (36 * T))
        assert abs(-np.log(mossbauer_fraction(E, A, th, T)) / expected - 1) < 1e-4


def test_mossbauer_fraction_falls_with_temperature():
    T = np.linspace(0.0, 600.0, 13)
    f = mossbauer_fraction(14.4125e-3, 57, 470.0, T)
    assert f.shape == T.shape
    assert np.all(np.diff(f) < 0)
    assert 0.78 < float(mossbauer_fraction(14.4125e-3, 57, 470.0, 300.0)) < 0.85
    with pytest.raises(ValueError):
        mossbauer_fraction(14.4125e-3, 57, 470.0, -1.0)
