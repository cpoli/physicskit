import numpy as np
import pytest

from physicskit.nuclear.stopping import bethe_stopping_power, bragg_curve, csda_range
from physicskit.nuclear.units import M_ALPHA


@pytest.mark.parametrize(("T", "S_pstar"), [(10.0, 45.67), (100.0, 7.289), (200.0, 4.492)])
def test_proton_in_water_matches_nist_pstar(T, S_pstar):
    # NIST PSTAR electronic stopping powers, MeV cm^2/g; uncorrected Bethe is within 1% here
    assert bethe_stopping_power(T) == pytest.approx(S_pstar, rel=0.01)


def test_100_mev_proton_range_matches_nist_pstar():
    assert csda_range(100.0) == pytest.approx(7.718, rel=0.01)


def test_stopping_power_scales_as_z_squared_at_equal_velocity():
    # same velocity => same T/M; an alpha (z=2) loses ~4x as much energy as a proton
    # (not exactly: W_max carries a small 2*gamma*m_e/M projectile-mass correction)
    T_p = 50.0
    T_alpha = T_p * M_ALPHA / 938.27208816
    ratio = bethe_stopping_power(T_alpha, mass=M_ALPHA, z=2) / bethe_stopping_power(T_p)
    assert ratio == pytest.approx(4.0, rel=1e-3)


def test_stopping_power_falls_then_has_a_relativistic_minimum():
    T = np.geomspace(10.0, 1e5, 400)
    S = bethe_stopping_power(T)
    i = np.argmin(S)
    assert 0 < i < len(T) - 1
    # minimum ionisation near beta*gamma ~ 3-4, i.e. T ~ 2-3 GeV for a proton
    assert 1500 < T[i] < 4000


def test_bragg_curve_depth_ends_at_the_csda_range_and_peaks_at_the_end():
    depth, S, T = bragg_curve(150.0)
    assert np.all(np.diff(depth) > 0)
    assert abs(depth[-1] - csda_range(150.0)) / depth[-1] < 1e-3
    assert np.argmax(S) == len(S) - 1
    assert T[0] == pytest.approx(150.0)


def test_csda_range_below_cutoff_raises():
    with pytest.raises(ValueError):
        csda_range(0.5)
