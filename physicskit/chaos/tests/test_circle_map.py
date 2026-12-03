from math import gcd

import numpy as np
import pytest

from physicskit.chaos.exceptions import InvalidParameterError
from physicskit.chaos.systems.maps import CircleMap, mode_locking_interval, winding_number


def _locked_widths(K, q_max):
    """Widths of all p/q tongues with q <= q_max inside one period 0 <= Omega < 1."""
    widths = []
    for q in range(1, q_max + 1):
        for p in range(q):
            if gcd(p, q) == 1:
                lo, hi = mode_locking_interval(p, q, K)
                widths.append(hi - lo)
    return np.array(widths)


def test_rigid_rotation_winding_number_is_omega():
    Omega = np.linspace(-0.3, 1.7, 41)
    assert np.allclose(winding_number(0.0, Omega), Omega, atol=1e-12)


def test_trajectory_is_lifted():
    traj = CircleMap(K=0.0, Omega=0.25).trajectory(n_iter=8)
    assert np.allclose(traj[:, 0], 0.25 * np.arange(9))


@pytest.mark.parametrize("K", [0.3, 0.7, 1.0])
def test_main_tongue_edges(K):
    lo, hi = mode_locking_interval(0, 1, K)
    assert abs(hi - K / (2 * np.pi)) < 1e-9 and abs(lo + K / (2 * np.pi)) < 1e-9
    # inside the tongue the orbit locks to a fixed point; just outside it drifts
    assert abs(winding_number(K, 0.95 * hi)) < 1e-10
    assert winding_number(K, 1.05 * hi, n_iter=20000) > 1e-4


@pytest.mark.parametrize(("p", "q"), [(1, 2), (1, 3), (2, 5), (3, 8)])
def test_winding_number_is_locked_across_the_tongue(p, q):
    lo, hi = mode_locking_interval(p, q, 1.0)
    Omega = np.linspace(lo, hi, 7)[1:-1]
    assert np.allclose(winding_number(1.0, Omega, n_iter=20000), p / q, atol=2e-4)


def test_tongues_are_symmetric_about_one_half():
    lo, hi = mode_locking_interval(2, 7, 0.8)
    lo2, hi2 = mode_locking_interval(5, 7, 0.8)
    assert abs(lo2 - (1 - hi)) < 1e-9 and abs(hi2 - (1 - lo)) < 1e-9


def test_critical_staircase_dimension():
    """At K = 1 the unlocked set has dimension D ~ 0.87 (Jensen, Bak and Bohr 1983).

    With N(r) = (1 - S(r)) / r, where S(r) is the total width of steps wider
    than r, N(r) ~ r^-D.
    """
    widths = _locked_widths(1.0, 30)
    r = np.logspace(-4, -2.2, 10)
    N = [(1 - widths[widths > ri].sum()) / ri for ri in r]
    D = -np.polyfit(np.log(r), np.log(N), 1)[0]
    assert abs(D - 0.87) < 0.02


def test_subcritical_staircase_is_incomplete():
    # below K = 1 the quasiperiodic Omega have positive measure
    assert _locked_widths(0.5, 15).sum() < 0.5 < _locked_widths(1.0, 15).sum()


def test_invalid_parameters():
    with pytest.raises(InvalidParameterError):
        CircleMap(K=-0.1)
    with pytest.raises(InvalidParameterError):
        winding_number(-1.0, 0.2)
    with pytest.raises(InvalidParameterError):
        mode_locking_interval(1, 0, 0.5)
