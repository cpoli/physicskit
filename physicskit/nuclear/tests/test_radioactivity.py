import numpy as np
import pytest

from physicskit.nuclear.radioactivity import activity, bateman_decay_chain, decay_constant, half_life, radioactive_decay_number


def test_decay_constant_half_life_roundtrip():
    t_half = 5.0
    lam = decay_constant(t_half)
    assert half_life(lam) == pytest.approx(t_half)


def test_radioactive_decay_number_matches_exponential_law():
    N0, lam, t = 1000.0, 0.05, np.linspace(0, 20, 5)
    N = radioactive_decay_number(N0, lam, t)
    assert N == pytest.approx(N0 * np.exp(-lam * t))
    assert radioactive_decay_number(N0, lam, 0.0) == pytest.approx(N0)


def test_activity():
    assert activity(200.0, 0.02) == pytest.approx(4.0)


def test_bateman_chain_species_one_matches_simple_exponential():
    N0, lam1, lam2 = 500.0, 0.3, 0.1
    t = np.linspace(0, 10, 6)
    N = bateman_decay_chain(N0, [lam1, lam2], t)
    assert N[0] == pytest.approx(radioactive_decay_number(N0, lam1, t))


def test_bateman_two_species_matches_textbook_closed_form():
    N0, lam1, lam2 = 500.0, 0.3, 0.1
    t = np.linspace(0, 10, 6)
    N = bateman_decay_chain(N0, [lam1, lam2], t)
    N2_expected = N0 * lam1 / (lam2 - lam1) * (np.exp(-lam1 * t) - np.exp(-lam2 * t))
    assert N[1] == pytest.approx(N2_expected)


def test_bateman_three_species_chain_shape_and_positivity():
    N = bateman_decay_chain(1000.0, [0.5, 0.3, 0.1], np.linspace(0, 5, 10))
    assert N.shape == (3, 10)
    assert np.all(N >= -1e-8)
