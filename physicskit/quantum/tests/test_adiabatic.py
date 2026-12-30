"""Tests for physicskit.quantum.chapters.adiabatic."""

import numpy as np
import pytest

from physicskit.quantum.chapters.adiabatic import (
    berry_phase,
    landau_zener_probability,
    landau_zener_sweep,
    spin_coherent_state,
)


def test_landau_zener_limits():
    assert landau_zener_probability(0.0, 1.0) == 1.0
    assert landau_zener_probability(1.0, 0.0) == 0.0
    assert landau_zener_probability(1.0, 2 * np.pi, hbar=1.0) == pytest.approx(np.exp(-1))
    assert landau_zener_probability(1.0, -2 * np.pi) == pytest.approx(np.exp(-1))


@pytest.mark.parametrize("Delta", [0.05, 0.2, 0.4, 0.6, 1.0])
@pytest.mark.parametrize("v", [1.0, -2.0])
def test_landau_zener_sweep_matches_formula(Delta, v):
    res = landau_zener_sweep(Delta, v)
    assert abs(res.transition_probability - landau_zener_probability(Delta, v)) < 1e-4
    assert res.adiabatic_population[0] == pytest.approx(1.0)


def test_landau_zener_sweep_without_gap_is_sudden():
    assert landau_zener_sweep(0.0, 1.0).transition_probability == pytest.approx(1.0)


def test_berry_phase_is_gauge_invariant():
    rng = np.random.default_rng(0)
    loop = np.array([spin_coherent_state(1.0, p) for p in np.linspace(0, 2 * np.pi, 300, endpoint=False)])
    regauged = loop * np.exp(1j * rng.uniform(0, 2 * np.pi, len(loop)))[:, None]
    assert berry_phase(regauged) == pytest.approx(berry_phase(loop), abs=1e-12)


@pytest.mark.parametrize("j", [0.5, 1.0, 1.5])
@pytest.mark.parametrize("theta", [0.3, 1.0, 2.0])
def test_berry_phase_is_minus_j_times_solid_angle(j, theta):
    loop = np.array([spin_coherent_state(theta, p, j) for p in np.linspace(0, 2 * np.pi, 2000, endpoint=False)])
    expected = -j * 2 * np.pi * (1 - np.cos(theta))
    assert abs(np.angle(np.exp(1j * (berry_phase(loop) - expected)))) < 1e-4
