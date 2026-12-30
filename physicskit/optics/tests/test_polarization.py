"""Closed-form checks of Jones, Stokes and Mueller calculus and the Fresnel equations."""

import numpy as np
import pytest

from physicskit.optics import (
    brewster_angle,
    critical_angle,
    degree_of_polarization,
    fresnel_coefficients,
    jones_vector,
    linear_polarizer,
    mueller_matrix,
    multilayer_response,
    rotator,
    stokes_parameters,
    stokes_vector,
    wave_plate,
)


def _intensity(E):
    return float(np.vdot(E, E).real)


@pytest.mark.parametrize("theta", np.linspace(0, np.pi, 7))
def test_malus_law(theta):
    assert abs(_intensity(linear_polarizer(theta) @ jones_vector(0.0)) - np.cos(theta) ** 2) < 1e-12


def test_three_polarizers_pass_one_eighth_of_unpolarized_light():
    S = stokes_vector(1.0, 0.0)
    for angle in (0.0, np.pi / 4, np.pi / 2):
        S = mueller_matrix(linear_polarizer(angle)) @ S
    assert abs(S[0] - 1 / 8) < 1e-12
    crossed = mueller_matrix(linear_polarizer(np.pi / 2)) @ mueller_matrix(linear_polarizer(0.0)) @ stokes_vector(1.0, 0.0)
    assert abs(crossed[0]) < 1e-12


def test_quarter_wave_plate_at_45_makes_circular_light():
    S = stokes_parameters(wave_plate(np.pi / 2, np.pi / 4) @ jones_vector(0.0))
    assert abs(abs(S[3]) - 1) < 1e-12 and abs(S[1]) < 1e-12 and abs(S[2]) < 1e-12


@pytest.mark.parametrize("theta", np.radians([0, 10, 22.5, 37, 60, 89]))
def test_half_wave_plate_rotates_by_twice_its_angle(theta):
    E = wave_plate(np.pi, theta) @ jones_vector(0.0)
    assert np.allclose(np.abs(E), np.abs(jones_vector(2 * theta)), atol=1e-12)
    assert np.allclose(stokes_parameters(E), stokes_parameters(jones_vector(2 * theta)), atol=1e-12)


def test_jones_vector_stokes_closed_form():
    psi, chi = 0.4, -0.3
    S = stokes_parameters(jones_vector(psi, chi))
    expected = [1, np.cos(2 * chi) * np.cos(2 * psi), np.cos(2 * chi) * np.sin(2 * psi), np.sin(2 * chi)]
    assert np.allclose(S, expected, atol=1e-12)
    assert np.allclose(stokes_vector(1.0, 1.0, psi, chi), expected, atol=1e-12)


def test_rotator_and_wave_plates_are_unitary():
    for J in (rotator(0.7), wave_plate(1.1, 0.3)):
        assert np.allclose(J.conj().T @ J, np.eye(2), atol=1e-12)


def test_mueller_matrix_agrees_with_jones_calculus():
    J = wave_plate(0.9, 0.2) @ linear_polarizer(1.1) @ rotator(0.4)
    E = jones_vector(0.3, 0.2)
    assert np.allclose(mueller_matrix(J) @ stokes_parameters(E), stokes_parameters(J @ E), atol=1e-12)


def test_degree_of_polarization():
    assert abs(degree_of_polarization(stokes_vector(3.0, 0.4, 0.2, 0.1)) - 0.4) < 1e-12
    assert abs(degree_of_polarization(stokes_parameters(jones_vector(0.5, 0.2))) - 1) < 1e-12
    # a polarizer fully polarizes unpolarized light; a retarder keeps P
    out = mueller_matrix(linear_polarizer(0.3)) @ stokes_vector(1.0, 0.0)
    assert abs(degree_of_polarization(out) - 1) < 1e-12
    kept = mueller_matrix(wave_plate(0.8, 0.5)) @ stokes_vector(1.0, 0.6, 0.1)
    assert abs(degree_of_polarization(kept) - 0.6) < 1e-12


def test_glass_normal_incidence_brewster_and_critical_angle():
    c = fresnel_coefficients(1.0, 1.5, 0.0)
    assert abs(c["R_s"] - 0.04) < 1e-12 and abs(c["R_p"] - 0.04) < 1e-12
    assert np.degrees(brewster_angle(1.0, 1.5)) == pytest.approx(56.31, abs=5e-3)
    assert fresnel_coefficients(1.0, 1.5, brewster_angle(1.0, 1.5))["R_p"] < 1e-30
    assert np.degrees(critical_angle(1.5, 1.0)) == pytest.approx(41.81, abs=5e-3)
    beyond = fresnel_coefficients(1.5, 1.0, np.radians(np.linspace(42, 89, 20)))
    assert np.allclose(beyond["R_s"], 1, atol=1e-12) and np.allclose(beyond["R_p"], 1, atol=1e-12)
    assert np.allclose(beyond["T_s"], 0, atol=1e-12) and np.allclose(beyond["T_p"], 0, atol=1e-12)
    below = fresnel_coefficients(1.5, 1.0, np.radians(np.linspace(0, 41.8, 20)))
    assert np.all(below["R_s"] < 1)


def test_critical_angle_requires_denser_incident_medium():
    with pytest.raises(ValueError):
        critical_angle(1.0, 1.5)


def test_energy_conservation():
    theta = np.radians(np.linspace(0, 89, 50))
    for n1, n2 in [(1.0, 1.5), (1.5, 1.0), (1.33, 2.4)]:
        c = fresnel_coefficients(n1, n2, theta)
        assert np.allclose(c["R_s"] + c["T_s"], 1, atol=1e-12)
        assert np.allclose(c["R_p"] + c["T_p"], 1, atol=1e-12)


def test_tir_field_decays_into_rarer_medium():
    # e^{-i omega t}: r_s = exp(-2i arctan(sqrt(sin^2 - n^2)/cos)) (Hecht eq. 4.70)
    n1, n2, th = 1.5, 1.0, np.radians(60)
    a = np.sqrt(np.sin(th) ** 2 - (n2 / n1) ** 2)
    assert abs(np.angle(fresnel_coefficients(n1, n2, th)["r_s"]) + 2 * np.arctan(a / np.cos(th))) < 1e-12


@pytest.mark.parametrize(("n1", "n2"), [(1.0, 1.5), (1.5, 1.0), (1.0, 2.0 + 0.5j), (1.33, 1.0)])
def test_fresnel_matches_multilayer_with_no_layers(n1, n2):
    for th in np.radians(np.linspace(0, 89, 37)):
        c = fresnel_coefficients(n1, n2, th)
        c2 = np.sqrt(1 - (n1 * np.sin(th) / n2) ** 2 + 0j)
        c2 = c2 if c2.imag >= 0 else -c2
        for pol in "sp":
            m = multilayer_response([], [], 500.0, n1, n2, th, pol)
            t = c[f"t_{pol}"] * (c2 / np.cos(th) if pol == "p" else 1)
            assert abs(c[f"r_{pol}"] - m["r"]) < 1e-12
            assert abs(t - m["t"]) < 1e-12
            assert abs(c[f"R_{pol}"] - m["R"]) < 1e-12
            assert abs(c[f"T_{pol}"] - m["T"]) < 1e-12
