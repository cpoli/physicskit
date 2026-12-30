import numpy as np
import pytest

from physicskit.fluids.exceptions import InvalidParameterError
from physicskit.fluids.systems.convection import rayleigh_benard_critical, rayleigh_benard_marginal_rayleigh
from physicskit.fluids.systems.instabilities import (
    circular_couette_velocity,
    kelvin_helmholtz_growth_rate,
    kelvin_helmholtz_ic,
    rayleigh_criterion,
    rayleigh_taylor_growth_rate,
    rayleigh_taylor_ic,
    simulate_kelvin_helmholtz,
    simulate_rayleigh_taylor,
    taylor_couette_critical,
    taylor_couette_marginal_taylor,
)
from physicskit.fluids.systems.navier_stokes import simulate_vorticity_streamfunction


def test_kelvin_helmholtz_growth_rate_is_linear_in_k_and_delta_u():
    assert kelvin_helmholtz_growth_rate(k=2.0, delta_u=3.0) == pytest.approx(3.0)
    assert kelvin_helmholtz_growth_rate(k=4.0, delta_u=3.0) == pytest.approx(6.0)


@pytest.mark.slow
def test_kelvin_helmholtz_shear_layer_perturbation_grows():
    n = 96
    omega0 = kelvin_helmholtz_ic(n, 2 * np.pi, shear_width=0.1, perturbation_amplitude=0.05)
    amps = []
    omega = omega0.copy()
    for _ in range(3):
        result = simulate_vorticity_streamfunction(omega, nu=0.001, dt=0.0025, steps=100, length=2 * np.pi)
        omega = result["omega"]
        dev = omega - omega.mean(axis=0, keepdims=True)
        amps.append(np.sqrt(np.mean(dev**2)))
    assert amps[-1] > 2 * amps[0]


def test_simulate_kelvin_helmholtz_matches_direct_vorticity_streamfunction_call():
    n, length = 64, 2 * np.pi
    omega0 = kelvin_helmholtz_ic(n, length, shear_width=0.1, perturbation_amplitude=0.05)
    result_wrapper = simulate_kelvin_helmholtz(omega0, nu=0.001, dt=0.0025, steps=50, length=length)
    result_direct = simulate_vorticity_streamfunction(omega0, nu=0.001, dt=0.0025, steps=50, length=length)
    assert result_wrapper["omega"] == pytest.approx(result_direct["omega"])


@pytest.mark.slow
def test_simulate_kelvin_helmholtz_shear_layer_rolls_up():
    n, length = 96, 2 * np.pi
    omega0 = kelvin_helmholtz_ic(n, length, shear_width=0.1, perturbation_amplitude=0.05)
    omega = omega0.copy()
    amps = []
    for _ in range(3):
        result = simulate_kelvin_helmholtz(omega, nu=0.001, dt=0.0025, steps=100, length=length)
        omega = result["omega"]
        dev = omega - omega.mean(axis=0, keepdims=True)
        amps.append(np.sqrt(np.mean(dev**2)))
    assert amps[-1] > 2 * amps[0]


def test_simulate_kelvin_helmholtz_rejects_nonpositive_viscosity():
    omega0 = kelvin_helmholtz_ic(32, 2 * np.pi, shear_width=0.1, perturbation_amplitude=0.05)
    with pytest.raises(InvalidParameterError):
        simulate_kelvin_helmholtz(omega0, nu=-0.001, dt=0.0025, steps=1, length=2 * np.pi)


def test_rayleigh_taylor_growth_rate_matches_sqrt_agk():
    A, g, k = 0.3, 9.8, 2.0
    assert rayleigh_taylor_growth_rate(k, A, g) == pytest.approx(np.sqrt(A * g * k))


def test_rayleigh_taylor_growth_rate_rejects_invalid_atwood_number():
    with pytest.raises(InvalidParameterError):
        rayleigh_taylor_growth_rate(k=1.0, atwood_number=1.5, g=1.0)


def test_rayleigh_taylor_growth_rate_rejects_negative_k():
    with pytest.raises(InvalidParameterError):
        rayleigh_taylor_growth_rate(k=-1.0, atwood_number=0.3, g=1.0)


def test_rayleigh_taylor_ic_rejects_invalid_atwood_number():
    with pytest.raises(InvalidParameterError):
        rayleigh_taylor_ic(32, 2 * np.pi, atwood_number=1.5)


def test_simulate_rayleigh_taylor_rejects_nonpositive_kappa_and_g():
    omega0, buoyancy0 = rayleigh_taylor_ic(32, 2 * np.pi, atwood_number=0.2)
    with pytest.raises(InvalidParameterError):
        simulate_rayleigh_taylor(omega0, buoyancy0, nu=0.001, kappa=0.0, g=1.0, dt=0.01, steps=1, length=2 * np.pi)
    with pytest.raises(InvalidParameterError):
        simulate_rayleigh_taylor(omega0, buoyancy0, nu=0.001, kappa=0.001, g=0.0, dt=0.01, steps=1, length=2 * np.pi)


def test_rayleigh_taylor_ic_starts_at_rest_with_heavy_fluid_on_top():
    omega0, buoyancy0 = rayleigh_taylor_ic(64, 2 * np.pi, atwood_number=0.3)
    assert np.all(omega0 == 0.0)
    top_mean = buoyancy0[:, -1].mean()
    bottom_mean = buoyancy0[:, 0].mean()
    assert bottom_mean > 0 > top_mean  # bottom is light (positive b), top is heavy


def test_rayleigh_taylor_interface_perturbation_grows_into_the_nonlinear_regime():
    n, length = 64, 2 * np.pi
    omega0, buoyancy0 = rayleigh_taylor_ic(n, length, atwood_number=0.3, perturbation_amplitude=0.01)
    omega, buoyancy = omega0.copy(), buoyancy0.copy()
    amps = []
    for _ in range(10):
        result = simulate_rayleigh_taylor(omega, buoyancy, nu=0.002, kappa=0.002, g=1.0, dt=0.01, steps=50, length=length)
        omega, buoyancy = result["omega"], result["buoyancy"]
        dev = buoyancy - buoyancy.mean(axis=0, keepdims=True)
        amps.append(np.sqrt(np.mean(dev**2)))
    assert amps[-1] > 3 * amps[0]


def test_simulate_rayleigh_taylor_rejects_nonpositive_parameters():
    omega0, buoyancy0 = rayleigh_taylor_ic(32, 2 * np.pi, atwood_number=0.2)
    with pytest.raises(InvalidParameterError):
        simulate_rayleigh_taylor(omega0, buoyancy0, nu=-1.0, kappa=0.001, g=1.0, dt=0.01, steps=1, length=2 * np.pi)


# --- Taylor-Couette ----------------------------------------------------------


def test_circular_couette_matches_walls_and_navier_stokes():
    R1, R2, W1, W2 = 1.0, 1.7, 2.0, -0.6
    assert circular_couette_velocity(R1, R1, R2, W1, W2) == pytest.approx(W1 * R1)
    assert circular_couette_velocity(R2, R1, R2, W1, W2) == pytest.approx(W2 * R2)
    # steady azimuthal Navier-Stokes: d/dr (dv/dr + v/r) = 0, i.e. v'' + v'/r - v/r^2 = 0
    r = np.linspace(R1, R2, 2001)
    v = circular_couette_velocity(r, R1, R2, W1, W2)
    dv = np.gradient(v, r, edge_order=2)
    d2v = np.gradient(dv, r, edge_order=2)
    assert np.max(np.abs((d2v + dv / r - v / r**2)[5:-5])) < 1e-5
    # equal angular velocities rotate rigidly
    np.testing.assert_allclose(circular_couette_velocity(r, R1, R2, 1.3, 1.3), 1.3 * r)
    with pytest.raises(InvalidParameterError):
        circular_couette_velocity(1.0, 2.0, 1.0, 1.0)


def test_rayleigh_criterion_boundary_is_mu_equals_eta_squared():
    R1, R2 = 1.0, 2.0
    eta2 = (R1 / R2) ** 2
    assert not rayleigh_criterion(R1, R2, 1.0, 0.0)
    assert not rayleigh_criterion(R1, R2, 1.0, eta2 - 1e-6)
    assert rayleigh_criterion(R1, R2, 1.0, eta2 + 1e-6)
    assert rayleigh_criterion(R1, R2, 1.0, 1.0)  # solid-body rotation
    assert not rayleigh_criterion(R1, R2, 1.0, -0.5)  # counter-rotation
    assert rayleigh_criterion(R1, R2, 0.0, 1.0)  # outer cylinder only


def test_narrow_gap_with_co_rotating_cylinders_is_rigid_benard_convection():
    T_c, a_c = taylor_couette_critical(mu=1.0)
    Ra_c, a_rb = rayleigh_benard_critical("rigid")
    assert T_c == pytest.approx(Ra_c, rel=1e-8)
    assert a_c == pytest.approx(a_rb, abs=1e-4)
    assert round(T_c) == 1708 and round(a_c, 2) == 3.12
    for a in (2.0, 3.117, 4.5):
        assert taylor_couette_marginal_taylor(a, 1.0) == pytest.approx(rayleigh_benard_marginal_rayleigh(a), rel=1e-8)


def test_narrow_gap_outer_cylinder_at_rest():
    # Chandrasekhar (1961), sec. 71: T_c = 3389.9, a_c = 3.13 for mu = 0
    T_c, a_c = taylor_couette_critical(mu=0.0)
    assert T_c == pytest.approx(3389.9, abs=0.1)
    assert a_c == pytest.approx(3.127, abs=2e-3)
    assert taylor_couette_critical(mu=0.0, n=20)[0] == pytest.approx(T_c, rel=1e-9)


@pytest.mark.parametrize("mu", [0.0, 0.25, 0.5, 0.75])
def test_averaged_estimate_for_co_rotation(mu):
    # replacing 1 + (mu - 1) zeta by its mean (1 + mu)/2 gives T_c = 2 * 1707.76 / (1 + mu)
    T_c, _ = taylor_couette_critical(mu)
    assert T_c == pytest.approx(2 * 1707.76 / (1 + mu), rel=0.01)


def test_marginal_taylor_rejects_bad_wavenumber():
    with pytest.raises(InvalidParameterError):
        taylor_couette_marginal_taylor(0.0)
