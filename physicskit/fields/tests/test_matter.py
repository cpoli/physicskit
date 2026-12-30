"""Fields in matter: linear dielectrics and magnetized bodies against closed forms."""

import numpy as np
import pytest

from physicskit.fields.electrodynamics import EPS0, MU0
from physicskit.fields.electrostatics import electric_field_from_potential, solve_poisson
from physicskit.fields.matter import bound_charge_density, magnetized_body_field, solve_poisson_dielectric


def _sphere_grid(n, L):
    x = np.linspace(-L, L, n)
    h = x[1] - x[0]
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    return X, Y, Z, h


def _dielectric_sphere(eps_r, E0=1.0, a=0.5, n=49, L=1.0):
    X, Y, Z, h = _sphere_grid(n, L)
    r = np.sqrt(X**2 + Y**2 + Z**2)
    eps = np.where(r < a, eps_r, 1.0)
    # exterior solution (Griffiths Example 4.7) as the box-face Dirichlet values
    K = (eps_r - 1) / (eps_r + 2)
    phi0 = -E0 * Z + K * E0 * a**3 * Z / np.maximum(r, 1e-12) ** 3
    sol = solve_poisson_dielectric(np.zeros_like(X), eps, h, phi0=phi0, tol=1e-10)
    return sol, eps, h, r, (X, Y, Z)


def test_vacuum_reduces_to_solve_poisson():
    rng = np.random.default_rng(1)
    rho = rng.normal(size=(21, 17)) * 1e-9
    a = solve_poisson_dielectric(rho, np.ones_like(rho), 0.05, tol=1e-12).phi
    b = solve_poisson(rho, 0.05, tol=1e-12).phi
    assert np.allclose(a, b, rtol=0, atol=1e-9 * np.max(np.abs(b)))


def test_uniform_dielectric_divides_potential_by_eps_r():
    rng = np.random.default_rng(2)
    rho = rng.normal(size=(15, 15, 15)) * 1e-9
    a = solve_poisson_dielectric(rho, np.full(rho.shape, 4.0), 0.1, tol=1e-12).phi
    b = solve_poisson(rho, 0.1, tol=1e-12).phi
    assert np.allclose(a, b / 4.0, rtol=0, atol=1e-9 * np.max(np.abs(b)))


@pytest.mark.parametrize("eps_r", [4.0, 10.0])
def test_dielectric_sphere_interior_field(eps_r):
    """A dielectric sphere in a uniform field E0 has the uniform interior field 3 E0 / (eps_r + 2)."""
    sol, eps, h, r, _ = _dielectric_sphere(eps_r)
    assert sol.converged
    E = electric_field_from_potential(sol.phi, h)
    inside = r < 0.35
    assert np.mean(E[2][inside]) == pytest.approx(3 / (eps_r + 2), rel=0.03)
    assert np.max(np.abs(E[0][inside])) < 0.02 * 3 / (eps_r + 2)


def test_bound_charge_of_dielectric_sphere():
    """The bound charge is net neutral and carries the dipole 4 pi eps0 a^3 (eps_r - 1)/(eps_r + 2) E0."""
    eps_r, a, E0 = 4.0, 0.5, 1.0
    sol, eps, h, r, (X, Y, Z) = _dielectric_sphere(eps_r, E0=E0, a=a)
    rho_b = bound_charge_density(sol.phi, eps, h)
    dV = h**3
    p_exact = 4 * np.pi * EPS0 * a**3 * (eps_r - 1) / (eps_r + 2) * E0
    assert abs(np.sum(rho_b) * dV) < 1e-6 * p_exact / a
    assert np.sum(Z * rho_b) * dV == pytest.approx(p_exact, rel=0.05)
    assert abs(np.sum(X * rho_b) * dV) < 1e-3 * p_exact


def _plate_charge(eps, h, V=1.0):
    """Charge per unit area on the x = 0 plate of a capacitor held at V (2D grid)."""
    nx, ny = eps.shape
    x = np.arange(nx) * h
    phi0 = np.zeros((nx, ny))
    phi0[0, :] = V
    # side walls take the linear-in-each-slab 1D solution, as if the plates were infinite
    xi = np.cumsum(np.r_[0.0, h / eps[:-1, 0]])
    phi0[:, 0] = phi0[:, -1] = V * (1 - xi / xi[-1])
    sol = solve_poisson_dielectric(np.zeros((nx, ny)), eps, h, phi0=phi0, tol=1e-12)
    j = ny // 2
    E_face = (sol.phi[0, j] - sol.phi[1, j]) / h
    return EPS0 * 2 / (1 / eps[0, j] + 1 / eps[1, j]) * E_face, x[-1]


def test_capacitor_half_filled_in_series():
    """Slab of eps_r over half the gap: C = eps0 / (d/2 + d/(2 eps_r)) per unit area."""
    eps_r, n, h = 5.0, 101, 0.01
    eps = np.ones((n, 11))
    eps[:50, :] = eps_r
    sigma, d = _plate_charge(eps, h)
    assert sigma == pytest.approx(EPS0 / (d / 2 / eps_r + d / 2), rel=0.01)


def test_capacitor_half_filled_in_parallel():
    """Dielectric filling half the plate area: C = (eps_r + 1) eps0 A / (2 d)."""
    eps_r, n, h = 5.0, 51, 0.02
    ny = 201
    x = np.arange(n) * h
    d = x[-1]
    eps = np.ones((n, ny))
    eps[:, : ny // 2] = eps_r
    phi0 = np.zeros((n, ny))
    phi0[0, :] = 1.0
    phi0[:, 0] = phi0[:, -1] = 1 - x / d
    sol = solve_poisson_dielectric(np.zeros((n, ny)), eps, h, phi0=phi0, tol=1e-12)
    E = electric_field_from_potential(sol.phi, h)
    D = EPS0 * eps * E[0]
    Q = np.sum(D[n // 2, 1:-1]) * h  # displacement flux through the midplane, per unit depth
    A = (ny - 2) * h
    assert Q == pytest.approx((eps_r + 1) * EPS0 * A / (2 * d), rel=0.01)


def test_magnetized_sphere_interior_field():
    """A uniformly magnetized sphere has B = (2/3) mu0 M and H = -M/3 inside (Griffiths Example 6.1)."""
    X, Y, Z, h = _sphere_grid(65, 1.0)
    r = np.sqrt(X**2 + Y**2 + Z**2)
    M0 = 1e5
    M = np.zeros((3, *X.shape))
    M[2] = np.where(r < 0.3, M0, 0.0)
    B, H = magnetized_body_field(M, h)
    inside = r < 0.2
    assert np.mean(B[2][inside]) == pytest.approx(2 / 3 * MU0 * M0, rel=0.03)
    assert np.mean(H[2][inside]) == pytest.approx(-M0 / 3, rel=0.05)
    assert np.max(np.abs(B[0][inside])) < 0.02 * MU0 * M0


def test_input_validation():
    with pytest.raises(ValueError):
        solve_poisson_dielectric(np.zeros((5, 5)), np.ones((5, 4)), 0.1)
    with pytest.raises(ValueError):
        solve_poisson_dielectric(np.zeros((5, 5)), np.zeros((5, 5)), 0.1)
    with pytest.raises(ValueError):
        magnetized_body_field(np.zeros((2, 5, 5, 5)), 0.1)
