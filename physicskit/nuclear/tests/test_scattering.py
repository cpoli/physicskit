import numpy as np
import pytest

from physicskit.nuclear.scattering import impact_parameter, rutherford_dsigma_domega


def test_rutherford_functional_form_sin4_law():
    thetas = np.linspace(0.2, 2.5, 8)
    vals = rutherford_dsigma_domega(thetas, Z1=2, Z2=79, E_kin=5.0)
    normalized = vals * np.sin(thetas / 2.0) ** 4
    assert normalized == pytest.approx(normalized[0])


def test_rutherford_diverges_at_zero_angle():
    val = rutherford_dsigma_domega(0.0, Z1=1, Z2=1, E_kin=1.0)
    assert np.isinf(val)


def test_impact_parameter_limits():
    b_head_on = impact_parameter(np.pi, Z1=1, Z2=79, E_kin=5.0)
    assert b_head_on == pytest.approx(0.0, abs=1e-10)

    b_small_angle = impact_parameter(1e-3, Z1=1, Z2=79, E_kin=5.0)
    b_larger_angle = impact_parameter(1e-2, Z1=1, Z2=79, E_kin=5.0)
    assert b_small_angle > b_larger_angle > 0
