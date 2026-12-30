"""Spectral form factor against the Poisson and Gaussian-ensemble closed forms."""

import numpy as np
import pytest
from scipy.integrate import quad

from physicskit.rmt.ensembles.gaussian import GOE, GSE, GUE
from physicskit.rmt.ensembles.poisson import PoissonEnsemble
from physicskit.rmt.stats import semicircle_cdf, spectral_form_factor, spectral_form_factor_theory

N = 150
TAU = np.linspace(0.1, 2.5, 25)


def _unfolded(cls, n_samples=1500, seed=7):
    return N * semicircle_cdf(cls(N, seed=seed).sample(n_samples).rescaled)


@pytest.mark.parametrize("cls,beta", [(GOE, 1), (GUE, 2), (GSE, 4)])
def test_gaussian_ensembles_match_closed_form(cls, beta):
    K = spectral_form_factor(_unfolded(cls), TAU, connected=True)
    theory = spectral_form_factor_theory(TAU, beta)
    keep = np.abs(TAU - 1) > 0.05  # the GSE log singularity
    resid = K[keep] - theory[keep]
    assert np.max(np.abs(resid)) < 0.1
    assert abs(resid.mean()) < 0.02


def test_poisson_plateau():
    E = PoissonEnsemble(N, seed=3).sample(1500).eigenvalues
    K = spectral_form_factor(E, TAU, connected=True)
    assert abs(K.mean() - 1) < 0.02


def test_picket_fence_and_normalization():
    E = np.arange(50.0)
    K = spectral_form_factor(E, [0.0, 0.3, 1.0, 2.0])
    assert np.allclose(K, [50, 0, 50, 50], atol=1e-9)
    # a single level: |Z|^2 = 1 at every time
    assert np.allclose(spectral_form_factor([[0.3]], TAU), 1.0)


def test_connected_part_removes_mean_density():
    # identical realizations: the connected part vanishes identically
    E = np.tile(np.sort(np.random.default_rng(1).uniform(0, 40, 40)), (5, 1))
    assert np.allclose(spectral_form_factor(E, TAU, connected=True), 0, atol=1e-10)


def test_chunking_does_not_change_result():
    E = _unfolded(GUE, n_samples=50)
    assert np.allclose(spectral_form_factor(E, TAU, chunk_size=7), spectral_form_factor(E, TAU, chunk_size=64))


@pytest.mark.parametrize("beta", [1, 2, 4])
def test_theory_small_tau_is_diagonal_approximation(beta):
    t = 1e-5
    assert spectral_form_factor_theory(t, beta) / t == pytest.approx(2 / beta, rel=1e-3)


def test_theory_is_continuous_and_saturates():
    eps = 1e-9
    goe = spectral_form_factor_theory([1 - eps, 1 + eps], 1)
    assert goe[0] == pytest.approx(2 - np.log(3), abs=1e-6)
    assert goe[1] == pytest.approx(2 - np.log(3), abs=1e-6)
    assert spectral_form_factor_theory(200.0, 1) == pytest.approx(1, abs=1e-4)
    assert spectral_form_factor_theory(2.0, 4) == pytest.approx(1.0)
    assert spectral_form_factor_theory(3.0, 4) == 1.0


@pytest.mark.parametrize("beta", [1, 2, 4])
def test_theory_integrates_to_level_repulsion_sum_rule(beta):
    # integral of (1 - K) over tau > 0 is 1/2: the sum rule integral Y_2 = 1
    val = quad(lambda t: 1 - float(spectral_form_factor_theory(t, beta)), 0, 400, points=[1, 2], limit=400)[0]
    assert val == pytest.approx(0.5, abs=3e-3)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        spectral_form_factor_theory(0.5, 3)
    with pytest.raises(ValueError):
        spectral_form_factor_theory(0.0, 2)
    with pytest.raises(ValueError):
        spectral_form_factor(np.zeros((2, 0)), TAU)
