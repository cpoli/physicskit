"""Tests for the Kronig-Penney delta comb and the nearly-free-electron
central equation in physicskit.condensed.models (units hbar = m = 1)."""

from __future__ import annotations

import numpy as np
import pytest

from physicskit.condensed.models import (
    kronig_penney_band_edges,
    kronig_penney_bands,
    nearly_free_electron_bands,
)


def test_bands_satisfy_the_kronig_penney_condition():
    P, a = 3.0, 1.5
    k = np.linspace(-np.pi / a, np.pi / a, 41)
    E = kronig_penney_bands(k, P, a=a, n_bands=4)
    assert E.shape == (41, 4)
    K = np.sqrt(2 * E)
    lhs = np.cos(K * a) + P * np.sin(K * a) / (K * a)
    np.testing.assert_allclose(lhs, np.broadcast_to(np.cos(k * a)[:, None], lhs.shape), atol=1e-10)
    assert np.all(np.diff(E, axis=1) > 0)  # bands ordered, separated by gaps


def test_bands_end_where_Ka_is_a_multiple_of_pi():
    P, a = 2.0, 1.0
    edges = kronig_penney_band_edges(P, a=a, n_bands=5)
    n = np.arange(1, 6)
    np.testing.assert_allclose(edges[:, 1], (n * np.pi / a) ** 2 / 2, rtol=1e-13)
    # bottoms lie inside ((n-1) pi, n pi), so every band is followed by a gap
    Ka_bottom = np.sqrt(2 * edges[:, 0]) * a
    assert np.all(Ka_bottom > (n - 1) * np.pi) and np.all(Ka_bottom < n * np.pi)
    # and the zone-centre / zone-boundary values reach them
    E = kronig_penney_bands(np.array([0.0, np.pi / a]), P, a=a, n_bands=5)
    np.testing.assert_allclose(np.minimum(E[0], E[1]), edges[:, 0], rtol=1e-12)
    np.testing.assert_allclose(np.maximum(E[0], E[1]), edges[:, 1], rtol=1e-12)


def test_weak_comb_gives_the_free_parabola():
    a = 1.0
    k = np.linspace(-np.pi, np.pi, 25)
    free = np.sort(np.array([(k + 2 * np.pi * m / a) ** 2 / 2 for m in range(-3, 4)]).T, axis=1)[:, :4]
    np.testing.assert_allclose(kronig_penney_bands(k, 0.0, a=a, n_bands=4), free, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(kronig_penney_bands(k, 1e-6, a=a, n_bands=4), free, atol=1e-5)


def test_strong_comb_gives_the_box_levels():
    edges = kronig_penney_band_edges(1e5, a=1.0, n_bands=3)
    box = (np.arange(1, 4) * np.pi) ** 2 / 2
    np.testing.assert_allclose(edges[:, 0], box, rtol=1e-4)
    np.testing.assert_allclose(edges[:, 1], box, rtol=1e-13)


def test_first_gap_of_a_weak_comb_is_twice_U_G():
    # delta comb of strength P/a: every Fourier component is U_G = P / a^2
    P, a = 0.01, 1.0
    edges = kronig_penney_band_edges(P, a=a, n_bands=2)
    assert edges[1, 0] - edges[0, 1] == pytest.approx(2 * P / a**2, rel=1e-2)


def test_nearly_free_electron_gap_is_twice_U_G():
    a = 1.0
    for U1 in [0.02, -0.05]:
        E = nearly_free_electron_bands(np.pi / a, [U1], a=a, n_bands=2)
        assert E[1] - E[0] == pytest.approx(2 * abs(U1), rel=1e-2)
    # and with no potential it is the folded free parabola
    k = np.linspace(-np.pi, np.pi, 9)
    np.testing.assert_allclose(nearly_free_electron_bands(k, [0.0], n_bands=3), kronig_penney_bands(k, 0.0, n_bands=3), atol=1e-12)


def test_central_equation_with_every_U_G_converges_to_kronig_penney():
    P, a = 1.0, 1.0
    k = np.linspace(0, np.pi, 7)
    U = np.full(400, P / a**2)
    nfe = nearly_free_electron_bands(k, U, a=a, n_bands=3) + P / a**2  # add the U_0 shift
    np.testing.assert_allclose(nfe, kronig_penney_bands(k, P, a=a, n_bands=3), rtol=5e-3)


def test_negative_strength_rejected():
    with pytest.raises(ValueError):
        kronig_penney_bands(0.0, -1.0)
