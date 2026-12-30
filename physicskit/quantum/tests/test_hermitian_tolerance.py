"""Regression tests for the absolute Hermiticity tolerance."""

import numpy as np
import pytest

from physicskit.quantum.core.operators import is_hermitian


@pytest.mark.parametrize("delta, expected", [(0.0, True), (5e-9, True), (5e-7, False)])
def test_is_hermitian_absolute_tolerance(delta, expected):
    matrix = np.array([[2.0, 1.0j], [-1.0j * (1.0 + delta), 2.0]])
    assert bool(is_hermitian(matrix, atol=1e-8)) is expected
