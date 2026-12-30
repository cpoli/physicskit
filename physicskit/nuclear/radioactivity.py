r"""The radioactive decay law and the Bateman equations for decay chains.

- :func:`decay_constant`, :func:`half_life`, :func:`radioactive_decay_number`,
  :func:`activity` -- the exponential decay law of Rutherford and Soddy
  (1902-1903).
- :func:`bateman_decay_chain` -- the Bateman (1910) solution for a linear
  chain of successive radioactive decays.

Times are in whatever unit the decay constants are the inverse of.
"""

from __future__ import annotations

import numpy as np

__all__ = ["decay_constant", "half_life", "radioactive_decay_number", "activity", "bateman_decay_chain"]


def decay_constant(half_life_):
    r"""Decay constant from half-life, :math:`\lambda=\ln2/t_{1/2}`.

    Examples
    --------
    >>> round(decay_constant(np.log(2)), 6)
    1.0
    """
    return float(np.log(2.0) / half_life_)


def half_life(decay_constant_):
    r"""Half-life from decay constant, :math:`t_{1/2}=\ln2/\lambda`.

    Examples
    --------
    >>> round(half_life(1.0), 6)
    0.693147
    """
    return float(np.log(2.0) / decay_constant_)


def radioactive_decay_number(N0, decay_constant_, t):
    r"""Surviving population, :math:`N(t)=N_0e^{-\lambda t}`.

    Parameters
    ----------
    N0 : float
        Initial population.
    decay_constant_ : float
        Decay constant :math:`\lambda`.
    t : array_like
        Time(s), same units as :math:`1/\lambda`.

    Returns
    -------
    ndarray or float

    Examples
    --------
    >>> round(float(radioactive_decay_number(100.0, 1.0, 0.693147)), 4)
    50.0
    """
    return N0 * np.exp(-decay_constant_ * np.asarray(t))


def activity(N, decay_constant_):
    r"""Decay rate (activity), :math:`A=\lambda N`.

    Examples
    --------
    >>> activity(100.0, 0.01)
    1.0
    """
    return decay_constant_ * N


def bateman_decay_chain(N0, decay_constants, t):
    r"""Population of every species in a linear radioactive decay chain.

    Solves the Bateman equations for a chain :math:`1\to2\to\cdots\to n`
    with decay constants ``decay_constants`` (species 1 starts with
    population ``N0``, all daughters start at zero):

    .. math::

        N_k(t) = N_0\Big(\prod_{i=1}^{k-1}\lambda_i\Big)
        \sum_{i=1}^{k}\frac{e^{-\lambda_i t}}
        {\prod_{j=1,j\neq i}^{k}(\lambda_j-\lambda_i)}

    with :math:`N_1(t)=N_0e^{-\lambda_1 t}`. A zero decay constant for the
    final species represents a stable end product.

    Parameters
    ----------
    N0 : float
        Initial population of species 1.
    decay_constants : sequence of float
        Decay constant of each of the ``n`` species in the chain. Must be
        pairwise distinct among the species actually populated (the
        closed-form sum divides by ``lambda_j - lambda_i``).
    t : array_like
        Times at which to evaluate the populations.

    Returns
    -------
    ndarray of shape (n, len(t))
        Population of each species over time.

    Examples
    --------
    >>> t = np.array([0.0, 1.0])
    >>> N = bateman_decay_chain(100.0, [1.0, 2.0], t)
    >>> N.shape
    (2, 2)
    >>> round(float(N[0, 0]), 6)
    100.0
    """
    t = np.asarray(t, dtype=float)
    lam = np.asarray(decay_constants, dtype=float)
    n = len(lam)
    N = np.zeros((n, len(t)))
    for k in range(n):  # k is 0-indexed species k+1
        prefactor = N0 * np.prod(lam[:k]) if k > 0 else N0
        total = np.zeros_like(t)
        for i in range(k + 1):
            denom = 1.0
            for j in range(k + 1):
                if j != i:
                    denom *= lam[j] - lam[i]
            total += np.exp(-lam[i] * t) / denom
        N[k] = prefactor * total
    return N
