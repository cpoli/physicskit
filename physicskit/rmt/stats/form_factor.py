r"""Spectral form factor: the Fourier transform of the two-level correlation.

For a spectrum unfolded to unit mean spacing, with :math:`N` levels
:math:`E_n` per realization, the form factor at time
:math:`\tau = t/t_H` (in units of the Heisenberg time
:math:`t_H = 2\pi\hbar/\Delta`) is

.. math::

    K(\tau) = \frac1N \left\langle \Big|\sum_n e^{-2\pi i E_n \tau}\Big|^2 \right\rangle,

and its connected part subtracts :math:`|\langle\sum_n e^{-2\pi i E_n\tau}\rangle|^2/N`,
the transform of the mean density, which only matters for
:math:`\tau \lesssim 1/N`. For :math:`\tau > 0` and :math:`N \to \infty`
it is :math:`1 - b(\tau)`, with :math:`b` the transform of Dyson's
two-level cluster function :math:`Y_2` (Mehta, *Random Matrices*, 3rd ed.,
2004, chapters 6 to 8; Haake, *Quantum Signatures of Chaos*, 3rd ed.,
2010, chapter 4):

.. math::

    K_\mathrm{Poisson} &= 1, \\
    K_\mathrm{GUE} &= \min(\tau, 1), \\
    K_\mathrm{GOE} &= \begin{cases} 2\tau - \tau\ln(1 + 2\tau), & \tau \le 1 \\
        2 - \tau\ln\dfrac{2\tau + 1}{2\tau - 1}, & \tau > 1 \end{cases} \\
    K_\mathrm{GSE} &= \begin{cases} \tfrac12\tau - \tfrac14\tau\ln|1 - \tau|, & \tau \le 2 \\
        1, & \tau > 2. \end{cases}

The linear ramp :math:`K \approx 2\tau/\beta` at small :math:`\tau` is
Berry's diagonal approximation to the Gutzwiller periodic-orbit sum,
and the plateau :math:`K = 1` beyond the Heisenberg time is the
discreteness of the spectrum (Berry, Proc. R. Soc. A 400, 229 (1985)).
:math:`K` does not self-average: a single realization fluctuates by
100 per cent, so it must be averaged over realizations or over
:math:`\tau`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["spectral_form_factor", "spectral_form_factor_theory"]


def spectral_form_factor(
    levels: ArrayLike,
    tau: ArrayLike,
    connected: bool = False,
    chunk_size: int = 64,
) -> np.ndarray:
    r"""Ensemble-averaged spectral form factor of unfolded spectra.

    .. math::

        K(\tau) = \frac1N \left\langle |Z(\tau)|^2 \right\rangle
        \;\Big[-\, \frac1N |\langle Z(\tau)\rangle|^2\Big],
        \qquad Z(\tau) = \sum_{n=1}^{N} e^{-2\pi i E_n \tau},

    with the bracketed term included when ``connected`` is True.

    Parameters
    ----------
    levels : array_like, shape (n_samples, N) or (N,)
        Unfolded levels, mean spacing 1 (see
        :func:`~physicskit.rmt.stats.unfolding.unfold_by_cdf`), one
        realization per row.
    tau : array_like
        Times in units of the Heisenberg time.
    connected : bool, default False
        Subtract the disconnected part :math:`|\langle Z\rangle|^2/N`.
    chunk_size : int, default 64
        Realizations processed at once, to bound memory.

    Returns
    -------
    numpy.ndarray
        :math:`K(\tau)`, the shape of ``tau``; :math:`K(0) = N`.

    Examples
    --------
    Equally spaced levels are perfectly rigid: :math:`K` vanishes between
    the revivals at integer :math:`\tau`.

    >>> E = np.arange(100.0)
    >>> np.round(spectral_form_factor(E, [0.5, 1.0]), 6)
    array([  0., 100.])

    Uncorrelated levels give the Poisson plateau :math:`K = 1`:

    >>> rng = np.random.default_rng(0)
    >>> E = rng.uniform(0, 200, size=(2000, 200))
    >>> K = spectral_form_factor(E, np.linspace(0.2, 2, 10), connected=True)
    >>> bool(abs(K.mean() - 1) < 0.02)
    True
    """
    E = np.asarray(levels, dtype=np.float64)
    if E.ndim == 1:
        E = E[None, :]
    if E.ndim != 2 or E.shape[1] == 0:
        raise ValueError("levels must have shape (n_samples, N) with N > 0")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    t = np.asarray(tau, dtype=np.float64)
    t_flat = t.ravel()
    n_samples, N = E.shape
    power = np.zeros(t_flat.size)
    mean_z = np.zeros(t_flat.size, dtype=complex)
    for start in range(0, n_samples, chunk_size):
        block = E[start : start + chunk_size]
        z = np.exp(-2j * np.pi * block[:, :, None] * t_flat[None, None, :]).sum(axis=1)
        power += np.sum(np.abs(z) ** 2, axis=0)
        mean_z += z.sum(axis=0)
    K = power / (n_samples * N)
    if connected:
        K = K - np.abs(mean_z / n_samples) ** 2 / N
    return K.reshape(t.shape)


def spectral_form_factor_theory(tau: ArrayLike, beta: int) -> np.ndarray:
    r"""Large-:math:`N` connected form factor of the Poisson and Gaussian ensembles.

    The closed forms in the module docstring, for :math:`\tau > 0` in
    units of the Heisenberg time.

    Parameters
    ----------
    tau : array_like
        Times, :math:`\tau > 0`.
    beta : {0, 1, 2, 4}
        Dyson index; 0 means uncorrelated (Poisson) levels.

    Returns
    -------
    numpy.ndarray
        :math:`K(\tau)`. The GSE form factor has an integrable logarithmic
        singularity at :math:`\tau = 1`, returned as ``inf``.

    Examples
    --------
    >>> spectral_form_factor_theory([0.5, 2.0], beta=2)
    array([0.5, 1. ])
    >>> round(float(spectral_form_factor_theory(1.0, beta=1)), 6)  # 2 - ln 3
    0.901388
    >>> # Berry's diagonal approximation, 2 tau / beta, is the small-tau slope
    >>> t = 1e-4
    >>> [round(float(spectral_form_factor_theory(t, b)) / t, 3) for b in (1, 2, 4)]
    [2.0, 1.0, 0.5]
    """
    t = np.asarray(tau, dtype=np.float64)
    if np.any(t <= 0):
        raise ValueError("tau must be positive")
    if beta == 0:
        return np.ones_like(t)
    if beta == 2:
        return np.minimum(t, 1.0)
    if beta == 1:
        small = np.minimum(t, 1.0)
        large = np.maximum(t, 1.0)
        return np.where(
            t <= 1,
            2 * small - small * np.log1p(2 * small),
            2 - large * np.log((2 * large + 1) / (2 * large - 1)),
        )
    if beta == 4:
        with np.errstate(divide="ignore"):
            inner = 0.5 * t - 0.25 * t * np.log(np.abs(1 - t))
        return np.where(t <= 2, inner, 1.0)
    raise ValueError(f"beta must be 0, 1, 2 or 4, got {beta}")
