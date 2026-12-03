"""Static plotting helpers: differential cross sections.

:func:`~physicskit.nuclear.visualizers.plot_decay_chain` now lives in
:mod:`physicskit.nuclear.visualizers` and is re-exported here.

Matplotlib is used throughout. Every function returns its figure object
rather than calling ``show()``, so it composes cleanly into larger
figures or headless pipelines.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

# Re-exported for backward compatibility; now lives in physicskit.nuclear.
from physicskit.nuclear.visualizers import plot_decay_chain  # noqa: F401

__all__ = ["plot_differential_cross_section"]


def plot_differential_cross_section(theta, dsigma_domega, ax=None, log_scale=True):
    """Plot a differential cross section :math:`d\\sigma/d\\Omega` vs. scattering angle.

    Parameters
    ----------
    theta : ndarray of shape (n,)
        Scattering angles (radians).
    dsigma_domega : ndarray of shape (n,)
        Differential cross section values, e.g. from
        :func:`physicskit.particle.scattering.rutherford_dsigma_domega`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into; a new figure is created if omitted.
    log_scale : bool, default=True
        Plot the cross section on a log y-axis, appropriate for the
        Rutherford formula's steep small-angle divergence.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes

    Examples
    --------
    >>> import numpy as np
    >>> from physicskit.particle.scattering import rutherford_dsigma_domega
    >>> theta = np.linspace(0.1, np.pi - 0.1, 50)
    >>> vals = rutherford_dsigma_domega(theta, Z1=2, Z2=79, E_kin=5.0)
    >>> fig, ax = plot_differential_cross_section(theta, vals)
    >>> isinstance(fig, plt.Figure)
    True
    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    ax.plot(theta, dsigma_domega)
    if log_scale:
        ax.set_yscale("log")
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"$d\sigma/d\Omega$")
    return fig, ax
