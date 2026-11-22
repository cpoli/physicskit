"""Spacetime diagrams: Minkowski diagrams of flat spacetime, and Kruskal-Szekeres and Penrose-Carter diagrams of Schwarzschild.

:func:`plot_minkowski_diagram` draws flat spacetime in :math:`c = 1`: the
light cone, the axes of a frame moving at :math:`\\beta`, its lines of
simultaneity, and any worldlines and events (Minkowski 1908).

Schwarzschild coordinates :math:`(t, r)` are singular at the horizon
:math:`r = 2M` -- a mere coordinate artifact, not a physical singularity,
but one that hides the true global structure of the spacetime. Kruskal and
Szekeres independently found coordinates :math:`(X, T)` that are perfectly
regular at the horizon and reveal that maximally extended Schwarzschild
spacetime actually contains *two* asymptotically flat regions connected by
a non-traversable wormhole (the Einstein-Rosen bridge). Compactifying
Kruskal coordinates further via Penrose and Carter's conformal
transformation brings the entire (infinite) spacetime into a single finite
diagram, making the causal structure -- including the true curvature
singularity at :math:`r=0` and the boundaries at infinity -- visible at a
glance.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from physicskit.relativity.chapters.special import lorentz_transform

__all__ = [
    "kruskal_coordinates",
    "penrose_carter_coordinates",
    "plot_kruskal_diagram",
    "plot_minkowski_diagram",
    "plot_penrose_diagram",
]


def kruskal_coordinates(t, r, M):
    """Convert Schwarzschild :math:`(t, r)` to Kruskal-Szekeres :math:`(X, T)`.

    For the exterior region (:math:`r > 2M`):

    .. math::

        X = \\sqrt{r/2M - 1}\\, e^{r/4M} \\cosh(t/4M), \\qquad
        T = \\sqrt{r/2M - 1}\\, e^{r/4M} \\sinh(t/4M)

    and for the interior (:math:`r < 2M`), :math:`\\sinh` and
    :math:`\\cosh` swap roles. Curves of constant :math:`r` are hyperbolae
    :math:`X^2 - T^2 = (r/2M - 1)e^{r/2M}`; curves of constant :math:`t` are
    straight lines through the origin; the horizon :math:`r=2M` maps to the
    lines :math:`X = \\pm T`.

    Parameters
    ----------
    t, r : float or array_like
        Schwarzschild time and radial coordinates.
    M : float
        Mass, in geometrized units.

    Returns
    -------
    X, T : float or ndarray
        Kruskal-Szekeres coordinates.
    """
    t = np.asarray(t, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    exterior = r > 2.0 * M
    prefactor = np.sqrt(np.abs(r / (2.0 * M) - 1.0)) * np.exp(r / (4.0 * M))
    X = np.where(exterior, prefactor * np.cosh(t / (4.0 * M)), prefactor * np.sinh(t / (4.0 * M)))
    T = np.where(exterior, prefactor * np.sinh(t / (4.0 * M)), prefactor * np.cosh(t / (4.0 * M)))
    return X, T


def penrose_carter_coordinates(t, r, M):
    """Compactified Penrose-Carter diagram coordinates.

    Applies :math:`\\arctan` to the Kruskal null coordinates
    :math:`u = T - X`, :math:`v = T + X`, bringing the entire
    (infinite-range) spacetime into a finite diamond
    :math:`(\\text{space}, \\text{time}) \\in (-\\pi/2, \\pi/2)^2`.

    Parameters
    ----------
    t, r : float or array_like
        Schwarzschild time and radial coordinates.
    M : float
        Mass, in geometrized units.

    Returns
    -------
    space, time : float or ndarray
        Compactified diagram coordinates; light rays travel at
        :math:`\\pm 45^\\circ` exactly as in the Kruskal diagram.
    """
    X, T = kruskal_coordinates(t, r, M)
    u = T - X
    v = T + X
    up = np.arctan(u)
    vp = np.arctan(v)
    space = (vp - up) / 2.0
    time = (vp + up) / 2.0
    return space, time


def _plot_r_and_t_lines(ax, coord_transform, M, r_lines, t_lines, n_dense=400, t_span=40.0, r_span=(1.0e-3, 30.0)):
    t_dense = np.linspace(-t_span * M, t_span * M, n_dense)
    for rl in r_lines:
        x, y = coord_transform(t_dense, np.full_like(t_dense, rl), M)
        ax.plot(x, y, color="steelblue", linewidth=1.0)

    r_dense = np.linspace(r_span[0] * M, r_span[1] * M, n_dense)
    for tl in t_lines:
        x, y = coord_transform(np.full_like(r_dense, tl), r_dense, M)
        ax.plot(x, y, color="salmon", linewidth=0.7)


def plot_kruskal_diagram(M, ax=None, r_lines=None, t_lines=None, lim=6.0):
    """Plot a Kruskal-Szekeres diagram: constant-:math:`r` and constant-:math:`t` grid lines,
    the horizon light cone, and the :math:`r=0` singularity.

    Parameters
    ----------
    M : float
        Mass, in geometrized units.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into. A new figure and axes are created if not given.
    r_lines : array_like, optional
        Radii (in units of ``M``) at which to draw constant-:math:`r` hyperbolae.
    t_lines : array_like, optional
        Times (in units of ``M``) at which to draw constant-:math:`t` rays.
    lim : float, default=6.0
        Axis limits, :math:`\\pm` this value.

    Returns
    -------
    matplotlib.axes.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    if r_lines is None:
        r_lines = np.array([0.5, 1.0, 1.5, 2.5, 3.5, 5.0]) * M
    if t_lines is None:
        t_lines = np.linspace(-8.0, 8.0, 9) * M

    _plot_r_and_t_lines(ax, kruskal_coordinates, M, r_lines, t_lines)

    ax.plot([-lim, lim], [-lim, lim], "k--", linewidth=1.2, label="horizon r=2M")
    ax.plot([-lim, lim], [lim, -lim], "k--", linewidth=1.2)

    Xs = np.linspace(-lim, lim, 200)
    ax.plot(Xs, np.sqrt(Xs**2 + 1.0), "r-", linewidth=2, label="singularity r=0")
    ax.plot(Xs, -np.sqrt(Xs**2 + 1.0), "r-", linewidth=2)

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("X")
    ax.set_ylabel("T")
    ax.set_title("Kruskal-Szekeres diagram")
    ax.legend(loc="upper left", fontsize=8)
    return ax


def plot_penrose_diagram(M, ax=None, r_lines=None, t_lines=None):
    """Plot a compactified Penrose-Carter diagram for maximally extended Schwarzschild spacetime.

    Parameters
    ----------
    M : float
        Mass, in geometrized units.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into. A new figure and axes are created if not given.
    r_lines : array_like, optional
        Radii (in units of ``M``) at which to draw constant-:math:`r` curves.
    t_lines : array_like, optional
        Times (in units of ``M``) at which to draw constant-:math:`t` curves.

    Returns
    -------
    matplotlib.axes.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    if r_lines is None:
        r_lines = np.array([0.5, 1.0, 2.0, 4.0, 8.0]) * M
    if t_lines is None:
        t_lines = np.linspace(-10.0, 10.0, 9) * M

    _plot_r_and_t_lines(ax, penrose_carter_coordinates, M, r_lines, t_lines, t_span=200.0, r_span=(1.0e-3, 400.0))

    lim = np.pi / 2.0
    ax.plot([-lim, lim], [-lim, lim], "k--", linewidth=1.2, label="horizon r=2M")
    ax.plot([-lim, lim], [lim, -lim], "k--", linewidth=1.2)

    ax.plot([-lim, 0], [0, lim], "r-", linewidth=2, label="singularity r=0")
    ax.plot([0, lim], [lim, 0], "r-", linewidth=2)

    ax.set_xlim(-lim - 0.1, lim + 0.1)
    ax.set_ylim(-lim - 0.1, lim + 0.1)
    ax.set_aspect("equal")
    ax.set_xlabel("space")
    ax.set_ylabel("time")
    ax.set_title("Penrose-Carter conformal diagram")
    ax.legend(loc="upper left", fontsize=8)
    return ax


def plot_minkowski_diagram(beta=None, ax=None, worldlines=None, events=None, lim=5.0, n_grid=4):
    r"""Plot a Minkowski diagram of flat spacetime in units with :math:`c = 1`.

    Time runs up and space to the right, so light travels at
    :math:`45^\circ`. A frame moving at :math:`\beta` along :math:`x` has
    its time axis on the line :math:`x = \beta t` and its space axis (its
    line of simultaneity through the origin) on :math:`t = \beta x`; both
    tilt toward the light cone as :math:`\beta \to 1` (H. Minkowski, "Raum
    und Zeit," *Phys. Z.* **10**, 104-111 (1909)). The dashed grid lines are
    the primed frame's lines of constant :math:`t'` and :math:`x'` at
    integer values, from :func:`physicskit.relativity.chapters.special.lorentz_transform`.

    Parameters
    ----------
    beta : float, optional
        Velocity of a second, primed frame, :math:`|\beta| < 1`. Its axes
        and grid are drawn only if given.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into. A new figure and axes are created if not given.
    worldlines : dict of str to array_like of shape (N, 2), optional
        Worldlines ``(t, x)`` to draw, keyed by legend label.
    events : dict of str to (t, x), optional
        Events to mark, keyed by label.
    lim : float, default=5.0
        Axis limits, :math:`\pm` this value in both :math:`x` and :math:`t`.
    n_grid : int, default=4
        Number of primed grid lines on each side of each primed axis.

    Returns
    -------
    matplotlib.axes.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    span = np.array([-lim, lim])
    ax.axhline(0.0, color="k", linewidth=0.8)
    ax.axvline(0.0, color="k", linewidth=0.8)
    ax.plot(span, span, color="gold", linewidth=1.5, label="light cone")
    ax.plot(span, -span, color="gold", linewidth=1.5)

    if beta is not None:
        s = np.linspace(-2.0 * lim, 2.0 * lim, 2)
        # primed coordinates (t', x') -> lab (t, x) is the boost by -beta
        t_axis = lorentz_transform(np.stack([s, np.zeros_like(s)], axis=-1), -beta)
        x_axis = lorentz_transform(np.stack([np.zeros_like(s), s], axis=-1), -beta)
        ax.plot(t_axis[:, 1], t_axis[:, 0], color="crimson", linewidth=1.5, label="t' axis")
        ax.plot(x_axis[:, 1], x_axis[:, 0], color="crimson", linewidth=1.5, linestyle="-.", label="x' axis")
        for k in range(-n_grid, n_grid + 1):
            if k == 0:
                continue
            const_t = lorentz_transform(np.stack([np.full_like(s, k), s], axis=-1), -beta)
            const_x = lorentz_transform(np.stack([s, np.full_like(s, k)], axis=-1), -beta)
            ax.plot(const_t[:, 1], const_t[:, 0], color="crimson", linewidth=0.5, linestyle="--", alpha=0.6)
            ax.plot(const_x[:, 1], const_x[:, 0], color="crimson", linewidth=0.5, linestyle=":", alpha=0.6)

    for label, wl in (worldlines or {}).items():
        wl = np.asarray(wl, dtype=float)
        ax.plot(wl[:, 1], wl[:, 0], linewidth=2.0, label=label)
    for label, (t, x) in (events or {}).items():
        ax.plot([x], [t], "o", color="k", markersize=5)
        ax.annotate(label, (x, t), textcoords="offset points", xytext=(5, 5), fontsize=8)

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_title("Minkowski diagram" if beta is None else f"Minkowski diagram, primed frame at beta = {beta:g}")
    ax.legend(loc="upper left", fontsize=8)
    return ax
