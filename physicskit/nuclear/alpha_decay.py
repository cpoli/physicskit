r"""Alpha decay as quantum tunnelling through the Coulomb barrier.

- :func:`gamow_factor` -- the WKB barrier-penetration exponent.
- :func:`alpha_half_life` -- the Gamow (1928) / Gurney-Condon half-life.
- :func:`geiger_nuttall_fit` -- the Geiger-Nuttall law (1911) the
  tunnelling picture explains.

Energies in MeV, lengths in fm, following K. S. Krane, *Introductory
Nuclear Physics* (Wiley, 1988), chapter 8.
"""

from __future__ import annotations

import numpy as np

from physicskit.nuclear.units import _C_FM_PER_S, ALPHA_FS, AMU, E2, M_ALPHA

__all__ = ["gamow_factor", "alpha_half_life", "geiger_nuttall_fit"]


def gamow_factor(Z, Q, z: int = 2, mass: float = M_ALPHA, radius: float = 0.0):
    r"""WKB Gamow factor :math:`G` for tunnelling through a Coulomb barrier.

    The transmission probability is :math:`e^{-2G}` with

    .. math::

        G = \sqrt{\frac{2mc^2}{Q}}\;zZ\alpha
        \left[\arccos\sqrt{x} - \sqrt{x(1-x)}\right],
        \qquad x = \frac{a}{b} = \frac{aQ}{zZ\alpha\hbar c},

    the WKB integral from the nuclear radius :math:`a` to the outer
    turning point :math:`b` (Krane eq. 8.17). For a point nucleus
    (:math:`a = 0`) it is :math:`G = \pi\eta`, with the Sommerfeld
    parameter :math:`\eta = zZ\alpha\sqrt{mc^2/2Q}`.

    Parameters
    ----------
    Z : int or array_like
        Charge number of the nucleus left behind (the daughter, for alpha decay).
    Q : float or array_like
        Kinetic energy of relative motion, in MeV.
    z : int, default=2
        Charge number of the tunnelling particle.
    mass : float, default=M_ALPHA
        Reduced mass of the pair, in MeV.
    radius : float, default=0.0
        Inner turning point :math:`a`, in fm.

    Returns
    -------
    float or ndarray

    Raises
    ------
    ValueError
        If ``Q`` is not positive, or ``radius`` is at or beyond the outer
        turning point.

    Examples
    --------
    >>> round(float(gamow_factor(90, 4.27, radius=9.3)), 1)
    44.4
    """
    Q = np.asarray(Q, dtype=float)
    if np.any(Q <= 0):
        raise ValueError("Q must be positive")
    x = radius * Q / (z * np.asarray(Z) * E2)
    if np.any(x >= 1):
        raise ValueError("radius must be inside the outer turning point zZ e^2 / Q")
    G = np.sqrt(2 * mass / Q) * z * np.asarray(Z) * ALPHA_FS * (np.arccos(np.sqrt(x)) - np.sqrt(x * (1 - x)))
    return G if G.ndim else float(G)


def alpha_half_life(Z, A, Q, r0: float = 1.2, V0: float = 35.0):
    r"""Alpha-decay half-life from the Gamow-Gurney-Condon tunnelling model.

    :math:`\lambda = f\,e^{-2G}`, with :math:`G` from
    :func:`gamow_factor` for the daughter charge :math:`Z-2`, the
    alpha-daughter reduced mass, and the touching-spheres radius
    :math:`a = r_0[(A-4)^{1/3} + 4^{1/3}]`. The assault frequency
    :math:`f = v/2a` uses the alpha's speed inside a well of depth
    :math:`V_0`, :math:`\tfrac12 mv^2 = Q + V_0` (Krane section 8.4).
    The model reaches the measured half-lives to within one or two
    orders of magnitude over a range of more than twenty.

    Parameters
    ----------
    Z, A : int
        Proton and mass numbers of the parent.
    Q : float or array_like
        Alpha-decay Q value, in MeV.
    r0 : float, default=1.2
        Radius parameter, in fm.
    V0 : float, default=35.0
        Depth of the nuclear well felt by the alpha, in MeV.

    Returns
    -------
    float or ndarray
        Half-life, in seconds.

    Examples
    --------
    >>> t = alpha_half_life(92, 238, 4.2697)
    >>> 1e8 < t / 3.156e7 < 1e11  # uranium-238: measured 4.46e9 years
    True
    """
    M_d = (A - 4) * AMU
    mu = M_ALPHA * M_d / (M_ALPHA + M_d)
    a = r0 * ((A - 4) ** (1 / 3) + 4 ** (1 / 3))
    Q = np.asarray(Q, dtype=float)
    f = np.sqrt(2 * (Q + V0) / M_ALPHA) * _C_FM_PER_S / (2 * a)
    lam = f * np.exp(-2 * gamow_factor(Z - 2, Q, mass=mu, radius=a))
    t = np.log(2) / lam
    return t if np.ndim(t) else float(t)


def geiger_nuttall_fit(Z, Q, half_life):
    r"""Fit of the Geiger-Nuttall law, :math:`\log_{10} t_{1/2} = a\,Z/\sqrt{Q} + b`.

    Geiger and Nuttall (1911) found the logarithm of an alpha emitter's
    decay constant linear in the logarithm of the alpha's range; in the
    form it took once tunnelling explained it, :math:`\log_{10} t_{1/2}`
    is linear in :math:`Z/\sqrt{Q}`, the large-barrier limit of
    :math:`2G/\ln 10`.

    Parameters
    ----------
    Z : array_like
        Charge numbers (the same convention for every point).
    Q : array_like
        Q values, in MeV.
    half_life : array_like
        Half-lives, in any one unit.

    Returns
    -------
    slope, intercept, r : float
        The least-squares line and its Pearson correlation coefficient.

    Examples
    --------
    >>> Q = [4.27, 4.86, 5.41]  # uranium-238, -234, -232
    >>> t = [4.46e9, 2.46e5, 68.9]  # years
    >>> slope, intercept, r = geiger_nuttall_fit([90, 90, 90], Q, t)
    >>> r > 0.99
    True
    """
    x = np.asarray(Z, dtype=float) / np.sqrt(np.asarray(Q, dtype=float))
    y = np.log10(np.asarray(half_life, dtype=float))
    slope, intercept = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    return float(slope), float(intercept), float(r)
