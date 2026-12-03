"""Polarization: Jones vectors and matrices, Stokes parameters, Mueller matrices, and the Fresnel equations.

A fully polarized monochromatic plane wave travelling along :math:`z` is
described by its Jones vector :math:`(E_x, E_y)` (Jones, J. Opt. Soc. Am. 31,
488 (1941)), and every linear, non-depolarizing element by a :math:`2\\times2`
Jones matrix acting on it. Partly polarized light needs the four real Stokes
parameters (Stokes, Trans. Camb. Phil. Soc. 9, 399 (1852)),

.. math::

    S_0 = |E_x|^2 + |E_y|^2, \\quad S_1 = |E_x|^2 - |E_y|^2, \\quad
    S_2 = 2\\operatorname{Re}(E_x^* E_y), \\quad S_3 = 2\\operatorname{Im}(E_x^* E_y),

averaged over the fluctuations of the field, and :math:`4\\times4` Mueller
matrices acting on them. The degree of polarization is
:math:`P = \\sqrt{S_1^2 + S_2^2 + S_3^2}/S_0`. With the time dependence
:math:`e^{-i\\omega t}` used throughout :mod:`physicskit.optics`,
:math:`(1, i)/\\sqrt2` has :math:`S_3 = +1`.

At a plane interface the s (TE) and p (TM) components reflect differently
(Fresnel, 1823; Hecht, *Optics*, 5th ed., sec. 4.6). :func:`fresnel_coefficients`
gives the closed forms, :func:`brewster_angle` the angle where p light is not
reflected, and :func:`critical_angle` the onset of total internal reflection.

Sign conventions: Jones matrices act in the fixed lab :math:`(x, y)` basis,
angles are measured from :math:`x` towards :math:`y`, and a wave plate's fast
axis lies at ``theta``. The p reflection coefficient follows the
tilted-admittance convention of :func:`~physicskit.optics.thin_films.multilayer_response`,
in which :math:`r_p = r_s` at normal incidence; Hecht's and Born and Wolf's
:math:`r_\\parallel` is :math:`-r_p`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "brewster_angle",
    "critical_angle",
    "degree_of_polarization",
    "fresnel_coefficients",
    "jones_vector",
    "linear_polarizer",
    "mueller_matrix",
    "rotator",
    "stokes_parameters",
    "stokes_vector",
    "wave_plate",
]


def _rotation(theta: float) -> NDArray[np.float64]:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def jones_vector(azimuth: float = 0.0, ellipticity: float = 0.0) -> NDArray[np.complex128]:
    """Unit Jones vector of elliptically polarized light.

    .. math::

        \\mathbf E = R(\\psi)\\begin{pmatrix}\\cos\\chi \\\\ i\\sin\\chi\\end{pmatrix},

    an ellipse with major axis at azimuth :math:`\\psi` and axis ratio
    :math:`\\tan\\chi`, so that :math:`S_1 = \\cos2\\chi\\cos2\\psi`,
    :math:`S_2 = \\cos2\\chi\\sin2\\psi` and :math:`S_3 = \\sin2\\chi`
    (Born and Wolf, *Principles of Optics*, sec. 1.4.2).

    Parameters
    ----------
    azimuth : float, default 0.0
        Orientation :math:`\\psi` of the major axis, in radians from :math:`x`.
    ellipticity : float, default 0.0
        Ellipticity angle :math:`\\chi \\in [-\\pi/4, \\pi/4]`: 0 is linear,
        :math:`\\pm\\pi/4` circular.

    Returns
    -------
    ndarray of complex, shape (2,)

    Examples
    --------
    >>> np.allclose(jones_vector(np.pi / 2), [0, 1])
    True
    >>> np.allclose(jones_vector(0.0, np.pi / 4), np.array([1, 1j]) / np.sqrt(2))
    True
    """
    return _rotation(azimuth) @ np.array([np.cos(ellipticity), 1j * np.sin(ellipticity)])


def linear_polarizer(theta: float = 0.0) -> NDArray[np.float64]:
    """Jones matrix of an ideal linear polarizer with transmission axis at ``theta``.

    .. math::

        P(\\theta) = \\begin{pmatrix}\\cos^2\\theta & \\cos\\theta\\sin\\theta \\\\
        \\cos\\theta\\sin\\theta & \\sin^2\\theta\\end{pmatrix}.

    Applied to linear light at angle 0 it passes the intensity
    :math:`\\cos^2\\theta`, Malus's law.

    Parameters
    ----------
    theta : float, default 0.0
        Transmission axis, in radians from :math:`x`.

    Returns
    -------
    ndarray, shape (2, 2)

    Examples
    --------
    >>> E = linear_polarizer(np.pi / 3) @ jones_vector(0.0)
    >>> round(float(np.vdot(E, E).real), 12)  # cos^2 60 deg
    0.25
    """
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c * c, c * s], [c * s, s * s]])


def wave_plate(retardance: float, theta: float = 0.0) -> NDArray[np.complex128]:
    """Jones matrix of a linear retarder with fast axis at ``theta``.

    .. math::

        W(\\Gamma, \\theta) = R(\\theta)\\begin{pmatrix}1 & 0 \\\\ 0 & e^{i\\Gamma}\\end{pmatrix}R(-\\theta),

    so the component along the slow axis lags by the retardance
    :math:`\\Gamma = 2\\pi(n_s - n_f)d/\\lambda`. :math:`\\Gamma = \\pi/2` is a
    quarter-wave plate and :math:`\\Gamma = \\pi` a half-wave plate, which
    turns linear light at angle :math:`\\alpha` into linear light at
    :math:`2\\theta - \\alpha`.

    Parameters
    ----------
    retardance : float
        Phase retardance :math:`\\Gamma` in radians.
    theta : float, default 0.0
        Fast axis, in radians from :math:`x`.

    Returns
    -------
    ndarray of complex, shape (2, 2)

    Examples
    --------
    A half-wave plate at 30 degrees turns horizontal light to 60 degrees:

    >>> E = wave_plate(np.pi, np.radians(30)) @ jones_vector(0.0)
    >>> round(float(np.degrees(np.arctan2(E[1].real, E[0].real))), 9)
    60.0
    """
    R = _rotation(theta)
    return np.asarray(R @ np.diag([1.0, np.exp(1j * retardance)]) @ R.T, dtype=np.complex128)


def rotator(angle: float) -> NDArray[np.float64]:
    """Jones matrix of a polarization rotator (an optically active medium or Faraday rotator).

    Parameters
    ----------
    angle : float
        Rotation of the plane of polarization, in radians, from :math:`x`
        towards :math:`y`.

    Returns
    -------
    ndarray, shape (2, 2)

    Examples
    --------
    >>> np.allclose(rotator(np.pi / 2) @ jones_vector(0.0), [0, 1])
    True
    """
    return _rotation(angle)


def stokes_parameters(E: ArrayLike) -> NDArray[np.float64]:
    """Stokes parameters :math:`(S_0, S_1, S_2, S_3)` of one or more Jones vectors.

    Parameters
    ----------
    E : array_like of complex, shape (..., 2)
        Jones vector(s) :math:`(E_x, E_y)`.

    Returns
    -------
    ndarray, shape (..., 4)

    Examples
    --------
    >>> stokes_parameters([1, 1j]).tolist()
    [2.0, 0.0, 0.0, 2.0]
    >>> stokes_parameters(jones_vector(np.pi / 4)).round(12).tolist()
    [1.0, 0.0, 1.0, 0.0]
    """
    E = np.asarray(E, dtype=complex)
    if E.shape[-1] != 2:
        raise ValueError("Jones vectors must have a last axis of length 2")
    Ex, Ey = E[..., 0], E[..., 1]
    cross = np.conj(Ex) * Ey
    return np.stack([abs(Ex) ** 2 + abs(Ey) ** 2, abs(Ex) ** 2 - abs(Ey) ** 2, 2 * cross.real, 2 * cross.imag], axis=-1)


def stokes_vector(intensity: float = 1.0, degree: float = 1.0, azimuth: float = 0.0, ellipticity: float = 0.0) -> NDArray[np.float64]:
    """Stokes vector of partly polarized light.

    .. math::

        \\mathbf S = S_0\\,\\bigl(1,\\; P\\cos2\\chi\\cos2\\psi,\\; P\\cos2\\chi\\sin2\\psi,\\; P\\sin2\\chi\\bigr):

    an incoherent sum of unpolarized light of intensity :math:`(1-P)S_0` and
    the fully polarized ellipse :math:`(\\psi, \\chi)` of intensity
    :math:`PS_0`. Its polarized part lies at radius :math:`P` on the
    Poincaré sphere.

    Parameters
    ----------
    intensity : float, default 1.0
        Total intensity :math:`S_0`.
    degree : float, default 1.0
        Degree of polarization :math:`P \\in [0, 1]`; 0 is unpolarized light.
    azimuth, ellipticity : float, default 0.0
        Ellipse of the polarized part, as in :func:`jones_vector`.

    Returns
    -------
    ndarray, shape (4,)

    Examples
    --------
    >>> stokes_vector(2.0, 0.0).tolist()  # unpolarized
    [2.0, 0.0, 0.0, 0.0]
    """
    if not 0.0 <= degree <= 1.0:
        raise ValueError("degree of polarization must lie in [0, 1]")
    c2x = np.cos(2 * ellipticity)
    p = intensity * degree
    return np.array([intensity, p * c2x * np.cos(2 * azimuth), p * c2x * np.sin(2 * azimuth), p * np.sin(2 * ellipticity)])


def degree_of_polarization(S: ArrayLike) -> NDArray[np.float64]:
    """Degree of polarization :math:`P = \\sqrt{S_1^2 + S_2^2 + S_3^2}/S_0`.

    Parameters
    ----------
    S : array_like, shape (..., 4)
        Stokes vector(s).

    Returns
    -------
    ndarray, shape (...)

    Examples
    --------
    Equal incoherent parts of horizontal and right-diagonal light are 71%
    polarized:

    >>> S = stokes_vector(1.0, 1.0, 0.0) + stokes_vector(1.0, 1.0, np.pi / 4)
    >>> round(float(degree_of_polarization(S)), 6)
    0.707107
    """
    S = np.asarray(S, dtype=float)
    return np.sqrt(S[..., 1] ** 2 + S[..., 2] ** 2 + S[..., 3] ** 2) / S[..., 0]


# coherency vector (ExEx*, ExEy*, EyEx*, EyEy*) -> Stokes vector
_A = np.array([[1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1j, -1j, 0]])
_A_INV = np.linalg.inv(_A)


def mueller_matrix(J: ArrayLike) -> NDArray[np.float64]:
    """Mueller matrix of a non-depolarizing element from its Jones matrix.

    .. math::

        M = A\\,(J \\otimes J^*)\\,A^{-1},

    with :math:`A` the matrix that maps the coherency vector
    :math:`(E_xE_x^*, E_xE_y^*, E_yE_x^*, E_yE_y^*)` to the Stokes vector
    (Azzam and Bashara, *Ellipsometry and Polarized Light*, 1977, sec. 2.6).
    Unlike the Jones matrix it acts on partly polarized and unpolarized
    light, :math:`\\mathbf S_{\\text{out}} = M\\mathbf S_{\\text{in}}`.

    Parameters
    ----------
    J : array_like, shape (2, 2)
        Jones matrix.

    Returns
    -------
    ndarray, shape (4, 4)

    Examples
    --------
    A polarizer passes half of unpolarized light, polarized:

    >>> (mueller_matrix(linear_polarizer(0.0)) @ stokes_vector(1.0, 0.0)).round(12).tolist()
    [0.5, 0.5, 0.0, 0.0]
    """
    J = np.asarray(J, dtype=complex)
    if J.shape != (2, 2):
        raise ValueError("Jones matrix must have shape (2, 2)")
    return np.real(_A @ np.kron(J, np.conj(J)) @ _A_INV)


def fresnel_coefficients(n1: ArrayLike, n2: ArrayLike, theta: ArrayLike) -> dict[str, NDArray]:
    """Fresnel amplitude and power coefficients of a plane interface.

    For incidence from index :math:`n_1` at angle :math:`\\theta_1` onto
    :math:`n_2`, with :math:`n_1\\sin\\theta_1 = n_2\\sin\\theta_2`,

    .. math::

        r_s = \\frac{n_1\\cos\\theta_1 - n_2\\cos\\theta_2}{n_1\\cos\\theta_1 + n_2\\cos\\theta_2}, \\quad
        t_s = \\frac{2n_1\\cos\\theta_1}{n_1\\cos\\theta_1 + n_2\\cos\\theta_2},

    .. math::

        r_p = \\frac{n_1\\cos\\theta_2 - n_2\\cos\\theta_1}{n_1\\cos\\theta_2 + n_2\\cos\\theta_1}, \\quad
        t_p = \\frac{2n_1\\cos\\theta_1}{n_1\\cos\\theta_2 + n_2\\cos\\theta_1}

    (Hecht, *Optics*, 5th ed., eqs. 4.42-4.45, with the sign of
    :math:`r_p` chosen so that :math:`r_p = r_s` at normal incidence, as in
    :func:`~physicskit.optics.thin_films.multilayer_response`). Beyond the
    critical angle :math:`\\cos\\theta_2` is imaginary, taken on the branch
    whose field decays into medium 2 for :math:`e^{-i\\omega t}`, and
    :math:`|r_s| = |r_p| = 1`.

    Parameters
    ----------
    n1, n2 : array_like
        Indices of the incident and exit media; ``n2`` may be complex,
        :math:`n + i\\kappa` with :math:`\\kappa > 0` for absorption.
    theta : array_like
        Angle of incidence in radians.

    Returns
    -------
    dict
        Complex ``"r_s"``, ``"r_p"``, ``"t_s"``, ``"t_p"`` and real power
        coefficients ``"R_s"``, ``"R_p"``, ``"T_s"``, ``"T_p"`` with
        :math:`R + T = 1` for lossless media, broadcast over the inputs.
        ``t_p`` is the ratio of total field amplitudes; the
        tangential-field ratio that ``multilayer_response`` returns is
        :math:`t_p\\cos\\theta_2/\\cos\\theta_1`.

    Examples
    --------
    >>> c = fresnel_coefficients(1.0, 1.5, 0.0)
    >>> round(float(c["R_s"]), 12), round(float(c["T_s"]), 12)
    (0.04, 0.96)
    >>> float(fresnel_coefficients(1.0, 1.5, brewster_angle(1.0, 1.5))["R_p"]) < 1e-30
    True
    """
    n1 = np.asarray(n1, dtype=complex)
    n2 = np.asarray(n2, dtype=complex)
    theta = np.asarray(theta, dtype=float)
    c1 = np.cos(theta) + 0j
    c2 = np.sqrt(1 - (n1 * np.sin(theta) / n2) ** 2 + 0j)
    c2 = np.where(c2.imag < 0, -c2, c2)  # decaying (or absorbed) transmitted wave
    r_s = (n1 * c1 - n2 * c2) / (n1 * c1 + n2 * c2)
    t_s = 2 * n1 * c1 / (n1 * c1 + n2 * c2)
    r_p = (n1 * c2 - n2 * c1) / (n1 * c2 + n2 * c1)
    t_p = 2 * n1 * c1 / (n1 * c2 + n2 * c1)
    # transmitted power through the tilted admittances eta_s = n cos, eta_p = n / cos
    T_s = np.real(n2 * c2) / np.real(n1 * c1) * abs(t_s) ** 2
    T_p = np.real(n2 / c2) / np.real(n1 / c1) * abs(t_p * c2 / c1) ** 2
    return {"r_s": r_s, "r_p": r_p, "t_s": t_s, "t_p": t_p, "R_s": abs(r_s) ** 2, "R_p": abs(r_p) ** 2, "T_s": T_s, "T_p": T_p}


def brewster_angle(n1: ArrayLike, n2: ArrayLike) -> NDArray[np.float64]:
    """Brewster's angle :math:`\\theta_B = \\arctan(n_2/n_1)`, where :math:`R_p = 0`.

    Brewster, Phil. Trans. R. Soc. 105, 125 (1815). At :math:`\\theta_B` the
    reflected and refracted rays are perpendicular, so reflected light is
    purely s-polarized.

    Parameters
    ----------
    n1, n2 : array_like
        Indices of the incident and exit media (real).

    Returns
    -------
    ndarray
        Angle in radians.

    Examples
    --------
    >>> round(float(np.degrees(brewster_angle(1.0, 1.5))), 2)
    56.31
    """
    return np.arctan(np.asarray(n2, dtype=float) / np.asarray(n1, dtype=float))


def critical_angle(n1: ArrayLike, n2: ArrayLike) -> NDArray[np.float64]:
    """Critical angle :math:`\\theta_c = \\arcsin(n_2/n_1)` for total internal reflection.

    Parameters
    ----------
    n1, n2 : array_like
        Indices of the incident and exit media, with :math:`n_1 > n_2`.

    Returns
    -------
    ndarray
        Angle in radians.

    Raises
    ------
    ValueError
        If :math:`n_1 \\le n_2`, where there is no total internal reflection.

    Examples
    --------
    >>> round(float(np.degrees(critical_angle(1.5, 1.0))), 2)
    41.81
    """
    ratio = np.asarray(n2, dtype=float) / np.asarray(n1, dtype=float)
    if np.any(ratio >= 1):
        raise ValueError("total internal reflection needs n1 > n2")
    return np.arcsin(ratio)
