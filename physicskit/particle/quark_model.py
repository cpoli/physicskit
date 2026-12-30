r"""The Eightfold Way and the constituent quark model.

Masses are in **MeV** (:math:`c=1`) and magnetic moments in nuclear
magnetons :math:`\mu_N = e\hbar/2m_p`.

- :data:`BARYON_OCTET`, :data:`BARYON_DECUPLET`, :data:`MESON_NONET` --
  the light-quark multiplets with their quark content and measured masses.
- :func:`quark_quantum_numbers`, :func:`weight_diagram` -- charge,
  isospin, strangeness and hypercharge from the quark content, and the
  SU(3) weight diagrams of Gell-Mann (1961) and Ne'eman (1961).
- :func:`gell_mann_okubo`, :func:`decuplet_equal_spacing` -- the
  Gell-Mann-Okubo mass relation of the octet and the equal spacing of the
  decuplet that predicted the :math:`\Omega^-`.
- :func:`baryon_magnetic_moment` -- baryon magnetic moments from
  constituent quarks (SU(6) spin-flavour wavefunctions).

Source: D. Griffiths, *Introduction to Elementary Particles*, 2nd ed.
(Wiley-VCH, 2008), sections 1.8 and 5.5-5.6.
"""

from __future__ import annotations

from typing import NamedTuple

__all__ = [
    "Hadron",
    "BARYON_OCTET",
    "BARYON_DECUPLET",
    "MESON_NONET",
    "quark_quantum_numbers",
    "weight_diagram",
    "gell_mann_okubo",
    "decuplet_equal_spacing",
    "baryon_magnetic_moment",
]

M_PROTON = 938.272
"""float: Proton mass in MeV, which sets the nuclear magneton."""

# Charge, I3 and strangeness of the light quarks; an upper-case letter is the antiquark.
_QUARKS = {"u": (2 / 3, 0.5, 0), "d": (-1 / 3, -0.5, 0), "s": (-1 / 3, 0.0, -1)}


class Hadron(NamedTuple):
    """A member of a light-quark multiplet."""

    quarks: str
    """str: Quark content; lower case for quarks, upper case for antiquarks
    (``"uD"`` is :math:`u\\bar d`). A neutral state that is a superposition
    (:math:`\\pi^0`, :math:`\\eta`, :math:`\\eta'`) lists one representative term."""

    mass: float
    """float: Measured mass in MeV (Particle Data Group)."""


BARYON_OCTET: dict[str, Hadron] = {
    "n": Hadron("udd", 939.565),
    "p": Hadron("uud", 938.272),
    "Sigma-": Hadron("dds", 1197.449),
    "Sigma0": Hadron("uds", 1192.642),
    "Lambda": Hadron("uds", 1115.683),
    "Sigma+": Hadron("uus", 1189.37),
    "Xi-": Hadron("dss", 1321.71),
    "Xi0": Hadron("uss", 1314.86),
}
"""dict: The spin-1/2 baryon octet."""

BARYON_DECUPLET: dict[str, Hadron] = {
    "Delta-": Hadron("ddd", 1232.0),
    "Delta0": Hadron("udd", 1232.0),
    "Delta+": Hadron("uud", 1232.0),
    "Delta++": Hadron("uuu", 1232.0),
    "Sigma*-": Hadron("dds", 1387.2),
    "Sigma*0": Hadron("uds", 1383.7),
    "Sigma*+": Hadron("uus", 1382.80),
    "Xi*-": Hadron("dss", 1535.0),
    "Xi*0": Hadron("uss", 1531.80),
    "Omega-": Hadron("sss", 1672.45),
}
"""dict: The spin-3/2 baryon decuplet."""

MESON_NONET: dict[str, Hadron] = {
    "K0": Hadron("dS", 497.611),
    "K+": Hadron("uS", 493.677),
    "pi-": Hadron("dU", 139.570),
    "pi0": Hadron("uU", 134.977),
    "eta": Hadron("dD", 547.862),
    "eta'": Hadron("sS", 957.78),
    "pi+": Hadron("uD", 139.570),
    "K-": Hadron("sU", 493.677),
    "K0bar": Hadron("sD", 497.611),
}
"""dict: The pseudoscalar (spin-0) meson nonet."""

_MULTIPLETS = {"baryon_octet": BARYON_OCTET, "baryon_decuplet": BARYON_DECUPLET, "meson_nonet": MESON_NONET}


def quark_quantum_numbers(quarks: str) -> dict[str, float]:
    r"""Additive quantum numbers of a hadron from its quark content.

    Each quark contributes its charge, isospin projection :math:`I_3`,
    strangeness :math:`S` and baryon number :math:`1/3`; an antiquark
    contributes the opposite. The hypercharge is :math:`Y = B + S`, and
    the result obeys the Gell-Mann-Nishijima relation :math:`Q = I_3 + Y/2`.

    Parameters
    ----------
    quarks : str
        Quark content, ``u``, ``d``, ``s`` for quarks and ``U``, ``D``,
        ``S`` for antiquarks.

    Returns
    -------
    dict
        Keys ``"charge"``, ``"I3"``, ``"S"``, ``"B"`` and ``"Y"``.

    Raises
    ------
    ValueError
        If ``quarks`` contains anything other than u, d, s, U, D, S.

    Examples
    --------
    >>> quark_quantum_numbers("uss")  # the Xi0
    {'charge': 0.0, 'I3': 0.5, 'S': -2, 'B': 1.0, 'Y': -1.0}
    """
    charge = I3 = B = 0.0
    S = 0
    for q in quarks:
        if q.lower() not in _QUARKS:
            raise ValueError(f"unknown quark {q!r}; use u, d, s and U, D, S for antiquarks")
        sign = -1 if q.isupper() else 1
        qc, qi, qs = _QUARKS[q.lower()]
        charge += sign * qc
        I3 += sign * qi
        S += sign * qs
        B += sign / 3
    charge, B = round(charge, 12), round(B, 12)
    return {"charge": charge + 0.0, "I3": I3, "S": S, "B": B, "Y": B + S}


def weight_diagram(multiplet: str) -> dict[str, tuple[float, float]]:
    r"""The SU(3) weight diagram of a multiplet: :math:`(I_3, Y)` for each member.

    Plotted with :math:`I_3` across and hypercharge :math:`Y` up, the
    octet is a hexagon with two states at its centre, the decuplet an
    inverted triangle, and the meson nonet a hexagon with three central
    states (Gell-Mann 1961; Ne'eman 1961).

    Parameters
    ----------
    multiplet : {"baryon_octet", "baryon_decuplet", "meson_nonet"}

    Returns
    -------
    dict
        Member name mapped to ``(I3, Y)``.

    Raises
    ------
    ValueError
        If ``multiplet`` is not one of the three names.

    Examples
    --------
    >>> weight_diagram("baryon_decuplet")["Omega-"]
    (0.0, -2.0)
    """
    if multiplet not in _MULTIPLETS:
        raise ValueError(f"multiplet must be one of {sorted(_MULTIPLETS)}")
    out = {}
    for name, hadron in _MULTIPLETS[multiplet].items():
        qn = quark_quantum_numbers(hadron.quarks)
        out[name] = (qn["I3"] + 0.0, qn["Y"] + 0.0)
    return out


def gell_mann_okubo(m_N: float, m_Sigma: float, m_Xi: float) -> float:
    r"""The :math:`\Lambda` mass predicted by the Gell-Mann-Okubo octet relation.

    .. math::

        2\,(m_N + m_\Xi) = 3\,m_\Lambda + m_\Sigma

    follows from SU(3) breaking by the strange-quark mass to first order
    (Gell-Mann 1962; Okubo 1962). It is solved here for :math:`m_\Lambda`.

    Parameters
    ----------
    m_N, m_Sigma, m_Xi : float
        Isospin-averaged masses of the nucleon, :math:`\Sigma` and
        :math:`\Xi`, in MeV.

    Returns
    -------
    float
        Predicted :math:`m_\Lambda`, in MeV.

    Examples
    --------
    >>> round(gell_mann_okubo(938.92, 1193.15, 1318.29), 1)  # measured 1115.7
    1107.1
    """
    return (2 * (m_N + m_Xi) - m_Sigma) / 3


def decuplet_equal_spacing(m_Delta: float, m_Sigma_star: float, m_Xi_star: float) -> tuple[float, float]:
    r"""Equal spacing of the decuplet and the :math:`\Omega^-` mass it predicts.

    To first order in the strange-quark mass the decuplet's mass grows by
    the same step for each unit of strangeness,
    :math:`m_{\Sigma^*} - m_\Delta = m_{\Xi^*} - m_{\Sigma^*} = m_\Omega - m_{\Xi^*}`.
    The step is taken as half of :math:`m_{\Xi^*} - m_\Delta`, and the prediction is
    :math:`m_\Omega = m_{\Xi^*} + \text{step}`, which Gell-Mann gave in
    1962 before the :math:`\Omega^-` was found at Brookhaven (Barnes et
    al., 1964).

    Parameters
    ----------
    m_Delta, m_Sigma_star, m_Xi_star : float
        Isospin-averaged masses of the :math:`S=0, -1, -2` rows, in MeV.

    Returns
    -------
    spacing : float
        Mass step per unit of strangeness, in MeV.
    m_Omega : float
        Predicted :math:`\Omega^-` mass, in MeV.

    Examples
    --------
    >>> spacing, m_Omega = decuplet_equal_spacing(1232.0, 1384.57, 1533.4)
    >>> round(spacing, 1), round(m_Omega, 1)  # measured Omega-: 1672.45
    (150.7, 1684.1)
    """
    spacing = (m_Xi_star - m_Delta) / 2
    return spacing, m_Xi_star + spacing


def _quark_moment(q: str, m_u: float, m_d: float, m_s: float) -> float:
    mass = {"u": m_u, "d": m_d, "s": m_s}[q]
    return _QUARKS[q][0] * M_PROTON / mass


def baryon_magnetic_moment(name: str, m_u: float = 336.0, m_d: float = 336.0, m_s: float = 509.0) -> float:
    r"""Magnetic moment of a ground-state baryon from its constituent quarks.

    Each quark is a Dirac particle with :math:`\mu_q = Q_q\,(m_p/m_q)\,\mu_N`.
    For an octet baryon :math:`qqq'` with two identical quarks the SU(6)
    spin-flavour wavefunction gives :math:`\mu = (4\mu_q - \mu_{q'})/3`;
    the :math:`\Lambda` carries the moment of its strange quark alone,
    :math:`\mu_\Lambda = \mu_s`, and
    :math:`\mu_{\Sigma^0} = (2\mu_u + 2\mu_d - \mu_s)/3`. In the decuplet
    all three spins are aligned, so :math:`\mu = \sum_q \mu_q`. With
    :math:`m_u = m_d` this gives :math:`\mu_n/\mu_p = -2/3`, against the
    measured :math:`-0.685` (Beg, Lee and Pais 1964; Griffiths section 5.6).

    Parameters
    ----------
    name : str
        A key of :data:`BARYON_OCTET` or :data:`BARYON_DECUPLET`.
    m_u, m_d, m_s : float, optional
        Constituent quark masses, in MeV (Griffiths' values by default).

    Returns
    -------
    float
        Magnetic moment, in nuclear magnetons.

    Raises
    ------
    ValueError
        If ``name`` is not a baryon of the octet or decuplet.

    Examples
    --------
    >>> round(baryon_magnetic_moment("p"), 2), round(baryon_magnetic_moment("n"), 2)  # measured 2.79, -1.91
    (2.79, -1.86)
    """

    def mu(q: str) -> float:
        return _quark_moment(q, m_u, m_d, m_s)

    if name in BARYON_DECUPLET:
        return sum(mu(q) for q in BARYON_DECUPLET[name].quarks)
    if name not in BARYON_OCTET:
        raise ValueError(f"{name!r} is not a baryon of the octet or decuplet")
    if name == "Lambda":
        return mu("s")
    if name == "Sigma0":
        return (2 * mu("u") + 2 * mu("d") - mu("s")) / 3
    quarks = BARYON_OCTET[name].quarks
    pair = next(q for q in quarks if quarks.count(q) == 2)
    odd = next(q for q in quarks if quarks.count(q) == 1)
    return (4 * mu(pair) - mu(odd)) / 3
