"""Backward-compatible alias for the nuclear-physics functions.

The semi-empirical mass formula, Q-values, the shell model and alpha decay
moved to :mod:`physicskit.nuclear` (:mod:`physicskit.nuclear.structure` and
:mod:`physicskit.nuclear.alpha_decay`). Every name that used to be importable
from here still is, as the same object; new code should import from
:mod:`physicskit.nuclear`.
"""

from __future__ import annotations

from physicskit.nuclear.alpha_decay import alpha_half_life, gamow_factor, geiger_nuttall_fit
from physicskit.nuclear.structure import (  # noqa: F401 -- private coefficients kept importable
    _A_A,
    _A_C,
    _A_P,
    _A_S,
    _A_V,
    _SPECTROSCOPIC,
    ShellLevel,
    binding_energy_per_nucleon,
    last_nucleon_spin_parity,
    q_value,
    semf_binding_energy,
    shell_closures,
    shell_model_levels,
)
from physicskit.nuclear.units import _C_FM_PER_S, AMU, E2, HBARC, M_ALPHA, M_NUCLEON  # noqa: F401

__all__ = [
    "semf_binding_energy",
    "binding_energy_per_nucleon",
    "q_value",
    "ShellLevel",
    "shell_model_levels",
    "shell_closures",
    "last_nucleon_spin_parity",
    "gamow_factor",
    "alpha_half_life",
    "geiger_nuttall_fit",
]
