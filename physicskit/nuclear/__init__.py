"""physicskit.nuclear: nuclear structure, radioactivity, reactions and fission.

Energies are in MeV and lengths in fm throughout (see
:mod:`physicskit.nuclear.units`); the formulas follow K. S. Krane,
*Introductory Nuclear Physics* (Wiley, 1988) unless a docstring says otherwise.

- :mod:`physicskit.nuclear.units` -- :math:`\\hbar c`, :math:`e^2`, and
  nucleon, pion, alpha and electron masses in MeV and fm.
- :mod:`physicskit.nuclear.radioactivity` -- the exponential decay law and
  the Bateman equations for decay chains.
- :mod:`physicskit.nuclear.structure` -- the semi-empirical mass formula,
  reaction Q-values, and the single-particle shell model.
- :mod:`physicskit.nuclear.alpha_decay` -- Gamow tunnelling through the
  Coulomb barrier and the Geiger-Nuttall law.
- :mod:`physicskit.nuclear.scattering` -- Rutherford scattering.
- :mod:`physicskit.nuclear.stopping` -- the Bethe stopping power, CSDA
  range and Bragg curve.
- :mod:`physicskit.nuclear.forces` -- Yukawa's meson-exchange potential.
- :mod:`physicskit.nuclear.deuteron` -- the square-well deuteron of Bethe
  and Peierls.
- :mod:`physicskit.nuclear.gamma` -- Weisskopf estimates of gamma-ray
  rates, internal conversion, and the Mössbauer recoil-free fraction.
- :mod:`physicskit.nuclear.reactions` -- the Breit-Wigner resonance formula.
- :mod:`physicskit.nuclear.fission` -- the Bohr-Wheeler liquid-drop fission
  barrier.
- :mod:`physicskit.nuclear.visualizers` -- decay-chain plots and animations.

These functions used to live in :mod:`physicskit.particle`, which still
re-exports every one of its old names.
"""

from physicskit.nuclear.alpha_decay import alpha_half_life, gamow_factor, geiger_nuttall_fit
from physicskit.nuclear.deuteron import (
    DEUTERON_BINDING,
    MU_NP,
    deuteron_binding_energy,
    deuteron_kappa,
    deuteron_wavefunction,
    deuteron_well_depth,
)
from physicskit.nuclear.fission import (
    coulomb_energy,
    critical_z2_over_a,
    deformation_energy,
    fissility,
    fission_barrier,
    surface_energy,
)
from physicskit.nuclear.forces import meson_mass_from_range, yukawa_potential, yukawa_range
from physicskit.nuclear.gamma import (
    K_B_MEV,
    gamma_recoil_energy,
    internal_conversion_coefficient,
    mossbauer_fraction,
    weisskopf_rate,
)
from physicskit.nuclear.radioactivity import activity, bateman_decay_chain, decay_constant, half_life, radioactive_decay_number
from physicskit.nuclear.reactions import breit_wigner_cross_section, spin_statistical_factor
from physicskit.nuclear.scattering import impact_parameter, rutherford_dsigma_domega
from physicskit.nuclear.stopping import K_BETHE, WATER_I_EV, WATER_Z_OVER_A, bethe_stopping_power, bragg_curve, csda_range
from physicskit.nuclear.structure import (
    ShellLevel,
    binding_energy_per_nucleon,
    last_nucleon_spin_parity,
    q_value,
    semf_binding_energy,
    shell_closures,
    shell_model_levels,
)
from physicskit.nuclear.units import ALPHA_FS, AMU, E2, HBARC, M_ALPHA, M_ELECTRON, M_NEUTRON, M_NUCLEON, M_PION, M_PROTON
from physicskit.nuclear.visualizers import animate_decay_chain_bars, plot_decay_chain

__version__ = "0.1.0"

__all__ = [
    # units
    "ALPHA_FS",
    "HBARC",
    "E2",
    "M_NUCLEON",
    "M_PROTON",
    "M_NEUTRON",
    "M_ALPHA",
    "M_PION",
    "M_ELECTRON",
    "AMU",
    # radioactivity
    "decay_constant",
    "half_life",
    "radioactive_decay_number",
    "activity",
    "bateman_decay_chain",
    # structure
    "semf_binding_energy",
    "binding_energy_per_nucleon",
    "q_value",
    "ShellLevel",
    "shell_model_levels",
    "shell_closures",
    "last_nucleon_spin_parity",
    # alpha decay
    "gamow_factor",
    "alpha_half_life",
    "geiger_nuttall_fit",
    # scattering
    "rutherford_dsigma_domega",
    "impact_parameter",
    # stopping
    "K_BETHE",
    "WATER_Z_OVER_A",
    "WATER_I_EV",
    "bethe_stopping_power",
    "csda_range",
    "bragg_curve",
    # forces
    "yukawa_range",
    "meson_mass_from_range",
    "yukawa_potential",
    # deuteron
    "DEUTERON_BINDING",
    "MU_NP",
    "deuteron_kappa",
    "deuteron_well_depth",
    "deuteron_binding_energy",
    "deuteron_wavefunction",
    # gamma decay
    "K_B_MEV",
    "weisskopf_rate",
    "internal_conversion_coefficient",
    "gamma_recoil_energy",
    "mossbauer_fraction",
    # reactions
    "spin_statistical_factor",
    "breit_wigner_cross_section",
    # fission
    "surface_energy",
    "coulomb_energy",
    "fissility",
    "critical_z2_over_a",
    "deformation_energy",
    "fission_barrier",
    # visualizers
    "plot_decay_chain",
    "animate_decay_chain_bars",
]
