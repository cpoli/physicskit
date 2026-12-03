r"""physicskit.semiclassical: WKB/EBK quantization, semiclassical propagators, trace formulas,
Bogomolny's transfer operator, Miller's classical S-matrix, dynamical tunnelling,
and quantum scarring.

- :mod:`physicskit.semiclassical.core.wkb` -- 1D WKB wavefunctions,
  classical turning points, Bohr-Sommerfeld (EBK) quantization, and
  Langer-corrected radial WKB.
- :mod:`physicskit.semiclassical.core.propagators` -- the Van
  Vleck-Morette semiclassical propagator, the multi-trajectory
  Herman-Kluk frozen-Gaussian propagator, and Heller's thawed Gaussian,
  all built on Numba-jitted classical trajectory integrators.
- :mod:`physicskit.semiclassical.core.gutzwiller` -- the (exact, for
  1D bound systems) Gutzwiller trace formula, reconstructing a spectrum
  from the classical action and period of a single periodic orbit, and
  the Balian-Bloch smoothed level density of a billiard.
- :mod:`physicskit.semiclassical.core.bogomolny` -- Bogomolny's
  transfer operator on the boundary of a convex billiard.
- :mod:`physicskit.semiclassical.core.path_integral` -- Feynman's sum
  over paths and its classical limit.
- :mod:`physicskit.semiclassical.core.classical_s_matrix` -- Miller's
  classical S-matrix for inelastic transitions, with the exact
  forced-oscillator result to compare against.
- :mod:`physicskit.semiclassical.systems.dynamical_tunnelling` -- Davis
  and Heller's dynamical tunnelling between mirror regions of phase space
  in two coupled stretches.
- :mod:`physicskit.semiclassical.systems.scarring` -- quantum scars on
  the stadium billiard's bouncing-ball orbit family, and a non-periodic
  Husimi phase-space projection.
- :mod:`physicskit.semiclassical.visualizers` -- classical
  trajectories overlaid on Wigner functions, trace-formula spectra, and
  scar maps.
"""

from __future__ import annotations

from physicskit.semiclassical.core.bogomolny import (
    bogomolny_quantization_function,
    bogomolny_transfer_operator,
)
from physicskit.semiclassical.core.classical_s_matrix import (
    classical_s_matrix_element,
    classical_s_matrix_probability,
    classical_s_matrix_roots,
    forced_oscillator_classical_map,
    forced_oscillator_quantum_probability,
)
from physicskit.semiclassical.core.gutzwiller import (
    balian_bloch_counting_function,
    balian_bloch_level_density,
    classical_period,
    gutzwiller_amplitude_from_monodromy,
    gutzwiller_density_of_states,
)
from physicskit.semiclassical.core.propagators import (
    coherent_state_overlap,
    count_caustics,
    frozen_gaussian_1d,
    herman_kluk_prefactor,
    herman_kluk_propagate_wavepacket,
    propagate_trajectory_monodromy_action,
    thawed_gaussian_propagate,
    thawed_gaussian_wavefunction,
    van_vleck_prefactor,
    van_vleck_propagator_1d,
)
from physicskit.semiclassical.core.wkb import (
    bohr_sommerfeld_energies,
    classical_momentum,
    langer_corrected_wkb,
    turning_points,
    wkb_action,
    wkb_wavefunction,
)
from physicskit.semiclassical.systems.dynamical_tunnelling import (
    davis_heller_dissociation_energy,
    davis_heller_eigenstates,
    davis_heller_potential,
    davis_heller_surface_of_section,
    davis_heller_wavefunction,
    local_mode_asymmetry,
    symmetric_stretch_instability_energy,
    symmetric_stretch_monodromy_trace,
    tunnelling_doublets,
)
from physicskit.semiclassical.systems.scarring import (
    bouncing_ball_energies,
    bouncing_ball_orbit_points,
    husimi_projection_1d,
    scar_enhancement,
)
from physicskit.semiclassical.visualizers import (
    plot_classical_trajectory_on_wigner,
    plot_density_of_states,
    plot_husimi_1d,
    plot_scar_map,
    plot_scar_map_interactive,
    plot_wkb_wavefunction,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # core.wkb
    "classical_momentum",
    "turning_points",
    "wkb_action",
    "bohr_sommerfeld_energies",
    "wkb_wavefunction",
    "langer_corrected_wkb",
    # core.propagators
    "propagate_trajectory_monodromy_action",
    "van_vleck_prefactor",
    "count_caustics",
    "van_vleck_propagator_1d",
    "frozen_gaussian_1d",
    "coherent_state_overlap",
    "herman_kluk_prefactor",
    "herman_kluk_propagate_wavepacket",
    "thawed_gaussian_propagate",
    "thawed_gaussian_wavefunction",
    # core.gutzwiller
    "classical_period",
    "gutzwiller_density_of_states",
    "gutzwiller_amplitude_from_monodromy",
    "balian_bloch_counting_function",
    "balian_bloch_level_density",
    # core.bogomolny
    "bogomolny_transfer_operator",
    "bogomolny_quantization_function",
    # core.classical_s_matrix
    "forced_oscillator_classical_map",
    "forced_oscillator_quantum_probability",
    "classical_s_matrix_roots",
    "classical_s_matrix_element",
    "classical_s_matrix_probability",
    # systems.dynamical_tunnelling
    "davis_heller_potential",
    "davis_heller_dissociation_energy",
    "symmetric_stretch_instability_energy",
    "symmetric_stretch_monodromy_trace",
    "davis_heller_surface_of_section",
    "davis_heller_eigenstates",
    "tunnelling_doublets",
    "local_mode_asymmetry",
    "davis_heller_wavefunction",
    # systems.scarring
    "bouncing_ball_energies",
    "bouncing_ball_orbit_points",
    "scar_enhancement",
    "husimi_projection_1d",
    # visualizers
    "plot_wkb_wavefunction",
    "plot_classical_trajectory_on_wigner",
    "plot_density_of_states",
    "plot_scar_map",
    "plot_husimi_1d",
    "plot_scar_map_interactive",
]
