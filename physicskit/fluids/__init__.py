"""physicskit.fluids: fluid dynamics from inviscid potential flow to compressible shocks, plus heat, sound, and elasticity.

Physical regimes, each a module of :mod:`physicskit.fluids.systems`,
sharing the doubly-periodic pseudo-spectral grid and RK4 time-stepping core
in :mod:`physicskit.fluids.core` wherever a grid-based simulation is needed:

- :mod:`~physicskit.fluids.systems.potential_flow` -- inviscid, irrotational
  flow built by superposing elementary solutions (uniform flow,
  source/sink, doublet, point vortex), including flow past a cylinder with
  lift.
- :mod:`~physicskit.fluids.systems.viscous_flow` -- classic exact viscous
  solutions: Couette and Poiseuille flow, Stokes drag, and the Blasius
  boundary layer.
- :mod:`~physicskit.fluids.systems.vortex_dynamics` -- point-vortex N-body
  dynamics via the Biot-Savart law, and the von Karman vortex street.
- :mod:`~physicskit.fluids.systems.instabilities` -- the Kelvin-Helmholtz
  and Rayleigh-Taylor instabilities, each with its linear growth-rate law
  and a full nonlinear simulation, and the onset of Taylor vortices between
  rotating cylinders.
- :mod:`~physicskit.fluids.systems.compressible_flow` -- the 1D Euler
  equations, Rankine-Hugoniot shock relations, and the Sod shock tube.
- :mod:`~physicskit.fluids.systems.navier_stokes` -- the 2D incompressible
  vorticity-streamfunction solver underlying the instability and
  turbulence-spectrum tools.
- :mod:`~physicskit.fluids.systems.turbulence` -- statistically stationary,
  forced 2D turbulence and its Kolmogorov-Kraichnan :math:`k^{-5/3}`
  inverse energy cascade.
- :mod:`~physicskit.fluids.systems.convection` -- Rayleigh-Bénard
  convection: the onset of convection for rigid and stress-free walls, and
  nonlinear convection rolls.
- :mod:`~physicskit.fluids.systems.shallow_water` -- the Saint-Venant
  shallow-water equations: the exact and simulated dam break, and Rossby's
  geostrophic adjustment on a rotating planet.
- :mod:`~physicskit.fluids.systems.water_waves` -- Airy's linear
  gravity-capillary surface waves: dispersion, group velocity, the
  spreading of a packet, and Kelvin's ship wake.
- :mod:`~physicskit.fluids.systems.lattice_boltzmann` -- the D2Q9 BGK
  lattice Boltzmann method, a kinetic route to the same Navier-Stokes
  dynamics with walls and obstacles by bounce-back.

Three further modules cover linear continuum mechanics beyond flow:

- :mod:`~physicskit.fluids.systems.heat_equation` -- Fourier's heat
  (diffusion) equation by explicit, Crank-Nicolson, and spectral solvers.
- :mod:`~physicskit.fluids.systems.acoustics` -- linear acoustics: sound
  waves in pipes and rooms and their standing modes.
- :mod:`~physicskit.fluids.systems.elasticity` -- 2D linear elasticity
  (plane stress and plane strain) by finite elements, with Lamé's
  pressurized cylinder.

Typical usage::

    import physicskit as pk
    import numpy as np

    # Flow past a lifting cylinder (clockwise circulation -> upward lift):
    flow = pk.fluids.flow_past_cylinder(U_inf=1.0, radius=1.0, circulation=-4 * np.pi)
    lift = pk.fluids.kutta_joukowski_lift(rho=1.2, U_inf=1.0, circulation=-4 * np.pi)
"""

from physicskit.fluids.exceptions import FluidskitError, InvalidParameterError
from physicskit.fluids.systems.acoustics import (
    acoustic_wave_1d,
    acoustic_wave_2d,
    ideal_gas_sound_speed,
    pipe_mode_frequencies,
    pipe_mode_shape,
    rectangular_room_mode_frequencies,
)
from physicskit.fluids.systems.compressible_flow import (
    exact_riemann_solution,
    normal_shock_relations,
    rankine_hugoniot_jump_conditions,
    sod_shock_tube,
)
from physicskit.fluids.systems.convection import (
    RayleighBenard2D,
    RayleighBenardWalls2D,
    rayleigh_benard_critical,
    rayleigh_benard_growth_rate_free,
    rayleigh_benard_marginal_rayleigh,
)
from physicskit.fluids.systems.elasticity import (
    PlaneElasticityResult,
    annulus_mesh,
    elasticity_matrix,
    lame_parameters,
    lame_thick_cylinder,
    plane_elasticity_solve,
    polar_stress,
    pressure_load,
    rectangle_mesh,
)
from physicskit.fluids.systems.heat_equation import (
    gaussian_heat_solution,
    heat_equation,
    heat_equation_spectral,
    laplacian_matrix,
)
from physicskit.fluids.systems.instabilities import (
    circular_couette_velocity,
    kelvin_helmholtz_growth_rate,
    kelvin_helmholtz_ic,
    rayleigh_criterion,
    rayleigh_taylor_growth_rate,
    rayleigh_taylor_ic,
    simulate_rayleigh_taylor,
    taylor_couette_critical,
    taylor_couette_marginal_taylor,
)
from physicskit.fluids.systems.lattice_boltzmann import (
    D2Q9_VELOCITIES,
    D2Q9_WEIGHTS,
    LBM_SOUND_SPEED_SQUARED,
    LatticeBoltzmannD2Q9,
    lbm_equilibrium,
    lbm_relaxation_time,
    lbm_viscosity,
)
from physicskit.fluids.systems.navier_stokes import NavierStokes2D, simulate_vorticity_streamfunction
from physicskit.fluids.systems.potential_flow import (
    PotentialFlow,
    doublet_potential,
    flow_past_cylinder,
    kutta_joukowski_lift,
    point_vortex_potential,
    pressure_coefficient,
    source_potential,
    uniform_flow_potential,
)
from physicskit.fluids.systems.shallow_water import (
    dam_break_exact,
    geostrophic_adjustment_steady,
    rotating_shallow_water_1d,
    shallow_water_1d,
)
from physicskit.fluids.systems.turbulence import ForcedTurbulence2D, ForcedTurbulence3D, kolmogorov_kraichnan_spectrum
from physicskit.fluids.systems.viscous_flow import (
    blasius_boundary_layer_thickness,
    blasius_skin_friction_coefficient,
    blasius_solve,
    couette_flow_velocity,
    poiseuille_flow_rate,
    poiseuille_flow_velocity,
    stokes_drag,
)
from physicskit.fluids.systems.vortex_dynamics import (
    VON_KARMAN_SPACING_RATIO,
    PointVortexSystem,
    point_vortex_velocities,
    von_karman_vortex_street,
)
from physicskit.fluids.systems.water_waves import (
    WATER_SURFACE_TENSION,
    KelvinWake,
    capillary_gravity_minimum,
    group_velocity,
    kelvin_wake,
    linear_wave_evolution,
    phase_velocity,
    water_wave_dispersion,
)
from physicskit.fluids.utils.dimensionless import (
    froude_number,
    mach_number,
    reynolds_number,
    strouhal_number,
    weber_number,
)
from physicskit.fluids.utils.spectral_analysis import energy_spectrum, kolmogorov_reference_slope
from physicskit.fluids.visualizers.compressible import plot_shock_tube_profiles
from physicskit.fluids.visualizers.flow_fields import plot_streamlines, plot_vorticity_field
from physicskit.fluids.visualizers.potential_flow import plot_pressure_coefficient
from physicskit.fluids.visualizers.spectra import plot_energy_spectrum

__version__ = "0.1.0"

__all__ = [
    "VON_KARMAN_SPACING_RATIO",
    "FluidskitError",
    "InvalidParameterError",
    "NavierStokes2D",
    "PointVortexSystem",
    "PotentialFlow",
    "blasius_boundary_layer_thickness",
    "blasius_skin_friction_coefficient",
    "blasius_solve",
    "couette_flow_velocity",
    "doublet_potential",
    "energy_spectrum",
    "flow_past_cylinder",
    "froude_number",
    "kelvin_helmholtz_growth_rate",
    "kelvin_helmholtz_ic",
    "kolmogorov_reference_slope",
    "kutta_joukowski_lift",
    "mach_number",
    "normal_shock_relations",
    "plot_energy_spectrum",
    "plot_pressure_coefficient",
    "plot_shock_tube_profiles",
    "plot_streamlines",
    "plot_vorticity_field",
    "point_vortex_potential",
    "point_vortex_velocities",
    "poiseuille_flow_rate",
    "poiseuille_flow_velocity",
    "pressure_coefficient",
    "rankine_hugoniot_jump_conditions",
    "rayleigh_taylor_growth_rate",
    "rayleigh_taylor_ic",
    "reynolds_number",
    "simulate_rayleigh_taylor",
    "simulate_vorticity_streamfunction",
    "sod_shock_tube",
    "source_potential",
    "stokes_drag",
    "strouhal_number",
    "uniform_flow_potential",
    "von_karman_vortex_street",
    "weber_number",
    "__version__",
    "PlaneElasticityResult",
    "acoustic_wave_1d",
    "acoustic_wave_2d",
    "annulus_mesh",
    "elasticity_matrix",
    "gaussian_heat_solution",
    "heat_equation",
    "heat_equation_spectral",
    "ideal_gas_sound_speed",
    "lame_parameters",
    "lame_thick_cylinder",
    "laplacian_matrix",
    "pipe_mode_frequencies",
    "pipe_mode_shape",
    "plane_elasticity_solve",
    "polar_stress",
    "pressure_load",
    "rectangle_mesh",
    "rectangular_room_mode_frequencies",
    "D2Q9_VELOCITIES",
    "D2Q9_WEIGHTS",
    "LBM_SOUND_SPEED_SQUARED",
    "LatticeBoltzmannD2Q9",
    "lbm_equilibrium",
    "lbm_relaxation_time",
    "lbm_viscosity",
    "ForcedTurbulence2D",
    "RayleighBenard2D",
    "dam_break_exact",
    "geostrophic_adjustment_steady",
    "kolmogorov_kraichnan_spectrum",
    "rayleigh_benard_critical",
    "rayleigh_benard_growth_rate_free",
    "rayleigh_benard_marginal_rayleigh",
    "rotating_shallow_water_1d",
    "shallow_water_1d",
    "exact_riemann_solution",
    "RayleighBenardWalls2D",
    "ForcedTurbulence3D",
    "WATER_SURFACE_TENSION",
    "KelvinWake",
    "capillary_gravity_minimum",
    "group_velocity",
    "kelvin_wake",
    "linear_wave_evolution",
    "phase_velocity",
    "water_wave_dispersion",
    "circular_couette_velocity",
    "rayleigh_criterion",
    "taylor_couette_critical",
    "taylor_couette_marginal_taylor",
]
