r"""physicskit.statphys: interactive, computational statistical mechanics.

``physicskit.statphys`` brings the core breakthroughs of statistical mechanics, lattice
physics, critical phenomena, molecular dynamics, and disordered systems into
a visual, computational Python framework:

- **Lattice models** (:mod:`physicskit.statphys.chapters.ising_lattice`): the 2D Ising
  model with Metropolis, Wolff and Swendsen-Wang cluster dynamics, the
  q-state Potts model,
  and the XY model's topological Kosterlitz-Thouless transition.
- **Disordered systems** (:mod:`physicskit.statphys.chapters.spin_glass`): the
  Edwards-Anderson Ising spin glass, with quenched bond disorder,
  frustration, and the replica-overlap order parameter.
- **Molecular dynamics** (:mod:`physicskit.statphys.chapters.molecular_dynamics`): a
  Velocity-Verlet-integrated Lennard-Jones gas that relaxes toward the
  Maxwell-Boltzmann distribution, with live tracking of Boltzmann's
  H-function.
- **Diffusion** (:mod:`physicskit.statphys.chapters.random_walk`): random walk
  ensembles illustrating the Einstein relation and the central limit
  theorem.
- **Stochastic dynamics** (:mod:`physicskit.statphys.chapters.langevin`,
  :mod:`physicskit.statphys.utils.fokker_planck`): overdamped Brownian
  motion and underdamped Langevin particles checking the Einstein relation
  :math:`D = k_BT/\gamma`, the Ornstein-Uhlenbeck process, and a 1D
  Fokker-Planck solver for the probability density itself.
- **Critical phenomena** (:mod:`physicskit.statphys.chapters.percolation`,
  :mod:`physicskit.statphys.chapters.renormalization`, :mod:`physicskit.statphys.chapters.sandpile`):
  site/bond percolation with Hoshen-Kopelman cluster labeling, Kadanoff
  block-spin renormalization group coarse-graining, and the
  self-organized-critical Bak-Tang-Wiesenfeld sandpile.
- **Perturbative renormalization** (:mod:`physicskit.statphys.chapters.epsilon_expansion`):
  the one-loop flow of the Landau-Ginzburg-Wilson model, its Gaussian and
  Wilson-Fisher fixed points, and the critical exponents to first order in
  :math:`\epsilon = 4 - d`.
- **Irreversibility** (:mod:`physicskit.statphys.chapters.ehrenfest_urn`): the
  Ehrenfest urn model, the simplest system reconciling reversible
  microscopic dynamics with an observed thermodynamic arrow of time.
- **Replica symmetry breaking** (:mod:`physicskit.statphys.chapters.spin_glass`): the
  infinite-range Sherrington-Kirkpatrick spin glass and its numerically
  observable replica-overlap distribution.
- **Interface growth** (:mod:`physicskit.statphys.chapters.kpz_growth`): the
  Kardar-Parisi-Zhang universality class via Restricted Solid-On-Solid
  deposition.
- **Nonequilibrium work** (:mod:`physicskit.statphys.chapters.nonequilibrium_work`):
  Jarzynski's equality, recovering exact equilibrium free energies from
  irreversible, finite-speed work measurements.
- **Flat-histogram sampling** (:mod:`physicskit.statphys.chapters.wang_landau`):
  Wang-Landau estimation of the Ising density of states, giving the
  thermodynamics at every temperature from one run.
- **Quantum Monte Carlo** (:mod:`physicskit.statphys.chapters.path_integral`):
  path-integral Monte Carlo of a particle in a harmonic or anharmonic
  well, as a classical ring polymer in imaginary time.
- **Exactly solved quantum gases** (:mod:`physicskit.statphys.chapters.lieb_liniger`):
  the Lieb-Liniger 1D Bose gas by Bethe ansatz, its ground-state energy
  from weak coupling to the fermionized Tonks-Girardeau limit.

Examples
--------
>>> from physicskit.statphys.chapters import Ising2D
>>> model = Ising2D(L=32, seed=0)
>>> round(float(model.T_C), 3)
2.269
>>> model.sweep(beta=1.0 / model.T_C, n_sweeps=100)
"""

from physicskit.statphys.chapters import (
    BlockSpinRG,
    BrownianMotion,
    BTWSandpile,
    EdwardsAndersonSpinGlass2D,
    EhrenfestUrn,
    Ising2D,
    JarzynskiHarmonicTrap,
    KPZInterface,
    LangevinDynamics,
    LennardJonesGas,
    OrnsteinUhlenbeck,
    PathIntegralParticle,
    Percolation2D,
    PottsModel2D,
    RandomWalk,
    SherringtonKirkpatrick,
    WangLandauIsing,
    XYModel2D,
)
from physicskit.statphys.chapters.epsilon_expansion import (
    epsilon_expansion_exponents,
    gaussian_fixed_point,
    lgw_angular_factor,
    lgw_beta_functions,
    lgw_critical_t,
    lgw_flow,
    lgw_scaling_eigenvalues,
    wilson_fisher_fixed_point,
)
from physicskit.statphys.chapters.langevin import einstein_diffusion_coefficient, stokes_einstein_diffusion_coefficient
from physicskit.statphys.chapters.lieb_liniger import (
    lieb_liniger_bethe_rapidities,
    lieb_liniger_coupling,
    lieb_liniger_energy,
    lieb_liniger_pair_correlation,
    lieb_liniger_rapidity_density,
    lieb_liniger_strong_coupling_energy,
    lieb_liniger_weak_coupling_energy,
    tonks_girardeau_energy,
)
from physicskit.statphys.chapters.path_integral import harmonic_x2_exact, harmonic_x2_primitive
from physicskit.statphys.chapters.wang_landau import canonical_from_density_of_states, ising_density_of_states_exact
from physicskit.statphys.utils.fokker_planck import fokker_planck_1d, fokker_planck_operator, fokker_planck_stationary

__version__ = "0.2.0"

__all__ = [
    "BTWSandpile",
    "BlockSpinRG",
    "BrownianMotion",
    "EdwardsAndersonSpinGlass2D",
    "EhrenfestUrn",
    "Ising2D",
    "JarzynskiHarmonicTrap",
    "KPZInterface",
    "LangevinDynamics",
    "LennardJonesGas",
    "OrnsteinUhlenbeck",
    "PathIntegralParticle",
    "Percolation2D",
    "PottsModel2D",
    "RandomWalk",
    "SherringtonKirkpatrick",
    "WangLandauIsing",
    "XYModel2D",
    "canonical_from_density_of_states",
    "einstein_diffusion_coefficient",
    "epsilon_expansion_exponents",
    "fokker_planck_1d",
    "fokker_planck_operator",
    "fokker_planck_stationary",
    "gaussian_fixed_point",
    "harmonic_x2_exact",
    "harmonic_x2_primitive",
    "ising_density_of_states_exact",
    "lgw_angular_factor",
    "lgw_beta_functions",
    "lgw_critical_t",
    "lgw_flow",
    "lgw_scaling_eigenvalues",
    "lieb_liniger_bethe_rapidities",
    "lieb_liniger_coupling",
    "lieb_liniger_energy",
    "lieb_liniger_pair_correlation",
    "lieb_liniger_rapidity_density",
    "lieb_liniger_strong_coupling_energy",
    "lieb_liniger_weak_coupling_energy",
    "stokes_einstein_diffusion_coefficient",
    "tonks_girardeau_energy",
    "wilson_fisher_fixed_point",
    "__version__",
]
