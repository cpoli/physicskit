"""Physics chapters: user-facing model classes built on :mod:`physicskit.statphys.core`.

- :mod:`physicskit.statphys.chapters.ising_lattice` -- Ising, Potts, and XY lattice spin models.
- :mod:`physicskit.statphys.chapters.spin_glass` -- the Edwards-Anderson Ising spin glass and the
  infinite-range Sherrington-Kirkpatrick model.
- :mod:`physicskit.statphys.chapters.molecular_dynamics` -- Lennard-Jones gas and the H-theorem.
- :mod:`physicskit.statphys.chapters.random_walk` -- random walks, diffusion, and the CLT.
- :mod:`physicskit.statphys.chapters.langevin` -- Brownian motion, underdamped Langevin dynamics,
  the Einstein relation, and the Ornstein-Uhlenbeck process.
- :mod:`physicskit.statphys.chapters.percolation` -- site/bond percolation and cluster geometry.
- :mod:`physicskit.statphys.chapters.renormalization` -- Kadanoff block-spin coarse-graining.
- :mod:`physicskit.statphys.chapters.epsilon_expansion` -- the momentum-shell RG of the
  Landau-Ginzburg-Wilson model and the Wilson-Fisher fixed point to first order in epsilon.
- :mod:`physicskit.statphys.chapters.sandpile` -- the Bak-Tang-Wiesenfeld self-organized-critical sandpile.
- :mod:`physicskit.statphys.chapters.ehrenfest_urn` -- the Ehrenfest urn model of statistical irreversibility.
- :mod:`physicskit.statphys.chapters.kpz_growth` -- the Kardar-Parisi-Zhang universality class via
  Restricted Solid-On-Solid interface growth.
- :mod:`physicskit.statphys.chapters.nonequilibrium_work` -- Jarzynski's equality for a dragged
  harmonic trap.
- :mod:`physicskit.statphys.chapters.wang_landau` -- Wang-Landau flat-histogram sampling of the
  Ising density of states.
- :mod:`physicskit.statphys.chapters.path_integral` -- path-integral Monte Carlo for a quantum
  particle in a well.
- :mod:`physicskit.statphys.chapters.lieb_liniger` -- the Lieb-Liniger 1D Bose gas by Bethe ansatz,
  from the Bogoliubov regime to the Tonks-Girardeau limit.
"""

from physicskit.statphys.chapters.ehrenfest_urn import EhrenfestUrn
from physicskit.statphys.chapters.ising_lattice import Ising2D, PottsModel2D, XYModel2D
from physicskit.statphys.chapters.kpz_growth import KPZInterface
from physicskit.statphys.chapters.langevin import BrownianMotion, LangevinDynamics, OrnsteinUhlenbeck
from physicskit.statphys.chapters.molecular_dynamics import LennardJonesGas
from physicskit.statphys.chapters.nonequilibrium_work import JarzynskiHarmonicTrap
from physicskit.statphys.chapters.path_integral import PathIntegralParticle
from physicskit.statphys.chapters.percolation import Percolation2D
from physicskit.statphys.chapters.random_walk import RandomWalk
from physicskit.statphys.chapters.renormalization import BlockSpinRG
from physicskit.statphys.chapters.sandpile import BTWSandpile
from physicskit.statphys.chapters.spin_glass import EdwardsAndersonSpinGlass2D, SherringtonKirkpatrick
from physicskit.statphys.chapters.wang_landau import WangLandauIsing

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
]
