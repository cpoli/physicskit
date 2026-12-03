from physicskit.classical.systems.chains import FPUTChain, HarmonicChain, SineGordonChain
from physicskit.classical.systems.hamiltonian import HenonHeilesSystem, PendulumSwarm, pendulum_action_angle
from physicskit.classical.systems.lagrangian import BeadOnRotatingHoop, CoupledOscillators, DoublePendulum
from physicskit.classical.systems.newtonian import DrivenDampedOscillator, KeplerSystem, ProjectileMotion
from physicskit.classical.systems.rotations import (
    EulerTop,
    HeavySymmetricTop,
    effective_potential_symmetric_top,
    find_theta_equilibrium,
    nutation_frequency,
    precession_frequency,
)
from physicskit.classical.systems.variational import (
    Cycloid,
    DescentPath,
    brachistochrone_curve,
    descent_time,
    minimize_descent_time,
)

__all__ = [
    "ProjectileMotion",
    "KeplerSystem",
    "DrivenDampedOscillator",
    "DoublePendulum",
    "BeadOnRotatingHoop",
    "CoupledOscillators",
    "HenonHeilesSystem",
    "PendulumSwarm",
    "pendulum_action_angle",
    "HarmonicChain",
    "FPUTChain",
    "SineGordonChain",
    "EulerTop",
    "HeavySymmetricTop",
    "effective_potential_symmetric_top",
    "find_theta_equilibrium",
    "nutation_frequency",
    "precession_frequency",
    "Cycloid",
    "DescentPath",
    "brachistochrone_curve",
    "descent_time",
    "minimize_descent_time",
]
