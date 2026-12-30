"""The nuclear names that moved to physicskit.nuclear stay importable from
physicskit.particle and its submodules, as the very same objects."""

import pytest

import physicskit.nuclear as nuclear
import physicskit.particle as particle
from physicskit.particle import decays, scattering, visualizers
from physicskit.particle import nuclear as particle_nuclear

_MOVED_FROM_PARTICLE = [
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
    "decay_constant",
    "half_life",
    "radioactive_decay_number",
    "activity",
    "bateman_decay_chain",
    "rutherford_dsigma_domega",
    "impact_parameter",
    "plot_decay_chain",
    "animate_decay_chain_bars",
]


@pytest.mark.parametrize("name", _MOVED_FROM_PARTICLE)
def test_particle_package_reexports_the_nuclear_object(name):
    assert getattr(particle, name) is getattr(nuclear, name)


@pytest.mark.parametrize(
    ("module", "names"),
    [
        (particle_nuclear, _MOVED_FROM_PARTICLE[:10] + ["HBARC", "E2", "M_NUCLEON", "M_ALPHA", "AMU"]),
        (decays, ["decay_constant", "half_life", "radioactive_decay_number", "activity", "bateman_decay_chain"]),
        (scattering, ["rutherford_dsigma_domega", "impact_parameter", "ALPHA_FS"]),
        (visualizers, ["plot_decay_chain", "animate_decay_chain_bars"]),
    ],
)
def test_old_submodules_reexport_the_nuclear_objects(module, names):
    for name in names:
        assert getattr(module, name) is getattr(nuclear, name)
