r"""Constants for nuclear physics in MeV and fm.

Nuclear energies are quoted in MeV and lengths in fm (:math:`10^{-15}` m),
so :math:`\hbar c` and :math:`e^2/4\pi\varepsilon_0` are the two numbers that
connect them. Values are CODATA 2018 / PDG.
"""

from __future__ import annotations

__all__ = ["ALPHA_FS", "HBARC", "E2", "M_NUCLEON", "M_PROTON", "M_NEUTRON", "M_ALPHA", "M_PION", "AMU", "M_ELECTRON"]

ALPHA_FS = 1 / 137.035999084
"""float: The fine-structure constant, :math:`\\alpha\\approx1/137.036`."""
HBARC = 197.3269804
"""float: :math:`\\hbar c` in MeV fm."""
E2 = ALPHA_FS * HBARC
"""float: :math:`e^2/4\\pi\\varepsilon_0 = \\alpha\\hbar c` in MeV fm (1.44)."""
M_NUCLEON = 938.919
"""float: Mean nucleon mass in MeV."""
M_PROTON = 938.27208816
"""float: Proton mass in MeV."""
M_NEUTRON = 939.56542052
"""float: Neutron mass in MeV."""
M_ALPHA = 3727.379
"""float: Alpha-particle mass in MeV."""
M_PION = 139.57039
"""float: Charged-pion mass in MeV."""
AMU = 931.494
"""float: Atomic mass unit in MeV."""
M_ELECTRON = 0.51099895
"""float: Electron mass in MeV."""
_C_FM_PER_S = 2.99792458e23
