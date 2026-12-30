r"""
Bloch's spin waves: magnons and the T^(3/2) law
================================================

Bloch (1930) showed that the low-lying excitations of a Heisenberg
ferromagnet are not single flipped spins but spin waves, each lowering the
total spin by one, with dispersion
:math:`\hbar\omega = 4JS(1 - \cos ka) \approx 2JSa^2k^2`
(:func:`~physicskit.condensed.magnetism.magnon_dispersion`). Being bosons
with a quadratic dispersion, their thermal population reduces the
magnetization as :math:`T^{3/2}`,
:math:`\Delta M/M(0) = (0.0587/SQ)(k_BT/2JS)^{3/2}`
(:func:`~physicskit.condensed.magnetism.bloch_magnetization_deficit`), not
exponentially as the mean field predicts. A direct sum of Bose factors over
the simple-cubic Brillouin zone
(:func:`~physicskit.condensed.magnetism.spin_wave_magnetization_deficit`)
reproduces the law at low temperature.
"""

import matplotlib.pyplot as plt
import numpy as np

from physicskit.condensed.magnetism import (
    bloch_magnetization_deficit,
    curie_temperature,
    magnon_dispersion,
    spin_wave_magnetization_deficit,
    weiss_magnetization,
)

J, S, a = 1.0, 0.5, 1.0

# %%
# The magnon branch
# -----------------

k = np.linspace(-np.pi / a, np.pi / a, 300)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(k * a, magnon_dispersion(k, J, S, a), lw=2, label=r"$4JS(1 - \cos ka)$")
axes[0].plot(k * a, 2 * J * S * (k * a) ** 2, "k:", lw=1, label=r"$2JSa^2k^2$")
axes[0].set_ylim(0, 4.5)
axes[0].set_xlabel("ka")
axes[0].set_ylabel(r"$\hbar\omega / J$")
axes[0].set_title("Ferromagnetic magnon, along one cube axis")
axes[0].legend(fontsize=8)

# %%
# The magnetization deficit
# -------------------------
#
# Spin waves against the Weiss mean field, which leaves only an
# exponentially small deficit at low temperature.

T = np.linspace(0.005, 0.1, 12) * 2 * J * S
numeric = np.array([spin_wave_magnetization_deficit(t, J, S, n_k=64) for t in T])
Tc = curie_temperature(J, S, 6)
axes[1].plot(T / (2 * J * S), bloch_magnetization_deficit(T, J, S), lw=2, label=r"Bloch $T^{3/2}$ law")
axes[1].plot(T / (2 * J * S), numeric, "o", label="Brillouin-zone sum")
axes[1].plot(T / (2 * J * S), 1 - weiss_magnetization(T, J, S, 6), "k--", lw=1, label="Weiss mean field")
axes[1].set_xlabel(r"$k_BT / 2JS$")
axes[1].set_ylabel(r"$\Delta M / M(0)$")
axes[1].set_title("Simple-cubic ferromagnet, S = 1/2")
axes[1].legend(fontsize=8)
fig.tight_layout()

# %%
# Check
# -----
# Quadratic magnons 2JSa^2k^2, Kittel's coefficient 0.0587 (exactly
# zeta(3/2) / (8 pi^(3/2)) = 0.05864), the zone sum matching it to Dyson's
# T^(5/2) correction, and the exponentially small mean-field deficit.
assert abs(magnon_dispersion(1e-4, J, S, a) / 1e-8 - 2 * J * S * a**2) < 1e-6
t = 0.02 * 2 * J * S
assert abs(bloch_magnetization_deficit(t, J, S) / (0.0587 / S * 0.02**1.5) - 1) < 2e-3
assert abs(spin_wave_magnetization_deficit(t, J, S, n_k=80) / bloch_magnetization_deficit(t, J, S) - 1) < 5e-3
assert 1 - weiss_magnetization(T[3], J, S, 6) < 1e-10 < bloch_magnetization_deficit(T[3], J, S)
