r"""
Berry's spectral rigidity: the ramp and plateau of the form factor
==================================================================

The spectral form factor is the Fourier transform of the two-level
correlation of a spectrum unfolded to unit mean spacing,

.. math::

    K(\tau) = \frac1N\Big\langle\Big|\sum_n e^{-2\pi i E_n\tau}\Big|^2\Big\rangle,

with time :math:`\tau` in units of the Heisenberg time
:math:`t_H = 2\pi\hbar/\Delta`. Through Gutzwiller's trace formula it is a
double sum over pairs of periodic orbits. Berry kept only the pairs of an
orbit with itself (and with its time reverse), and the Hannay-Ozorio de
Almeida sum rule then gives a linear ramp,

.. math::

    K(\tau) \approx \frac{2}{\beta}\,\tau, \qquad \tau \ll 1,

the random-matrix result at short times. At :math:`\tau = 1` the
discreteness of the spectrum takes over and :math:`K` saturates at the
plateau 1. Integrable systems, with Poisson levels, have the plateau from
the start. This example measures :math:`K` for the GUE, GOE and Poisson
levels against the exact random-matrix forms, then for the many-body
Sachdev-Ye-Kitaev Hamiltonian, which has no random-matrix structure but
still shows the ramp and the plateau.
"""

import itertools
import math

import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse

from physicskit.rmt.ensembles.gaussian import GOE, GUE
from physicskit.rmt.ensembles.poisson import PoissonEnsemble
from physicskit.rmt.ensembles.syk import majorana_operators
from physicskit.rmt.stats import semicircle_cdf, spectral_form_factor, spectral_form_factor_theory

N = 200
N_SAMPLES = 2000
tau = np.linspace(0.02, 2.0, 100)


def smooth(K, width=5):
    """Running mean over neighbouring times: K does not self-average."""
    kernel = np.ones(width) / width
    return np.convolve(K, kernel, mode="same")


# %%
# Gaussian ensembles and Poisson levels
# -------------------------------------
# The Gaussian spectra are unfolded exactly with the semicircle CDF,
# :math:`E_n \to N F(E_n)`.
K = {}
for name, cls in [("GUE", GUE), ("GOE", GOE)]:
    levels = N * semicircle_cdf(cls(N, seed=2026).sample(N_SAMPLES).rescaled)
    K[name] = spectral_form_factor(levels, tau, connected=True)
K["Poisson"] = spectral_form_factor(PoissonEnsemble(N, seed=2026).sample(N_SAMPLES).eigenvalues, tau, connected=True)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
ax = axes[0]
for (name, beta), colour in zip([("GUE", 2), ("GOE", 1), ("Poisson", 0)], ["C0", "C1", "C2"]):
    ax.plot(tau, K[name], ".", ms=3, color=colour, alpha=0.6)
    ax.plot(tau, spectral_form_factor_theory(tau, beta), "-", color=colour, label=f"{name}")
for beta, colour in [(2, "C0"), (1, "C1")]:
    short = tau < 0.6
    ax.plot(tau[short], 2 * tau[short] / beta, "--", color=colour, lw=1)
ax.plot([], [], "k--", lw=1, label=r"Berry: $2\tau/\beta$")
ax.set_xlabel(r"$\tau = t / t_H$")
ax.set_ylabel(r"$K(\tau)$")
ax.set_ylim(0, 1.4)
ax.set_title(f"N = {N}, {N_SAMPLES} realizations")
ax.legend(loc="lower right")

# %%
# The SYK model
# -------------
# :math:`N_M = 14` Majorana fermions with random four-body couplings. For
# :math:`N_M \equiv 6 \pmod 8` the two fermion-parity sectors carry the
# same spectrum, each in the GUE class, so one level of every degenerate
# pair is kept: 64 levels per realization. The product of four Majorana
# operators is fixed, and only the couplings are random, so the
# Hamiltonian is assembled as one sparse matrix-vector product. The levels
# are unfolded with the ensemble-averaged counting function.
N_M, Q = 14, 4
gammas = majorana_operators(N_M)
dim = gammas[0].shape[0]
terms = []
for idx in itertools.combinations(range(N_M), Q):
    P = gammas[idx[0]] @ gammas[idx[1]] @ gammas[idx[2]] @ gammas[idx[3]]
    terms.append(sparse.csr_matrix(P).reshape(1, dim * dim))
basis = (1j ** (Q // 2)) * sparse.vstack(terms).T.tocsr()

rng = np.random.default_rng(2026)
std = math.sqrt(math.factorial(Q - 1) / N_M ** (Q - 1))
spectra = []
for _ in range(1500):
    H = (basis @ rng.normal(0.0, std, basis.shape[1])).reshape(dim, dim)
    spectra.append(np.linalg.eigvalsh(H))
spectra = np.array(spectra)
degeneracy = np.max(np.abs(spectra[:, 0::2] - spectra[:, 1::2]))
E_syk = spectra[:, 0::2]
M = E_syk.shape[1]
pooled = np.sort(E_syk.ravel())
unfolded = M * np.interp(E_syk, pooled, (np.arange(pooled.size) + 0.5) / pooled.size)
tau_syk = np.linspace(0.02, 3.0, 150)
K_syk = spectral_form_factor(unfolded, tau_syk, connected=True)

ax = axes[1]
ax.plot(tau_syk, K_syk, ".", ms=3, color="C3", alpha=0.5, label=f"SYK, {M} levels")
ax.plot(tau_syk, smooth(K_syk), "-", color="C3", lw=1.2, label="running mean")
ax.plot(tau_syk, spectral_form_factor_theory(tau_syk, 2), "k--", lw=1, label=r"GUE $\min(\tau, 1)$")
ax.set_xlabel(r"$\tau = t / t_H$")
ax.set_ylabel(r"$K(\tau)$")
ax.set_ylim(0, 1.4)
ax.set_title(r"SYK, $N_M = 14$, $q = 4$: ramp and plateau")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()

ramp = (tau_syk > 0.1) & (tau_syk < 0.8)
slope = np.polyfit(tau_syk[ramp], K_syk[ramp], 1)[0]
plateau = K_syk[tau_syk > 1.3].mean()
print(f"SYK ramp slope {slope:.3f}, plateau {plateau:.3f}")

# %%
# Check
# -----
# The measured form factors follow the closed forms: :math:`K = \tau` up to
# the Heisenberg time and 1 after it for the GUE,
# :math:`2\tau - \tau\ln(1 + 2\tau)` below it for the GOE, and 1 for Poisson
# levels; the SYK spectrum has a unit-slope ramp and a plateau at 1.
gue_resid = smooth(K["GUE"] - np.minimum(tau, 1))[3:-3]
assert np.max(np.abs(gue_resid)) < 0.05
below = tau < 1
assert np.max(np.abs(smooth(K["GOE"] - (2 * tau - tau * np.log1p(2 * tau)))[3:-3][below[3:-3]])) < 0.05
assert abs(K["Poisson"][tau > 0.2].mean() - 1) < 0.02
assert degeneracy < 1e-10
assert abs(slope - 1) < 0.15
assert abs(plateau - 1) < 0.05
