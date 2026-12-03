r"""
Mössbauer: recoil-free emission of gamma rays
================================================

A free nucleus that emits a gamma ray of energy :math:`E_\gamma` recoils
with :math:`E_R=E_\gamma^2/2Mc^2`. For the 129 keV line of
:sup:`191`\ Ir that is about 0.05 eV, some ten thousand natural line widths,
so a second nucleus cannot absorb the photon resonantly. In 1958
Mössbauer, working on iridium near 88 K, found that resonant absorption
*grew* as he cooled the source. In a crystal, a fraction :math:`f` of
emissions leaves the lattice in the same phonon state, and the whole
crystal takes up the recoil. For a Debye solid, Lamb's result for neutron
capture (1939) gives this fraction:

.. math::  f=\exp\!\left\{-\frac{6E_R}{k_B\Theta_D}\left[\frac14+
   \left(\frac{T}{\Theta_D}\right)^2\int_0^{\Theta_D/T}\frac{x\,dx}{e^x-1}\right]\right\}.

This is the Debye-Waller factor :math:`e^{-k^2\langle x^2\rangle}`, which
falls with temperature as the zero-point and thermal motion grow. This
example plots :func:`~physicskit.nuclear.gamma.mossbauer_fraction` for
Mössbauer's :sup:`191`\ Ir and for the 14.4 keV line of :sup:`57`\ Fe,
which later became the workhorse of Mössbauer spectroscopy.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from physicskit.nuclear.gamma import K_B_MEV, gamma_recoil_energy, mossbauer_fraction

SOURCES = {
    r"$^{191}$Ir, 129 keV ($\Theta_D$ = 420 K)": (0.12916, 191, 420.0, "firebrick"),
    r"$^{57}$Fe, 14.4 keV ($\Theta_D$ = 470 K)": (14.4125e-3, 57, 470.0, "steelblue"),
}
T = np.linspace(0.0, 600.0, 121)

# %%
# Recoil energy against line width
# ------------------------------------
E_Ir, A_Ir, th_Ir, _ = SOURCES[r"$^{191}$Ir, 129 keV ($\Theta_D$ = 420 K)"]
ER_Ir = gamma_recoil_energy(E_Ir, A_Ir)
Gamma_Ir = 6.582e-22 / (0.13e-9 / np.log(2))  # hbar / tau for t_1/2 of about 0.13 ns (approximate)
print(f"191Ir: E_R = {ER_Ir * 1e6:.3f} eV, natural width = {Gamma_Ir * 1e6:.1e} eV, ratio = {ER_Ir / Gamma_Ir:.0e}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3))
for label, (E, A, th, color) in SOURCES.items():
    f = mossbauer_fraction(E, A, th, T)
    ax1.plot(T, f, color=color, label=label)
    ER = gamma_recoil_energy(E, A)
    ax2.plot(T, -np.log(f), color=color, label=label)
    ax2.plot(T, 6 * ER * T / (K_B_MEV * th**2), color=color, ls=":", lw=1)
    print(f"{label}: f(0 K) = {f[0]:.3f}, f(88 K) = {mossbauer_fraction(E, A, th, 88.0):.3f}, f(300 K) = {mossbauer_fraction(E, A, th, 300.0):.3f}")

ax1.axvline(88.0, color="0.6", ls="--", lw=0.8)
ax1.text(92, 0.5, "Mössbauer's\n88 K", fontsize=8, color="0.4")
ax1.set_xlabel("T [K]")
ax1.set_ylabel("recoil-free fraction f")
ax1.set_title("Lamb-Mössbauer factor of a Debye solid")
ax1.legend(fontsize=8)
ax2.set_xlabel("T [K]")
ax2.set_ylabel(r"$-\ln f = k^2\langle x^2\rangle$")
ax2.set_title(r"Debye-Waller exponent (dotted: classical $6E_RT/k_B\Theta_D^2$)")
ax2.legend(fontsize=8)
fig.tight_layout()

plt.show()

# %%
# Check
# -----
# f(0) = exp(-3 E_R / 2 k Theta_D), f falls monotonically with T, the
# exponent approaches the classical line at high T, and iron keeps about
# 80% recoil-free emission at room temperature.
for E, A, th, _ in SOURCES.values():
    ER = gamma_recoil_energy(E, A)
    f = mossbauer_fraction(E, A, th, T)
    assert abs(f[0] - np.exp(-1.5 * ER / (K_B_MEV * th))) < 1e-12
    assert np.all(np.diff(f) < 0)
    T_hot = 20 * th
    assert abs(-np.log(mossbauer_fraction(E, A, th, T_hot)) / (6 * ER / (K_B_MEV * th) * (T_hot / th + th / (36 * T_hot))) - 1) < 1e-4
assert 0.78 < mossbauer_fraction(14.4125e-3, 57, 470.0, 300.0) < 0.85
assert ER_Ir / Gamma_Ir > 1e3
