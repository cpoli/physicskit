r"""
Josephson's tunnelling supercurrent: the RCSJ junction and the SQUID
=====================================================================

Josephson (1962) predicted that Cooper pairs tunnel between two
superconductors with a current :math:`I = I_c\sin\varphi`, set by the
difference of their phases, while a voltage makes the phase wind at
:math:`\dot\varphi = 2eV/\hbar`. Shunting the junction by its resistance
and capacitance (Stewart and McCumber, 1968) turns it into a damped
pendulum driven by the bias current,
:math:`\beta_c\ddot\varphi + \dot\varphi + \sin\varphi = I/I_c`
(:func:`~physicskit.condensed.josephson.rcsj_trajectory`). Below
:math:`I_c` the phase stands still and no voltage appears; above it the
phase runs and the overdamped junction shows :math:`\langle V\rangle = I_cR\sqrt{(I/I_c)^2 - 1}`
(:func:`~physicskit.condensed.josephson.rcsj_iv_curve`), while a
capacitive one (:math:`\beta_c > 1`) is hysteretic. Two junctions in a
loop form a dc SQUID whose critical current oscillates with the enclosed
flux in units of :math:`\Phi_0 = h/2e`
(:func:`~physicskit.condensed.josephson.squid_critical_current`;
Jaklevic et al., 1964).
"""

import matplotlib.pyplot as plt
import numpy as np

from physicskit.condensed.josephson import FLUX_QUANTUM, rcsj_iv_curve, rcsj_trajectory, squid_critical_current

# %%
# Phase dynamics: locked below I_c, running above
# ------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for i in [0.8, 1.05, 1.5]:
    t, phi, v = rcsj_trajectory(i, beta_c=0.0, dt=0.02, n_steps=3000)
    axes[0].plot(t, v, lw=1.5, label=f"$I/I_c$ = {i}")
axes[0].set_xlabel(r"time ($\hbar / 2eRI_c$)")
axes[0].set_ylabel(r"$V / I_cR = \dot\varphi$")
axes[0].set_title("Overdamped junction: voltage pulses at each phase slip")
axes[0].legend(fontsize=8)

# %%
# I-V curves and hysteresis
# -------------------------
#
# The current is swept up and back down; the state carries over, as in the
# laboratory.

i_up = np.linspace(0.0, 2.0, 41)
v_od = rcsj_iv_curve(i_up, beta_c=0.0)
beta_c = 10.0
v_up = rcsj_iv_curve(i_up, beta_c=beta_c)
v_down = rcsj_iv_curve(i_up[::-1], beta_c=beta_c)[::-1]
axes[1].plot(v_od, i_up, lw=2, label=r"$\beta_c = 0$")
axes[1].plot(np.sqrt(np.clip(i_up**2 - 1, 0, None)), i_up, "k:", lw=1, label=r"$\sqrt{i^2 - 1}$")
axes[1].plot(v_up, i_up, "C1-", lw=2, label=rf"$\beta_c = {beta_c:g}$, sweep up")
axes[1].plot(v_down, i_up, "C1--", lw=2, label=rf"$\beta_c = {beta_c:g}$, sweep down")
axes[1].set_xlabel(r"$\langle V\rangle / I_cR$")
axes[1].set_ylabel(r"$I / I_c$")
axes[1].set_title("RCSJ current-voltage curves")
axes[1].legend(fontsize=8)
fig.tight_layout()

# %%
# The dc SQUID
# ------------

flux = np.linspace(-2, 2, 500)
fig2, ax2 = plt.subplots(figsize=(7, 4.5))
for alpha in [0.0, 0.3]:
    ax2.plot(flux, squid_critical_current(flux, asymmetry=alpha), lw=2, label=rf"asymmetry $\alpha$ = {alpha}")
ax2.set_xlabel(r"$\Phi / \Phi_0$")
ax2.set_ylabel(r"$I_{max} / I_c$")
ax2.set_title(rf"dc SQUID, $\Phi_0 = h/2e = {FLUX_QUANTUM:.4e}$ Wb")
ax2.legend(fontsize=8)
fig2.tight_layout()

# %%
# Check
# -----
# Phi_0 = 2.0678e-15 Wb; no voltage below I_c; v = sqrt(i^2 - 1) above it
# for beta_c = 0; the beta_c = 10 junction is hysteretic and ohmic at high
# bias; the SQUID modulates with period Phi_0, vanishing at Phi_0 / 2.
assert abs(FLUX_QUANTUM / 2.067833848e-15 - 1) < 1e-9
assert np.all(np.abs(v_od[i_up < 0.95]) < 1e-6)
above = i_up > 1.1
np.testing.assert_allclose(v_od[above], np.sqrt(i_up[above] ** 2 - 1), rtol=5e-3)
mid = (i_up > 0.6) & (i_up < 0.95)
assert np.all(v_up[mid] < 1e-4) and np.all(v_down[mid] > 0.5 * i_up[mid])
assert abs(v_down[-1] / i_up[-1] - 1) < 0.05
np.testing.assert_allclose(squid_critical_current(flux + 1), squid_critical_current(flux), atol=1e-12)
assert squid_critical_current(0.5) < 1e-12
