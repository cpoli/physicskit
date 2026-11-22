r"""
Predicting the Omega-minus from the decuplet's equal spacing
==============================================================

The spin-3/2 baryons known in 1962 filled nine places of an SU(3)
decuplet: the four :math:`\Delta`, three :math:`\Sigma^*` and two
:math:`\Xi^*`. Their masses rose by about 150 MeV per unit of
strangeness, so Gell-Mann predicted a tenth member at the triangle's
tip: a strangeness :math:`-3` baryon, :math:`sss` in the quark language
he and Zweig introduced in 1964, about 150 MeV above the :math:`\Xi^*`.
Too light to decay strongly, it would live long enough to leave a track.
In 1964 a bubble-chamber photograph at Brookhaven showed exactly that
particle, the :math:`\Omega^-` (Barnes et al.). This example computes the
prediction with :func:`~physicskit.particle.quark_model.decuplet_equal_spacing`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from physicskit.particle.quark_model import BARYON_DECUPLET, decuplet_equal_spacing, weight_diagram

rows = {0: ["Delta++", "Delta+", "Delta0", "Delta-"], -1: ["Sigma*+", "Sigma*0", "Sigma*-"], -2: ["Xi*0", "Xi*-"]}
masses = {S: np.mean([BARYON_DECUPLET[n].mass for n in names]) for S, names in rows.items()}
spacing, m_Omega = decuplet_equal_spacing(masses[0], masses[-1], masses[-2])
measured = BARYON_DECUPLET["Omega-"].mass
for S, m in masses.items():
    print(f"S = {S:+d}: mean mass {m:7.1f} MeV")
print(f"step per unit strangeness: {spacing:.1f} MeV")
print(f"predicted Omega-: {m_Omega:.1f} MeV, measured {measured:.2f} MeV ({(m_Omega / measured - 1) * 100:+.1f}%)")

# %%
# The decuplet triangle and its mass ladder
# ---------------------------------------------
w = weight_diagram("baryon_decuplet")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
for name, (I3, Y) in w.items():
    colour = "firebrick" if name == "Omega-" else "steelblue"
    ax1.scatter(I3, Y, s=90, color=colour)
    ax1.annotate(name, (I3, Y), textcoords="offset points", xytext=(6, 6), fontsize=8)
ax1.plot([-1.5, 1.5, 0, -1.5], [1, 1, -2, 1], color="0.7", zorder=0)
ax1.set_xlabel("$I_3$")
ax1.set_ylabel("hypercharge $Y$")
ax1.set_title("The decuplet: the $\\Omega^-$ completes the triangle")

S = np.array([0, -1, -2, -3])
ax2.plot(S[:3], [masses[s] for s in S[:3]], "o", color="steelblue", label="known in 1962")
ax2.plot(S, masses[0] - spacing * S, "--", color="0.5", label=f"equal spacing, {spacing:.0f} MeV")
ax2.plot(-3, m_Omega, "s", mfc="none", color="firebrick", ms=10, label="prediction")
ax2.plot(-3, measured, "*", color="firebrick", ms=12, label="Brookhaven 1964")
ax2.set_xlabel("strangeness $S$")
ax2.set_ylabel("mass [MeV]")
ax2.invert_xaxis()
ax2.legend(fontsize=8)
ax2.set_title("Mass grows by one step per strange quark")
fig.tight_layout()

plt.show()

# %%
# Check
# -----
# The step is about 150 MeV and the predicted Omega- lies within 1% of
# 1672.45 MeV, at the tip (I3 = 0, Y = -2) of the triangle.
assert 140 < spacing < 160
assert abs(m_Omega / 1672.45 - 1) < 0.01
assert w["Omega-"] == (0.0, -2.0)
