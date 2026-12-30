Breakthroughs in Fluid Dynamics
=================================


.. include:: /_generated/nav/fluids.rst

.. epigraph::

   "The internal motion of water assumes one or other of two broadly
   distinguishable forms -- either the elements of the fluid follow one
   another along lines of motion which lead in the most direct manner to
   their destination, or they eddy about in sinuous paths the most
   indirect possible." -- Osborne Reynolds, *An Experimental Investigation
   of the Circumstances which Determine whether the Motion of Water shall
   be Direct or Sinuous*, 1883

From Daniel Bernoulli's pressure-speed trade-off to Kolmogorov's universal
law for the turbulent energy cascade, the physics behind
:mod:`physicskit.fluids` spans nearly three centuries of learning to
describe motion that never stops rearranging itself. Every stop below has a
pointer to the corresponding implementation in this package, so the theory
and the code stay next to each other rather than in separate documents.

.. contents:: Timeline
   :local:
   :depth: 1

1738 -- Bernoulli's Principle
------------------------------

In *Hydrodynamica*, Daniel Bernoulli related a fluid's pressure to its
speed along a streamline: where the flow speeds up, pressure must drop, and
vice versa, so that the sum of pressure, kinetic, and potential energy per
unit volume stays constant. It is the single most quoted result in fluid
mechanics -- and, applied naively outside its assumptions (steady,
incompressible, inviscid, along one streamline), also the most commonly
*mis*-quoted -- but within those assumptions it is exact, and it underlies
every pressure calculation in this package's inviscid-flow tools.

.. math::

   p + \tfrac{1}{2}\rho|\mathbf{u}|^2 + \rho g z = \text{const. along a streamline}

*Implementation:* :func:`physicskit.fluids.systems.potential_flow.pressure_coefficient`
implements exactly this trade-off as the dimensionless pressure coefficient
:math:`C_p = 1 - |\mathbf{u}|^2/U_\infty^2`, used throughout the potential-flow
tools (e.g. :func:`~physicskit.fluids.systems.potential_flow.flow_past_cylinder`)
to turn a computed velocity field into a pressure distribution.

*References:* D. Bernoulli, *Hydrodynamica, sive de viribus et motibus
fluidorum commentarii* (Dulsecker, Strasbourg, 1738).

.. minigallery:: ../../examples/fluids/potential_flow/plot_bernoulli_principle.py

1752 -- D'Alembert's Paradox
------------------------------

Jean le Rond d'Alembert applied the equations of inviscid, irrotational
flow to steady motion past a closed body and found, to his own evident
discomfort, that the theory predicts exactly zero net drag on the body no
matter its shape -- a flatly unphysical result for anything moving through
a real fluid, which he presented to the Berlin Academy as an unresolved
paradox rather than a triumph. The gap between this prediction and
everyday experience persisted for a century and a half, until Prandtl's
boundary-layer theory below finally located the missing physics: drag is
generated in a viscous layer too thin for the inviscid theory to see at
all, not by the outer flow the theory does describe. Potential flow is not
wrong within its own assumptions, in other words -- it is simply silent
about the one region where viscosity, however small, always matters.

*Implementation:* :func:`physicskit.fluids.systems.potential_flow.flow_past_cylinder`
with its default ``circulation=0.0`` builds exactly the symmetric, inviscid
flow d'Alembert's paradox describes; integrating the resulting surface
pressure (:func:`~physicskit.fluids.systems.potential_flow.pressure_coefficient`)
all the way around the cylinder gives exactly zero net force along the
free-stream direction, however finely the integral is resolved -- the
viscosity that would break that symmetry is simply absent from the
calculation, and only reappears in this package's
:mod:`~physicskit.fluids.systems.viscous_flow` tools below.

*References:* J. le Rond d'Alembert, *Essai d'une nouvelle théorie de la
résistance des fluides* (David, Paris, 1752).

.. minigallery:: ../../examples/fluids/potential_flow/plot_dalembert_paradox.py

1757 -- Euler's Equations of Fluid Motion
--------------------------------------------

Leonhard Euler derived the equations of motion for an idealized fluid with
no internal friction, applying Newton's second law to an infinitesimal
fluid parcel under pressure and body forces alone. Euler's equations were
the first general mathematical description of fluid flow and remain exact
wherever viscosity is genuinely negligible -- the regime this package's
:mod:`~physicskit.fluids.systems.potential_flow` and (for supersonic
flow) :mod:`~physicskit.fluids.systems.compressible_flow` tools work in.

*Implementation:* :mod:`physicskit.fluids.systems.potential_flow` builds
solutions of the incompressible, irrotational limit of Euler's equations by
superposition; :mod:`physicskit.fluids.systems.compressible_flow` solves
the compressible 1D form directly, discontinuities included.

*References:* L. Euler, "Principes généraux du mouvement des fluides,"
Mémoires de l'Académie des Sciences de Berlin 11 (1757), 274-315.

.. minigallery:: ../../examples/fluids/potential_flow/plot_source_sink_doublet.py

1807 -- 1822 -- Fourier's Heat Equation
---------------------------------------

Joseph Fourier presented his theory of heat conduction to the Paris
Academy in 1807 and published it in full as *Théorie analytique de la
chaleur* in 1822. He derived the heat equation,

.. math::

   \frac{\partial u}{\partial t} = \alpha\,\nabla^2 u,

from a local law, that heat flows down the temperature gradient at a rate
proportional to it (Fourier's law), together with conservation of energy.
To solve it he expanded the initial temperature in sines and cosines. Each
mode decays independently as :math:`e^{-\alpha k^2 t}`, so fine detail
disappears first and every temperature profile smooths toward equilibrium.
Lagrange and Laplace objected that a discontinuous function could not be a
sum of smooth sines. Settling that objection took most of the nineteenth
century and produced the modern notions of function, convergence, and
integral. The same equation governs momentum diffusion in the viscous term
of the Navier-Stokes equations below, the spreading of a dye, and, as
Einstein showed in 1905, the probability density of a Brownian particle.

*Implementation:* :func:`physicskit.fluids.systems.heat_equation.heat_equation`
solves the heat equation on 1D-3D grids with the explicit FTCS scheme (with
its stability bound enforced) or with Crank-Nicolson;
:func:`~physicskit.fluids.systems.heat_equation.heat_equation_spectral` is
Fourier's own mode-by-mode solution on a periodic domain; and
:func:`~physicskit.fluids.systems.heat_equation.gaussian_heat_solution` is
the closed-form spreading Gaussian the solvers are checked against.

*References:* J. Fourier, *Théorie analytique de la chaleur* (Firmin
Didot, Paris, 1822); J. Crank and P. Nicolson, "A practical method for
numerical evaluation of solutions of partial differential equations of the
heat-conduction type," Proc. Camb. Phil. Soc. 43, 50-67 (1947).

.. minigallery:: ../../examples/fluids/continuum_mechanics/plot_fourier_heat_equation.py

1822 -- 1845 -- The Navier-Stokes Equations
-----------------------------------------------

Claude-Louis Navier (1822) and George Gabriel Stokes (1845) independently
arrived at the equations governing a viscous fluid by adding an internal
friction (viscous stress) term to Euler's equations,
:math:`\partial_t\mathbf{u} + (\mathbf{u}\cdot\nabla)\mathbf{u} =
-\nabla p/\rho + \nu\nabla^2\mathbf{u}`. Navier's paper was read before the
Academy in 1822 but not actually published, in the Mémoires, until 1827;
and Adhémar Barré de Saint-Venant independently derived the same
viscous-flow equations in 1843, two years ahead of Stokes's 1845 paper,
though it is Navier and Stokes whose names endure. More than a century and
a half later, the existence and smoothness of general solutions to the
Navier-Stokes equations in three dimensions remains unproven -- one of the
seven Clay Millennium Prize problems -- yet they remain the working
equations of essentially all of fluid dynamics, from weather forecasting to
aircraft design. This content previously lived in
:doc:`/history/fields_breakthroughs` under :mod:`physicskit.fields`; the
solver itself has since moved to this package as its general-purpose
incompressible-flow workhorse.

*Implementation:* :class:`physicskit.fluids.systems.navier_stokes.NavierStokes2D`
solves the equivalent vorticity-transport form of exactly this equation in
two dimensions, pseudo-spectrally on a doubly periodic domain, built on the
shared grid and time-stepping machinery in :mod:`physicskit.fluids.core`.

*References:* C. L. M. H. Navier, "Mémoire sur les lois du mouvement des
fluides," Mémoires de l'Académie Royale des Sciences de l'Institut de
France 6 (1827), 389-440 (read before the Academy in 1822); A. J. C. Barré
de Saint-Venant, Comptes Rendus 17 (1843), 1240-1243; G. G. Stokes, "On the
Theories of the Internal Friction of Fluids in Motion...," Trans.
Cambridge Phil. Soc. 8 (1845), 287-319.

.. minigallery:: ../../examples/fluids/navier_stokes/plot_decaying_vortex_patch.py

1841 -- Airy's Theory of Water Waves
------------------------------------

George Biddell Airy, the Astronomer Royal, wrote the first complete linear
theory of surface waves on water of arbitrary depth in his long article
"Tides and Waves." Treating the flow beneath a small-amplitude wave
:math:`\eta = a\cos(kx - \omega t)` as irrotational, with the pressure
fixed at the free surface and no flow through the bed at depth :math:`h`,
he found that each wavelength travels at its own speed:

.. math::

   \omega^2 = g k \tanh(k h), \qquad
   \omega^2 = \left(g k + \frac{\sigma k^3}{\rho}\right)\tanh(k h)

the second form with the surface tension :math:`\sigma` that Kelvin added
in 1871 for ripples. Long waves all move at :math:`\sqrt{gh}`, the speed of
Saint-Venant's later shallow-water equations, while deep-water waves are
dispersive with :math:`c = \sqrt{g/k}`. Stokes (1876) and Rayleigh (1877)
then explained why a group of such waves moves at only half the speed of
its crests: energy travels at the group velocity
:math:`c_g = d\omega/dk`. Between gravity and capillary waves the phase
speed has a minimum, :math:`(4g\sigma/\rho)^{1/4} = 23.1` cm/s at a
wavelength of 1.71 cm on clean water.

*Implementation:* :func:`physicskit.fluids.systems.water_waves.water_wave_dispersion`,
:func:`~physicskit.fluids.systems.water_waves.phase_velocity` and
:func:`~physicskit.fluids.systems.water_waves.group_velocity` evaluate the
dispersion relation at any depth and surface tension;
:func:`~physicskit.fluids.systems.water_waves.capillary_gravity_minimum`
gives the slowest ripple; and
:func:`~physicskit.fluids.systems.water_waves.linear_wave_evolution`
evolves a surface profile mode by mode, so a packet can be watched moving
at :math:`c_g` and spreading.

*References:* G. B. Airy, "Tides and Waves," *Encyclopaedia
Metropolitana*, vol. 5 (1841), 241-396; H. Lamb, *Hydrodynamics*, 6th ed.
(Cambridge, 1932), arts. 228, 236 and 267; J. Lighthill, *Waves in Fluids*
(Cambridge, 1978), ch. 3.

.. minigallery:: ../../examples/fluids/water_waves/plot_airy_water_wave_dispersion.py

1851 -- Stokes' Law
------------------------

George Gabriel Stokes, the same year he began the viscous-fluid work that
would culminate in the Navier-Stokes equations above, solved a much more
specific problem exactly: steady, slow flow past a rigid sphere. At low
enough Reynolds number that the nonlinear advection term is negligible
next to viscous diffusion -- the "creeping flow" limit -- the equations
reduce to the linear Stokes equations, :math:`\mu\nabla^2\mathbf{u} =
\nabla p`, which Stokes solved in closed form for a sphere of radius
:math:`R` moving at speed :math:`v` through a fluid of viscosity
:math:`\mu`, giving a drag force

.. math::

   F_D = 6\pi\mu R v

directly proportional to the sphere's radius and speed, with no
dependence on the fluid's density at all -- inertia has dropped out of
the problem entirely. Stokes' law underlies Robert Millikan's oil-drop
experiment -- begun in 1909 but not published as the landmark measurement
of the electron's charge until 1910, and refined further in 1913 -- the
terminal velocity of sedimenting particles and raindrops, and (via the
closely related Stokes-Einstein relation above) Einstein's own 1905
treatment of Brownian motion.

*Implementation:* :func:`physicskit.fluids.systems.viscous_flow.stokes_drag`
implements exactly this closed-form drag law.

*References:* G. G. Stokes, "On the Effect of the Internal Friction of
Fluids on the Motion of Pendulums," Trans. Cambridge Phil. Soc. 9 (1851),
8-106; R. A. Millikan, "The Isolation of an Ion, a Precision Measurement of
its Charge, and the Correction of Stokes's Law," Science 32 (1910),
436-448; R. A. Millikan, "On the Elementary Electrical Charge and the
Avogadro Constant," Phys. Rev. 2 (1913), 109-143.

.. minigallery:: ../../examples/fluids/viscous_flow/plot_stokes_drag.py

1868 -- 1871 -- The Kelvin-Helmholtz Instability
----------------------------------------------------

Hermann von Helmholtz (1868) and Lord Kelvin (1871) showed that any
interface separating two fluid layers sliding past each other is
unconditionally unstable to small ripples: the shear itself supplies the
energy to grow the perturbation, with no threshold velocity required.
Kelvin-Helmholtz instability is now recognized throughout nature and
engineering -- from billow clouds and the flapping edge of a flag to the
turbulent mixing layer behind a jet engine -- as the generic mechanism by
which a thin shear layer rolls itself up into a row of discrete vortices.
This content, too, previously lived in :doc:`/history/fields_breakthroughs`.

*Implementation:* :func:`physicskit.fluids.systems.instabilities.kelvin_helmholtz_ic`
seeds exactly this thin, rippled shear layer;
:func:`~physicskit.fluids.systems.instabilities.kelvin_helmholtz_growth_rate`
gives the vortex-sheet linear growth-rate law; and
:class:`~physicskit.fluids.systems.navier_stokes.NavierStokes2D` evolves the
seeded layer through the roll-up into discrete vortex cores, via the
dedicated :func:`~physicskit.fluids.systems.instabilities.simulate_kelvin_helmholtz`
wrapper built on the same pseudo-spectral vorticity-streamfunction engine.
:func:`physicskit.fluids.visualizers.flow_fields.animate_kelvin_helmholtz`
animates that roll-up directly, redrawing the vorticity field frame by
frame from a single smooth ripple to the fully separated "cat's eye"
vortex row. See it in
:doc:`/api/gallery/fluids/instabilities/plot_kelvin_helmholtz`.

*References:* H. Helmholtz, "Über discontinuirliche Flüssigkeitsbewegungen,"
Monatsberichte der Königlichen Preussischen Akademie der Wissenschaften zu
Berlin 23 (1868), 215-228; W. Thomson (Lord Kelvin), "Hydrokinetic
solutions and observations," Phil. Mag. Ser. 4, 42(281) (1871), 362-377.

.. minigallery:: ../../examples/fluids/instabilities/plot_kelvin_helmholtz.py

1871 -- The Saint-Venant Shallow-Water Equations
------------------------------------------------

Adhémar Barré de Saint-Venant derived the equations of unsteady flow in
rivers and canals by assuming that the depth :math:`h` is small compared
with the horizontal scale, so that the pressure is hydrostatic and the
velocity :math:`u` can be averaged over the depth:

.. math::

   \partial_t h + \partial_x(hu) = 0, \qquad
   \partial_t(hu) + \partial_x\left(hu^2 + \tfrac12 gh^2\right) = 0.

The system is hyperbolic, with long waves travelling at
:math:`\sqrt{gh}`, and mathematically identical to 1D gas dynamics with
:math:`\gamma = 2`, so steep waves break into bores just as compression
waves steepen into shocks. Its Riemann problem is the dam break: August
Ritter (1892) solved the release of a reservoir onto a dry bed, where a
rarefaction fan leaves exactly :math:`4h_L/9` of water at the dam site and
the wet front runs at :math:`2\sqrt{gh_L}`, and J. J. Stoker (1957) added
the bore that forms over a wet bed. The same equations, with Coriolis and
bottom-slope terms, model tides, storm surges, tsunamis and the large-scale
atmosphere.

*Implementation:* :func:`physicskit.fluids.systems.shallow_water.shallow_water_1d`
solves the equations with a second-order finite-volume HLL scheme that
handles dry cells, and
:func:`~physicskit.fluids.systems.shallow_water.dam_break_exact` gives the
Ritter and Stoker solutions it is checked against.

*References:* A. J. C. Barré de Saint-Venant, *C. R. Acad. Sci. Paris*
**73**, 147-154 and 237-240 (1871); A. Ritter, *Z. Ver. Dtsch. Ing.*
**36**, 947-954 (1892); J. J. Stoker, *Water Waves* (Interscience, 1957),
ch. 10.

.. minigallery:: ../../examples/fluids/shallow_water/plot_saint_venant_dam_break.py

1883 -- Reynolds' Pipe-Flow Experiments
-------------------------------------------

Osborne Reynolds injected a thread of dye into water flowing through a
glass pipe and watched it stay a smooth, straight filament at low flow
rates but break up into chaotic swirls above a threshold -- the transition
from laminar to turbulent flow. Reynolds showed that the single
dimensionless ratio now named for him, :math:`Re = UL/\nu`, controls exactly
where that transition happens, regardless of the pipe's size or the
fluid's identity: the founding result of dimensional-similarity reasoning
in fluid mechanics, and the reason a scaled wind-tunnel model can predict
a full-size aircraft's behavior at all.

*Implementation:* :func:`physicskit.fluids.utils.dimensionless.reynolds_number`
computes exactly this ratio; nearly every other function in
:mod:`physicskit.fluids` is only valid in the Reynolds-number regime its
docstring specifies (Stokes' law at :math:`Re \ll 1`, potential flow's
irrotational assumption breaking down once boundary-layer separation sets
in at moderate-to-high :math:`Re`).

*References:* O. Reynolds, "An Experimental Investigation of the
Circumstances Which Determine Whether the Motion of Water Shall Be Direct
or Sinuous...," Phil. Trans. R. Soc. Lond. 174 (1883), 935-982.

.. minigallery:: ../../examples/fluids/viscous_flow/plot_reynolds_number_scaling.py

1887 -- Kelvin's Ship Wake
--------------------------

In a lecture "On Ship Waves," Lord Kelvin explained why the waves behind a
moving ship fill a wedge of the same angle whatever the ship's speed. A
point disturbance moving at :math:`U` over deep water radiates only those
waves that keep pace with it: a wave heading at angle :math:`\theta` to
the track must have :math:`c(k) = U\cos\theta`, so
:math:`k = g/(U^2\cos^2\theta)`. Summing them by Kelvin's own method of
stationary phase, the crests lie along

.. math::

   x = -\frac{\varphi U^2}{g}\cos\theta\,(1 + \sin^2\theta), \qquad
   y = \frac{\varphi U^2}{g}\cos^2\theta\,\sin\theta, \qquad
   \varphi = 2\pi n.

Transverse waves cross the track every :math:`2\pi U^2/g`, diverging
waves run along the arms, and the two families meet in cusps on the lines
:math:`|y/x| = 1/(2\sqrt 2)`. The wake's half-angle is therefore
:math:`\arcsin(1/3) = 19.47^\circ` for a duck, a canal boat or a liner,
since :math:`U` only sets the scale.

*Implementation:* :func:`physicskit.fluids.systems.water_waves.kelvin_wake`
returns the crest curves, the half-angle measured from them, the
transverse wavelength and the cusp direction :math:`\sin^2\theta = 1/3`.

*References:* W. Thomson (Lord Kelvin), "On ship waves," *Proc. Inst.
Mech. Eng.* **38**, 409-434 (1887); J. Lighthill, *Waves in Fluids*
(Cambridge, 1978), sec. 3.10.

.. minigallery:: ../../examples/fluids/water_waves/plot_kelvin_ship_wake.py

1900 -- 1916 -- Bénard Cells and Rayleigh's Convection Threshold
----------------------------------------------------------------

Henri Bénard heated thin layers of spermaceti from below in 1900 and saw
them organize into a regular pattern of hexagonal convection cells. Lord
Rayleigh (1916) explained when such convection starts. A layer of depth
:math:`d` with temperature difference :math:`\Delta T` across it stays at
rest, carrying heat by conduction alone, until buoyancy overcomes viscous
and thermal diffusion. That happens when the Rayleigh number

.. math::

   Ra = \frac{g\alpha\Delta T d^3}{\nu\kappa}

exceeds a critical value, the minimum over horizontal wavenumbers
:math:`a` of the marginal-stability curve :math:`Ra(a)`. For stress-free
walls Rayleigh found :math:`Ra(a) = (\pi^2 + a^2)^3/a^2`, with minimum
:math:`Ra_c = 27\pi^4/4 \approx 657.5` at :math:`a_c = \pi/\sqrt2`.
Jeffreys (1928) and Pellew and Southwell (1940) solved the case of rigid
walls, :math:`Ra_c \approx 1708` at :math:`a_c \approx 3.117`, which
experiments by Schmidt and Milverton (1935) and later Silveston confirmed.
Bénard's hexagons, it later turned out, were driven mostly by surface
tension (Pearson 1958), but Rayleigh-Bénard convection became the
standard example of a pattern-forming instability and of the transition
to turbulence in a closed system.

*Implementation:* :func:`physicskit.fluids.systems.convection.rayleigh_benard_critical`
gives the onset for both boundary conditions, the rigid one from
Chandrasekhar's exact characteristic determinant;
:class:`~physicskit.fluids.systems.convection.RayleighBenard2D` integrates
the nonlinear Boussinesq equations between stress-free walls on the
pseudo-spectral grid, where its linear growth rates match
:func:`~physicskit.fluids.systems.convection.rayleigh_benard_growth_rate_free`,
and :class:`~physicskit.fluids.systems.convection.RayleighBenardWalls2D`
solves them between rigid walls with a Chebyshev expansion in depth, where
the simulated growth rate changes sign at :math:`Ra \approx 1708`.

*References:* H. Bénard, *Rev. Gén. Sci. Pures Appl.* **11**, 1261-1271
and 1309-1328 (1900); Lord Rayleigh, *Phil. Mag.* **32**, 529-546 (1916);
H. Jeffreys, *Proc. R. Soc. A* **118**, 195-208 (1928); A. Pellew and R.
V. Southwell, *Proc. R. Soc. A* **176**, 312-343 (1940); S.
Chandrasekhar, *Hydrodynamic and Hydromagnetic Stability* (Oxford, 1961),
ch. II.

.. minigallery:: ../../examples/fluids/convection/plot_rayleigh_benard_onset.py

1902 -- 1906 -- The Kutta-Joukowski Lift Theorem
------------------------------------------------------

Independently of each other, Martin Wilhelm Kutta (in an unpublished 1902
analysis) and Nikolai Zhukovsky (Joukowski, in a 1906 paper) showed that a
two-dimensional body generating a net circulation :math:`\Gamma` around
itself in a stream of speed :math:`U_\infty` experiences a lift force per
unit span of exactly :math:`L' = \rho U_\infty \Gamma`, regardless of the
body's shape -- true for any circulation, however it arises, and the
theoretical foundation on which all of classical airfoil theory rests.
Zhukovsky's better-known 1910 paper is a distinct, later contribution: it
applies the lift theorem to a specific family of realistic wing cross
sections (the "Joukowski airfoils") generated by a conformal map of a
circle, rather than establishing the circulation-lift relation itself.
Where that circulation actually comes from on a real airfoil (the Kutta
condition, requiring smooth flow off a sharp trailing edge rather than the
unphysical flow-around-a-corner potential theory would otherwise allow) is
a separate, later piece of the story; the theorem above holds regardless of
the mechanism that sets :math:`\Gamma`.

*Implementation:* :func:`physicskit.fluids.systems.potential_flow.kutta_joukowski_lift`
implements exactly this closed-form lift law, and is directly cross-checked
in this package by :func:`~physicskit.fluids.systems.potential_flow.flow_past_cylinder`
with nonzero ``circulation``: integrating that flow's surface pressure
(:func:`~physicskit.fluids.systems.potential_flow.pressure_coefficient`) all
the way around the cylinder reproduces the theorem's prediction to numerical
precision.

*References:* M. W. Kutta, unpublished lecture notes (1902); N. E.
Zhukovsky (Joukowski), "O prisoedinennykh vikhryakh" ["On Attached
Vortices"], Trudy Otdeleniya Fizicheskikh Nauk Obshchestva Lyubitelei
Estestvoznaniya 13(2), 12-25 (1906) -- the original derivation of the
lift theorem itself (exact page range not independently re-verified
against the original Russian volume); N. Joukowski, "Über die Konturen
der Tragflächen der Drachenflieger," Zeitschrift für Flugtechnik und
Motorluftschiffahrt 1 (1910), 281-284 (the later airfoil-shape paper).

.. minigallery:: ../../examples/fluids/potential_flow/plot_cylinder_with_lift.py

1904 -- Prandtl's Boundary-Layer Theory
--------------------------------------------

Ludwig Prandtl proposed, in a paper presented at the 1904 International
Congress of Mathematicians, that viscosity's effects are confined to a thin
layer next to a solid boundary even at very high Reynolds number, with the
flow outside that layer well approximated as inviscid. This single
observation reconciled two previously irreconcilable pictures of fluid
flow -- d'Alembert's paradox-ridden inviscid theory, which incorrectly
predicts zero drag on a body, and the full viscous equations, too difficult
to solve directly for most engineering flows -- and remains the conceptual
foundation of essentially all aerodynamic and hydrodynamic design.

*Implementation:* :mod:`physicskit.fluids.systems.viscous_flow` is built
entirely around this thin-layer idea, from
:func:`~physicskit.fluids.systems.viscous_flow.couette_flow_velocity` and
:func:`~physicskit.fluids.systems.viscous_flow.poiseuille_flow_velocity`'s
exact internal-flow profiles to the boundary-layer solution below.

*References:* L. Prandtl, "Über Flüssigkeitsbewegung bei sehr kleiner
Reibung," Verhandlungen des III. Internationalen Mathematiker-Kongresses,
Heidelberg 1904, Leipzig: Teubner (1905), pp. 484-491.

.. minigallery:: ../../examples/fluids/viscous_flow/plot_couette_poiseuille.py

1908 -- Blasius's Exact Boundary-Layer Solution
-----------------------------------------------------

Paul Richard Heinrich Blasius, a doctoral student of Prandtl's, found that
Prandtl's boundary-layer equations for the simplest possible case -- steady
flow over a flat plate with no imposed pressure gradient -- admit a
similarity solution: rescaling the wall-normal coordinate by
:math:`\sqrt{\nu x/U_\infty}` collapses the velocity profile at every
downstream station onto one universal curve, reducing a partial
differential equation to a single ordinary one. It remains the standard
textbook benchmark for a boundary-layer solver.

*Implementation:* :func:`physicskit.fluids.systems.viscous_flow.blasius_solve`
solves exactly this similarity equation by a shooting method;
:func:`~physicskit.fluids.systems.viscous_flow.blasius_boundary_layer_thickness`
and :func:`~physicskit.fluids.systems.viscous_flow.blasius_skin_friction_coefficient`
convert the resulting profile into the classic
:math:`\delta_{99}\propto\sqrt{x}` and :math:`c_f\propto Re_x^{-1/2}` scalings.

*References:* H. Blasius, "Grenzschichten in Flüssigkeiten mit kleiner
Reibung," Zeitschrift für Mathematik und Physik 56 (1908), 1-37.

.. minigallery:: ../../examples/fluids/viscous_flow/plot_blasius_boundary_layer.py

1883 / 1950 -- The Rayleigh-Taylor Instability
----------------------------------------------------

Lord Rayleigh's 1883 linear stability analysis showed that a heavier fluid
resting on top of a lighter one under gravity is unconditionally unstable,
with a small interface ripple growing at rate :math:`\sigma=\sqrt{Agk}`
(the Atwood number :math:`A` measures the density contrast); G. I. Taylor's
1950 paper extended the analysis to a fluid accelerated in any direction,
showing the same instability arises whenever the acceleration points from
heavy fluid toward light. The instability now bears both names and is
observed from a lava lamp's plumes to the turbulent mixing layer inside a
supernova remnant.

*Implementation:* :func:`physicskit.fluids.systems.instabilities.rayleigh_taylor_ic`
builds the rippled heavy-over-light interface;
:func:`~physicskit.fluids.systems.instabilities.rayleigh_taylor_growth_rate`
implements the linear growth-rate law above; and
:func:`~physicskit.fluids.systems.instabilities.simulate_rayleigh_taylor`
evolves the coupled Boussinesq vorticity-buoyancy system through the
instability's characteristic mushroom-shaped plumes. Despite existing
alongside the Kelvin-Helmholtz tools above from the start, this
time-stepper had never actually been animated or plotted evolving until
:func:`physicskit.fluids.visualizers.flow_fields.animate_rayleigh_taylor`
was added, redrawing the buoyancy field -- the field in which the rising
light plumes and falling heavy fingers are most visually distinct --
frame by frame from the rippled interface through the fully developed
mushroom plumes. See it in
:doc:`/api/gallery/fluids/instabilities/plot_rayleigh_taylor`.

*References:* Lord Rayleigh (J. W. Strutt), "Investigation of the character
of the equilibrium of an incompressible heavy fluid of variable density,"
Proc. London Math. Soc. s1-14(1) (1883), 170-177; G. I. Taylor, "The
instability of liquid surfaces when accelerated in a direction
perpendicular to their planes. I," Proc. R. Soc. A 201(1065) (1950),
192-196.

.. minigallery:: ../../examples/fluids/instabilities/plot_rayleigh_taylor.py

1858 -- 1869 -- Helmholtz's and Kelvin's Vortex and Circulation Theorems
--------------------------------------------------------------------------

Hermann von Helmholtz showed that in an ideal (inviscid, barotropic) fluid,
vortex lines move as if frozen into the fluid and the circulation around
any closed material curve is conserved as that curve is carried along by
the flow -- vorticity can be stretched, tilted, and advected, but never
created or destroyed in the fluid's interior. Lord Kelvin gave the
circulation-conservation result its cleanest general statement a decade
later, now known as Kelvin's circulation theorem,
:math:`d\Gamma/dt = 0` for any closed curve moving with an ideal fluid.
Together these theorems are the reason a finite collection of point
vortices is not merely a convenient numerical trick but an *exact* solution
of the incompressible Euler equations, and they underlie every one of the
vortex-dynamics results below, from the stability of the von Karman street
to the simple orbiting and self-propelling vortex pairs it is built from.

*Implementation:* :func:`physicskit.fluids.systems.vortex_dynamics.point_vortex_velocities`
and :class:`~physicskit.fluids.systems.vortex_dynamics.PointVortexSystem`
advance exactly this frozen-in, circulation-conserving dynamics: each point
vortex's own circulation never changes, and it advects only with the
velocity induced by every other vortex, precisely as Helmholtz's theorems
require.

*References:* H. Helmholtz, "Über Integrale der hydrodynamischen
Gleichungen, welche den Wirbelbewegungen entsprechen," J. Reine Angew.
Math. 55 (1858), 25-55; W. Thomson (Lord Kelvin), "On Vortex Motion,"
Trans. R. Soc. Edinb. 25 (1869), 217-260.

.. minigallery:: ../../examples/fluids/vortex_dynamics/plot_vortex_pair.py

1911 -- 1912 -- The von Karman Vortex Street
--------------------------------------------------

Henri Benard first observed the phenomenon experimentally in 1908, watching
a staggered, alternating trail of vortices form in the wake behind a bluff
body and reporting it simply as the flow "become[ing] turbulent" behind the
obstacle, with no theoretical account of why the wake organized itself that
way. Theodore von Karman's 1911 analysis of that same staggered vortex
trail -- building on decades of vorticity and circulation theory following
Helmholtz's and Kelvin's vortex theorems above -- turned Benard's
qualitative observation into a quantitative stability calculation. Von
Karman and Hans Rubach showed, in particular, that a doubly infinite
staggered double row of alternating-sign vortices is linearly stable to
vortex-row perturbations only at one specific spacing ratio,
:math:`h/l \approx 0.2805` -- a configuration observed, to remarkable
precision, behind essentially every real bluff body from a chimney to a
violin string in the wind. Because the underlying flow was Benard's
experimental discovery three years before it was von Karman's theory, the
wake pattern is often more properly called the Benard-von Karman street.
This content previously lived in :doc:`/history/fields_breakthroughs`,
illustrated there by a continuous vorticity field; it is illustrated here
by the point-vortex N-body dynamics von Karman's own analysis was
originally framed in.

.. code-block:: text

   Wake behind a bluff body: staggered rows of alternating-sign vortices

     (+)       (+)       (+)       (+)         <- top row, spacing l
          (-)       (-)       (-)       (-)    <- bottom row, offset l/2,
                                                    separation h
                 flow  ------------------->

     von Karman's stability ratio:  h / l = 0.2805
     (the only spacing linearly stable to vortex-row perturbations)

*Implementation:* :func:`physicskit.fluids.systems.vortex_dynamics.von_karman_vortex_street`
builds exactly this staggered configuration at the stable spacing ratio
:data:`~physicskit.fluids.systems.vortex_dynamics.VON_KARMAN_SPACING_RATIO`,
and :class:`~physicskit.fluids.systems.vortex_dynamics.PointVortexSystem`
advances the resulting N-body Biot-Savart dynamics
(:func:`~physicskit.fluids.systems.vortex_dynamics.point_vortex_velocities`)
forward in time.

*References:* H. Benard, "Formation de centres de giration à l'arrière
d'un obstacle en mouvement," C. R. Acad. Sci. 147 (1908), 839-842; T. von
Karman, Nachr. Ges. Wiss. Göttingen, Math.-Phys. Kl. (1911), 509-517; T.
von Karman and H. Rubach, "Über den Mechanismus des Flüssigkeits- und
Luftwiderstandes," Physikalische Zeitschrift 13 (1912), 49-59.

.. minigallery:: ../../examples/fluids/vortex_dynamics/plot_von_karman_street.py

1870, 1887 -- 1889 -- The Rankine-Hugoniot Jump Conditions
----------------------------------------------------------------

William Rankine (1870) first wrote down the mass and momentum conditions a
steady one-dimensional discontinuity in a compressible flow must satisfy;
Pierre Henri Hugoniot (1887, 1889) completed the picture by adding the
energy condition, and derived the resulting pressure-density relation --
the Hugoniot curve -- that an ideal-gas shock must lie on. Together these
conservation laws are what make a genuinely discontinuous solution of the
compressible flow equations mathematically consistent, rather than merely
a convenient idealization of a very thin, very fast transition region.

*Implementation:* :func:`physicskit.fluids.systems.compressible_flow.rankine_hugoniot_jump_conditions`
implements these conservation laws directly, as residuals for verifying a
candidate jump; :func:`~physicskit.fluids.systems.compressible_flow.normal_shock_relations`
solves them in closed form for an ideal gas as a function of the upstream
Mach number, and :func:`~physicskit.fluids.systems.compressible_flow.sod_shock_tube`
resolves the same jump dynamically inside a full Riemann-problem simulation.

*References:* W. J. M. Rankine, Phil. Trans. R. Soc. Lond. 160 (1870),
277-288; H. Hugoniot, Journal de l'École Polytechnique 57 (1887), 3-97, and
58 (1889), 1-125.

.. minigallery::
   ../../examples/fluids/compressible_flow/plot_normal_shock.py
   ../../examples/fluids/compressible_flow/plot_sod_shock_tube.py

1922 -- Richardson's Qualitative Turbulent Cascade
--------------------------------------------------------

Lewis Fry Richardson, in *Weather Prediction by Numerical Process*, pictured
turbulence as a hierarchy of eddies breaking down into ever-smaller ones,
each generation of eddies handing its energy down to the next until the
eddies are finally small enough for viscosity to dissipate it as heat --
summarized in his famous verse, "Big whorls have little whorls that feed on
their velocity, and little whorls have lesser whorls and so on to
viscosity." Richardson's picture is entirely qualitative: it names the
cascade and its direction without predicting any statistical law for it.
That quantitative step -- turning "little whorls have lesser whorls" into a
specific, universal energy spectrum -- had to wait nineteen years for
Kolmogorov's theory below.

*Implementation:* Richardson's cascade has no closed-form law of its own to
implement; its first quantitative realization is the Kolmogorov entry
below. Here :func:`~physicskit.fluids.utils.spectral_analysis.energy_spectrum`
measures the energy actually flowing from Richardson's "big whorls" down
to his "lesser whorls" in a simulated flow.

*References:* L. F. Richardson, *Weather Prediction by Numerical Process*
(Cambridge University Press, Cambridge, 1922).

.. minigallery:: ../../examples/fluids/navier_stokes/plot_richardson_cascade.py

1923 -- Taylor's Vortices Between Rotating Cylinders
----------------------------------------------------

Rayleigh (1917) had argued that an inviscid swirling flow is stable only
if its angular momentum per unit mass, :math:`r^2\Omega`, increases
outward; otherwise a displaced ring of fluid is flung further out by the
centrifugal imbalance. G. I. Taylor took the problem to viscous fluid
between two concentric rotating cylinders. He solved the linear stability
problem for axisymmetric disturbances and, in the same paper, built the
apparatus and photographed the result: past a critical rotation rate the
circular Couette flow gives way to a stack of steady, counter-rotating
toroidal vortices, at exactly the predicted speed and spacing. It was the
first time a hydrodynamic stability calculation was confirmed in detail by
experiment. In the narrow-gap limit the onset is governed by the Taylor
number

.. math::

    T = -\frac{4A\Omega_1 d^4}{\nu^2}, \qquad v(r) = Ar + \frac{B}{r},

and for co-rotating cylinders the eigenvalue problem is the same as
Rayleigh-Bénard convection between rigid plates, so
:math:`T_c = 1707.8` at axial wavenumber :math:`a_c = 3.12`.

*Implementation:*
:func:`~physicskit.fluids.systems.instabilities.circular_couette_velocity`
gives the base flow,
:func:`~physicskit.fluids.systems.instabilities.rayleigh_criterion` tests
Rayleigh's inviscid condition, and
:func:`~physicskit.fluids.systems.instabilities.taylor_couette_marginal_taylor`
and :func:`~physicskit.fluids.systems.instabilities.taylor_couette_critical`
solve the narrow-gap marginal-stability problem by Chebyshev collocation.

*References:* G. I. Taylor, Phil. Trans. R. Soc. Lond. A 223 (1923),
289-343; Lord Rayleigh, Proc. R. Soc. Lond. A 93 (1917), 148-154;
S. Chandrasekhar, *Hydrodynamic and Hydromagnetic Stability* (Clarendon
Press, Oxford, 1961), ch. VII.

.. minigallery:: ../../examples/fluids/instabilities/plot_taylor_couette_onset.py

1938 -- Rossby's Geostrophic Adjustment
---------------------------------------

On a rotating planet, large-scale winds and currents blow along
isobars rather than down pressure gradients: the Coriolis force balances
the pressure gradient, :math:`fv = g\,\partial_x\eta`. Carl-Gustaf Rossby
asked in 1937-1938 how a flow reaches this geostrophic balance from an
unbalanced start, such as a sudden step in the height of a fluid layer.
Without rotation the step would collapse completely into gravity waves.
With rotation, the linear shallow-water equations conserve the potential
vorticity :math:`\partial_x v - f\eta/H` at each point, so the step cannot
disappear. Part of its energy radiates away as inertia-gravity waves, and
the rest stays as a balanced front with a jet along it,

.. math::

   \eta = \eta_0\,\mathrm{sgn}(x)\left(1 - e^{-|x|/L_d}\right),
   \qquad L_d = \frac{\sqrt{gH}}{f},

whose width is the Rossby radius of deformation, :math:`L_d`. For an
infinite step exactly one third of the released potential energy ends up
in the balanced jet. :math:`L_d` (about 1000 km in the atmosphere, tens of
km in the ocean) sets the size of cyclones, fronts and ocean eddies, and
geostrophic adjustment is why the large-scale flow is close to balance at
all times.

*Implementation:* :func:`physicskit.fluids.systems.shallow_water.rotating_shallow_water_1d`
evolves the linear rotating shallow-water equations exactly, mode by mode,
and :func:`~physicskit.fluids.systems.shallow_water.geostrophic_adjustment_steady`
inverts the conserved potential vorticity for the balanced end state.

*References:* C.-G. Rossby, *J. Mar. Res.* **1**, 15-28 (1937) and 239-263
(1938); A. E. Gill, *Atmosphere-Ocean Dynamics* (Academic Press, 1982),
sec. 7.2-7.3.

.. minigallery:: ../../examples/fluids/shallow_water/plot_rossby_geostrophic_adjustment.py

1941 -- Kolmogorov's Theory of the Turbulent Cascade
----------------------------------------------------------

Andrey Kolmogorov's 1941 (K41) theory proposed that, far from whatever
large-scale process forces a turbulent flow and far above the small scale
where viscosity finally dissipates its energy, the statistics of
turbulence in this "inertial range" depend on nothing but the rate at
which energy cascades down from large eddies to small ones -- a hypothesis
of local isotropy and universality that dimensional analysis alone turns
into a specific prediction. Andrey Obukhov, working independently that
same year, derived the explicit spectral form this prediction takes: the
kinetic energy spectrum's famous :math:`-5/3` power law, since verified in
turbulent flows ranging from laboratory wind tunnels to the solar wind.

.. math::

   E(k) = C\,\varepsilon^{2/3} k^{-5/3}

*Implementation:* :class:`physicskit.fluids.systems.turbulence.ForcedTurbulence2D`
drives a 2D flow to a statistically steady state by injecting energy at a
fixed rate :math:`\varepsilon` around a forcing wavenumber :math:`k_f`, and
time-averages its energy spectrum. In two dimensions the energy cascades
to larger scales (Kraichnan 1967), so the Kolmogorov range is
:math:`k < k_f`, where the measured spectrum follows :math:`k^{-5/3}`;
:func:`~physicskit.fluids.systems.turbulence.kolmogorov_kraichnan_spectrum`
gives the reference law.

*References:* A. N. Kolmogorov, Doklady Akademii Nauk SSSR 30 (1941),
301-305, and 32 (1941), 16-18 (reprinted Proc. R. Soc. A 434 (1991), 9-13
and 15-17); A. M. Obukhov, Doklady Akademii Nauk SSSR 32 (1941), 22-24; R. H. Kraichnan, Phys. Fluids
10, 1417-1423 (1967).

.. minigallery:: ../../examples/fluids/navier_stokes/plot_turbulent_cascade.py

1986 -- 1992 -- From Lattice Gases to the Lattice Boltzmann Method
------------------------------------------------------------------

Uriel Frisch, Brosl Hasslacher and Yves Pomeau (1986) showed that Boolean
particles hopping between the sites of a hexagonal lattice and colliding
by simple conserving rules obey the Navier-Stokes equations on large
scales. The lattice only needs enough symmetry for the momentum-flux
tensor to come out isotropic. That was a surprise, because the
microscopic model has nothing in common with a real fluid except its
conservation laws. The lattice gas was noisy, however, so Guy McNamara
and Gianluigi Zanetti (1988) replaced the particles by their mean
populations: the lattice Boltzmann equation. Yue-Hong Qian, Dominique
d'Humières and Pierre Lallemand (1992) replaced the collision table by a
single relaxation toward a local equilibrium, the Bhatnagar-Gross-Krook
operator, on the nine-velocity square lattice D2Q9. A Chapman-Enskog
expansion then gives a fluid with viscosity
:math:`\nu = c_s^2(\tau - \tfrac12)` fixed by the relaxation time alone.
The method is local, trivially parallel, and handles complex walls by
simple bounce-back. It is now a workhorse for flows in porous media,
multiphase flow and microfluidics.

*Implementation:* :class:`physicskit.fluids.systems.lattice_boltzmann.LatticeBoltzmannD2Q9`
is a D2Q9 BGK solver with Guo's body-force term and halfway bounce-back
walls on a periodic lattice;
:func:`~physicskit.fluids.systems.lattice_boltzmann.lbm_viscosity` and
:func:`~physicskit.fluids.systems.lattice_boltzmann.lbm_equilibrium` give
the viscosity law and the equilibrium distribution.

*References:* U. Frisch, B. Hasslacher and Y. Pomeau, "Lattice-gas
automata for the Navier-Stokes equation," Phys. Rev. Lett. 56, 1505-1508
(1986); G. R. McNamara and G. Zanetti, "Use of the Boltzmann equation to
simulate lattice-gas automata," Phys. Rev. Lett. 61, 2332-2335 (1988);
Y. H. Qian, D. d'Humières and P. Lallemand, "Lattice BGK models for
Navier-Stokes equation," Europhys. Lett. 17, 479-484 (1992); Z. Guo,
C. Zheng and B. Shi, Phys. Rev. E 65, 046308 (2002).

.. minigallery:: ../../examples/fluids/lattice_boltzmann/plot_lattice_boltzmann_bgk.py

See Also
--------

- :doc:`/api/fluids`
- :doc:`/api/gallery/fluids/index`
- :doc:`/history/fields_breakthroughs` (the Navier-Stokes, Kelvin-Helmholtz,
  and von Karman entries above moved here from that chronology)
- :doc:`/history/chaos_breakthroughs` (shared KAM/turbulence-adjacent
  territory: both chronologies end at the boundary between orderly and
  chaotic motion, one in phase space and one in real space)
