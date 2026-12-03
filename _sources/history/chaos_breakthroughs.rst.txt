Breakthroughs in Chaos Theory and Dynamical Systems
===================================================


.. include:: /_generated/nav/chaos.rst

.. epigraph::

   "One meteorologist remarked that if the theory were correct, one flap
   of a sea gull's wings would be enough to alter the course of the
   weather forever." -- Edward N. Lorenz, *Deterministic Nonperiodic
   Flow*, 1963

Chaos theory is the study of deterministic systems whose long-term
behavior is, in practice, unpredictable: simple, exactly-specified rules
that nonetheless generate motion too sensitive to initial conditions, too
intricately structured, or too effectively random to forecast far into the
future. The systems, maps, billiards, and diagnostics collected in
:mod:`physicskit.chaos` retrace the century-long path from Poincare's
first glimpse of this phenomenon in celestial mechanics to the modern
toolkit -- Lyapunov exponents, fractal dimensions, Poincare sections -- used
to quantify it, and on into its quantum-mechanical counterpart. This
chronology traces the major conceptual breakthroughs behind the package,
with a pointer to the corresponding implementation in this package at
each stop.

.. contents:: Timeline
   :local:
   :depth: 1

1890 -- Poincare and the Three-Body Problem
-------------------------------------------

While competing for King Oscar II of Sweden's prize on the stability of
the solar system, Henri Poincare discovered that even the *restricted*
three-body problem -- a massless particle moving under the gravity of two
massive bodies in circular orbit about each other -- has no general
closed-form solution, and that its trajectories can depend on initial
conditions with essentially unpredictable sensitivity. This was the first
documented discovery of what is now called deterministic chaos, decades
before the term existed, and it emerged not from a toy model but from the
oldest problem in mathematical physics: predicting the motion of the
planets.

*Implementation:* :class:`physicskit.chaos.systems.continuous.RestrictedThreeBody`
integrates exactly this planar circular restricted three-body problem in
the co-rotating frame, and
:meth:`~physicskit.chaos.systems.continuous.RestrictedThreeBody.jacobi_constant`
computes its conserved rotating-frame energy analog, useful for telling a
regular orbit (like the classic Arenstorf orbit used as the default
initial condition) from a chaotic one nearby.
:func:`~physicskit.chaos.systems.continuous.lagrange_points` locates the
system's five equilibrium points -- L1 through L5, the same points later
named for Lagrange's own exact solutions of the general three-body
problem -- by root-finding directly on the rotating-frame equations of
motion, and
:func:`physicskit.chaos.visualizers.dynamic_plots.animate_restricted_three_body`
animates a trajectory alongside both primaries and all five labeled
Lagrange points, making it directly visible how closely (or not) a given
orbit weaves past each fixed point of the rotating frame.

*References:* H. Poincare, "Sur le probleme des trois corps et les
equations de la dynamique," *Acta Mathematica* **13**, 1-270 (1890) --
the corrected prize memoir, supplemented by *Les methodes nouvelles de la
mecanique celeste* (Gauthier-Villars, 1892-1899).

.. minigallery:: ../../examples/chaos/continuous_systems/plot_restricted_three_body.py

1929 -- 1942 -- Andronov, Hopf, and the Birth of a Limit Cycle
--------------------------------------------------------------

Van der Pol's 1926 relaxation oscillator showed that a nonlinear circuit
settles onto a self-sustained oscillation, a limit cycle, whatever its
starting point. Aleksandr Andronov recognized in 1929 that Poincaré's
limit cycles were the mathematical form of such self-oscillations, and
with his school in Gorky worked out how one is born in a planar system:
when the fixed point's two complex eigenvalues :math:`\mu \pm i\omega`
cross the imaginary axis, a cycle appears around it. Eberhard Hopf proved
the general :math:`n`-dimensional theorem in 1942. Near onset every such
system reduces to the normal form

.. math::

   \dot r = \mu r + a r^3, \qquad \dot\phi = \omega,

whose cycle radius :math:`\sqrt{-\mu/a}` grows continuously from zero when
the first Lyapunov coefficient :math:`a` is negative (supercritical). When
:math:`a > 0` (subcritical), the fixed point instead loses stability by
merging with an unstable cycle, and the system jumps to a distant
large-amplitude oscillation, with hysteresis when :math:`\mu` is lowered
again. The Hopf bifurcation is the generic way oscillations start, in
chemical clocks such as the Brusselator (Prigogine and Lefever, 1968),
lasers, neurons and the vortex shedding behind a cylinder. It is also the
first step of the Landau and Ruelle-Takens routes to turbulence below, a
route to complexity distinct from Feigenbaum's period-doubling cascade.

*Implementation:* :class:`physicskit.chaos.systems.bifurcations.HopfNormalForm`
integrates the normal form with optional quintic term, and
:meth:`~physicskit.chaos.systems.bifurcations.HopfNormalForm.limit_cycle_radii`
gives its cycles and their stability in closed form;
:class:`~physicskit.chaos.systems.bifurcations.Brusselator` has its Hopf
point at :math:`b_c = 1 + a^2`, where its Jacobian's eigenvalues are
:math:`\pm ia`.

*References:* A. A. Andronov, *C. R. Acad. Sci. Paris* **189**, 559-561
(1929); E. Hopf, *Ber. Math.-Phys. Kl. Sächs. Akad. Wiss. Leipzig* **94**,
1-22 (1942); I. Prigogine and R. Lefever, *J. Chem. Phys.* **48**,
1695-1700 (1968); J. E. Marsden and M. McCracken, *The Hopf Bifurcation
and Its Applications* (Springer, 1976).

.. minigallery:: ../../examples/chaos/bifurcations/plot_hopf_bifurcation.py

1945 -- 1949 -- Cartwright, Littlewood, and Levinson: Chaos in the Forced Van der Pol Oscillator
------------------------------------------------------------------------------------------------

The first proof of chaos in an equation from physics came from radio
engineering, not celestial mechanics. In 1927 Balthasar van der Pol and
Jan van der Mark drove a neon-lamp relaxation oscillator with a periodic
signal and found that it locked onto whole submultiples of the driving
frequency. Between these locked states they heard an "irregular noise"
in the telephone receivers, which they dismissed as "a subsidiary
phenomenon". It is probably
the first experimental sighting of deterministic chaos. In 1938 the
British Department of Scientific and Industrial Research, worried about
the valve (vacuum-tube) oscillators at the heart of the new radar
systems, asked mathematicians for help with the nonlinear differential
equations of radio engineering. Their erratic behaviour was the practical
problem. Mary Cartwright took up the call, and she and J. E. Littlewood
worked on the forced Van der Pol equation for the next several years.

In 1945 they announced what they had found in the relaxation limit of
large :math:`k`. For a range of forcing amplitudes, the equation has two
stable periodic motions at the same parameter values, and their periods
are different odd multiples of the forcing period. Alongside them sits a
"bad" invariant set holding infinitely many periodic orbits and
uncountably many non-periodic ones. This is exactly the structure now
called chaos, 18 years before Lorenz. Norman Levinson (1949) replaced the
smooth nonlinearity with a piecewise-linear one that could be analysed
more explicitly, and he recovered the same picture. When Stephen Smale
conjectured in 1960 that structurally stable systems have only finitely
many periodic orbits, Levinson wrote to him with his result as a
counterexample. Working through Levinson's example is what led Smale to
the horseshoe (see the 1965 entry below).

.. math::

   \ddot{y} - k (1 - y^2) \dot{y} + y = b \lambda k \cos(\lambda t + a)

*Implementation:* :class:`physicskit.chaos.systems.continuous.ForcedVanDerPol`
integrates :math:`\ddot{x} - \mu (1 - x^2) \dot{x} + x = A \cos(\omega t)`,
which is Cartwright and Littlewood's equation with :math:`\mu = k`,
:math:`\omega = \lambda`, :math:`A = b \lambda k` and phase :math:`a = 0`.
Its defaults (:math:`\mu = 10`, :math:`\omega = 2.5`, :math:`b = 0.58`)
sit in the regime where stable subharmonics of period :math:`3T` and
:math:`5T` coexist, :math:`T = 2\pi/\omega`.
:meth:`~physicskit.chaos.systems.continuous.ForcedVanDerPol.stroboscopic_map`
samples many trajectories once per forcing period in parallel. That is
enough to tell the two stable motions apart, map their interleaved basins
of attraction, and follow an orbit along the basin boundary, where the
bad set lives.

*References:* B. van der Pol and J. van der Mark, "Frequency
Demultiplication," *Nature* **120**, 363-364 (1927); M. L. Cartwright and
J. E. Littlewood, "On Non-Linear Differential Equations of the Second
Order: I. The Equation :math:`\ddot{y} - k(1-y^2)\dot{y} + y = b\lambda k
\cos(\lambda t + a)`, :math:`k` Large," *J. London Math. Soc.* **20**\(3),
180-189 (1945); N. Levinson, "A Second Order Differential Equation with
Singular Solutions," *Ann. Math.* **50**\(1), 127-153 (1949); S. Smale,
"Finding a Horseshoe on the Beaches of Rio," *Math. Intelligencer*
**20**\(1), 39-44 (1998).

.. minigallery:: ../../examples/chaos/continuous_systems/plot_cartwright_littlewood_forced_van_der_pol.py

1954 -- 1963 -- The KAM Theorem
-------------------------------

Andrey Kolmogorov announced, at the 1954 International Congress of
Mathematicians, that most of the invariant tori of an integrable
Hamiltonian system survive a small perturbation rather than being
immediately destroyed -- contradicting the older intuition that chaos
should appear as soon as any nonlinearity is switched on. Vladimir Arnold
(1963) and Jurgen Moser (1962) supplied the rigorous proofs, for the
Hamiltonian and area-preserving-map settings respectively, that now bear
all three names as the Kolmogorov-Arnold-Moser (KAM) theorem. KAM tori
that survive act as impenetrable barriers in phase space; as the
perturbation strengthens, tori break up outside-in (by irrationality of
their winding number, per the later Greene/MacKay theory), opening more
and more of the phase space to chaotic wandering.

*Implementation:* the fully integrable billiards --
:class:`physicskit.chaos.systems.billiards.CircleBilliard`,
:class:`~physicskit.chaos.systems.billiards.RectangleBilliard`, and
:class:`~physicskit.chaos.systems.billiards.EllipseBilliard` (whose
Poincare section is exactly foliated by smooth invariant curves tangent to
a confocal caustic; see
:meth:`~physicskit.chaos.systems.billiards.EllipseBilliard.foci`) --
illustrate the unperturbed side of KAM, while
:class:`~physicskit.chaos.systems.billiards.TruncatedCircleBilliard`
gives a genuinely *mixed* phase space where surviving KAM curves coexist
with a chaotic sea, both visualized with
:func:`physicskit.chaos.visualizers.phase_space.plot_poincare_section`.

*References:* A. N. Kolmogorov, *Dokl. Akad. Nauk SSSR* **98**, 527-530
(1954); V. I. Arnold, *Russian Math. Surveys* **18**\(5), 9-36, and
**18**\(6), 85-191 (1963); J. Moser, *Nachr. Akad. Wiss. Gottingen
Math.-Phys. Kl. II*, 1-20 (1962).

.. minigallery::
   ../../examples/chaos/billiards/plot_poincare_comparison.py
   ../../examples/chaos/billiards/plot_ellipse_billiard.py

1961 -- Arnold Tongues and Mode Locking
---------------------------------------

Vladimir Arnold studied maps of the circle onto itself, the discrete-time
picture of an oscillator driven at a second frequency, as a model problem
for small denominators. For the family
:math:`\theta \mapsto \theta + \Omega - (K/2\pi)\sin 2\pi\theta` he showed
that the rotation number, the frequency ratio the system actually adopts,
is locked to each rational :math:`p/q` over a whole interval of
:math:`\Omega` as soon as :math:`K > 0`. In the :math:`(\Omega, K)` plane
these intervals are wedges growing out of the rational points of the
:math:`K = 0` axis, with widths of order :math:`K^q`. They are now called
Arnold tongues, and they explain the entrainment of clocks, heartbeats and
driven electronic oscillators to a ratio of whole numbers. The main
tongue has exact edges,

.. math::

    W = 0 \quad \text{for} \quad |\Omega| \le \frac{K}{2\pi}.

*Implementation:* :class:`physicskit.chaos.systems.maps.CircleMap`
iterates the sine circle map on its lift,
:func:`~physicskit.chaos.systems.maps.winding_number` measures the rotation
number, and :func:`~physicskit.chaos.systems.maps.mode_locking_interval`
finds the edges of any :math:`p/q` tongue as the saddle-node bifurcations
of the :math:`p/q` periodic orbit.

*References:* V. I. Arnold, *Izv. Akad. Nauk SSSR Ser. Mat.* **25**, 21-86
(1961), English translation in *Amer. Math. Soc. Transl. Ser. 2* **46**,
213-284 (1965).

.. minigallery:: ../../examples/chaos/maps/plot_circle_map_arnold_tongues.py

1963 -- Lorenz and the Butterfly Effect
---------------------------------------

Meteorologist Edward Lorenz, simplifying a model of atmospheric
convection down to three coupled nonlinear ordinary differential
equations, discovered by accident (rounding a restarted numerical
integration to fewer digits) that two trajectories starting
imperceptibly apart diverge completely within a finite time -- while both
remain confined to a bounded, intricately folded, non-repeating shape
that came to be called a strange attractor. Lorenz's 1963 paper,
*Deterministic Nonperiodic Flow*, is the founding document of chaos
theory as a quantitative science, and his metaphor for sensitive
dependence (a seagull's, later a butterfly's, wingflap) gave the field its
popular name.

.. math::

   \dot{x} &= \sigma (y - x) \\
   \dot{y} &= x (\rho - z) - y \\
   \dot{z} &= x y - \beta z

*Implementation:* :class:`physicskit.chaos.systems.continuous.Lorenz`
integrates exactly this system, with the classic
:math:`(\sigma, \rho, \beta) = (10, 28, 8/3)` parameters as its defaults;
:func:`~physicskit.chaos.visualizers.section.plot_poincare_map` slices the
attractor at the plane :math:`z = \rho - 1`, the classic surface-of-section
through the two unstable fixed points its two lobes wind around.

*References:* E. N. Lorenz, "Deterministic Nonperiodic Flow," *J. Atmos.
Sci.* **20**\(2), 130-141 (1963).

.. minigallery:: ../../examples/chaos/continuous_systems/plot_lorenz_attractor.py

1965 -- Smale's Horseshoe Map
-----------------------------

Stephen Smale, looking for the simplest possible topological mechanism
behind the persistent, structurally stable chaos in Levinson's
forced-oscillator counterexample (see the 1945 -- 1949 entry above),
distilled it down to a single geometric operation: take a square, stretch it
into a long thin strip, fold that strip in half, and lay it back down across
the original square so it intersects the square in two disjoint bands. Points
that never escape this stretch-fold-return operation under repeated
iteration, forward and backward, form an invariant Cantor set on which the
map is exactly conjugate to the full shift on two symbols -- meaning every
possible bi-infinite sequence of "left band, right band" choices is realized
by exactly one orbit. This gave chaos its first rigorous, coordinate-free
signature (a horseshoe implies an invariant set with positive topological
entropy and dense periodic orbits) and its first bridge to symbolic
dynamics, independent of any specific equation.

*Implementation:* :class:`physicskit.chaos.systems.maps.SmaleHorseshoe`
is the piecewise-linear horseshoe: it squeezes the unit square by
:math:`\lambda < 1/2`, stretches it by :math:`\mu > 2`, and folds it so
the two legs lie back across the square.
:meth:`~physicskit.chaos.systems.maps.SmaleHorseshoe.fold` gives the image
at any stage of the fold,
:meth:`~physicskit.chaos.systems.maps.SmaleHorseshoe.survives` picks out
the points that stay in the square, whose limit is the invariant Cantor
set, and
:meth:`~physicskit.chaos.systems.maps.SmaleHorseshoe.periodic_points`
returns all :math:`2^n` points of period :math:`n` in closed form, one per
symbol sequence.

*References:* S. Smale, "Diffeomorphisms with Many Periodic Points," in
*Differential and Combinatorial Topology* (S. S. Cairns, ed.), Princeton
Univ. Press (1965), pp. 63-80; survey *Bull. Amer. Math. Soc.* **73**,
747-817 (1967).

.. minigallery:: ../../examples/chaos/maps/plot_smale_horseshoe.py

1970 -- 1974 -- Sinai, Bunimovich, and the Chaotic Billiard
-----------------------------------------------------------

Building on George Birkhoff's 1927 study of billiards in convex regions
(which introduced the boundary-arclength and reflection-angle coordinates
still used to reduce a billiard's flow to a discrete boundary map) and on
the Boltzmann-Sinai ergodic hypothesis for hard-sphere gases, Yakov Sinai
proved in 1970 that a square table with a convex scatterer removed from
its center -- now called the Sinai billiard -- is not merely chaotic but
fully ergodic and mixing, the first rigorous proof of ergodicity for a
physically motivated Hamiltonian system. Leonid Bunimovich then showed
(1974) that convexity of the scatterer is not even required: his stadium
billiard, bounded entirely by straight edges and *outward-curving*
semicircles, is chaotic through a purely geometric defocusing mechanism,
proving that chaos does not require negative curvature anywhere on the
boundary.

*Implementation:* :class:`physicskit.chaos.systems.billiards.SinaiBilliard`
and :class:`~physicskit.chaos.systems.billiards.BunimovichStadium`
implement exactly these two shapes;
:meth:`physicskit.chaos.core.base_system.BilliardSystem.simulate` returns
each bounce's Birkhoff coordinates ``(s, sin_phi)`` directly, in the
spirit of Birkhoff's original reduction.

*References:* Ya. G. Sinai, *Russian Math. Surveys* **25**\(2), 137-189
(1970); L. A. Bunimovich, *Funct. Anal. Appl.* **8**\(3), 254-255 (1974,
announcement), full proof in *Commun. Math. Phys.* **65**\(3), 295-312
(1979); G. D. Birkhoff, *Dynamical Systems*, AMS Colloq. Publ. **9**
(1927).

.. minigallery::
   ../../examples/chaos/billiards/plot_sinai_billiard.py
   ../../examples/chaos/billiards/plot_bunimovich_stadium.py

1971 -- Ruelle, Takens, and the Route to Turbulence
----------------------------------------------------

The prevailing Landau-Hopf picture of turbulence held that a fluid becomes
turbulent gradually, by accumulating an ever-growing number of independent
oscillation frequencies as more instabilities switch on, each adding another
dimension to a quasi-periodic torus in phase space. David Ruelle and Floris
Takens argued in their 1971 paper "On the Nature of Turbulence" that this
picture is wrong on mathematical grounds: a torus of four or more
incommensurate frequencies is not generically stable, and arbitrarily small
perturbations should instead collapse it onto a strange, non-periodic
attractor after only two or three bifurcations. In naming and formalizing
this "strange attractor" -- a set with fractal, sensitive-dependence
structure sitting inside a low-dimensional flow -- they gave Lorenz's 1963
discovery its general theoretical home and predicted that genuine turbulence
should already be visible in remarkably simple, low-dimensional systems.
Otto Rossler took this prediction at face value in 1976, deliberately
engineering the simplest possible continuous flow -- a single, gentle
stretch-and-fold band rather than Lorenz's double-lobed butterfly -- to
demonstrate exactly the strange attractor Ruelle and Takens had predicted
must exist.

.. math::

   \dot{x} &= -y - z \\
   \dot{y} &= x + a y \\
   \dot{z} &= b + z (x - c)

*Implementation:* :class:`physicskit.chaos.systems.continuous.Rossler`
integrates exactly this system, with the classic
:math:`(a, b, c) = (0.2, 0.2, 5.7)` parameters as its defaults, producing
the single-band strange attractor built to confirm the Ruelle-Takens
scenario; :func:`~physicskit.chaos.visualizers.section.plot_poincare_map`
sections it at :math:`y = 0`, collapsing the ribbon-like attractor onto the
near-one-dimensional folded curve that makes its single stretch-and-fold
mechanism directly visible.

*References:* D. Ruelle and F. Takens, *Commun. Math. Phys.* **20**\(3),
167-192 (1971), erratum *Commun. Math. Phys.* **23**, 343-344 (1971); O.
Rossler, *Phys. Lett. A* **57**\(5), 397-398 (1976).

.. minigallery:: ../../examples/chaos/continuous_systems/plot_rossler_attractor.py

1975 -- Kuramoto and the Onset of Synchronization
-------------------------------------------------

Huygens noticed in 1665 that two pendulum clocks hung on the same beam fell
into step. Fireflies flashing in unison, pacemaker cells in the heart and
applauding audiences show the same collective synchronization of
oscillators with different natural frequencies. Arthur Winfree (1967)
modelled it as a phase transition in a population of weakly coupled
limit-cycle oscillators. Yoshiki Kuramoto (1975) reduced each oscillator to
its phase, coupled every pair with the same strength :math:`K`,

.. math::

   \dot\theta_i = \omega_i + \frac{K}{N}\sum_j \sin(\theta_j - \theta_i)
   = \omega_i + K r \sin(\psi - \theta_i),

and solved the model exactly as :math:`N \to \infty`. The mean field
:math:`r e^{i\psi} = \langle e^{i\theta_j} \rangle` stays at zero until the
critical coupling :math:`K_c = 2/(\pi g(0))`, set by the density of natural
frequencies at their centre. Above it, the oscillators with
:math:`|\omega_i| < Kr` lock to the mean field, and for a Lorentzian
:math:`g(\omega)` of half-width :math:`\gamma`

.. math::

   r = \sqrt{1 - 2\gamma/K}.

The model became the reference for synchronization in physics, biology
and engineering (Josephson junction arrays, power grids), and the exact
reduction found by Ott and Antonsen in 2008 later explained why the
Lorentzian case is solvable in closed form.

*Implementation:* :class:`physicskit.chaos.systems.synchronization.Kuramoto`
integrates :math:`N` oscillators through the mean field, in :math:`O(N)`
per step, with natural frequencies at the quantiles of a Lorentzian or
Gaussian distribution;
:func:`~physicskit.chaos.systems.synchronization.kuramoto_order_parameter_lorentzian`
is the closed-form :math:`r(K)`.

*References:* A. T. Winfree, *J. Theor. Biol.* **16**, 15-42 (1967); Y.
Kuramoto, in *International Symposium on Mathematical Problems in
Theoretical Physics*, Lecture Notes in Physics **39**, 420-422 (Springer,
1975); S. H. Strogatz, *Physica D* **143**, 1-20 (2000); E. Ott and T. M.
Antonsen, *Chaos* **18**, 037113 (2008).

.. minigallery:: ../../examples/chaos/synchronization/plot_kuramoto_synchronization.py

1975 -- 1978 -- Feigenbaum Universality
---------------------------------------

Studying the period-doubling cascade of the logistic map as it is tuned
toward chaos, Mitchell Feigenbaum discovered in 1975 that the parameter
values at which each successive period doubles converge geometrically,
with a ratio

.. math::

   \delta = \lim_{n \to \infty} \frac{r_n - r_{n-1}}{r_{n+1} - r_n} \approx 4.6692016\ldots

that is *universal*: the same constant governs the period-doubling route
to chaos in essentially any one-dimensional map with a single quadratic
maximum, and in a wide class of real physical experiments (convecting
fluids, driven electronic circuits) far removed from the map itself. This
was one of the first demonstrations that chaotic systems obey their own
precise, quantitative, and broadly universal laws.

*Implementation:* :class:`physicskit.chaos.systems.maps.LogisticMap`
implements exactly this map, ``x' = r*x*(1-x)``, whose docstring notes the
period-doubling accumulation at the Feigenbaum constant; sweep it with
:func:`physicskit.chaos.visualizers.bifurcation.plot_bifurcation_diagram`
and :func:`~physicskit.chaos.visualizers.bifurcation.map_bifurcation_sampler`
to see the cascade directly.

*References:* M. J. Feigenbaum, *J. Stat. Phys.* **19**\(1), 25-52
(1978), and **21**\(6), 669-706 (1979).

.. minigallery:: ../../examples/chaos/maps/plot_logistic_map.py

1980 -- Pomeau-Manneville Intermittency
----------------------------------------

Period-doubling and the quasi-periodic Ruelle-Takens route are not the only
ways a dissipative system can slide into chaos. Yves Pomeau and Paul
Manneville identified a third, qualitatively distinct mechanism in 1980:
near a tangent (saddle-node) bifurcation, a trajectory spends increasingly
long, apparently regular "laminar" stretches close to the fixed point that
is about to vanish, each one abruptly interrupted by a short, chaotic
"burst" that reinjects the trajectory back into the laminar region before
the cycle repeats. Unlike period-doubling, which resolves into a clean
hierarchy of periodic windows before chaos fully takes hold, intermittency
alternates unpredictably between long nearly-periodic episodes and brief
chaotic ones arbitrarily close to the transition, with the mean laminar
length diverging as a power law in the distance from the tangency. Because
the mechanism requires only a generic tangent bifurcation in a
one-dimensional return map, it turns up -- alongside period-doubling and
quasi-periodicity -- as one of the three canonical routes to chaos found
repeatedly in fluid, chemical, and electronic experiments.

*Connection:* physicskit.chaos has no dedicated laminar-length or
intermittency diagnostic, but the same tangent-bifurcation mechanism is
directly visible in :class:`physicskit.chaos.systems.maps.LogisticMap`:
the period-three window discussed below (its left edge sits at exactly
``r ~= 3.8284``) is born at a tangent bifurcation, and iterating the map at
values of `r` approaching that threshold from below, using
:func:`physicskit.chaos.visualizers.bifurcation.map_bifurcation_sampler`
to generate the raw trajectory rather than the swept diagram, shows exactly
the long laminar episodes punctuated by short chaotic bursts that define
type-I intermittency.

*References:* Y. Pomeau and P. Manneville, "Intermittent Transition to
Turbulence in Dissipative Dynamical Systems," *Commun. Math. Phys.* **74**,
189-197 (1980).

.. minigallery:: ../../examples/chaos/chaos_metrics/plot_intermittency.py

1964 -- 1976 -- Sharkovskii, Li-Yorke, May, and Chaos in Population Biology
----------------------------------------------------------------------------

In 1964, Oleksandr Sharkovskii proved a purely order-theoretic fact about
continuous one-dimensional maps that would not reach the Western literature
for over a decade: the periods of a map's periodic orbits are always
linearly ordered by a specific, non-numerical ordering -- now called the
Sharkovskii ordering -- with 3 at its head, so that the mere existence of a
period-three orbit already forces the coexistence of periodic orbits of
*every* other period. Unaware of this result, published in Ukrainian, James
Yorke and Tien-Yien Li rediscovered the period-three implication
independently eleven years later, in a short 1975 paper whose title
supplied the word "chaos" to the field -- but their genuinely novel
contribution went further than Sharkovskii's order-theoretic count of
periods: they proved that any map with a period-three orbit also carries an
uncountable "scrambled set" of points that are neither periodic nor
asymptotically periodic, wandering forever without settling into any
repeating pattern, a topological signature of disorder that Sharkovskii's
theorem does not by itself supply. The following year, ecologist Robert
May's Nature review "Simple Mathematical Models with Very Complicated
Dynamics" carried the same message to a far wider scientific audience,
arguing that the discrete logistic map -- the simplest textbook model of a
population with limited resources -- passes through exactly this bifurcation
cascade as its growth rate increases, and urged biologists, economists, and
physicists alike not to mistake the resulting complicated, irregular
long-term behavior for measurement noise or an unmodeled random influence:
it can be the deterministic, exact output of an arbitrarily simple rule.

*Implementation:* the same
:class:`physicskit.chaos.systems.maps.LogisticMap` used for Feigenbaum's
universal constant reproduces Li-Yorke's period-three window directly: it
sits at the map's largest periodic island, near ``r ~= 3.8284``, plainly
visible as a stripe of order breaking up the surrounding chaos in
:func:`physicskit.chaos.visualizers.bifurcation.plot_bifurcation_diagram`.

*References:* A. N. Sharkovskii, *Ukr. Math. J.* **16**, 61-71 (1964);
T.-Y. Li and J. A. Yorke, *Am. Math. Monthly* **82**\(10), 985-992 (1975);
R. M. May, *Nature* **261**\(5560), 459-467 (1976).

.. minigallery:: ../../examples/chaos/chaos_metrics/plot_bifurcation_diagram.py

1976 -- The Henon Map and Strange Attractors
--------------------------------------------

Michel Henon, seeking a simpler two-dimensional map that would reproduce
the essential stretch-and-fold mechanism behind Lorenz's three-dimensional
strange attractor without the cost of integrating a differential
equation, introduced the map :math:`x' = 1 - ax^2 + y,\ y' = bx`. At his
classic parameters, :math:`a=1.4,\ b=0.3`, iterating the map produces a
strange attractor with the same qualitative fractal, self-similar
cross-section as a Poincare section of the Lorenz flow -- proof that the
Lorenz attractor's essential geometry could be captured in a model simple
enough to analyze rigorously.

*Implementation:* :class:`physicskit.chaos.systems.maps.HenonMap` uses
exactly these classic parameters as its defaults;
:func:`~physicskit.chaos.visualizers.bifurcation.plot_bifurcation_diagram`
(via :func:`~physicskit.chaos.visualizers.bifurcation.map_bifurcation_sampler`)
sweeps ``a`` to show the period-doubling cascade the map passes through on
its way to that classic attractor.

*References:* M. Henon, *Commun. Math. Phys.* **50**\(1), 69-77 (1976).

.. minigallery:: ../../examples/chaos/maps/plot_henon_map.py

1979 -- The Chirikov-Taylor Standard Map
----------------------------------------

Boris Chirikov introduced the standard map -- a periodically kicked
rotor reduced to a single area-preserving map on the
:math:`(\theta, p)` cylinder -- and, in his landmark 1979 review *A
Universal Instability of Many-Dimensional Oscillator Systems*, used it to
formulate the resonance-overlap criterion: chaos becomes essentially
global once neighboring nonlinear resonances in phase space grow wide
enough to overlap. Because nearly any kicked or periodically driven
nonlinear oscillator reduces locally to this same map, it became the
single most-studied model system in all of nonlinear dynamics, the
standard testbed for both classical KAM breakup and (via its exact
quantization) quantum chaos.

.. math::

   p_{n+1} = p_n + k \sin\theta_n, \qquad
   \theta_{n+1} = \theta_n + p_{n+1}

*Implementation:* :class:`physicskit.chaos.systems.maps.StandardMap`
implements exactly this map; its docstring records Chirikov's own
regimes -- integrable at ``k=0``, chaos onset around ``k~1``, global
(resonance-overlap) chaos for ``k >~ 4-5`` -- and sweeping ``k`` through
:func:`~physicskit.chaos.utils.metrics.map_lyapunov_spectrum` turns that
qualitative picture into a directly measured largest Lyapunov exponent.

*References:* B. V. Chirikov, *Phys. Rep.* **52**\(5), 263-379 (1979).

.. minigallery:: ../../examples/chaos/maps/plot_standard_map.py

1979 -- 1982 -- The Quantum Kicked Rotor and Dynamical Localization
----------------------------------------------------------------------

Chirikov's classical standard map heats without bound once the kick
strength crosses the resonance-overlap threshold: a particle's momentum
random-walks diffusively through the chaotic sea, its kinetic energy
growing linearly in time with no equilibrium in sight (the map-based
cousin of Arnold diffusion in higher-dimensional Hamiltonian systems).
Giulio Casati, Boris Chirikov, Felix Izrailev, and Joseph Ford asked, in
1979, what becomes of this classical heating once the rotor is quantized,
and found numerically that it does not persist: the quantum kicked rotor's
momentum distribution tracks the classical diffusion only briefly before
saturating, its tails decaying exponentially rather than continuing to
spread. Shmuel Fishman, Dov Grempel, and Rafael Prange explained why in
1982 by mapping the quantized kicked rotor's Floquet eigenproblem onto an
effective one-dimensional tight-binding (Anderson) model: the quasi-energy
eigenstates themselves turn out to be exponentially localized in momentum,
in direct analogy with Anderson localization of electrons in a disordered
lattice -- except here the effective "disorder" comes not from any real
spatial randomness but from the quasi-periodic structure of the map's own
kinetic phase. This "dynamical localization" is a purely quantum
interference effect with no classical counterpart, and one of the sharpest
demonstrations that quantizing a classically chaotic system does not
simply reproduce its chaos: destructive interference between paths that
revisit the same momentum after different numbers of kicks arrests the
classical random walk outright.

*Implementation:* :class:`physicskit.chaos.quantum.maps.QuantumKickedRotor`
builds exactly the Floquet operator this analysis quantizes -- alternating
a kick phase and a free-rotation phase joined by the discrete Fourier
transform, in exact correspondence with
:class:`physicskit.chaos.systems.maps.StandardMap` -- and
:meth:`~physicskit.chaos.quantum.maps.QuantumKickedRotor.evolve` propagates
a wavepacket through it kick by kick; its
:meth:`~physicskit.chaos.quantum.maps.QuantumKickedRotor.husimi`
distribution (built on
:func:`physicskit.chaos.quantum.husimi.husimi_function`) directly
visualizes how the packet's spread saturates well short of filling the
chaotic sea that the classical :class:`~physicskit.chaos.systems.maps.StandardMap`
explores freely at the same kick strength.

*References:* G. Casati, B. V. Chirikov, F. M. Izrailev, and J. Ford, in
*Stochastic Behavior in Classical and Quantum Hamiltonian Systems*,
Lecture Notes in Physics **93**, Springer, 334-352 (1979); S. Fishman, D.
R. Grempel, and R. E. Prange, *Phys. Rev. Lett.* **49**, 509-512 (1982).

.. minigallery:: ../../examples/chaos/quantum_chaos/plot_quantum_kicked_rotor.py

1980 -- 1985 -- Benettin's Method for Lyapunov Exponents
--------------------------------------------------------

Giancarlo Benettin and collaborators (1980) turned the Lyapunov
exponent -- Aleksandr Lyapunov's 1892 measure of how fast nearby
trajectories of a dynamical system diverge -- into a practical numerical
algorithm: evolve a small orthonormal frame of tangent vectors alongside
the trajectory under the linearized dynamics, periodically
re-orthonormalizing it with a QR decomposition to prevent every vector
from collapsing onto the single fastest-growing direction, and accumulate
the logarithmic growth rate of each axis. Alan Wolf and collaborators
(1985) popularized a closely related direct estimator for experimental
time series. Because a positive largest Lyapunov exponent is by far the
most widely used operational *definition* of chaos, this pair of methods
turned "is this system chaotic?" from a qualitative judgment into a
number.

*Implementation:* :func:`physicskit.chaos.utils.metrics.benettin_lyapunov_spectrum`
and :func:`~physicskit.chaos.utils.metrics.map_lyapunov_spectrum` implement
exactly the Benettin QR method, for flows and maps respectively;
:func:`~physicskit.chaos.utils.metrics.lyapunov_exponent_from_divergence`
implements the direct-divergence estimator. The generalized baker's map's
:meth:`~physicskit.chaos.systems.maps.BakersMap.lyapunov_exponents` gives
the rare case of an exact, closed-form answer, used to validate all three
numerically.

*References:* G. Benettin et al., *Meccanica* **15**, 9-20 and 21-30
(1980); A. Wolf et al., *Physica D* **16**\(3), 285-317 (1985);
foundational: A. M. Lyapunov, doctoral thesis (1892).

.. minigallery::
   ../../examples/chaos/chaos_metrics/plot_lyapunov_divergence.py
   ../../examples/chaos/chaos_metrics/plot_lyapunov_spectrum.py
   ../../examples/chaos/maps/plot_bakers_map.py

1981 -- 1993 -- Takens' Embedding Theorem and Experimental Chaos
------------------------------------------------------------------

Every tool above assumes a known equation of motion to integrate. Real
experimental data -- a single scalar voltage trace, a fluid probe's
velocity record -- offers no such thing, only a sequence of numbers
sampled from *some* unknown dynamical system. Floris Takens showed, in his
1981 paper "Detecting Strange Attractors in Turbulence," that this is
enough: for generic systems and a generic observable, stacking delayed
copies of a single scalar time series, :math:`\mathbf{y}(t) =
\big(x(t),\,x(t-\tau),\,x(t-2\tau),\,\ldots,\,x(t-(d-1)\tau)\big)`, into a
sufficiently high-dimensional space reconstructs an attractor that is
diffeomorphic to the true (unobserved) one -- the reconstructed and true
attractors share every dynamical invariant, from Lyapunov exponents to
fractal dimension, even though only one scalar channel was ever measured.
Two further methodological breakthroughs made the theorem practically
usable on noisy, finite data: Michael Rosenstein and collaborators' 1993
algorithm extracts the largest Lyapunov exponent directly from a
delay-embedded time series by tracking how nearby reconstructed
trajectories diverge, with no equations of motion required at any step;
and James Theiler and collaborators' 1992 method of surrogate data --
randomizing a series' phases while preserving its power spectrum and
amplitude distribution -- gives a rigorous statistical null hypothesis
against which a measured "chaotic" signature can be tested, so a positive
Lyapunov exponent or a fractal dimension is not mistaken for an artifact
of linear, filtered noise. Together, embedding, exponent estimation, and
surrogate testing turned chaos from a property of equations into
something directly measurable in a laboratory time series.

*Implementation:* :func:`physicskit.chaos.utils.timeseries.delay_embed`
implements exactly Takens' delay-coordinate reconstruction;
:func:`~physicskit.chaos.utils.timeseries.rosenstein_lyapunov` (built on
:func:`~physicskit.chaos.utils.timeseries.average_log_divergence`)
implements the Rosenstein algorithm directly on top of it, and
:func:`~physicskit.chaos.utils.timeseries.surrogate_test`, backed by
:func:`~physicskit.chaos.utils.timeseries.iaaft_surrogate`'s
iterative-amplitude-adjusted-Fourier-transform surrogates, reproduces
Theiler et al.'s significance test -- all three applicable to a bare
scalar time series with no known equations of motion at all, unlike every
other Lyapunov or dimension estimator in this package.

*References:* F. Takens, *Lecture Notes in Mathematics* **898**, Springer,
366-381 (1981); M. T. Rosenstein et al., *Physica D* **65**, 117-134
(1993); J. Theiler et al., *Physica D* **58**, 77-94 (1992).

.. minigallery:: ../../examples/chaos/chaos_metrics/plot_timeseries_analysis.py

1982 -- D'Humieres, Beasley, Huberman, and Libchaber's Forced Pendulum
-------------------------------------------------------------------------

Feigenbaum's universality was discovered in an abstract one-dimensional
map; the natural next question was whether the same period-doubling
route to chaos would survive intact in an actual mechanical system, with
inertia, viscous damping, and continuous-time dynamics rather than a
single discrete iteration. Dominique D'Humieres, Malcolm Beasley,
Bernardo Huberman, and Albert Libchaber answered it in their 1982 paper
"Chaotic States and Routes to Chaos in the Forced Pendulum" (*Physical
Review A* 26, 3483): studying the sinusoidally driven, damped pendulum --
realized experimentally as a phase-locked-loop electronic circuit obeying
exactly the same equation of motion -- they mapped out, as the forcing
amplitude is swept, the same cascade of period-doubling bifurcations into
chaos, interspersed with windows of periodic behavior, that the logistic
map had already shown in the abstract. It was one of the clearest early
demonstrations that Feigenbaum's route to chaos is not a peculiarity of
one-dimensional maps but a generic feature of forced nonlinear
oscillators, mechanical or electronic alike.

.. math::

   \ddot\theta + \gamma\dot\theta + \frac{g}{l}\sin\theta = A\cos(\omega_d t)

*Implementation:* :class:`physicskit.chaos.systems.continuous.DrivenPendulum`
integrates exactly this equation; sampling its
:meth:`~physicskit.chaos.systems.continuous.DrivenPendulum.rhs` once per
forcing period with
:func:`physicskit.chaos.visualizers.bifurcation.stroboscopic_bifurcation_sampler`
and sweeping the forcing amplitude with
:func:`~physicskit.chaos.visualizers.bifurcation.plot_bifurcation_diagram`
reproduces the same period-doubling cascade as
:class:`physicskit.chaos.systems.maps.LogisticMap`, this time in a genuine
forced mechanical oscillator rather than an abstract map;
:func:`physicskit.chaos.visualizers.dynamic_plots.animate_driven_pendulum`
animates the pendulum swinging under damping and periodic forcing
directly.

.. minigallery:: ../../examples/chaos/continuous_systems/plot_driven_pendulum.py

1983 -- Mandelbrot and the Correlation Dimension
------------------------------------------------

Benoit Mandelbrot's *The Fractal Geometry of Nature* (1982) popularized
the idea that strange attractors, like coastlines and mountain ranges,
have a well-defined but generally *non-integer* dimension, quantifying
how densely a self-similar set fills the space it lives in. The following
year, Peter Grassberger and Itamar Procaccia gave the first practical
algorithm for measuring this dimension directly from a finite set of
trajectory points -- the correlation dimension -- by counting how the
fraction of point pairs closer together than :math:`\varepsilon` scales
as :math:`\varepsilon \to 0`, converging far faster with limited data than
the older box-counting approach.

*Implementation:* :func:`physicskit.chaos.utils.dimension.box_counting_dimension`
implements the classical box-counting (capacity) dimension;
:func:`~physicskit.chaos.utils.dimension.correlation_dimension` implements
the Grassberger-Procaccia algorithm directly.

*References:* B. B. Mandelbrot, *The Fractal Geometry of Nature* (Freeman,
1982); P. Grassberger and I. Procaccia, *Physica D* **9**, 189-208 (1983),
and *Phys. Rev. Lett.* **50**, 346-349 (1983).

.. minigallery:: ../../examples/chaos/chaos_metrics/plot_fractal_dimension.py

1983 -- Jensen, Bak and Bohr: The Complete Devil's Staircase
-------------------------------------------------------------

Mogens Høgh Jensen, Per Bak and Tomas Bohr followed the Arnold tongues of
the circle map up to the critical coupling :math:`K = 1`, where the map
stops being invertible. There the mode-locked steps of the winding number
fill the whole :math:`\Omega` axis: the staircase is complete, and the
quasiperiodic values of :math:`\Omega` that remain form a Cantor set of
zero measure. From the widths of the steps they measured its fractal
dimension, and argued that the value is universal for maps with a cubic
inflection point, the critical point of the transition from
quasiperiodicity to chaos,

.. math::

    N(r) = \frac{1 - S(r)}{r} \propto r^{-D}, \qquad D \approx 0.87,

where :math:`S(r)` is the total width of steps wider than :math:`r`.

*Implementation:* :func:`~physicskit.chaos.systems.maps.winding_number`
draws the staircase, and the exact step widths from
:func:`~physicskit.chaos.systems.maps.mode_locking_interval` for all
:math:`q \le 30` give :math:`D` from the scaling of the gaps.

*References:* M. H. Jensen, P. Bak and T. Bohr, *Phys. Rev. Lett.* **50**,
1637-1639 (1983); *Phys. Rev. A* **30**, 1960-1969 and 1970-1981 (1984).

.. minigallery:: ../../examples/chaos/maps/plot_circle_map_devils_staircase.py

1983 -- 1985 -- Chua's Circuit: Chaos Confirmed in Hardware
-----------------------------------------------------------

Leon Chua designed, in 1983, the simplest possible electronic circuit --
two capacitors, one inductor, one resistor, and a single piecewise-linear
nonlinear resistor (the "Chua diode") -- explicitly to prove that chaos
was not a numerical artifact of digital simulation but a genuine physical
phenomenon. That original 1983 design was never itself written up as a
stand-alone paper: Tomasz Matsumoto published the first simulation in
1984, and Gui-Qing Zhong and Franco Ayrom built and measured real hardware
in 1985, observing exactly the predicted double-scroll attractor -- two
spiral lobes with the trajectory switching unpredictably between them --
before Chua, Motomasa Komuro, and Matsumoto gave the complete mathematical
formalization in 1986, including a rigorous proof via the Shil'nikov
criterion that the circuit's equations really do generate chaos. It
remains the canonical example of experimentally verified chaos in a
physical system simple enough to build on a breadboard.

*Implementation:* :class:`physicskit.chaos.systems.continuous.Chua`
integrates exactly this circuit's equations, including the piecewise-linear
diode characteristic, and reproduces the double-scroll attractor at the
classic parameters; :func:`~physicskit.chaos.visualizers.divergence.plot_lyapunov_divergence`
confirms the attractor is genuinely chaotic by tracking the exponential
separation of two initially nearby trajectories.

*References:* T. Matsumoto, *IEEE Trans. Circuits Syst.* **CAS-31**\(12),
1055-1058 (1984); G.-Q. Zhong and F. Ayrom, *Int. J. Circuit Theory Appl.*
**13**\(1), 93-98 (1985); full formalization L. O. Chua, M. Komuro, and T.
Matsumoto, *IEEE Trans. Circuits Syst.* **CAS-33**\(11), 1072-1118 (1986).

.. minigallery:: ../../examples/chaos/continuous_systems/plot_chua_circuit.py

1984 -- Quantum Chaos: Scars and the BGS Conjecture
---------------------------------------------------

Quantizing a classically chaotic system raises an immediate puzzle: the
linear Schrodinger equation has none of the exponential sensitivity that
defines classical chaos, so where does the classical chaos go? Eric
Heller found part of the answer in 1984: some quantum eigenstates of a
classically chaotic billiard show anomalously enhanced density along
individual unstable classical periodic orbits -- "scars" -- rather than
spreading uniformly as naive intuition would suggest. That same year,
Oriol Bohigas, Marie-Joya Giannoni, and Charles Schmit conjectured that
the statistical fluctuations of a chaotic quantum system's energy levels
universally match those of the appropriate random-matrix ensemble,
while classically integrable systems instead show uncorrelated
(Poissonian) level statistics -- the Bohigas-Giannoni-Schmit conjecture,
still the organizing principle of quantum chaos today.

*Implementation:* :class:`physicskit.chaos.quantum.billiards.QuantumBilliard`
solves for the Dirichlet eigenstates of any billiard shape in this
package, with
:meth:`~physicskit.chaos.quantum.billiards.QuantumBilliard.weyl_counting_function`
giving the smooth level-counting baseline whose *fluctuations* are exactly
what BGS statistics describe; the exactly-quantized, exactly-unitary
:class:`physicskit.chaos.quantum.maps.QuantumKickedRotor` (already
introduced above for its role in dynamical localization) and
:class:`~physicskit.chaos.quantum.maps.QuantumBakersMap` (Floquet
quantizations of the Standard and Baker's maps) are the map-based
counterparts, and
:func:`physicskit.chaos.quantum.husimi.husimi_function` visualizes a
quantum state's Husimi distribution directly against the classical phase
space it approaches -- including scarring on the classical orbits Heller
identified.

*References:* E. J. Heller, *Phys. Rev. Lett.* **53**\(16), 1515-1518
(1984); O. Bohigas, M.-J. Giannoni, and C. Schmit, *Phys. Rev. Lett.*
**52**\(1), 1-4 (1984).

.. minigallery::
   ../../examples/chaos/quantum_chaos/plot_quantum_billiard_eigenstates.py
   ../../examples/chaos/quantum_chaos/plot_quantum_bakers_map.py

1990 -- Pecora and Carroll: Synchronizing Chaotic Systems
---------------------------------------------------------

Sensitive dependence on initial conditions seemed to rule out two chaotic
systems ever running in step. Louis Pecora and Thomas Carroll showed in
1990 that a chaotic system can force a copy of part of itself into exact
synchrony. A Lorenz transmitter sends one variable, say :math:`x(t)`, to a
receiver that integrates the remaining equations with :math:`x(t)` in
place of its own,

.. math::

    \dot y' = x(\rho - z') - y', \qquad \dot z' = x y' - \beta z',

and :math:`(y', z')` converges to :math:`(y, z)` from any start when both
conditional Lyapunov exponents of the receiver are negative. Whether that
happens depends on which variable is sent: the :math:`x` and :math:`y`
drives synchronize, the :math:`z` drive does not. They built the effect
with electronic circuits, and it became the basis of proposals for
chaos-based secure communication.

*Implementation:* :class:`~physicskit.chaos.systems.synchronization.PecoraCarrollLorenz`
integrates transmitter and receiver together for each drive, and
:meth:`~physicskit.chaos.systems.synchronization.PecoraCarrollLorenz.conditional_lyapunov_exponents`
computes the receiver's exponents by the Benettin QR method.

*References:* L. M. Pecora and T. L. Carroll, *Phys. Rev. Lett.* **64**,
821-824 (1990).

.. minigallery:: ../../examples/chaos/synchronization/plot_pecora_carroll_synchronization.py

1990 -- Ott, Grebogi and Yorke: Controlling Chaos
-------------------------------------------------

Edward Ott, Celso Grebogi and James Yorke turned the instability of chaos
into an advantage. A chaotic attractor is dense with unstable periodic
orbits, and an ergodic chaotic orbit eventually passes close to each of
them. Linearizing the map about a chosen orbit, they computed the small
parameter change that pushes the next point onto that orbit's stable
manifold,

.. math::

    \delta p_n = -\frac{\lambda_u\,\mathbf f_u\cdot\delta z_n}{\mathbf f_u\cdot\mathbf w},

and applied it only when it was below a fixed small bound. The controller
waits for the chaos to bring the orbit near the target, then holds it
there with kicks that shrink to nothing. Their example was the Henon map,
and the method was soon used on a magnetoelastic ribbon, lasers and
cardiac tissue.

*Implementation:* :func:`~physicskit.chaos.systems.synchronization.ogy_control`
stabilizes the Henon map's saddle fixed point with bounded kicks to
:math:`a`, recording the orbit, the kicks and the iteration of capture.

*References:* E. Ott, C. Grebogi and J. A. Yorke, *Phys. Rev. Lett.*
**64**, 1196-1199 (1990).

.. minigallery:: ../../examples/chaos/synchronization/plot_ogy_chaos_control.py

See Also
--------

- :doc:`/api/chaos`
- :doc:`/history/condensed_breakthroughs`
- :doc:`/history/fields_breakthroughs`
