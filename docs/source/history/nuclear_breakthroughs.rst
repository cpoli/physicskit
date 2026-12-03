Breakthroughs in Nuclear Physics
================================


.. include:: /_generated/nav/nuclear.rst

.. epigraph::

   "It was quite the most incredible event that has ever happened to me in
   my life. It was almost as incredible as if you fired a 15-inch shell at
   a piece of tissue paper and it came back and hit you."

   -- Ernest Rutherford, recalling the Geiger-Marsden alpha-scattering
   results, 1911

Nuclear physics began with an accident on a cloudy Paris afternoon.
Within half a century it had found the nucleus, taken it apart, and
learned to split it. Two pictures run through that history. The first
treats the nucleus as a charged liquid drop, whose surface tension and
Coulomb repulsion explain binding energies, the stability of iron, and
fission. The second treats it as a few nucleons moving in a common
well, whose shells explain the magic numbers. Around them sit the
measurements that made the subject quantitative: decay constants and
half-lives, the Rutherford cross section, resonance widths, and the
stopping of fast particles in matter. This chronology traces those
breakthroughs from the discovery of radioactivity to the shell model
and the Mössbauer effect,
each with a pointer to the code in :mod:`physicskit.nuclear` and a short
runnable example that reproduces its signature result.

.. contents:: Timeline
   :local:
   :depth: 1

1896 -- Becquerel's Discovery of Radioactivity
-----------------------------------------------

Henri Becquerel set out to test whether phosphorescent uranium salts,
after exposure to sunlight, emitted the newly discovered X-rays. A run
of overcast days in Paris left his photographic plates, wrapped in
opaque paper with a uranium salt sample on top, undeveloped in a drawer
for several days with no sunlight at all -- yet on developing them anyway
he found a sharp image of the sample, exposed with no external excitation
whatsoever. The uranium itself was spontaneously emitting penetrating
radiation, unprompted by light, chemistry, or any known energy source.
This chance observation -- Becquerel rays, soon renamed radioactivity by
Marie Curie -- opened an entirely new domain of physics: matter that
transforms itself, releasing energy from within the atom, at a rate

.. math::

   A(t) = -\frac{dN}{dt} = \lambda N(t)

set by nothing but the sample itself, exactly the blackening rate that
exposed Becquerel's plate.

*Connection:* every quantity in :mod:`physicskit.nuclear.radioactivity` --
the decay constant returned by :func:`~physicskit.nuclear.radioactivity.decay_constant`,
the population :func:`~physicskit.nuclear.radioactivity.radioactive_decay_number`,
the :func:`~physicskit.nuclear.radioactivity.activity` of a sample -- is a
precise, quantitative descendant of Becquerel's qualitative observation
that a lump of uranium salt spontaneously exposes a photographic plate.

*References:* H. Becquerel, "Sur les radiations émises par
phosphorescence," C. R. Acad. Sci. 122, 420-421 (1896); follow-up notes,
*ibid.* pp. 501-503 and 559-564.

.. minigallery:: ../../examples/nuclear/radioactivity/plot_03_becquerel_uranium_plate.py

1902-1903 -- Rutherford and Soddy's Law of Radioactive Decay
--------------------------------------------------------------

Working with thorium compounds at McGill, Ernest Rutherford and Frederick
Soddy showed that radioactivity is the signature of one element
transmuting into another: a parent atom spontaneously converts to a
different "daughter" element, and the number of parent atoms remaining
falls off exponentially in time,

.. math::

   N(t) = N_0\, e^{-\lambda t},

with decay constant :math:`\lambda` characteristic of the parent species
and independent of temperature, pressure, or chemical environment --
a striking sign that the process is nuclear, not chemical. Their 1902-1903
papers, "The Cause and Nature of Radioactivity" and "Radioactive Change,"
introduced both the disintegration theory of radioactivity and the
notion of a characteristic period (later formalized as the half-life
:math:`t_{1/2} = \ln 2/\lambda`) at which half of any sample decays.

*Implementation:* :func:`physicskit.nuclear.radioactivity.decay_constant` and
:func:`~physicskit.nuclear.radioactivity.half_life` convert between
:math:`\lambda` and :math:`t_{1/2}`;
:func:`~physicskit.nuclear.radioactivity.radioactive_decay_number` evaluates
:math:`N(t)` exactly, and :func:`~physicskit.nuclear.radioactivity.activity`
gives the corresponding decay rate :math:`-dN/dt = \lambda N`.

*References:* E. Rutherford and F. Soddy, "The Cause and Nature of
Radioactivity, Parts I and II," Phil. Mag. Ser. 6, 4, 370-396 and
569-585 (1902); "Radioactive Change," Phil. Mag. 5, 576-591 (1903).

.. minigallery:: ../../examples/nuclear/radioactivity/plot_01_decay_law.py

1910 -- Bateman's Equations for Radioactive Decay Chains
------------------------------------------------------------

Real radioactive samples rarely decay in one step: uranium and thorium
each head long chains of successive daughters, each one itself unstable.
Harry Bateman, prompted by correspondence with Rutherford, solved the
resulting linear system of coupled decay equations in closed form,
giving the population of the :math:`n`-th species in a chain
:math:`N_1 \to N_2 \to \cdots \to N_n` at time :math:`t` as an explicit
sum of exponentials in the decay constants
:math:`\lambda_1, \ldots, \lambda_n`:

.. math::

   N_k(t) = N_0\Big(\prod_{i=1}^{k-1}\lambda_i\Big)
   \sum_{i=1}^{k}\frac{e^{-\lambda_i t}}
   {\prod_{j=1,j\neq i}^{k}(\lambda_j-\lambda_i)}.

Published in 1910 in the *Proceedings of the Cambridge Philosophical
Society* -- decades before its most important applications in nuclear
reactor physics and radioactive dating existed -- Bateman's solution
remains the standard closed-form answer to the decay-chain problem.

*Implementation:* :func:`physicskit.nuclear.radioactivity.bateman_decay_chain`
evaluates exactly this closed-form solution for an arbitrary chain of
decay constants and initial populations ``N0``, and
:func:`physicskit.nuclear.visualizers.plot_decay_chain` plots the
resulting populations directly;
:func:`physicskit.nuclear.visualizers.animate_decay_chain_bars` animates
the same populations as a bar chart evolving frame by frame, watching the
parent deplete and each daughter rise and then fall in its turn.

*References:* H. Bateman, "The solution of a system of differential
equations occurring in the theory of radioactive transformations," Proc.
Cambridge Phil. Soc. 15, 423-427 (1910).

.. minigallery:: ../../examples/nuclear/radioactivity/plot_02_decay_chains.py

1911 -- Rutherford Scattering and the Discovery of the Nucleus
------------------------------------------------------------------

Interpreting Hans Geiger and Ernest Marsden's 1909 observation that a
small fraction of alpha particles fired at a thin gold foil bounced back
at large angles -- utterly unexpected under J. J. Thomson's diffuse
"plum pudding" atomic model, and at that stage still only a qualitative
anomaly with no theory to explain it -- Rutherford showed in 1911 that
the results implied nearly all of an atom's mass and positive charge is
concentrated in a minuscule central nucleus. Treating the alpha particle
and nucleus as point charges interacting via the Coulomb force, he
derived the differential cross section for elastic Coulomb scattering,

.. math::

   \frac{d\sigma}{d\Omega} = \left(\frac{Z_1 Z_2 \alpha}{4 E_{\rm kin}}\right)^2
   \frac{1}{\sin^4(\theta/2)},

predicting the full :math:`1/\sin^4(\theta/2)` angular dependence of the
scattered alpha particles, including the fraction expected at the large
angles that had first drawn attention to the anomaly. The precise
quantitative test of that prediction did not come until two years later:
Geiger and Marsden's 1913 measurements, scanning the scattering rate
across a wide range of angles, foil thicknesses, and alpha-particle
velocities, confirmed Rutherford's formula point for point and remain,
to this day, the textbook experimental verification of the existence of
the atomic nucleus.

*Implementation:* :func:`physicskit.nuclear.scattering.rutherford_dsigma_domega`
implements this formula directly (with
:data:`~physicskit.nuclear.units.ALPHA_FS` as its default
coupling constant), and
:func:`~physicskit.nuclear.scattering.impact_parameter` recovers the
classical impact parameter :math:`b(\theta)` behind a given scattering
angle -- the geometric quantity Rutherford used to argue that the
nucleus's size sets a lower bound on how close an alpha particle can
approach before the inverse-square law must break down.

*References:* E. Rutherford, "The Scattering of alpha and beta Particles
by Matter and the Structure of the Atom," Phil. Mag. Ser. 6, 21, 669-688
(1911). The qualitative large-angle anomaly that motivated the theory:
H. Geiger and E. Marsden, Proc. R. Soc. A 82, 495-500 (1909). The
definitive quantitative test, published two years after Rutherford's
theory: H. Geiger and E. Marsden, Phil. Mag. 25, 604-623 (1913).

.. minigallery:: ../../examples/nuclear/reactions/plot_01_rutherford_scattering.py

1911 -- Geiger and Nuttall: Alpha Range and Lifetime
------------------------------------------------------

Hans Geiger and John Nuttall measured the ranges in air of the alpha
particles from the uranium, thorium and actinium series and set them
against the emitters' decay constants. On a log-log plot each series
fell on a straight line: the longer an alpha's range, the more energetic
it was and the shorter-lived its parent. The effect is enormous. Across
the even-even emitters from polonium to uranium a factor of two in alpha
energy spans more than twenty orders of magnitude in half-life, from
the 0.3 µs of polonium-212 to the 4.5 billion years of uranium-238.
Written in terms of the decay energy :math:`Q` and the daughter charge
:math:`Z`, the law reads

.. math::

   \log_{10} t_{1/2} = a\,\frac{Z}{\sqrt{Q}} + b .

It stayed an empirical rule for seventeen years. Classically an alpha
with 4-9 MeV cannot escape a Coulomb barrier of some 25 MeV at all; the
explanation came in 1928, when Gamow, and Gurney and Condon, treated the
decay as quantum tunnelling (see the quantum history). The tunnelling
probability :math:`e^{-2G}` has a Gamow factor :math:`G` proportional to
:math:`Z/\sqrt{Q}` for a barrier much higher than :math:`Q`, which is
the Geiger-Nuttall line.

*Implementation:* :func:`physicskit.nuclear.alpha_decay.geiger_nuttall_fit`
fits the law to measured half-lives.
:func:`~physicskit.nuclear.alpha_decay.gamow_factor` evaluates the WKB
integral through the Coulomb barrier, and
:func:`~physicskit.nuclear.alpha_decay.alpha_half_life` turns it into a
half-life that lands within a factor of 100 of uranium-238 and
polonium-212, 24 decades apart.

*References:* H. Geiger and J. M. Nuttall, "The ranges of the α
particles from various radioactive substances and a relation between
range and period of transformation," Phil. Mag. Ser. 6, 22, 613-621
(1911). G. Gamow, Z. Phys. 51, 204-212 (1928); R. W. Gurney and E. U.
Condon, Nature 122, 439 (1928). K. S. Krane, *Introductory Nuclear
Physics* (Wiley, 1988), section 8.4.

.. minigallery:: ../../examples/nuclear/radioactivity/plot_04_geiger_nuttall_law.py

1930 -- Bethe's Stopping-Power Formula and the Bragg Peak
-------------------------------------------------------------

By 1904 William Henry Bragg had found that alpha particles from radium
have a definite range in air, and that they ionise most strongly near
the end of it. Niels Bohr's classical theory of 1913 explained the
energy loss as many small momentum transfers to atomic electrons, but it
had no way to fix the minimum transfer. In 1930 Hans Bethe redid the
calculation with the Born approximation of quantum mechanics. In the
modern PDG form, the mean energy loss per unit areal density is

.. math::

   -\frac{1}{\rho}\frac{dE}{dx} = K z^2 \frac{Z}{A}\frac{1}{\beta^2}
   \left[\frac12\ln\frac{2m_ec^2\beta^2\gamma^2 W_{\max}}{I^2}
   - \beta^2\right],

where the projectile has charge :math:`ze` and speed :math:`\beta c`,
:math:`W_{\max}` is the largest energy a single electron can receive,
and :math:`I` is the material's mean excitation energy. The
:math:`1/\beta^2` factor is the whole story of the Bragg peak. A
particle that has slowed down loses energy faster, so it slows faster
still, and deposits most of its energy in a sharp peak just before it
stops. That is why proton beams can treat deep tumours while sparing the
tissue in front of them.

*Implementation:* :func:`physicskit.nuclear.stopping.bethe_stopping_power`
evaluates the formula above (without the shell and density-effect
corrections), :func:`~physicskit.nuclear.stopping.csda_range` integrates
its inverse to the continuous-slowing-down range, and
:func:`~physicskit.nuclear.stopping.bragg_curve` gives the energy
deposited against depth. For protons in water both stay within 1% of
NIST PSTAR between 10 and 200 MeV.

*References:* H. Bethe, "Zur Theorie des Durchgangs schneller
Korpuskularstrahlen durch Materie," Ann. Phys. 397, 325-400 (1930).
W. H. Bragg and R. Kleeman, Phil. Mag. 8, 726-738 (1904). Particle Data
Group, "Passage of particles through matter," eq. 34.5. K. S. Krane,
*Introductory Nuclear Physics* (Wiley, 1988), section 7.1.

.. minigallery:: ../../examples/nuclear/reactions/plot_07_bethe_stopping_bragg_peak.py

1932 -- Chadwick's Discovery of the Neutron
------------------------------------------------

For two decades after Rutherford's nuclear model, the nucleus was
assumed to be built from protons and enough bound electrons to fix its
charge -- a picture in tension with nuclear spin statistics and unable to
explain the strange, highly penetrating, electrically neutral radiation
Bothe and Becker (and then Irene and Frederic Joliot-Curie) had observed
coming from beryllium bombarded by alpha particles. James Chadwick showed
by careful energy-momentum bookkeeping that this radiation could not be
gamma rays, as others supposed, but had to be a new, roughly
proton-mass, electrically neutral particle: the neutron. This single
discovery replaced the proton-electron nucleus with the modern
proton-neutron picture, at a stroke resolving the spin-statistics puzzle
and supplying the second fundamental constituent every nuclear model
since has been built from -- a nucleus of mass number :math:`A` and
atomic number :math:`Z` is exactly :math:`Z` protons and :math:`N=A-Z`
neutrons.

*Connection:* the neutron and proton counts ``N = A - Z`` and ``Z`` that
parametrize every nucleus in :mod:`physicskit.nuclear.structure` --
:func:`~physicskit.nuclear.structure.semf_binding_energy`,
:func:`~physicskit.nuclear.structure.binding_energy_per_nucleon`, and
:func:`~physicskit.nuclear.structure.q_value` -- presuppose exactly the
proton-neutron nucleus Chadwick's discovery established; none of them
are expressible in the proton-electron model it replaced, which has no
independent way to vary :math:`N` at fixed :math:`Z`.

*References:* J. Chadwick, "Possible Existence of a Neutron," Nature
129, 312 (1932); "The Existence of a Neutron," Proc. R. Soc. A 136,
692-708 (1932).

.. minigallery:: ../../examples/nuclear/reactions/plot_02_chadwick_neutron.py

1932 -- Cockcroft and Walton: The First Artificial Nuclear Disintegration
------------------------------------------------------------------------------

Using a voltage-multiplying accelerator of their own design, John
Cockcroft and Ernest Walton fired protons, accelerated through only
about 700 kV, at a lithium-7 target and observed it split into two
alpha particles,

.. math::

   {}^{1}\mathrm{H} + {}^{7}\mathrm{Li} \;\longrightarrow\; 2\,{}^{4}\mathrm{He},

the first nuclear reaction ever induced entirely by artificially
accelerated particles -- "splitting the atom" in the popular press of the
day. Measuring the kinetic energy of the outgoing alpha particles with a
scintillation screen, they found it matched, to within experimental
error, the energy predicted from the reactants' and products' mass
difference via :math:`Q = \Delta m\,c^2`: the first direct, quantitative
laboratory verification of Einstein's mass-energy relation in a nuclear
reaction, for which Cockcroft and Walton shared the 1951 Nobel Prize in
Physics.

*Implementation:* :func:`physicskit.nuclear.structure.q_value` computes
exactly this mass-difference energy release, :math:`Q=\sum m_{\rm
reactants}-\sum m_{\rm products}`, for an arbitrary reaction's rest
masses.

*References:* J. D. Cockcroft and E. T. S. Walton, Proc. R. Soc. A 137,
229-242 (1932); earlier preliminary note, Proc. R. Soc. A 136, 619-630
(1932).

.. minigallery:: ../../examples/nuclear/reactions/plot_03_cockcroft_walton_disintegration.py

1935 -- The Weizsacker Semi-Empirical Mass Formula
------------------------------------------------------

Carl Friedrich von Weizsacker combined the liquid-drop picture of the
nucleus -- treating it as an incompressible fluid of nucleons held
together by a short-range, saturating force -- with quantum corrections
for symmetry and pairing into a single closed-form estimate of nuclear
binding energy as a function of mass number :math:`A` and atomic number
:math:`Z`:

.. math::

   B(Z,A) = a_V A - a_S A^{2/3} - a_C \frac{Z(Z-1)}{A^{1/3}}
   - a_A \frac{(A-2Z)^2}{A} + \delta(A,Z),

a volume term, a surface term (penalizing nucleons at the drop's
"surface"), a Coulomb repulsion term, an asymmetry term favoring
:math:`N \approx Z`, and a pairing term rewarding even-even
configurations. Despite its simplicity -- five fitted constants
standing in for the full many-body problem -- the semi-empirical mass
formula (SEMF) reproduces the binding energy of nearly every known
nuclide to a few percent, explains the peak of nuclear stability near
iron, and correctly predicts that both very light and very heavy nuclei
can release energy: by fusion in the first case, fission in the second.

*Implementation:* :func:`physicskit.nuclear.structure.semf_binding_energy`
evaluates :math:`B(Z,A)` exactly as above, and
:func:`~physicskit.nuclear.structure.binding_energy_per_nucleon` gives
:math:`B(Z,A)/A`, whose maximum near iron this formula was the first to
explain quantitatively.

*References:* C. F. von Weizsäcker, "Zur Theorie der Kernmassen," Z.
Phys. 96, 431-458 (1935).

.. minigallery:: ../../examples/nuclear/structure/plot_01_weizsacker_semf.py

1935 -- Yukawa's Meson Theory of the Nuclear Force
-----------------------------------------------------

The nuclear force is strong, but it reaches only about the size of a
nucleus, a femtometre or two. Hideki Yukawa explained that short range
in 1935 by letting the force be carried by a new particle with mass.
A virtual quantum of rest energy :math:`mc^2` can exist only for a time
:math:`\hbar/mc^2`, so it can travel at most a distance
:math:`a=\hbar/mc` before it must be reabsorbed. The static field of
such a quantum obeys :math:`(\nabla^2 - 1/a^2)\phi = 0` away from its
source, giving the Yukawa potential

.. math::

   V(r) = -g^2\,\frac{e^{-r/a}}{r},

Coulomb's law cut off exponentially beyond the range :math:`a`. Running
the argument backwards, a range of about 1.4 fm requires a carrier of
about 140 MeV, some 270 electron masses. The muon found in 1936-1937
had nearly the right mass but hardly interacted with nuclei. The real
meson, the pion at 139.6 MeV, was found in 1947, and Yukawa received the
1949 Nobel Prize.

*Implementation:* :func:`physicskit.nuclear.forces.yukawa_potential`
evaluates :math:`V(r)`, :func:`~physicskit.nuclear.forces.yukawa_range`
gives the range :math:`\hbar c/mc^2` for a carrier of given mass, and
:func:`~physicskit.nuclear.forces.meson_mass_from_range` runs Yukawa's
estimate in reverse.

*References:* H. Yukawa, "On the Interaction of Elementary Particles.
I," Proc. Phys.-Math. Soc. Japan 17, 48-57 (1935). K. S. Krane,
*Introductory Nuclear Physics* (Wiley, 1988), section 4.5.

.. minigallery:: ../../examples/nuclear/structure/plot_03_yukawa_meson_range.py

1935 -- Bethe and Peierls: The Deuteron and the Range of the Nuclear Force
-----------------------------------------------------------------------------

The deuteron is the simplest nucleus: one proton and one neutron, bound
by only 2.22 MeV, with no excited states. Bethe and Peierls showed in
1935 how much that single number tells about the force between
nucleons. Model the force as an attractive square well of depth
:math:`V_0` and range :math:`R`. The s-wave radial function is
:math:`u=A\sin kr` inside and :math:`u=Be^{-\kappa r}` outside, with
:math:`k=\sqrt{2\mu(V_0-B)}/\hbar` and :math:`\kappa=\sqrt{2\mu B}/\hbar`.
Matching the logarithmic derivative at :math:`r=R` gives

.. math::

   k\cot kR = -\kappa .

Because the binding is so weak, :math:`kR` sits just above
:math:`\pi/2`. The well is barely deep enough to hold one bound state,
about 35 MeV for :math:`R\approx2` fm, and only the product
:math:`V_0R^2` is fixed by the binding energy. The outside tail falls
off over :math:`1/\kappa\approx4.3` fm, twice the force's range, so the
two nucleons spend most of their time outside the well. Bethe and
Peierls used the same wavefunction to calculate the photodisintegration
cross section of the deuteron.

*Implementation:* :func:`physicskit.nuclear.deuteron.deuteron_well_depth`
solves the matching condition for :math:`V_0`,
:func:`~physicskit.nuclear.deuteron.deuteron_binding_energy` inverts it,
:func:`~physicskit.nuclear.deuteron.deuteron_kappa` gives
:math:`\kappa`, and
:func:`~physicskit.nuclear.deuteron.deuteron_wavefunction` returns the
normalised :math:`u(r)`.

*References:* H. A. Bethe and R. Peierls, "Quantum Theory of the
Diplon," Proc. R. Soc. Lond. A 148, 146-156 (1935). K. S. Krane,
*Introductory Nuclear Physics* (Wiley, 1988), section 4.1.

.. minigallery:: ../../examples/nuclear/structure/plot_04_bethe_peierls_deuteron.py

1936 -- Breit and Wigner: The Shape of a Nuclear Resonance
--------------------------------------------------------------

Fermi's group in Rome found in 1934-1935 that slow neutrons are
captured far more readily than fast ones. Some nuclei absorb them with
cross sections thousands of times their geometric area, but only in
narrow bands of energy. Niels Bohr read this as the formation of a
*compound nucleus*: neutron and target fuse into a long-lived state that
forgets how it was made before it decays. Gregory Breit and Eugene
Wigner gave the cross section in 1936. For a state of energy
:math:`E_R`, total width :math:`\Gamma` and partial widths
:math:`\Gamma_a` and :math:`\Gamma_b` for the entrance and exit
channels,

.. math::

   \sigma_{ab}(E) = \frac{\pi}{k^2}\,g\,
   \frac{\Gamma_a\Gamma_b}{(E-E_R)^2+\Gamma^2/4},

with :math:`g` a spin-counting factor and :math:`k` the wavenumber. The
resonance is a Lorentzian whose full width at half maximum is
:math:`\Gamma=\hbar/\tau`, so a width measures a lifetime. The peak
height, set by :math:`\pi/k^2`, scales with the square of the neutron's
wavelength rather than with the nucleus's size. The same formula
later described the hadron resonances of particle physics, from the
:math:`\Delta` to the :math:`Z`.

*Implementation:*
:func:`physicskit.nuclear.reactions.breit_wigner_cross_section`
evaluates the single-level formula above, and
:func:`~physicskit.nuclear.reactions.spin_statistical_factor` gives
:math:`g=(2J+1)/[(2s_a+1)(2s_b+1)]`.

*References:* G. Breit and E. Wigner, "Capture of Slow Neutrons," Phys.
Rev. 49, 519-531 (1936). N. Bohr, "Neutron Capture and Nuclear
Constitution," Nature 137, 344-348 (1936). K. S. Krane, *Introductory
Nuclear Physics* (Wiley, 1988), section 11.10.

.. minigallery:: ../../examples/nuclear/reactions/plot_05_breit_wigner_resonance.py

1938-1939 -- Hahn, Strassmann, Meitner, and Frisch: The Discovery of Nuclear Fission
------------------------------------------------------------------------------------

Bombarding uranium with neutrons in Berlin, Otto Hahn and Fritz
Strassmann found, to their own disbelief, that the product was
chemically identical to barium -- roughly half the mass of uranium --
rather than a slightly heavier transuranic element as everyone had
expected. Lise Meitner and her nephew Otto Frisch, in exile in Sweden,
recognized what Hahn could not bring himself to publish: the uranium
nucleus, in Meitner and Frisch's words, had "split" into two lighter
nuclei, releasing energy because the liquid drop's surface tension is
overwhelmed by Coulomb repulsion once :math:`Z` is large enough. Using
Weizsacker's own binding-energy formula, Meitner and Frisch estimated the
energy release at roughly 200 MeV per fission -- around forty million
times the energy released per atom in a chemical reaction -- correctly
identifying the process, coining the term "fission," and setting off the
chain of events that led, within seven years, to both civilian nuclear
power and nuclear weapons. Hahn alone received the 1944 Nobel Prize in
Chemistry for the discovery; Meitner's and Frisch's theoretical
identification of what Hahn had actually observed is now recognized as
essential to the discovery.

*Implementation:* the energy release Meitner and Frisch estimated is
exactly :math:`Q=\sum m_{\rm reactants}-\sum m_{\rm products}`, computed
by :func:`physicskit.nuclear.structure.q_value`, and is equally well
recovered as the *increase* in total binding energy,
:math:`B_{\rm fragments}-B_{\rm parent}`, from
:func:`~physicskit.nuclear.structure.semf_binding_energy` -- the same
liquid-drop formula from the previous entry, now applied on the
heavy-nucleus side of the binding-energy curve where splitting, not
fusing, is what releases energy.

*References:* O. Hahn and F. Strassmann, Naturwissenschaften 27, 11-15
(1939); L. Meitner and O. R. Frisch, Nature 143, 239-240 (1939); O. R.
Frisch, Nature 143, 276 (1939).

.. minigallery:: ../../examples/nuclear/reactions/plot_04_nuclear_fission.py

1939 -- Bohr and Wheeler: The Liquid-Drop Theory of Fission
--------------------------------------------------------------

Within months of the discovery of fission, Niels Bohr and John Wheeler
worked out when a charged liquid drop splits. Stretch a spherical
nucleus into a spheroid with quadrupole deformation :math:`\alpha_2`.
Its surface energy rises and its Coulomb energy falls:

.. math::

   \Delta E = \left(\tfrac25E_S - \tfrac15E_C\right)\alpha_2^2
   = \tfrac25E_S(1-x)\,\alpha_2^2,\qquad
   x = \frac{E_C}{2E_S} = \frac{Z^2/A}{(Z^2/A)_{\rm crit}},

with :math:`(Z^2/A)_{\rm crit} = 2a_S/a_C \approx 50`. Below
:math:`x=1` the sphere resists small distortions, but a large enough
stretch passes over a saddle point and the drop splits. The height of
that saddle is the fission barrier, which vanishes as :math:`(1-x)^3`
as :math:`x\to1`. Bohr and Wheeler also explained why slow neutrons
split :sup:`235`\ U but not :sup:`238`\ U. A neutron captured by the odd
:sup:`235`\ U makes the even-even :sup:`236`\ U and gains the extra
pairing energy, enough to clear the barrier. Capture by :sup:`238`\ U
makes the odd :sup:`239`\ U and falls short. The liquid drop alone
overestimates the measured barriers of 5-6 MeV; the difference is the
shell correction, added by Strutinsky in 1967.

*Implementation:* :func:`physicskit.nuclear.fission.deformation_energy`
gives the small-deformation energy above,
:func:`~physicskit.nuclear.fission.fissility` and
:func:`~physicskit.nuclear.fission.critical_z2_over_a` the fissility
parameter, and :func:`~physicskit.nuclear.fission.fission_barrier` the
barrier height as an expansion in :math:`1-x`.

*References:* N. Bohr and J. A. Wheeler, "The Mechanism of Nuclear
Fission," Phys. Rev. 56, 426-450 (1939). V. M. Strutinsky, Nucl. Phys.
A 95, 420-442 (1967). K. S. Krane, *Introductory Nuclear Physics*
(Wiley, 1988), section 13.1.

.. minigallery:: ../../examples/nuclear/reactions/plot_06_bohr_wheeler_fission_barrier.py

1949 -- Goeppert Mayer, Haxel, Jensen and Suess: The Nuclear Shell Model
------------------------------------------------------------------------

Nuclei with 2, 8, 20, 28, 50, 82 or 126 protons or neutrons stand out:
they have more stable isotopes, larger nucleon separation energies and
nearly spherical shapes. Maria Goeppert Mayer collected the evidence in
1948 and read it as closed shells, but no smooth potential well gave
those numbers. A harmonic oscillator closes shells at 2, 8, 20, 40, 70,
112, and a flat-bottomed well only reshuffles the levels between them.
In 1949 Mayer, and independently Otto Haxel, Hans Jensen and Hans Suess,
found the missing ingredient: a strong spin-orbit force
:math:`V_{\ell s}(r)\,\boldsymbol\ell\cdot\mathbf s` that splits each
orbit into :math:`j = \ell \pm 1/2` and pushes the
:math:`j = \ell + 1/2` member of the highest-:math:`\ell` orbit of each
oscillator shell down into the shell below. The :math:`1f_{7/2}`,
:math:`1g_{9/2}`, :math:`1h_{11/2}` and :math:`1i_{13/2}` intruders then
close shells at exactly the observed magic numbers. The same level
scheme gives the ground-state spin and parity of an odd-:math:`A`
nucleus from its last nucleon alone: :math:`5/2^+` for oxygen-17
(:math:`1d_{5/2}`) and :math:`9/2^+` for lead-209 (:math:`2g_{9/2}`).
Mayer and Jensen shared the 1963 Nobel Prize for it.

*Implementation:* :func:`physicskit.nuclear.structure.shell_model_levels`
solves the radial Schrödinger equation of a nucleon in an oscillator or
a Woods-Saxon well with a Thomas spin-orbit term, using
:class:`~physicskit.quantum.core.eigensolvers.NumerovSolver`.
:func:`~physicskit.nuclear.structure.shell_closures` reads off the magic
numbers from the gaps, and
:func:`~physicskit.nuclear.structure.last_nucleon_spin_parity` the
:math:`j^\pi` of the odd nucleon.

*References:* M. G. Mayer, "On Closed Shells in Nuclei," Phys. Rev. 74,
235-239 (1948), and "On Closed Shells in Nuclei. II," Phys. Rev. 75,
1969-1970 (1949). O. Haxel, J. H. D. Jensen and H. E. Suess, "On the
'Magic Numbers' in Nuclear Structure," Phys. Rev. 75, 1766 (1949). K. S.
Krane, *Introductory Nuclear Physics* (Wiley, 1988), section 5.1.

.. minigallery:: ../../examples/nuclear/structure/plot_02_nuclear_shell_model.py

1951 -- Weisskopf's Single-Particle Estimates of Gamma-Ray Rates
-------------------------------------------------------------------

Gamma-ray lifetimes spanned more than twenty orders of magnitude, from
femtoseconds to the hours of the long-lived isomers, and there was no
baseline to compare them with. Victor Weisskopf supplied one. He let a
single proton jump between two orbits in a uniform sphere of radius
:math:`R` and computed the rate for each multipole. For an electric
:math:`2^L`-pole the rate is

.. math::

   \lambda(EL) = \frac{2(L+1)}{L[(2L+1)!!]^2}\,\alpha c\,k^{2L+1}
   \left(\frac{3}{L+3}\right)^2 R^{2L},

which gives :math:`\lambda(E1)\approx10^{14}A^{2/3}E^3` per second for
:math:`E` in MeV. Because the photon wavelength is far longer than the
nucleus (:math:`kR\ll1`), each extra unit of angular momentum slows the
transition by about :math:`(kR)^2`. This explained isomers as
high-multipole transitions between nearly degenerate levels with very
different spins. Measured rates have been quoted in "Weisskopf units"
ever since. A fast E2 transition points to collective motion, and a
slow E1 transition points to a selection rule.

*Connection:* :func:`~physicskit.nuclear.gamma.weisskopf_rate` evaluates
the estimate for any :math:`EL` or :math:`ML`, and
:func:`~physicskit.nuclear.gamma.internal_conversion_coefficient` gives
Krane's order-of-magnitude K-shell conversion coefficient, the channel
that competes with slow, high-multipole gammas.

*References:* V. F. Weisskopf, "Radiative transition probabilities in
nuclei," Phys. Rev. 83, 1073 (1951). J. M. Blatt and V. F. Weisskopf,
*Theoretical Nuclear Physics* (Wiley, 1952), chapter 12. K. S. Krane,
*Introductory Nuclear Physics* (Wiley, 1988), chapter 10.

.. minigallery:: ../../examples/nuclear/radioactivity/plot_05_weisskopf_gamma_estimates.py

1958 -- Mössbauer's Recoil-Free Gamma Emission
------------------------------------------------

A gamma ray emitted by a free nucleus loses the recoil energy
:math:`E_R=E_\gamma^2/2Mc^2`. That is far more than the natural line
width, so the photon misses the resonance of an identical absorber.
Rudolf Mössbauer, a doctoral student in Heidelberg, was studying the
129 keV line of :sup:`191`\ Ir. He expected cooling to narrow the
thermal Doppler overlap and reduce resonant absorption, but he saw it
increase. His explanation was that a nucleus bound in a crystal can emit
without exciting any phonon, so the whole lattice takes up the recoil
and the line keeps its natural width. For a Debye solid the recoil-free
fraction is the Debye-Waller factor that Lamb had derived for neutron
capture in 1939:

.. math::

   f = \exp\!\left\{-\frac{6E_R}{k_B\Theta_D}\left[\frac14 +
   \left(\frac{T}{\Theta_D}\right)^2\int_0^{\Theta_D/T}
   \frac{x\,dx}{e^x-1}\right]\right\}.

The result is a gamma-ray line about :math:`10^{-12}` of its own energy
wide. With :sup:`57`\ Fe it became a spectroscopy of hyperfine fields
and chemical shifts, and in 1960 Pound and Rebka used it to measure
the gravitational redshift. Mössbauer shared the 1961 Nobel Prize in
Physics.

*Connection:* :func:`~physicskit.nuclear.gamma.mossbauer_fraction` evaluates
the Lamb-Mössbauer factor of a Debye solid and
:func:`~physicskit.nuclear.gamma.gamma_recoil_energy` the free-nucleus
recoil it avoids.

*References:* R. L. Mössbauer, "Kernresonanzfluoreszenz von
Gammastrahlung in Ir191," Z. Phys. 151, 124-143 (1958). W. E. Lamb,
"Capture of neutrons by atoms in a crystal," Phys. Rev. 55, 190-197
(1939). K. S. Krane, *Introductory Nuclear Physics* (Wiley, 1988),
chapter 10.

.. minigallery:: ../../examples/nuclear/radioactivity/plot_06_mossbauer_recoil_free_fraction.py

See Also
--------

- :doc:`/tutorials/nuclear_decay_chains_and_scattering`
- :doc:`/history/particle_breakthroughs`
- :doc:`/api/nuclear`
- :doc:`/api/index`
