Breakthroughs in Condensed Matter Physics
============================================


.. include:: /_generated/nav/condensed.rst

.. epigraph::

   "More is different." -- P. W. Anderson, *Science*, 1972

Condensed matter physics is the study of what happens when enormous numbers
of quantum particles are put together: emergent order, broken symmetries,
and -- since the 1980s -- emergent *topology*. This chronology traces the
major conceptual breakthroughs behind :mod:`physicskit.condensed`, from
Drude's 1900 electron gas and Bloch's 1928 theorem to the topological
superconductors of the 21st century. Every stop has a pointer to the corresponding implementation in
this package, a structural diagram of the system it describes, and a
short, runnable example reproducing the milestone's signature observable.

.. contents:: Timeline
   :local:
   :depth: 1

1900 -- Drude's Theory of Metals
--------------------------------

Three years after J. J. Thomson identified the electron, Paul Drude
proposed that a metal's conduction electrons behave as a classical gas:
free between collisions, accelerated by applied fields, and randomized by
collisions with the ions every :math:`\tau` on average. The equation of
motion

.. math::

   m\frac{d\mathbf v}{dt} = q(\mathbf E + \mathbf v\times\mathbf B) - \frac{m\mathbf v}{\tau}

gives Ohm's law with :math:`\sigma_0 = nq^2\tau/m`, a frequency-dependent
conductivity :math:`\sigma_0/(1 - i\omega\tau)` that explained the
infrared reflectivity of metals, and a Hall resistivity
:math:`\rho_{yx} = B/(nq)` whose sign reads off the carriers' charge.
Using classical kinetic theory for the heat current, Drude also derived
the Wiedemann-Franz law, :math:`\kappa/\sigma T` constant, with a value
that agreed well with experiment only thanks to two compensating errors.
The model's failures (the missing electronic heat capacity, and Hall
coefficients of the wrong sign in some metals) had to wait for quantum
statistics and band theory.

*Implementation:* :func:`physicskit.condensed.transport.drude_conductivity`,
:func:`~physicskit.condensed.transport.drude_ac_conductivity`,
:func:`~physicskit.condensed.transport.drude_conductivity_tensor`, and
:func:`~physicskit.condensed.transport.hall_coefficient` give the DC, AC,
and magnetotransport response of the Drude gas.

*References:* P. Drude, "Zur Elektronentheorie der Metalle," Ann. Phys.
306, 566-613 (1900); N. W. Ashcroft and N. D. Mermin, *Solid State
Physics* (1976), Ch. 1.

.. minigallery:: ../../examples/condensed/transport/plot_drude_model.py

1905 -- Langevin and Curie: Diamagnetism and Paramagnetism
----------------------------------------------------------

Pierre Curie's 1895 measurements showed that the susceptibility of
paramagnetic salts falls as :math:`1/T`, while that of diamagnets is
small, negative and temperature-independent. Paul Langevin explained both.
Permanent atomic moments :math:`\mu` aligning against thermal agitation give

.. math::

   M = n\mu\,L\!\left(\frac{\mu B}{k_BT}\right), \quad L(x) = \coth x - \frac{1}{x}
   \;\Rightarrow\; \chi = \frac{\mu_0 n\mu^2}{3k_BT} = \frac{C}{T},

and Larmor precession of the electrons of closed shells induces a moment
opposing the field, :math:`\chi = -\mu_0 nZe^2\langle r^2\rangle/6m`.
Quantized moments (Brillouin, 1927) replace :math:`L` by the Brillouin
function :math:`B_J`; in a metal, Pauli's (1927) spin paramagnetism
:math:`\chi_P = 3\mu_0 n\mu_B^2/2E_F` is temperature-independent and
Landau's (1930) orbital diamagnetism is :math:`-\chi_P/3`.

*Implementation:* :func:`physicskit.condensed.magnetism.langevin_function`,
:func:`~physicskit.condensed.magnetism.brillouin_function`,
:func:`~physicskit.condensed.magnetism.paramagnetic_magnetization`,
:func:`~physicskit.condensed.magnetism.curie_susceptibility`,
:func:`~physicskit.condensed.magnetism.langevin_diamagnetic_susceptibility`,
and :func:`~physicskit.condensed.magnetism.pauli_susceptibility`; Landau's
diamagnetism is under the 1930 entry.

*References:* P. Curie, Ann. Chim. Phys. 5, 289-405 (1895); P. Langevin,
"Magnetisme et theorie des electrons," Ann. Chim. Phys. 5, 70-127 (1905);
L. Brillouin, J. Phys. Radium 8, 74-84 (1927); W. Pauli, Z. Phys. 41,
81-102 (1927).

.. minigallery:: ../../examples/condensed/magnetism/plot_langevin_curie_paramagnetism.py

1907 -- Weiss's Molecular Field and Ferromagnetism
--------------------------------------------------

Pierre Weiss explained why iron magnetizes spontaneously by supposing that
each moment feels, besides the applied field, an internal "molecular
field" proportional to the magnetization itself. Self-consistency then
requires

.. math::

   \sigma = B_S\!\left(\frac{3S}{S+1}\,\frac{T_c}{T}\,\sigma\right), \qquad
   k_BT_c = \frac{2zJS(S+1)}{3},

which has a nonzero solution only below the Curie temperature
:math:`T_c`, where :math:`\sigma` rises as :math:`\sqrt{1 - T/T_c}`; above
it the susceptibility follows the Curie-Weiss law
:math:`C/(T - T_c)`. Heisenberg (1928) identified the molecular field
with quantum-mechanical exchange :math:`-2J\,\mathbf S_i\cdot\mathbf S_j`
between :math:`z` neighbours. The same mean field, applied to classical
Ising spins and to Landau's free-energy expansion, is in
:class:`physicskit.statphys.chapters.ising_lattice.Ising2D` and
:func:`physicskit.statphys.utils.landau_theory.landau_equilibrium_magnetization`.

*Implementation:* :func:`physicskit.condensed.magnetism.curie_temperature`
and :func:`~physicskit.condensed.magnetism.weiss_magnetization` solve the
mean-field equation for any spin and coordination number, with an
optional applied field.

*References:* P. Weiss, "L'hypothese du champ moleculaire et la propriete
ferromagnetique," J. Phys. Theor. Appl. 6, 661-690 (1907); W. Heisenberg,
Z. Phys. 49, 619-636 (1928).

.. minigallery:: ../../examples/condensed/magnetism/plot_weiss_molecular_field.py

1912 -- Born and von Karman: Lattice Dynamics and Phonons
---------------------------------------------------------

Max Born and Theodore von Karman modeled a crystal as atoms joined by
springs and, to avoid the complications of surfaces, imposed *periodic*
boundary conditions, an idea now used throughout solid-state physics. The
normal modes are then plane waves labeled by a wavevector :math:`\mathbf k`
in the Brillouin zone, with frequencies given by the eigenvalues of the
dynamical matrix,

.. math::

   \omega^2(\mathbf k)\,\mathbf e = D(\mathbf k)\,\mathbf e, \qquad
   \omega(k) = 2\sqrt{K/m}\,\bigl|\sin(ka/2)\bigr| \ \text{(monatomic chain)}.

Every lattice has three (in 3D) *acoustic* branches with
:math:`\omega \approx ck` at long wavelengths, the sound waves; a lattice
with several atoms per cell adds *optical* branches, separated by a gap.
The quanta of these modes were later named phonons.

*Implementation:* :func:`physicskit.condensed.phonons.monatomic_chain_dispersion`
and :func:`~physicskit.condensed.phonons.diatomic_chain_dispersion` give
the 1D chains, and
:func:`~physicskit.condensed.phonons.square_lattice_dynamical_matrix` and
:func:`~physicskit.condensed.phonons.square_lattice_phonon_dispersion` a
2D square lattice with nearest- and next-nearest-neighbor springs, whose
longitudinal and transverse sound speeds follow from the spring constants.

*References:* M. Born and T. von Karman, "Uber Schwingungen in
Raumgittern," Phys. Z. 13, 297-309 (1912).

.. minigallery:: ../../examples/condensed/phonons/plot_born_von_karman_phonon_dispersion.py

1912 -- Debye's Theory of the Heat Capacity of Solids
-----------------------------------------------------

Classical equipartition gives every atom of a solid a heat capacity of
:math:`3k_B` (the Dulong-Petit law), but by 1900 it was clear that
diamond and other hard solids fall well below it at low temperature.
Einstein's 1907 model, with all atoms oscillating at one quantized
frequency, explained the drop but predicted an exponential decline that
was too fast. Peter Debye instead quantized the *sound waves* of the
solid, with :math:`\omega = ck` up to a cutoff chosen so the number of
modes equals the number of degrees of freedom. The result,

.. math::

   \frac{C}{Nk_B} = 9\left(\frac{T}{\Theta_D}\right)^3
       \int_0^{\Theta_D/T}\frac{x^4e^x}{(e^x-1)^2}\,dx
   \;\xrightarrow{T\ll\Theta_D}\; \frac{12\pi^4}{5}\left(\frac{T}{\Theta_D}\right)^3,

with the Debye temperature :math:`\Theta_D = \hbar c(6\pi^2n)^{1/3}/k_B`,
fit experiment over the whole temperature range. The :math:`T^3` law holds
for any 3D insulator because only the long-wavelength acoustic phonons are
excited at low temperature.

*Implementation:* :func:`physicskit.condensed.phonons.debye_heat_capacity`
and :func:`~physicskit.condensed.phonons.debye_temperature` implement
Debye's model; :func:`~physicskit.condensed.phonons.lattice_heat_capacity`
sums Einstein's mode heat capacity over a sampled phonon dispersion,
giving the :math:`T^d` law of a :math:`d`-dimensional lattice without the
continuum approximation.

*References:* P. Debye, "Zur Theorie der spezifischen Warmen," Ann. Phys.
344, 789-839 (1912); A. Einstein, Ann. Phys. 327, 180-190 (1907).

.. minigallery:: ../../examples/condensed/phonons/plot_debye_heat_capacity.py

1927-1928 -- Sommerfeld's Electron Gas and Boltzmann Transport
--------------------------------------------------------------

Arnold Sommerfeld kept Drude's picture of free electrons but replaced the
Maxwell-Boltzmann distribution with the Fermi-Dirac distribution that
Pauli had just applied to electrons. Because of the exclusion principle
only electrons within about :math:`k_BT` of the Fermi energy can be
excited, which explained at once why the electrons contribute so little
to the heat capacity. Combined with the Boltzmann equation in the
relaxation-time approximation, the linear response to fields and
temperature gradients depends only on the Fermi window
:math:`-\partial f/\partial\varepsilon`, and the Sommerfeld expansion
gives two universal results for degenerate metals: the Wiedemann-Franz
law

.. math::

   \frac{\kappa}{\sigma T} = \frac{\pi^2}{3}\left(\frac{k_B}{e}\right)^2,

and a thermopower (Seebeck coefficient) smaller than Drude's by a factor
of order :math:`k_BT/E_F`, given by Mott's formula
:math:`S = \frac{\pi^2k_B^2T}{3q}\,\frac{d\ln\sigma}{d\varepsilon}`.
The same equations apply to Bloch electrons in any band, which is how
transport is computed from band structures today.

*Implementation:* :func:`physicskit.condensed.transport.boltzmann_transport`
computes the conductivity, Seebeck, and electronic thermal conductivity
tensors of any band sampled on a :math:`k`-grid, returning a
:class:`~physicskit.condensed.transport.BoltzmannTransport` whose
``lorenz_number`` is :math:`\pi^2/3` for a degenerate metal;
:func:`~physicskit.condensed.transport.fermi_window` is the thermal
factor :math:`-\partial f/\partial\varepsilon`.

*References:* A. Sommerfeld, "Zur Elektronentheorie der Metalle auf Grund
der Fermischen Statistik," Z. Phys. 47, 1-32 and 43-60 (1928); N. F. Mott
and H. Jones, *The Theory of the Properties of Metals and Alloys* (1936);
Ashcroft and Mermin, Ch. 2 and 13.

.. minigallery:: ../../examples/condensed/transport/plot_sommerfeld_boltzmann_transport.py

1928 -- Bloch's Theorem and Band Theory
------------------------------------------

Felix Bloch showed that the eigenstates of a single electron in a
perfectly periodic crystal potential :math:`V(\mathbf{r}) = V(\mathbf{r} + \mathbf{R})`
take the form

.. math::

   \psi_{n\mathbf{k}}(\mathbf{r}) = e^{i\mathbf{k}\cdot\mathbf{r}}\, u_{n\mathbf{k}}(\mathbf{r}),
   \qquad u_{n\mathbf{k}}(\mathbf{r} + \mathbf{R}) = u_{n\mathbf{k}}(\mathbf{r}),

turning the Schrodinger equation :math:`H\psi = E\psi` for an infinite
solid into a finite eigenvalue problem :math:`H(\mathbf{k})u_{n\mathbf{k}} =
E_n(\mathbf{k}) u_{n\mathbf{k}}` at each crystal momentum :math:`\mathbf{k}`,
periodic on the Brillouin zone torus. This single idea -- that a crystal's
electronic structure decomposes into bands :math:`E_n(\mathbf{k})` -- is
the foundation of every model in this package.

*Implementation:* :class:`physicskit.condensed.tight_binding.Hamiltonian`
constructs :math:`H(\mathbf{k})` directly by Bloch-summing real-space
hoppings; :meth:`~physicskit.condensed.tight_binding.Hamiltonian.bands`
returns :math:`E_n(\mathbf{k})`.
:func:`~physicskit.condensed.tight_binding.build_finite_cluster` truncates
that same translational symmetry to a finite, open chain, so
:func:`~physicskit.condensed.visualizers.plot_lattice_structure` can draw
the real-space structure Bloch's theorem is summing over directly,
alongside the reciprocal-space band.

*References:* F. Bloch, "Uber die Quantenmechanik der Elektronen in
Kristallgittern," Z. Phys. 52, 555-600 (1929).

.. minigallery:: ../../examples/condensed/tight_binding/plot_bloch_bands.py

1930 -- Landau Levels and Quantum Diamagnetism
--------------------------------------------------

Lev Landau solved the quantum mechanics of a charged particle in a uniform
magnetic field, finding that the continuous kinetic energy spectrum
collapses into discrete, macroscopically degenerate levels

.. math::

   E_n = \hbar\omega_c\left(n + \tfrac{1}{2}\right), \qquad \omega_c = \frac{eB}{m}, \qquad n = 0, 1, 2, \dots

Quantized cyclotron orbits are the microscopic origin of orbital (Landau)
diamagnetism in metals, and, decoupled from any lattice, the direct
ancestor of the quantum Hall effect fifty years later. Each level's
macroscopic degeneracy per unit area,

.. math::

   n_B = \frac{1}{2\pi\ell_B^2} = \frac{eB}{2\pi\hbar}, \qquad \ell_B = \sqrt{\frac{\hbar}{eB}},

set by the magnetic length :math:`\ell_B`, is what makes a partially
filled Landau level's filling factor :math:`\nu = n_e/n_B` the natural
variable of the quantum Hall effect below.

*Implementation:* :func:`physicskit.condensed.landau_levels.landau_level_energies`,
:func:`~physicskit.condensed.landau_levels.landau_degeneracy`, and
:func:`~physicskit.condensed.landau_levels.filling_factor` implement this
continuum solution directly, and
:func:`physicskit.condensed.magnetism.landau_susceptibility` gives the
resulting diamagnetic susceptibility :math:`-\chi_P/3` of a free electron gas; the Peierls substitution in
:func:`physicskit.condensed.tight_binding.apply_peierls_phase` is the
lattice (tight-binding) route to the same physics -- turning a uniform
flux into Hofstadter-like, near-degenerate bands on a finite lattice, and
sweeping the flux continuously from 0 to 1 traces out the full Hofstadter
butterfly itself.

*References:* L. Landau, "Diamagnetismus der Metalle," Z. Phys. 64,
629-637 (1930).

.. minigallery:: ../../examples/condensed/landau_levels/plot_landau_levels.py
.. minigallery:: ../../examples/condensed/tight_binding/plot_peierls_landau_levels.py

1930 -- Bloch's Spin Waves and the T^(3/2) Law
----------------------------------------------

Felix Bloch showed that the low-lying excitations of a Heisenberg
ferromagnet are not single reversed spins but spin waves, a reversal
shared coherently across the lattice. On a chain they disperse as

.. math::

   \hbar\omega(k) = 4JS(1 - \cos ka) \;\approx\; 2JSa^2k^2,

with the same quadratic form at small :math:`k` in three dimensions;
as bosons (magnons), their thermal population lowers the
magnetization by

.. math::

   \frac{\Delta M}{M(0)} = \frac{\zeta(3/2)}{8\pi^{3/2}}\,\frac{1}{SQ}\left(\frac{k_BT}{2JS}\right)^{3/2},

Bloch's :math:`T^{3/2}` law, in place of Weiss's exponentially small
deficit. The quadratic dispersion also rules out ferromagnetism in one and
two dimensions, where the magnon sum diverges.

*Implementation:* :func:`physicskit.condensed.magnetism.magnon_dispersion`
and :func:`~physicskit.condensed.magnetism.bloch_magnetization_deficit`
give the dispersion and the :math:`T^{3/2}` law for sc, bcc, and fcc
lattices; :func:`~physicskit.condensed.magnetism.spin_wave_magnetization_deficit`
sums Bose factors over the Brillouin zone directly.

*References:* F. Bloch, "Zur Theorie des Ferromagnetismus," Z. Phys. 61,
206-219 (1930); C. Kittel, *Introduction to Solid State Physics*, 8th ed.
(2005), Ch. 12.

.. minigallery:: ../../examples/condensed/magnetism/plot_bloch_spin_waves.py

1931 -- The Kronig-Penney Model and Nearly Free Electrons
---------------------------------------------------------

Ralph Kronig and William Penney found a periodic potential in which
Bloch's theorem can be solved exactly: a chain of square barriers, which
in the limit of thin, high barriers becomes a comb of delta functions of
strength :math:`\hbar^2P/ma`. Energies :math:`E = \hbar^2K^2/2m` are
allowed only where

.. math::

   \cos ka = \cos Ka + P\,\frac{\sin Ka}{Ka}

has a solution, i.e. where the right-hand side lies between -1 and 1. The
spectrum breaks into bands separated by gaps opening at the zone
boundaries :math:`k = n\pi/a`. For a weak potential the gaps are
:math:`2|U_G|`, as the nearly-free-electron "central equation"
predicts; for a strong one the bands shrink onto the
levels of isolated wells, the tight-binding limit.

*Implementation:* :func:`physicskit.condensed.models.kronig_penney_bands`
and :func:`~physicskit.condensed.models.kronig_penney_band_edges` solve the
delta-comb condition exactly; :func:`~physicskit.condensed.models.nearly_free_electron_bands`
diagonalizes the central equation for any set of Fourier components
:math:`U_G`.

*References:* R. de L. Kronig and W. G. Penney, "Quantum mechanics of
electrons in crystal lattices," Proc. R. Soc. A 130, 499-513 (1931);
C. Kittel, *Introduction to Solid State Physics*, 8th ed. (2005), Ch. 7.

.. minigallery:: ../../examples/condensed/periodic_potentials/plot_kronig_penney_bands.py

1931 -- Wilson's Band Theory of Semiconductors
----------------------------------------------

Alan Wilson used Bloch's bands to explain the difference between metals,
insulators, and semiconductors: a metal has a partly filled band, an
insulator a full valence band separated by a gap from an empty conduction
band, and a semiconductor is an insulator whose gap :math:`E_g` is small
enough for thermal excitation. With effective densities of states
:math:`N_{c,v} = 2(m^*_{e,h}k_BT/2\pi\hbar^2)^{3/2}`, the carrier densities obey
the law of mass action

.. math::

   np = n_i^2 = N_cN_v\,e^{-E_g/k_BT},

so that intrinsic conduction rises exponentially with temperature, and
impurities ("donors" and "acceptors") that add electrons or holes shift
the Fermi level without changing :math:`np`.

*Implementation:* :func:`physicskit.condensed.semiconductors.effective_density_of_states`,
:func:`~physicskit.condensed.semiconductors.intrinsic_carrier_density`,
:func:`~physicskit.condensed.semiconductors.intrinsic_fermi_level`, and
:func:`~physicskit.condensed.semiconductors.carrier_densities_doped` (charge
neutrality with ionized donors and acceptors, solved for the Fermi level).

*References:* A. H. Wilson, "The theory of electronic semi-conductors,"
Proc. R. Soc. A 133, 458-491 (1931); S. M. Sze and K. K. Ng, *Physics of
Semiconductor Devices*, 3rd ed. (2007), Ch. 1.

.. minigallery:: ../../examples/condensed/semiconductors/plot_wilson_semiconductor_carriers.py

1931 -- Bethe's Ansatz for the Heisenberg Chain
-----------------------------------------------

Heisenberg's 1928 exchange model explained ferromagnetism as a quantum
effect of the Pauli principle, but even its simplest version -- a ring of
spin-1/2 moments coupled antiferromagnetically,

.. math::

   H = J \sum_i \mathbf{S}_i \cdot \mathbf{S}_{i+1}, \qquad J > 0,

-- resisted solution: the classical Neel state of alternating spins is
not an eigenstate. Hans Bethe guessed the form of *every* eigenstate:
with :math:`M` down spins ("magnons") of rapidities :math:`\lambda_j`,
the amplitudes are sums of plane waves, and consistency under two-magnon
scattering reduces the :math:`2^N`-dimensional problem to :math:`M`
coupled algebraic equations,

.. math::

   \left(\frac{\lambda_j + i/2}{\lambda_j - i/2}\right)^{N}
   = \prod_{k \ne j} \frac{\lambda_j - \lambda_k + i}{\lambda_j - \lambda_k - i},
   \qquad
   E = \frac{JN}{4} - \frac{J}{2}\sum_j \frac{1}{\lambda_j^2 + 1/4}.

Lamek Hulthen solved them for the ground state in the thermodynamic limit
in 1938, finding :math:`E_0/N = J(1/4 - \ln 2)`. The "Bethe ansatz" later
solved the Lieb-Liniger Bose gas, the Hubbard chain, and the Kondo
problem, and started the study of quantum integrability.

*Implementation:* :func:`physicskit.condensed.spin_chains.bethe_ansatz_xxx_ground_energy`
solves the logarithmic Bethe equations for the ground state of any even
ring; :func:`~physicskit.condensed.spin_chains.xxz_hamiltonian` builds the
sparse Heisenberg (XXZ) Hamiltonian in a fixed-magnetization sector, and
:func:`~physicskit.condensed.spin_chains.lowest_eigenstates` diagonalizes
it with Lanczos, reproducing Bethe's energies to machine precision.

*References:* H. Bethe, "Zur Theorie der Metalle. I. Eigenwerte und
Eigenfunktionen der linearen Atomkette," Z. Phys. 71, 205-226 (1931); L.
Hulthen, Ark. Mat. Astron. Fys. 26A, No. 11 (1938); M. Karbach and G.
Muller, "Introduction to the Bethe ansatz I," Computers in Physics 11,
36-43 (1997).

.. minigallery:: ../../examples/condensed/spin_chains/plot_bethe_ansatz_heisenberg_chain.py

1949 -- Shockley's Theory of the p-n Junction
---------------------------------------------

William Shockley worked out the theory of the junction between p- and
n-type regions, the device behind the transistor his group had just
invented. Carriers diffuse across the junction until a depletion layer of
ionized dopants builds up a built-in potential

.. math::

   V_{bi} = \frac{k_BT}{e}\ln\frac{N_AN_D}{n_i^2}, \qquad
   W = \sqrt{\frac{2\varepsilon(V_{bi} - V)}{e}\left(\frac{1}{N_A} + \frac{1}{N_D}\right)},

and minority carriers injected over the reduced barrier give the diode law
:math:`I = I_s(e^{eV/k_BT} - 1)`: exponential forward conduction, a small
saturated reverse current.

*Implementation:* :func:`physicskit.condensed.semiconductors.pn_junction`
returns a :class:`~physicskit.condensed.semiconductors.PNJunction` with
the depletion-approximation fields and potentials;
:func:`~physicskit.condensed.semiconductors.solve_pn_poisson` solves the
nonlinear Poisson-Boltzmann equation without that approximation; and
:func:`~physicskit.condensed.semiconductors.shockley_current` gives the
ideal-diode law.

*References:* W. Shockley, "The theory of p-n junctions in semiconductors
and p-n junction transistors," Bell Syst. Tech. J. 28, 435-489 (1949).

.. minigallery:: ../../examples/condensed/semiconductors/plot_shockley_pn_junction.py

1950 -- Ginzburg-Landau Theory
------------------------------------

Vitaly Ginzburg and Lev Landau proposed a phenomenological theory of
superconductivity built entirely on symmetry, seven years before BCS
supplied a microscopic mechanism: expand the free energy in a complex
order parameter :math:`\psi(\mathbf{r})` (the superconducting condensate
wavefunction) and its gradient,

.. math::

   f[\psi] = a|\psi|^2 + \frac{b}{2}|\psi|^4 + \frac{\hbar^2}{2m}|\nabla\psi|^2,

and let symmetry and stability alone fix the physics. Minimizing :math:`f`
gives a nonzero equilibrium :math:`|\psi_0|^2 = -a/b` below the transition
(:math:`a<0`) and, from the competition between the gradient term and the
electromagnetic coupling absorbed into it, two emergent length scales: the
coherence length :math:`\xi` over which :math:`\psi` heals from a boundary
back to :math:`\psi_0`, and the magnetic penetration depth :math:`\lambda`.
Their ratio, the Ginzburg-Landau parameter :math:`\kappa=\lambda/\xi`,
alone decides whether flux is excluded entirely (Type I,
:math:`\kappa<1/\sqrt2`) or threads the material as a vortex lattice
(Type II, :math:`\kappa>1/\sqrt2`). This order-parameter, broken-symmetry
language -- rather than any microscopic pairing mechanism -- is exactly
what reappears at the 2D XY model's Kosterlitz-Thouless transition below.

*Implementation:* :func:`physicskit.condensed.ginzburg_landau.gl_equilibrium_order_parameter`,
:func:`~physicskit.condensed.ginzburg_landau.gl_coherence_length`,
:func:`~physicskit.condensed.ginzburg_landau.gl_penetration_depth`, and
:func:`~physicskit.condensed.ginzburg_landau.ginzburg_landau_parameter`
compute exactly these quantities;
:func:`~physicskit.condensed.ginzburg_landau.gl_order_parameter_profile`
is the exact healing profile at a boundary.

*References:* V. L. Ginzburg and L. D. Landau, "On the theory of
superconductivity," Zh. Eksp. Teor. Fiz. 20, 1064-1082 (1950); the Type-II
vortex lattice that :func:`~physicskit.condensed.ginzburg_landau.ginzburg_landau_parameter`
selects between was itself solved by A. A. Abrikosov, Zh. Eksp. Teor.
Fiz. 32, 1442-1452 (1957) [Sov. Phys. JETP 5, 1174-1182 (1957)].

.. minigallery:: ../../examples/condensed/ginzburg_landau/plot_ginzburg_landau_healing.py

1954 -- The Slater-Koster Tight-Binding Framework
------------------------------------------------------

John Slater and George Koster showed how to build realistic band
structures from a *minimal* empirical basis: a linear combination of
atomic orbitals (LCAO), with hopping matrix elements between neighboring
orbitals as fitting parameters rather than computed from first principles.
This traded first-principles rigor for tractability and physical
transparency, and remains the standard language for model-building in
condensed matter theory to this day.

*Implementation:* :class:`physicskit.condensed.tight_binding.Lattice` and
:class:`physicskit.condensed.tight_binding.Hamiltonian` are a direct,
general-purpose realization of the Slater-Koster LCAO philosophy --
specify orbitals, specify hoppings, Bloch-sum the result.

*References:* J. C. Slater and G. F. Koster, "Simplified LCAO Method for
the Periodic Potential Problem," Phys. Rev. 94, 1498-1524 (1954).

.. minigallery:: ../../examples/condensed/tight_binding/plot_slater_koster_bands.py

1957 -- BCS Theory of Superconductivity
--------------------------------------------

Bardeen, Cooper, and Schrieffer explained superconductivity as a
condensate of electron pairs (Cooper pairs) bound by an effective
phonon-mediated attraction, however weak. Pairing opens a gap
:math:`\Delta` in the single-particle excitation spectrum, and the
resulting condensate flows without dissipation. The Bogoliubov-de Gennes
(BdG) formalism recasts this as a single-particle-like problem in an
enlarged Nambu (particle-hole) space, diagonalized to give the
quasiparticle spectrum :math:`E(\mathbf{k}) = \sqrt{\xi(\mathbf{k})^2 + |\Delta(\mathbf{k})|^2}`.

*Implementation:* :func:`physicskit.condensed.correlated.bdg_bcs_hamiltonian`
and :func:`physicskit.condensed.correlated.bdg_spectrum` build and
diagonalize exactly this s-wave BdG Hamiltonian.

*References:* J. Bardeen, L. N. Cooper, and J. R. Schrieffer, "Theory of
Superconductivity," Phys. Rev. 108, 1175-1204 (1957); the Bogoliubov-de
Gennes formalism: N. N. Bogoliubov, Zh. Eksp. Teor. Fiz. 34, 58-65 (1958);
J. G. Valatin, Nuovo Cimento 7, 843-857 (1958).

.. minigallery:: ../../examples/condensed/correlated/plot_bcs_gap.py

1958 -- Anderson Localization
------------------------------------

Philip Anderson showed that quenched, random disorder is not a small
perturbative correction to a metal's conductivity but can halt transport
outright: interference between all the scattering paths off a random
potential exponentially localizes *every* electronic eigenstate, at any
nonzero disorder strength, in one and two dimensions (in three dimensions
only above a critical disorder, the mobility edge). A localized state's
probability density decays as

.. math::

   |\psi(x)|^2 \sim e^{-2|x-x_0|/\xi},

with localization length :math:`\xi`; an extended state instead spreads
over the whole system, distinguished numerically by the inverse
participation ratio :math:`\text{IPR}=\sum_i|\psi_i|^4/\left(\sum_i|\psi_i|^2\right)^2`,
which is :math:`O(1/N)` when extended and :math:`O(1)` when localized.
This is the disorder physics that broadens the sharp Landau levels above
into the finite-width plateaus actually measured in the quantum Hall
effect below.

*Implementation:* :func:`physicskit.condensed.anderson_localization.anderson_chain_hamiltonian`
builds the disordered 1D tight-binding chain;
:func:`~physicskit.condensed.anderson_localization.inverse_participation_ratio`
and :func:`~physicskit.condensed.anderson_localization.localization_length`
diagnose localization directly from its eigenstates.

*References:* P. W. Anderson, "Absence of Diffusion in Certain Random
Lattices," Phys. Rev. 109, 1492-1505 (1958).

.. minigallery:: ../../examples/condensed/anderson_localization/plot_anderson_localization.py

1962 -- The Josephson Effect
----------------------------

Brian Josephson, then a graduate student, predicted that Cooper pairs can
tunnel between two superconductors separated by a thin barrier, carrying
a supercurrent set by the difference :math:`\varphi` of their phases with
no voltage at all, while a voltage makes the phase wind:

.. math::

   I = I_c\sin\varphi, \qquad \frac{d\varphi}{dt} = \frac{2eV}{\hbar}.

A dc voltage thus produces an alternating current at :math:`f = 2eV/h`
(483.6 MHz per microvolt). Shapiro (1963) saw the inverse, steps at
:math:`V_n = nhf/2e` in junctions irradiated at frequency :math:`f`, now
the basis of the voltage standard. In the resistively and capacitively
shunted junction (Stewart and McCumber, 1968) the phase obeys
:math:`\beta_c\ddot\varphi + \dot\varphi + \sin\varphi = I/I_c`, a driven
damped pendulum; two junctions in a loop (Jaklevic et al., 1964) give the
SQUID, whose critical current oscillates with flux in units of
:math:`\Phi_0 = h/2e`.

*Implementation:* :data:`physicskit.condensed.josephson.FLUX_QUANTUM`,
:func:`~physicskit.condensed.josephson.josephson_frequency`,
:func:`~physicskit.condensed.josephson.rcsj_trajectory`,
:func:`~physicskit.condensed.josephson.rcsj_iv_curve` (swept I-V curves
with hysteresis and microwave drive), and
:func:`~physicskit.condensed.josephson.squid_critical_current`.

*References:* B. D. Josephson, "Possible new effects in superconductive
tunnelling," Phys. Lett. 1, 251-253 (1962); S. Shapiro, Phys. Rev. Lett.
11, 80-82 (1963); R. C. Jaklevic, J. Lambe, A. H. Silver, and J. E.
Mercereau, Phys. Rev. Lett. 12, 159-160 (1964); W. C. Stewart, Appl.
Phys. Lett. 12, 277-280 (1968); D. E. McCumber, J. Appl. Phys. 39,
3113-3118 (1968).

.. minigallery:: ../../examples/condensed/josephson/plot_josephson_rcsj.py
.. minigallery:: ../../examples/condensed/josephson/plot_shapiro_steps.py

1963 -- The Hubbard Model and Correlated Electrons
--------------------------------------------------------

John Hubbard (with independent, essentially simultaneous work by Martin
Gutzwiller and Junjiro Kanamori) proposed the minimal model of interacting
electrons on a lattice: band electrons that hop between sites, penalized
by a Coulomb repulsion :math:`U` whenever two electrons of opposite spin
occupy the same site. Deceptively simple, it is the standard model for
Mott insulators, high-:math:`T_c` cuprate superconductivity, and quantum
magnetism -- and, apart from special limits and one dimension, it remains
unsolved in general.

.. math::

   H = -t \sum_{\langle ij \rangle, \sigma} c_{i\sigma}^\dagger c_{j\sigma}
       + U \sum_i n_{i\uparrow} n_{i\downarrow}

Where :math:`t` is the nearest-neighbor hopping amplitude, :math:`U` the
onsite Coulomb repulsion, and :math:`n_{i\sigma} = c_{i\sigma}^\dagger
c_{i\sigma}` the number operator for spin :math:`\sigma` on site
:math:`i`. As :math:`U/t \to \infty` at half filling, double occupancy is
suppressed entirely and the itinerant metal is driven into a Mott
insulator of singly occupied, localized moments.

*Implementation:* :func:`physicskit.condensed.correlated.hubbard_1d_exact_diagonalization`
builds and diagonalizes the full Fock-space Hamiltonian in a fixed
:math:`(n_\uparrow, n_\downarrow)` sector for small clusters.

*References:* J. Hubbard, "Electron Correlations in Narrow Energy Bands,"
Proc. R. Soc. A 276, 238-257 (1963); M. C. Gutzwiller, Phys. Rev. Lett.
10, 159-162 (1963); J. Kanamori, Prog. Theor. Phys. 30, 275-289 (1963).

.. minigallery:: ../../examples/condensed/correlated/plot_hubbard_mott_transition.py

1961-1970 -- The Transverse-Field Ising Chain as Free Fermions
--------------------------------------------------------------

Elliott Lieb, Theodore Schultz and Daniel Mattis showed in 1961 that the
Jordan-Wigner transformation -- which writes each spin-1/2 as a fermion
dressed by a string of signs from all the sites to its left -- turns
certain spin chains into *non-interacting* fermions. Pierre Pfeuty applied
it in 1970 to the Ising chain in a transverse field,

.. math::

   H = -J\sum_i \sigma^x_i\sigma^x_{i+1} - h\sum_i \sigma^z_i,

the simplest model of a quantum phase transition: quantum fluctuations
driven by :math:`h` destroy the ferromagnetic order at zero temperature.
After a Bogoliubov transformation every eigenstate is a set of occupied
fermion modes with energies

.. math::

   \varepsilon_k = 2\sqrt{J^2 + h^2 - 2Jh\cos k},

whose gap :math:`2|h - J|` closes at the critical point :math:`h = J`.
The model is equivalent to the classical 2D Ising model solved by Onsager
and is still the standard test case for quantum critical behavior.

*Implementation:* :func:`physicskit.condensed.spin_chains.tfim_hamiltonian`
builds the Hamiltonian in either :math:`\mathbb{Z}_2` parity sector;
:func:`~physicskit.condensed.spin_chains.tfim_free_fermion_spectrum`
reproduces all :math:`2^N` eigenvalues from the fermion modes (with the
periodic/antiperiodic boundary conditions fixed by the parity), and
:func:`~physicskit.condensed.spin_chains.tfim_ground_state_energy` gives
the exact ground-state energy.

*References:* E. Lieb, T. Schultz, and D. Mattis, "Two soluble models of
an antiferromagnetic chain," Ann. Phys. 16, 407-466 (1961); P. Pfeuty,
"The one-dimensional Ising model with a transverse field," Ann. Phys. 57,
79-90 (1970).

.. minigallery:: ../../examples/condensed/spin_chains/plot_transverse_field_ising_free_fermions.py

1973 -- The Kosterlitz-Thouless Phase Transition
-------------------------------------------------------

Kosterlitz and Thouless (with foundational input from Berezinskii)
identified a phase transition in 2D systems with continuous symmetry that
has no local order parameter at all: it is driven instead by the unbinding
of topological vortex-antivortex pairs. This was one of the earliest
demonstrations that *topology*, not symmetry breaking alone, can organize
a phase transition -- a theme that would come to dominate condensed matter
theory a decade later.

.. math::

   E_{\text{vortex}} = \pi J \ln(L/a), \qquad k_B T_{KT} \approx \frac{\pi}{2}J

Where :math:`J` is the spin-stiffness (coupling) of the 2D XY model,
:math:`a` a microscopic core cutoff, and :math:`L` the system size: a
single vortex costs energy that diverges logarithmically with system size,
but its *entropy* of placement diverges the same way, so a bound
vortex-antivortex pair (net energy independent of :math:`L`) is
thermodynamically favored below :math:`T_{KT}` and unbinds above it.

*Not implemented as a fermionic band or pairing model* -- :mod:`physicskit.condensed`
targets those rather than classical XY spin textures, so this transition's
actual implementation lives in :mod:`physicskit.statphys` instead:
:class:`physicskit.statphys.chapters.ising_lattice.XYModel2D` Metropolis-
samples the classical 2D XY model directly (built on the numba-jitted
sweep and vorticity kernels in :mod:`physicskit.statphys.core.monte_carlo`),
and :meth:`~physicskit.statphys.chapters.ising_lattice.XYModel2D.vortex_count`
tracks exactly the bound-pair-to-plasma unbinding described above.
Conceptually, within this package, it is the direct ancestor of the
topological (rather than symmetry-breaking) organizing principle that TKNN
and Haldane apply to electronic bands below.

*References:* J. M. Kosterlitz and D. J. Thouless, J. Phys. C 6,
1181-1203 (1973), with the two-years-earlier precursor V. L. Berezinskii,
Sov. Phys. JETP 32, 493-500 (1971).

.. minigallery:: ../../examples/statphys/xy_model/plot_kt_vortex_energy_entropy.py

1979 -- Su-Schrieffer-Heeger (SSH) Model and Topological Solitons
---------------------------------------------------------------------

Su, Schrieffer, and Heeger showed that a 1D dimerized chain -- alternating
strong (intracell) and weak (intercell) bonds, modeling polyacetylene --
hosts domain-wall solitons pinned to the boundary between the two possible
dimerization patterns. Cast on an *open* finite chain, the same physics
produces a pair of protected, exponentially localized zero-energy states,
one at each end. It is the earliest and simplest example of the
bulk-boundary correspondence that would come to define topological band
theory: a bulk topological invariant (the Zak phase) predicting the
existence of boundary modes.

.. math::

   H(k) = \begin{pmatrix} 0 & v + w e^{-ik} \\ v + w e^{ik} & 0 \end{pmatrix}

Where :math:`v` is the intracell hopping amplitude and :math:`w` the
intercell hopping amplitude, each real. The bulk gap closes only at
:math:`v = w`; for :math:`v < w` the chain is topological (Zak phase
:math:`\pi`, protected zero-energy edge modes under open boundaries), and
for :math:`v > w` it is trivial (Zak phase :math:`0`, no edge modes).

*Implementation:* :func:`physicskit.condensed.models.ssh_hamiltonian`
(Bloch form) and :func:`physicskit.condensed.models.ssh_lattice_hamiltonian`
(real-space builder, for use with :func:`~physicskit.condensed.tight_binding.build_ribbon`);
:func:`physicskit.condensed.topology.zak_phase` computes the bulk
invariant.

*References:* W. P. Su, J. R. Schrieffer, and A. J. Heeger, "Solitons in
Polyacetylene," Phys. Rev. Lett. 42, 1698-1701 (1979).

.. minigallery:: ../../examples/condensed/topology/plot_ssh_edge_states.py

1980 -- The Integer Quantum Hall Effect
--------------------------------------------

Klaus von Klitzing, Gerhard Dorda, and Michael Pepper discovered that the
Hall conductance of a two-dimensional electron gas in a strong magnetic
field is quantized to extraordinary precision,

.. math::

   \sigma_{xy} = \nu\,\frac{e^2}{h}, \qquad \nu \in \mathbb{Z},

independent of sample details, geometry, or disorder. The quantization was
so precise it now defines the SI standard of electrical resistance; von
Klitzing alone was awarded the 1985 Nobel Prize in Physics for the
discovery. The puzzle of *why* an integer emerges with such robustness
would be resolved two years later.

*Implementation:* the effect itself is a bulk transport measurement, but
its topological explanation is directly reproducible on the lattice:
:func:`physicskit.condensed.models.harper_hofstadter_hamiltonian` builds
the Bloch Hamiltonian of a 2D electron gas on a lattice threaded by a
rational flux :math:`p/q` per plaquette (the lattice route to a magnetic
field, complementing the continuum :mod:`physicskit.condensed.landau_levels`
picture used to motivate it above), and feeding its :math:`q` magnetic
sub-bands one at a time into
:func:`~physicskit.condensed.topology.compute_chern_number` (the same TKNN
machinery applied to Haldane's model below) gives the exactly quantized
Hall conductance at every gap directly, as a sum of individually integer
Chern numbers.

*References:* K. von Klitzing, G. Dorda, and M. Pepper, Phys. Rev. Lett.
45, 494-497 (1980).

.. minigallery:: ../../examples/condensed/topology/plot_iqhe_hall_conductance.py

1982 -- The TKNN Invariant
--------------------------------

Thouless, Kohmoto, Nightingale, and den Nijs (TKNN) showed that the
quantized Hall conductance is a topological invariant: the integral of the
Berry curvature :math:`\Omega(\mathbf{k})` of the occupied Bloch bands over
the Brillouin zone,

.. math::

   C = \frac{1}{2\pi}\int_{\mathrm{BZ}} \Omega(\mathbf{k})\, d^2k \in \mathbb{Z},

now called the (first) Chern number. Because :math:`C` can only change
when a bulk energy gap closes, it is invariant under any smooth
perturbation that preserves the gap -- explaining the extreme precision of
von Klitzing's measurement as a topological, rather than a merely
material, fact. This is the single idea that turned "band theory" into
"topological band theory."

*Implementation:* :func:`physicskit.condensed.topology.compute_chern_number`
and :func:`physicskit.condensed.topology.compute_berry_curvature`
implement the Fukui-Hatsugai-Suzuki lattice discretization of exactly this
integral, returning exactly quantized integers.

*References:* D. J. Thouless, M. Kohmoto, M. P. Nightingale, and M. den
Nijs, Phys. Rev. Lett. 49, 405-408 (1982).

.. minigallery:: ../../examples/condensed/topology/plot_chern_number.py

1982-1983 -- The Fractional Quantum Hall Effect and Laughlin's Wavefunction
-------------------------------------------------------------------------------

Daniel Tsui, Horst Stormer, and Arthur Gossard found that an even cleaner
two-dimensional electron gas in a strong magnetic field develops Hall
plateaus not only at integer filling but at simple fractions,
:math:`\nu = 1/3` foremost among them -- a result the single-particle
Landau-level picture behind the integer effect above cannot explain at
all, since a partially filled Landau level is macroscopically degenerate
and gapless without electron-electron interactions. Robert Laughlin
supplied the missing many-body mechanism the following year: a trial
wavefunction

.. math::

   \Psi_{1/m}(z_1,\dots,z_N) = \prod_{i<j}(z_i - z_j)^m \, e^{-\sum_i |z_i|^2/4\ell_B^2}, \qquad m \text{ odd},

(with :math:`z_j = x_j + iy_j` the electron coordinates and :math:`\ell_B`
the magnetic length from the Landau-level analysis above) whose zeroes at
coincident particle positions are exactly what strong Coulomb repulsion
demands, and whose quasihole excitations carry fractional charge
:math:`e/m` -- the first evidence that a strongly correlated electron
liquid can support excitations obeying neither Bose nor Fermi statistics.

*Implementation:* fractional quantum Hall states are intrinsically
many-body and lie outside the single-particle and mean-field (BdG,
Hartree) framework used elsewhere in :mod:`physicskit.condensed`, but
Laughlin's trial wavefunction sidesteps diagonalization entirely: its
squared modulus doubles as the Boltzmann weight of a classical 2D plasma
(Laughlin's own "plasma analogy"), which
:func:`physicskit.condensed.laughlin.laughlin_metropolis_sweep` samples
directly by ordinary Metropolis Monte Carlo.
:func:`~physicskit.condensed.laughlin.laughlin_pair_correlation` extracts
the wavefunction's defining signature from those samples -- a
"correlation hole" driving :math:`g(r) \to 0` as :math:`r \to 0`, far
stronger than Pauli exclusion alone would enforce -- and
:func:`~physicskit.condensed.laughlin.laughlin_radial_density` shows the
resulting state is an incompressible liquid: flat at the bulk density
through the droplet's interior, falling to zero only within a few
magnetic lengths of its edge.

*References:* D. C. Tsui, H. L. Stormer, and A. C. Gossard, Phys. Rev.
Lett. 48, 1559-1562 (1982); R. B. Laughlin, Phys. Rev. Lett. 50,
1395-1398 (1983).

.. minigallery:: ../../examples/condensed/laughlin/plot_laughlin_correlation_hole.py

1986 -- High-Temperature Cuprate Superconductivity
-------------------------------------------------------

Georg Bednorz and K. Alex Muller discovered superconductivity above 30 K
in a lanthanum-barium-copper-oxide perovskite, La-Ba-Cu-O, shattering the
roughly 23 K ceiling that phonon-mediated BCS pairing had seemed to impose
and touching off the search for the cuprate superconductors that remain,
decades later, the highest-transition-temperature materials at ambient
pressure. The cuprates are layered, doped Mott insulators -- their
undoped parent compounds are antiferromagnetic insulators precisely in
the strong-coupling limit of the Hubbard model above -- and the Hubbard
model (or its strong-coupling descendant, the :math:`t`-:math:`J` model)
remains the leading candidate for a minimal microscopic description of
their pairing mechanism, still unresolved as of this writing.

*Implementation:* no dedicated cuprate (:math:`t`-:math:`J`, or multi-band
Emery) model is implemented here, but the qualitative signature -- a
Mott-insulating antiferromagnet at half filling -- is already reachable
from the same Hubbard exact-diagonalization solver used for the 1963
Mott transition above:
:func:`physicskit.condensed.correlated.hubbard_spin_correlations` extracts
the real-space spin-spin correlations
:math:`\langle S_i^z S_j^z\rangle` directly from its many-body ground
state (exploiting that :math:`S^z` is diagonal in the occupation-number
basis the solver already works in), and at half filling and strong
coupling those correlations alternate in sign with separation and
sharpen toward the classical Neel value as :math:`U/t` grows -- exactly
the short-range antiferromagnetic order believed to survive doping into
the cuprates' metallic, superconducting phase.

*References:* J. G. Bednorz and K. A. Muller, "Possible High
:math:`T_c` Superconductivity in the Ba-La-Cu-O System," Z. Phys. B 64,
189-193 (1986).

.. minigallery:: ../../examples/condensed/correlated/plot_cuprate_afm_correlations.py

1988 -- The Haldane Model
--------------------------------

Duncan Haldane asked whether the integer quantum Hall effect requires a
net magnetic field at all -- and showed it does not. His model threads
complex second-neighbor hopping :math:`t_2 e^{i\phi}` through a honeycomb
lattice in a pattern with zero *net* flux per unit cell, yet nonzero local
curvature that breaks time-reversal symmetry. The result is a Chern
insulator, :math:`C = \pm 1`, entirely from a lattice-scale
"orbital magnetism" -- the first concrete example of what is now called
the quantum anomalous Hall effect, and the direct template for the
:math:`\mathbb{Z}_2` topological insulators discovered two decades later.

*Implementation:* :func:`physicskit.condensed.models.haldane_model` and
:func:`physicskit.condensed.models.haldane_lattice_hamiltonian`.

*References:* F. D. M. Haldane, Phys. Rev. Lett. 61, 2015-2018 (1988).

.. minigallery:: ../../examples/condensed/topology/plot_haldane_phase_transition.py

2001 -- The Kitaev Chain
------------------------------

Alexei Kitaev showed that a 1D spinless p-wave superconductor can host
unpaired **Majorana zero modes** -- particles that are their own
antiparticles -- localized at the two ends of an open chain, whenever the
chemical potential satisfies :math:`|\mu| < 2t`. Because a pair of
spatially separated Majorana modes encodes one nonlocal fermionic (qubit)
degree of freedom, immune to any local perturbation, the Kitaev chain
became the founding proposal for topologically protected, fault-tolerant
quantum computation.

*Implementation:* :func:`physicskit.condensed.models.kitaev_chain_hamiltonian`
(Bloch form) and :func:`physicskit.condensed.models.kitaev_chain_bdg_real_space`
(open chain, exposing the Majorana end modes directly in the spectrum).

*References:* A. Yu. Kitaev, "Unpaired Majorana fermions in quantum
wires," Phys.-Usp. 44, 131-136 (2001), arXiv:cond-mat/0010440.

.. minigallery:: ../../examples/condensed/topology/plot_kitaev_majorana_modes.py

2004 -- Isolation of Graphene
------------------------------------

Andre Geim, Konstantin Novoselov, and six coworkers mechanically
exfoliated a single atomic layer of carbon from graphite, producing the
first genuinely 2D crystal and confirming that it survives as a stable,
freestanding material. Graphene's low-energy quasiparticles obey a
massless relativistic (Dirac) equation rather than the usual Schrodinger
equation, turning a tabletop condensed matter experiment into a
laboratory for relativistic quantum phenomena, and putting the honeycomb
lattice -- and Haldane's sixteen-year-old model built on it -- at the
center of the field. Geim and Novoselov shared the 2010 Nobel Prize in
Physics for this work.

*Implementation:* :func:`physicskit.condensed.models.graphene_hamiltonian`
reproduces the linear (Dirac) dispersion near the Brillouin zone corners.

*References:* K. S. Novoselov, A. K. Geim, S. V. Morozov, D. Jiang, Y.
Zhang, S. V. Dubonos, I. V. Grigorieva, and A. A. Firsov, "Electric Field
Effect in Atomically Thin Carbon Films," Science 306, 666-669 (2004).

.. minigallery:: ../../examples/condensed/topology/plot_graphene_dirac_cone.py

2004 -- Calabrese and Cardy: Entanglement Entropy at Criticality
----------------------------------------------------------------

How much entanglement does a ground state carry? For a block of
:math:`\ell` sites the answer is the von Neumann entropy
:math:`S = -\operatorname{tr}\rho_A\ln\rho_A` of its reduced density
matrix. In gapped systems entanglement is short-ranged and :math:`S`
obeys an *area law*: it scales with the block's boundary, which in one
dimension means it saturates. Building on Holzhey, Larsen and Wilczek
(1994) and on numerics by Vidal, Latorre, Rico and Kitaev (2003),
Pasquale Calabrese and John Cardy derived from conformal field theory
that at a 1D quantum critical point the entropy instead grows
logarithmically,

.. math::

   S(\ell) = \frac{c}{3}\ln\!\left[\frac{N}{\pi}\sin\frac{\pi\ell}{N}\right] + c',

for a periodic chain of length :math:`N`, with the universal prefactor set
by the central charge :math:`c`. Entanglement scaling has since become a
standard way to detect criticality and measure :math:`c`, and the area
law explains why matrix-product-state methods such as DMRG work so well
for gapped chains.

*Implementation:* :func:`physicskit.condensed.spin_chains.entanglement_entropy`
and :func:`~physicskit.condensed.spin_chains.entanglement_profile` compute
:math:`S(\ell)` from the Schmidt decomposition of an exact ground state;
:func:`~physicskit.condensed.spin_chains.calabrese_cardy_entropy` is the
formula above, and :func:`~physicskit.condensed.spin_chains.fit_central_charge`
extracts :math:`c \approx 1/2` for the critical Ising chain.

*References:* P. Calabrese and J. Cardy, "Entanglement entropy and
quantum field theory," J. Stat. Mech. P06002 (2004); C. Holzhey, F.
Larsen, and F. Wilczek, Nucl. Phys. B 424, 443-467 (1994); G. Vidal, J. I.
Latorre, E. Rico, and A. Kitaev, Phys. Rev. Lett. 90, 227902 (2003).

.. minigallery:: ../../examples/condensed/spin_chains/plot_calabrese_cardy_entanglement.py

2005-2006 -- The Kane-Mele and BHZ Models: :math:`\mathbb{Z}_2` Topological Insulators
-------------------------------------------------------------------------------------------

Charles Kane and Eugene Mele showed in 2005 that adding *intrinsic
spin-orbit coupling* to graphene -- two time-reversed copies of Haldane's
model, one per spin -- produces a time-reversal-symmetric insulator with a
new, :math:`\mathbb{Z}_2`-valued (rather than integer-valued) topological
invariant, protecting a pair of helical, counter-propagating edge states:
the quantum spin Hall effect. The following year, Bernevig, Hughes, and
Zhang predicted the effect would appear concretely in HgTe/CdTe quantum
wells (the BHZ model), where Konig et al. observed it in 2007 -- the
first experimentally realized topological insulator.

*Implementation:* :func:`physicskit.condensed.models.kane_mele_hamiltonian`
and :func:`physicskit.condensed.models.bhz_hamiltonian`;
:func:`physicskit.condensed.topology.z2_invariant` computes the
:math:`\mathbb{Z}_2` invariant via the spin-Chern-number reduction valid
whenever :math:`s_z` is conserved.

*References:* C. L. Kane and E. J. Mele, Phys. Rev. Lett. 95, 146802
(2005) and Phys. Rev. Lett. 95, 226801 (2005); B. A. Bernevig, T. L.
Hughes, and S.-C. Zhang, "Quantum Spin Hall Effect and Topological Phase
Transition in HgTe Quantum Wells," Science 314, 1757-1761 (2006).

.. minigallery:: ../../examples/condensed/topology/plot_z2_topological_insulator.py

2007 -- Experimental Discovery of the Quantum Spin Hall Effect
-------------------------------------------------------------------

Markus Konig, Laurens Molenkamp, and coworkers measured a two-terminal
conductance quantized at :math:`2e^2/h` in HgTe/CdTe quantum wells thin
enough to invert their bands, exactly as the BHZ model above predicted --
the direct experimental confirmation that a pair of helical, spin-locked
edge states can conduct without dissipation, immune to backscattering off
nonmagnetic disorder because a spin-up right-mover has no
same-momentum, same-spin partner to scatter into. This was the first
experimental realization of a topological insulator of any kind, and the
direct 1D-edge precursor of the 3D surface states confirmed two years
later.

*Implementation:* :func:`physicskit.condensed.models.bhz_ribbon_hamiltonian`
builds the open-boundary BHZ ribbon whose helical edge-state pair -- gapless
at :math:`k_x=0`, exactly the modes carrying Konig et al.'s quantized
conductance -- appears whenever :func:`~physicskit.condensed.models.bhz_hamiltonian`
is in its band-inverted (topological) regime. Gridding
:func:`~physicskit.condensed.topology.z2_invariant` over the same model's
:math:`(M, B)` plane traces the full bulk phase boundary at once, tying
the two ribbon calculations above to the region of parameter space they
each sit in.

*References:* M. Konig et al., Science 318, 766-770 (2007).

.. minigallery:: ../../examples/condensed/topology/plot_qsh_edge_states.py

2008-2009 -- Experimental Discovery of 3D Topological Insulators
-----------------------------------------------------------------------

Fu, Kane, and Mele had extended the 2D :math:`\mathbb{Z}_2` classification
to three dimensions in 2007, predicting a "strong" topological insulator
whose *every* surface, of any orientation, hosts a single, gapless,
spin-momentum-locked Dirac cone -- immune to gapping by any
time-reversal-symmetric perturbation. Hasan's group, working with Bi\
:sub:`2`\ Se\ :sub:`3` crystals grown by Cava's group, confirmed this
directly by ARPES in 2008-2009, resolving exactly one Dirac cone at the
surface Brillouin zone center of a real, three-dimensional crystal; the
prediction was independently confirmed for Bi\ :sub:`2`\ Te\ :sub:`3` by
Shen's group at Stanford the same year. Together they turned the quantum
spin Hall edge above into a genuinely 3D phenomenon, and launched
topological insulators as a full materials class.

*Implementation:* :func:`physicskit.condensed.topological_insulator_3d.topological_insulator_3d_hamiltonian`
is the minimal 4-band lattice model with this physics (Qi-Zhang, Rev. Mod.
Phys. 2011), a cubic-lattice generalization of the BHZ model;
:func:`~physicskit.condensed.topological_insulator_3d.topological_insulator_3d_slab_hamiltonian`
exposes the surface Dirac cone directly by opening one direction, and
:func:`~physicskit.condensed.topological_insulator_3d.surface_dirac_hamiltonian`
is its low-energy effective form.

*References:* L. Fu, C. L. Kane, and E. J. Mele, Phys. Rev. Lett. 98,
106803 (2007); D. Hsieh et al., Nature 452, 970-974 (2008); Y. Xia et
al., Nat. Phys. 5, 398-402 (2009); Y. L. Chen et al., Science 325,
178-181 (2009).

.. minigallery:: ../../examples/condensed/topology/plot_3d_ti_surface_states.py

2011-2015 -- Weyl and Dirac Semimetals
---------------------------------------------

Xiangang Wan, Ari Turner, Ashvin Vishwanath, and Sergey Savrasov predicted
theoretically that breaking either inversion or time-reversal symmetry in
a 3D Dirac material splits each doubly-degenerate Dirac point into a pair
of nondegenerate Weyl nodes of opposite chirality -- momentum-space
sources and sinks of Berry curvature, each carrying a quantized charge of
:math:`\pm 1` on any small sphere surrounding it, the direct 3D
generalization of the 2D TKNN invariant above. A Weyl semimetal's surface
hosts open, non-closed "Fermi arcs" connecting the surface projections of
opposite-chirality bulk nodes -- a bulk-boundary signature with no
two-dimensional analogue. Shuang-Yang Xu and coworkers, and independently
Bin-Quan Lv and coworkers, confirmed the prediction by ARPES in TaAs in
2015, directly imaging both the bulk Weyl nodes and their connecting
surface Fermi arcs.

*Implementation:* :mod:`physicskit.condensed.weyl` implements exactly the
natural extension of the cubic-lattice framework already used for the 3D
topological insulator above: a minimal two-band model,
:func:`~physicskit.condensed.weyl.weyl_semimetal_hamiltonian`, whose mass
term vanishes at exactly two points on the :math:`k_z` axis -- a Weyl node
is what remains of Fu-Kane-Mele's protected surface Dirac cone once
time-reversal or inversion symmetry is broken, and here that breaking is
built into the model from the start rather than tuned to a critical point.
:func:`~physicskit.condensed.weyl.weyl_node_locations` gives their exact
positions, and
:func:`~physicskit.condensed.weyl.weyl_semimetal_slab_hamiltonian` exposes
the lattice-model fingerprint of a Fermi arc directly: opening the lattice
along one direction produces a single chiral surface mode crossing zero
energy between the two nodes' surface projections, and a full gap outside
that range.

*References:* X. Wan, A. M. Turner, A. Vishwanath, and S. Y. Savrasov,
Phys. Rev. B 83, 205101 (2011); S.-Y. Xu et al., Science 349, 613-617
(2015); B. Q. Lv et al., Phys. Rev. X 5, 031013 (2015).

.. minigallery:: ../../examples/condensed/topology/plot_weyl_semimetal_fermi_arcs.py

2008-2009 -- The Tenfold Way: A Periodic Table of Topological Phases
----------------------------------------------------------------------------

Andreas Schnyder, Shinsei Ryu, Akira Furusaki, and Andreas Ludwig, and
independently Alexei Kitaev, realized that every noninteracting
Hamiltonian in this chronology -- Bloch bands, BdG superconductors, and
everything between -- is an instance of just ten symmetry classes, fixed
by the presence or absence of time-reversal and particle-hole symmetry,
the sign each squares to, and whether their product enforces a chiral
(sublattice) symmetry. Tabulated against spatial dimension, the ten
classes and their allowed topological invariants (:math:`\mathbb{Z}`,
:math:`\mathbb{Z}_2`, or none) form the "periodic table" of topological
insulators and superconductors: the integer Chern number of Haldane and
TKNN, the :math:`\mathbb{Z}_2` invariant of Kane-Mele and BHZ, and the
Majorana-hosting invariant of the Kitaev chain are not separate
phenomena but the same classification scheme read off at different rows
and columns of one table. It is, in this sense, the retrospective,
unifying framework underneath every topological model this package
implements -- which is why it closes this chronology out of strict date
order, alongside the Weyl semimetals discovered several years later.

*Not directly implemented as a single, unified function* -- the
classification is instead realized piecewise across this package:
:func:`physicskit.condensed.topology.z2_invariant` (symmetry class AII),
:func:`physicskit.condensed.topology.compute_chern_number` (class A),
and the Kitaev chain's BdG spectrum in
:func:`physicskit.condensed.models.kitaev_chain_bdg_real_space` (class D)
each instantiate one entry of the tenfold-way table, rather than the
table itself.

*References:* A. P. Schnyder, S. Ryu, A. Furusaki, and A. W. W. Ludwig,
Phys. Rev. B 78, 195125 (2008); A. Kitaev, AIP Conf. Proc. 1134, 22-30
(2009).

.. minigallery:: ../../examples/condensed/topology/plot_tenfold_way_classification.py

See Also
--------

- :doc:`/tutorials/ssh_topological_edge_states`
- :doc:`/tutorials/graphene_and_haldane`
- :doc:`/api/condensed`
