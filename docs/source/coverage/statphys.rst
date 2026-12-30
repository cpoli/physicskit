physicskit.statphys: textbook coverage
======================================

.. include:: /_generated/nav/statphys.rst

The chapters of the two-volume graduate statistical physics course, mapped to :mod:`physicskit.statphys`. Thermodynamics and the chemistry of gases are in the sibling kits.

**Textbook:** M. Kardar, *Statistical Physics of Particles* and *Statistical Physics of Fields* (Cambridge University Press, 2007). Rows marked P are from the first volume, F from the second.

**Table of contents checked against:** publisher front matter for `Particles <https://assets.cambridge.org/97805218/73420/frontmatter/9780521873420_frontmatter.pdf>`__ and `Fields <https://assets.cambridge.org/97805218/73413/frontmatter/9780521873413_frontmatter.pdf>`__ (chapters and sections).

**Summary:** 17 chapters -- 9 covered, 6 partly covered, 0 missing, 2 covered by a sibling kit.

.. list-table::
   :header-rows: 1
   :widths: 30 14 56
   :class: coverage-table

   * - Chapter
     - Status
     - physicskit
   * - P1. Thermodynamics
     - :bdg-info:`sibling kit`
     - Carnot and power cycles are in `engineeringkit <https://cpoli.github.io/engineeringkit/>`__ ``engineeringkit.thermodynamics``; thermodynamic potentials and phase equilibria are in `chemistrykit <https://cpoli.github.io/chemistrykit/>`__ ``chemistrykit.thermo``.
   * - P2. Probability
     - :bdg-success:`covered`
     - :mod:`statphys.chapters.random_walk <physicskit.statphys.chapters.random_walk>`
       
       Examples: :ref:`sphx_glr_api_gallery_statphys_random_walk_plot_diffusion_and_clt.py`
   * - P3. Kinetic theory of gases
     - :bdg-warning:`partly covered`
     - :mod:`statphys.chapters.molecular_dynamics <physicskit.statphys.chapters.molecular_dynamics>`, :mod:`statphys.chapters.ehrenfest_urn <physicskit.statphys.chapters.ehrenfest_urn>`
       
       Examples: :ref:`sphx_glr_api_gallery_statphys_molecular_dynamics_plot_maxwell_boltzmann_relaxation.py`, :ref:`sphx_glr_api_gallery_statphys_molecular_dynamics_plot_alder_wainwright_molecular_dynamics.py`, :ref:`sphx_glr_api_gallery_statphys_ehrenfest_urn_plot_ehrenfest_irreversibility.py`
       
       Relaxation to Maxwell-Boltzmann and irreversibility are covered; the BBGKY hierarchy is not, and the Boltzmann equation appears only in the relaxation-time approximation of :mod:`physicskit.condensed.transport`. Hydrodynamics is in :doc:`fluids`.
   * - P4. Classical statistical mechanics
     - :bdg-success:`covered`
     - :mod:`statphys.utils.thermodynamics <physicskit.statphys.utils.thermodynamics>`
       
       Examples: :ref:`sphx_glr_api_gallery_statphys_ising_plot_gibbs_canonical_ensemble.py`, :ref:`sphx_glr_api_gallery_statphys_molecular_dynamics_plot_maxwell_velocity_distribution.py`
   * - P5. Interacting particles
     - :bdg-info:`sibling kit`
     - :mod:`statphys.utils.landau_theory <physicskit.statphys.utils.landau_theory>`
       
       The virial expansion is in `chemistrykit <https://cpoli.github.io/chemistrykit/>`__ ``chemistrykit.statmech`` (``virial``) and the van der Waals equation in ``chemistrykit.thermo``.
   * - P6. Quantum statistical mechanics
     - :bdg-success:`covered`
     - :mod:`statphys.chapters.path_integral <physicskit.statphys.chapters.path_integral>`, :mod:`condensed.phonons <physicskit.condensed.phonons>`
       
       Examples: :ref:`sphx_glr_api_gallery_statphys_path_integral_plot_path_integral_monte_carlo.py`
       
       Vibrations of a solid are in :doc:`condensed` (Debye) and black-body radiation in :doc:`quantum`.
   * - P7. Ideal quantum gases
     - :bdg-success:`covered`
     - :mod:`statphys.utils.thermodynamics <physicskit.statphys.utils.thermodynamics>`
       
       Examples: :ref:`sphx_glr_api_gallery_statphys_quantum_statistics_plot_bose_fermi_distributions.py`
       
       The degenerate Fermi gas of metals is in :mod:`physicskit.condensed.transport`; superfluid vortices are in :mod:`physicskit.fields.quantum_fields`.
   * - F1. Collective behavior, from particles to fields
     - :bdg-success:`covered`
     - :mod:`statphys.chapters.ising_lattice <physicskit.statphys.chapters.ising_lattice>`
       
       Examples: :ref:`sphx_glr_api_gallery_statphys_ising_plot_ising_phase_transition.py`
       
       Phonons and elasticity are in :doc:`condensed`.
   * - F2. Statistical fields
     - :bdg-warning:`partly covered`
     - :mod:`statphys.utils.landau_theory <physicskit.statphys.utils.landau_theory>`
       
       Examples: :ref:`sphx_glr_api_gallery_statphys_landau_theory_plot_landau_mean_field.py`
       
       Landau-Ginzburg mean-field theory is covered; Goldstone modes and domain walls are not computed.
   * - F3. Fluctuations
     - :bdg-warning:`partly covered`
     - :mod:`statphys.utils.thermodynamics <physicskit.statphys.utils.thermodynamics>`
       
       Examples: :ref:`sphx_glr_api_gallery_statphys_ising_plot_finite_size_scaling.py`
       
       Correlation functions and susceptibilities are measured; Gaussian fluctuation corrections and the Ginzburg criterion are not.
   * - F4. The scaling hypothesis
     - :bdg-success:`covered`
     - :mod:`statphys.utils.finite_size_scaling <physicskit.statphys.utils.finite_size_scaling>`, :mod:`statphys.chapters.renormalization <physicskit.statphys.chapters.renormalization>`
       
       Examples: :ref:`sphx_glr_api_gallery_statphys_ising_plot_finite_size_scaling.py`, :ref:`sphx_glr_api_gallery_statphys_renormalization_plot_block_spin_rg_flow.py`
   * - F5. Perturbative renormalization group
     - :bdg-success:`covered`
     - :mod:`statphys.chapters.epsilon_expansion <physicskit.statphys.chapters.epsilon_expansion>`
       
       Examples: :ref:`sphx_glr_api_gallery_statphys_renormalization_plot_wilson_fisher_epsilon_expansion.py`
       
       The one-loop flow of the Landau-Ginzburg-Wilson model, its Gaussian and Wilson-Fisher fixed points, and the exponents to first order in :math:`\epsilon`.
   * - F6. Lattice systems
     - :bdg-warning:`partly covered`
     - :mod:`statphys.core.monte_carlo <physicskit.statphys.core.monte_carlo>`, :mod:`statphys.chapters.renormalization <physicskit.statphys.chapters.renormalization>`
       
       Examples: :ref:`sphx_glr_api_gallery_statphys_ising_plot_metropolis_algorithm.py`, :ref:`sphx_glr_api_gallery_statphys_ising_plot_swendsen_wang_cluster_algorithm.py`, :ref:`sphx_glr_api_gallery_statphys_renormalization_plot_block_spin_rg_flow.py`
       
       Monte Carlo and block-spin RG are covered; transfer matrices and the Migdal-Kadanoff approximation are ROADMAP item 27.
   * - F7. Series expansions
     - :bdg-warning:`partly covered`
     - :mod:`statphys.utils.partition_function <physicskit.statphys.utils.partition_function>`, :mod:`statphys.chapters.ising_lattice <physicskit.statphys.chapters.ising_lattice>`
       
       Examples: :ref:`sphx_glr_api_gallery_statphys_yang_lee_plot_yang_lee_zeros.py`
       
       Exact finite partition functions and Onsager's critical point are covered; high- and low-temperature series and duality are not.
   * - F8. Beyond spin waves
     - :bdg-success:`covered`
     - :mod:`statphys.core.monte_carlo <physicskit.statphys.core.monte_carlo>`
       
       Examples: :ref:`sphx_glr_api_gallery_statphys_xy_model_plot_kt_vortex_energy_entropy.py`, :ref:`sphx_glr_api_gallery_statphys_xy_model_plot_kt_vortex_unbinding.py`
   * - F9. Dissipative dynamics
     - :bdg-success:`covered`
     - :mod:`statphys.chapters.langevin <physicskit.statphys.chapters.langevin>`, :mod:`statphys.utils.fokker_planck <physicskit.statphys.utils.fokker_planck>`, :mod:`statphys.chapters.kpz_growth <physicskit.statphys.chapters.kpz_growth>`
       
       Examples: :ref:`sphx_glr_api_gallery_statphys_stochastic_processes_plot_langevin_fluctuation_dissipation.py`, :ref:`sphx_glr_api_gallery_statphys_stochastic_processes_plot_fokker_planck_equation.py`, :ref:`sphx_glr_api_gallery_statphys_ising_plot_critical_slowing_down.py`, :ref:`sphx_glr_api_gallery_statphys_kpz_plot_kpz_roughening.py`
   * - F10. Directed paths in random media
     - :bdg-warning:`partly covered`
     - :mod:`statphys.chapters.kpz_growth <physicskit.statphys.chapters.kpz_growth>`, :mod:`condensed.anderson_localization <physicskit.condensed.anderson_localization>`
       
       Examples: :ref:`sphx_glr_api_gallery_statphys_kpz_plot_kpz_roughening.py`
       
       KPZ roughening, which maps onto the directed polymer, and Anderson localization are covered; the directed-polymer transfer matrix is not.
