physicskit.condensed: textbook coverage
=======================================

.. include:: /_generated/nav/condensed.rst

The chapters of the standard undergraduate solid-state text, mapped to :mod:`physicskit.condensed`. Crystallography, defects and materials science sit in the sibling kits.

**Textbook:** C. Kittel, *Introduction to Solid State Physics*, 8th ed. (Wiley, 2005).

**Table of contents checked against:** `Wikipedia <https://en.wikipedia.org/wiki/Introduction_to_Solid_State_Physics>`__, cross-checked against a course page for chapters 1-4, the BYU errata list and the `Wiley page <https://www.wiley.com/en-us/introduction-to-solid-state-physics-8th-edition-p-9780471415268>`__ (chapters only).

**Summary:** 22 chapters -- 8 covered, 4 partly covered, 3 missing, 7 covered by a sibling kit.

.. list-table::
   :header-rows: 1
   :widths: 30 14 56
   :class: coverage-table

   * - Chapter
     - Status
     - physicskit
   * - 1. Crystal Structure
     - :bdg-info:`sibling kit`
     - Bravais lattices and packing are in `chemistrykit <https://cpoli.github.io/chemistrykit/>`__ ``chemistrykit.crystal`` (``crystal_systems``, ``packing``); lattice construction for band models is in `tbkit <https://cpoli.github.io/tbkit/>`__.
   * - 2. Wave Diffraction and the Reciprocal Lattice
     - :bdg-info:`sibling kit`
     - Bragg diffraction and structure factors are in `chemistrykit <https://cpoli.github.io/chemistrykit/>`__ ``chemistrykit.crystal`` (``xrd``).
   * - 3. Crystal Binding and Elastic Constants
     - :bdg-info:`sibling kit`
     - :mod:`fluids.systems.elasticity <physicskit.fluids.systems.elasticity>`
       
       Madelung sums and lattice energies are in `chemistrykit <https://cpoli.github.io/chemistrykit/>`__ ``chemistrykit.crystal`` (``madelung``, ``lattice_energy``); elastic constants are in `engineeringkit <https://cpoli.github.io/engineeringkit/>`__ ``engineeringkit.materials``.
   * - 4. Phonons I. Crystal Vibrations
     - :bdg-success:`covered`
     - :mod:`condensed.phonons <physicskit.condensed.phonons>`
       
       Examples: :ref:`sphx_glr_api_gallery_condensed_phonons_plot_born_von_karman_phonon_dispersion.py`
   * - 5. Phonons II. Thermal Properties
     - :bdg-success:`covered`
     - :mod:`condensed.phonons <physicskit.condensed.phonons>`
       
       Examples: :ref:`sphx_glr_api_gallery_condensed_phonons_plot_debye_heat_capacity.py`
       
       Anharmonic thermal expansion and phonon thermal conductivity are not implemented.
   * - 6. Free Electron Fermi Gas
     - :bdg-success:`covered`
     - :mod:`condensed.transport <physicskit.condensed.transport>`
       
       Examples: :ref:`sphx_glr_api_gallery_condensed_transport_plot_drude_model.py`, :ref:`sphx_glr_api_gallery_condensed_transport_plot_sommerfeld_boltzmann_transport.py`
   * - 7. Energy Bands
     - :bdg-success:`covered`
     - :mod:`condensed.tight_binding <physicskit.condensed.tight_binding>`, :mod:`condensed.models <physicskit.condensed.models>`
       
       Examples: :ref:`sphx_glr_api_gallery_condensed_periodic_potentials_plot_kronig_penney_bands.py`, :ref:`sphx_glr_api_gallery_condensed_tight_binding_plot_bloch_bands.py`, :ref:`sphx_glr_api_gallery_condensed_tight_binding_plot_slater_koster_bands.py`
   * - 8. Semiconductor Crystals
     - :bdg-success:`covered`
     - :mod:`condensed.semiconductors <physicskit.condensed.semiconductors>`
       
       Examples: :ref:`sphx_glr_api_gallery_condensed_semiconductors_plot_wilson_semiconductor_carriers.py`, :ref:`sphx_glr_api_gallery_condensed_semiconductors_plot_shockley_pn_junction.py`
   * - 9. Fermi Surfaces and Metals
     - :bdg-warning:`partly covered`
     - :mod:`condensed.tight_binding <physicskit.condensed.tight_binding>`, :mod:`condensed.landau_levels <physicskit.condensed.landau_levels>`
       
       Examples: :ref:`sphx_glr_api_gallery_condensed_landau_levels_plot_landau_levels.py`, :ref:`sphx_glr_api_gallery_condensed_tight_binding_plot_peierls_landau_levels.py`
       
       Fermi surfaces of tight-binding bands can be plotted; de Haas-van Alphen oscillations and Fermi-surface measurement are not implemented.
   * - 10. Superconductivity
     - :bdg-success:`covered`
     - :mod:`condensed.correlated <physicskit.condensed.correlated>`, :mod:`condensed.ginzburg_landau <physicskit.condensed.ginzburg_landau>`, :mod:`condensed.josephson <physicskit.condensed.josephson>`
       
       Examples: :ref:`sphx_glr_api_gallery_condensed_correlated_plot_bcs_gap.py`, :ref:`sphx_glr_api_gallery_condensed_ginzburg_landau_plot_ginzburg_landau_healing.py`, :ref:`sphx_glr_api_gallery_condensed_josephson_plot_josephson_rcsj.py`, :ref:`sphx_glr_api_gallery_condensed_josephson_plot_shapiro_steps.py`
   * - 11. Diamagnetism and Paramagnetism
     - :bdg-success:`covered`
     - :mod:`condensed.magnetism <physicskit.condensed.magnetism>`, :mod:`condensed.landau_levels <physicskit.condensed.landau_levels>`
       
       Examples: :ref:`sphx_glr_api_gallery_condensed_magnetism_plot_langevin_curie_paramagnetism.py`
   * - 12. Ferromagnetism and Antiferromagnetism
     - :bdg-success:`covered`
     - :mod:`condensed.magnetism <physicskit.condensed.magnetism>`, :mod:`condensed.spin_chains <physicskit.condensed.spin_chains>`
       
       Examples: :ref:`sphx_glr_api_gallery_condensed_magnetism_plot_weiss_molecular_field.py`, :ref:`sphx_glr_api_gallery_condensed_magnetism_plot_bloch_spin_waves.py`, :ref:`sphx_glr_api_gallery_condensed_spin_chains_plot_bethe_ansatz_heisenberg_chain.py`
   * - 13. Magnetic Resonance
     - :bdg-info:`sibling kit`
     - :mod:`quantum.chapters.spin <physicskit.quantum.chapters.spin>`
       
       NMR is in `chemistrykit <https://cpoli.github.io/chemistrykit/>`__ ``chemistrykit.spectro`` (``nmr``); spin precession and Rabi oscillations are in :doc:`quantum`.
   * - 14. Plasmons, Polaritons, and Polarons
     - :bdg-danger:`missing`
     - ROADMAP item 25 (optical and dielectric response of solids).
   * - 15. Optical Processes and Excitons
     - :bdg-danger:`missing`
     - ROADMAP item 25 (Kramers-Kronig relations, excitons).
   * - 16. Dielectrics and Ferroelectrics
     - :bdg-warning:`partly covered`
     - :mod:`fields.matter <physicskit.fields.matter>`, :mod:`statphys.utils.landau_theory <physicskit.statphys.utils.landau_theory>`
       
       Linear dielectrics are in :doc:`fields`, and Landau theory in :doc:`statphys`; the local field and the Clausius-Mossotti relation are in :mod:`physicskit.fields.matter`. Ferroelectric transitions and the Lyddane-Sachs-Teller relation are ROADMAP item 25.
   * - 17. Surface and Interface Physics
     - :bdg-danger:`missing`
     - ROADMAP item 25 (surface states and the work function). Topological surface states are covered separately in :mod:`physicskit.condensed.topological_insulator_3d`.
   * - 18. Nanostructures
     - :bdg-warning:`partly covered`
     - :mod:`condensed.landau_levels <physicskit.condensed.landau_levels>`, :mod:`condensed.topology <physicskit.condensed.topology>`, :mod:`quantum.chapters.potentials <physicskit.quantum.chapters.potentials>`
       
       Examples: :ref:`sphx_glr_api_gallery_condensed_topology_plot_iqhe_hall_conductance.py`, :ref:`sphx_glr_api_gallery_condensed_topology_plot_graphene_zigzag_flake.py`
       
       Quantum Hall physics, graphene flakes and confined states are covered; Coulomb blockade and conductance quantization in point contacts are not (Landauer transport is in `tbkit <https://cpoli.github.io/tbkit/>`__).
   * - 19. Noncrystalline Solids
     - :bdg-warning:`partly covered`
     - :mod:`condensed.anderson_localization <physicskit.condensed.anderson_localization>`
       
       Examples: :ref:`sphx_glr_api_gallery_condensed_anderson_localization_plot_anderson_localization.py`
       
       Localization in disordered lattices is covered; glass structure and radial distribution functions are not.
   * - 20. Point Defects
     - :bdg-info:`sibling kit`
     - Vacancies and Schottky/Frenkel defects are in `chemistrykit <https://cpoli.github.io/chemistrykit/>`__ ``chemistrykit.crystal`` (``defects``).
   * - 21. Dislocations
     - :bdg-info:`sibling kit`
     - Dislocations and plasticity are in `engineeringkit <https://cpoli.github.io/engineeringkit/>`__ ``engineeringkit.materials`` (``plasticity``, ``creep``).
   * - 22. Alloys
     - :bdg-info:`sibling kit`
     - Phase diagrams are in `engineeringkit <https://cpoli.github.io/engineeringkit/>`__ ``engineeringkit.materials`` (``phases``).
