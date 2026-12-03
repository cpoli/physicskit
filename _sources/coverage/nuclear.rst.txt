physicskit.nuclear: textbook coverage
=====================================

.. include:: /_generated/nav/nuclear.rst

The chapters of the standard undergraduate nuclear physics text, mapped to :mod:`physicskit.nuclear`. Particle physics and nuclear astrophysics have their own domains, so several rows point there.

**Textbook:** K. S. Krane, *Introductory Nuclear Physics* (Wiley, 1988).

**Table of contents checked against:** the contents pages of a scanned copy on the `Internet Archive <https://archive.org/details/introductory-nuclear-physics>`__ (chapters and sections).

**Summary:** 20 chapters -- 10 covered, 9 partly covered, 1 missing.

.. list-table::
   :header-rows: 1
   :widths: 30 14 56
   :class: coverage-table

   * - Chapter
     - Status
     - physicskit
   * - 1. Basic Concepts
     - :bdg-success:`covered`
     - :mod:`nuclear.units <physicskit.nuclear.units>`
   * - 2. Elements of Quantum Mechanics
     - :bdg-success:`covered`
     - :mod:`quantum <physicskit.quantum>`
       
       See :doc:`quantum`.
   * - 3. Nuclear Properties
     - :bdg-warning:`partly covered`
     - :mod:`nuclear.structure <physicskit.nuclear.structure>`
       
       Examples: :ref:`sphx_glr_api_gallery_nuclear_structure_plot_01_weizsacker_semf.py`
       
       Masses and binding energies are covered; charge radii from electron scattering and electromagnetic moments are not.
   * - 4. The Force Between Nucleons
     - :bdg-success:`covered`
     - :mod:`nuclear.deuteron <physicskit.nuclear.deuteron>`, :mod:`nuclear.forces <physicskit.nuclear.forces>`, :mod:`nuclear.scattering <physicskit.nuclear.scattering>`
       
       Examples: :ref:`sphx_glr_api_gallery_nuclear_structure_plot_04_bethe_peierls_deuteron.py`, :ref:`sphx_glr_api_gallery_nuclear_structure_plot_03_yukawa_meson_range.py`
   * - 5. Nuclear Models
     - :bdg-warning:`partly covered`
     - :mod:`nuclear.structure <physicskit.nuclear.structure>`
       
       Examples: :ref:`sphx_glr_api_gallery_nuclear_structure_plot_02_nuclear_shell_model.py`
       
       The shell model is covered; the collective model and rotational bands are not.
   * - 6. Radioactive Decay
     - :bdg-success:`covered`
     - :mod:`nuclear.radioactivity <physicskit.nuclear.radioactivity>`
       
       Examples: :ref:`sphx_glr_api_gallery_nuclear_radioactivity_plot_01_decay_law.py`, :ref:`sphx_glr_api_gallery_nuclear_radioactivity_plot_02_decay_chains.py`, :ref:`sphx_glr_api_gallery_nuclear_radioactivity_plot_03_becquerel_uranium_plate.py`
   * - 7. Detecting Nuclear Radiations
     - :bdg-warning:`partly covered`
     - :mod:`nuclear.stopping <physicskit.nuclear.stopping>`
       
       Examples: :ref:`sphx_glr_api_gallery_nuclear_reactions_plot_07_bethe_stopping_bragg_peak.py`
       
       Stopping power and range are covered; detector signatures are in :doc:`particle`. Counting statistics and detector response are not.
   * - 8. Alpha Decay
     - :bdg-success:`covered`
     - :mod:`nuclear.alpha_decay <physicskit.nuclear.alpha_decay>`
       
       Examples: :ref:`sphx_glr_api_gallery_nuclear_radioactivity_plot_04_geiger_nuttall_law.py`
   * - 9. Beta Decay
     - :bdg-success:`covered`
     - :mod:`particle.decays <physicskit.particle.decays>`
       
       Fermi's theory, the electron spectrum and parity violation are in :doc:`particle`.
   * - 10. Gamma Decay
     - :bdg-success:`covered`
     - :mod:`nuclear.gamma <physicskit.nuclear.gamma>`
       
       Examples: :ref:`sphx_glr_api_gallery_nuclear_radioactivity_plot_05_weisskopf_gamma_estimates.py`, :ref:`sphx_glr_api_gallery_nuclear_radioactivity_plot_06_mossbauer_recoil_free_fraction.py`
       
       Weisskopf estimates, an order-of-magnitude K-shell conversion coefficient and the Mössbauer recoil-free fraction.
   * - 11. Nuclear Reactions
     - :bdg-warning:`partly covered`
     - :mod:`nuclear.reactions <physicskit.nuclear.reactions>`, :mod:`nuclear.scattering <physicskit.nuclear.scattering>`
       
       Examples: :ref:`sphx_glr_api_gallery_nuclear_reactions_plot_01_rutherford_scattering.py`, :ref:`sphx_glr_api_gallery_nuclear_reactions_plot_03_cockcroft_walton_disintegration.py`, :ref:`sphx_glr_api_gallery_nuclear_reactions_plot_05_breit_wigner_resonance.py`
       
       Q-values, Rutherford scattering and resonances are covered; the optical model and compound-nucleus reactions are not.
   * - 12. Neutron Physics
     - :bdg-warning:`partly covered`
     - :mod:`nuclear.reactions <physicskit.nuclear.reactions>`
       
       Examples: :ref:`sphx_glr_api_gallery_nuclear_reactions_plot_02_chadwick_neutron.py`
       
       The discovery kinematics are covered; neutron moderation is ROADMAP item 29.
   * - 13. Nuclear Fission
     - :bdg-success:`covered`
     - :mod:`nuclear.fission <physicskit.nuclear.fission>`
       
       Examples: :ref:`sphx_glr_api_gallery_nuclear_reactions_plot_04_nuclear_fission.py`, :ref:`sphx_glr_api_gallery_nuclear_reactions_plot_06_bohr_wheeler_fission_barrier.py`
       
       Reactor physics (the four-factor formula) is ROADMAP item 29.
   * - 14. Nuclear Fusion
     - :bdg-warning:`partly covered`
     - :mod:`nuclear.alpha_decay <physicskit.nuclear.alpha_decay>`, :mod:`astro.stellar_structure <physicskit.astro.stellar_structure>`
       
       The Gamow factor and stellar hydrogen burning (:doc:`astro`) are covered; controlled fusion is ROADMAP item 16.
   * - 15. Accelerators
     - :bdg-warning:`partly covered`
     - :mod:`plasma.acceleration <physicskit.plasma.acceleration>`
       
       Examples: :ref:`sphx_glr_api_gallery_nuclear_reactions_plot_03_cockcroft_walton_disintegration.py`
       
       The Cockcroft-Walton experiment and plasma wakefields (:doc:`plasma`) are covered; cyclotrons and synchrotrons are not.
   * - 16. Nuclear Spin and Moments
     - :bdg-danger:`missing`
     - ROADMAP item 29 (Schmidt lines and hyperfine structure).
   * - 17. Meson Physics
     - :bdg-success:`covered`
     - :mod:`nuclear.forces <physicskit.nuclear.forces>`, :mod:`particle.decays <physicskit.particle.decays>`
       
       Examples: :ref:`sphx_glr_api_gallery_nuclear_structure_plot_03_yukawa_meson_range.py`
       
       Pions, kaons and CP violation are in :doc:`particle`.
   * - 18. Particle Physics
     - :bdg-success:`covered`
     - :mod:`particle <physicskit.particle>`
       
       See :doc:`particle`.
   * - 19. Nuclear Astrophysics
     - :bdg-warning:`partly covered`
     - :mod:`astro.stellar_structure <physicskit.astro.stellar_structure>`
       
       Stellar nucleosynthesis is in :doc:`astro`; primordial nucleosynthesis is ROADMAP item 19.
   * - 20. Applications of Nuclear Physics
     - :bdg-warning:`partly covered`
     - :mod:`nuclear.radioactivity <physicskit.nuclear.radioactivity>`, :mod:`nuclear.stopping <physicskit.nuclear.stopping>`
       
       Examples: :ref:`sphx_glr_api_gallery_nuclear_reactions_plot_07_bethe_stopping_bragg_peak.py`
       
       Radioactive dating and the Bragg peak of ion therapy are covered; geochronology is also in `earthsciencekit <https://cpoli.github.io/earthsciencekit/>`__.
