physicskit.particle: textbook coverage
======================================

.. include:: /_generated/nav/particle.rst

The chapters of the standard undergraduate particle physics text, mapped to :mod:`physicskit.particle`.

**Textbook:** D. Griffiths, *Introduction to Elementary Particles*, 2nd revised ed. (Wiley-VCH, 2008).

**Table of contents checked against:** `the publisher's page <https://www.wiley-vch.de/en/areas-interest/natural-sciences/introduction-to-elementary-particles-978-3-527-40601-2>`__ (chapter titles only; no section list was found online).

**Summary:** 12 chapters -- 8 covered, 4 partly covered.

.. list-table::
   :header-rows: 1
   :widths: 30 14 56
   :class: coverage-table

   * - Chapter
     - Status
     - physicskit
   * - 1. Historical Introduction to the Elementary Particles
     - :bdg-success:`covered`
     - :mod:`particle <physicskit.particle>`
       
       Examples: :ref:`sphx_glr_api_gallery_particle_detector_signatures_plot_01_anderson_positron.py`, :ref:`sphx_glr_api_gallery_particle_kaon_system_plot_02_rochester_butler_v_particles.py`, :ref:`sphx_glr_api_gallery_particle_resonance_discovery_plot_01_jpsi_november_revolution.py`
       
       The :doc:`history page </history/particle_breakthroughs>` follows the same story.
   * - 2. Elementary Particle Dynamics
     - :bdg-success:`covered`
     - :mod:`particle.scattering <physicskit.particle.scattering>`, :mod:`nuclear.forces <physicskit.nuclear.forces>`
       
       Examples: :ref:`sphx_glr_api_gallery_particle_electroweak_plot_01_qed_annihilation.py`
       
       Yukawa's meson exchange is in :doc:`nuclear`.
   * - 3. Relativistic Kinematics
     - :bdg-success:`covered`
     - :mod:`particle.kinematics <physicskit.particle.kinematics>`
       
       Examples: :ref:`sphx_glr_api_gallery_particle_kinematics_plot_01_mass_energy_equivalence.py`, :ref:`sphx_glr_api_gallery_particle_kinematics_plot_02_compton_scattering.py`, :ref:`sphx_glr_api_gallery_particle_kinematics_plot_03_mandelstam_variables.py`
   * - 4. Symmetries
     - :bdg-success:`covered`
     - :mod:`particle.quark_model <physicskit.particle.quark_model>`
       
       Examples: :ref:`sphx_glr_api_gallery_particle_quark_model_plot_01_eightfold_way_octet.py`, :ref:`sphx_glr_api_gallery_particle_weak_interaction_plot_03_parity_violation.py`, :ref:`sphx_glr_api_gallery_particle_kaon_system_plot_01_kaon_cp_violation.py`
   * - 5. Bound States
     - :bdg-warning:`partly covered`
     - :mod:`particle.quark_model <physicskit.particle.quark_model>`, :mod:`particle.confinement <physicskit.particle.confinement>`
       
       Examples: :ref:`sphx_glr_api_gallery_particle_quark_model_plot_03_quark_magnetic_moments.py`, :ref:`sphx_glr_api_gallery_particle_qcd_plot_01_confinement.py`
       
       Hadron magnetic moments and the confining string are covered; positronium and quarkonium spectra are not.
   * - 6. The Feynman Calculus
     - :bdg-warning:`partly covered`
     - :mod:`particle.decays <physicskit.particle.decays>`, :mod:`particle.kinematics <physicskit.particle.kinematics>`
       
       Examples: :ref:`sphx_glr_api_gallery_particle_weak_interaction_plot_01_two_and_three_body_decay.py`
       
       Phase space, decay rates and cross sections are covered; the book's toy ABC theory is not.
   * - 7. Quantum Electrodynamics
     - :bdg-warning:`partly covered`
     - :mod:`particle.scattering <physicskit.particle.scattering>`
       
       Examples: :ref:`sphx_glr_api_gallery_particle_electroweak_plot_01_qed_annihilation.py`
       
       The :math:`e^+e^- \to \mu^+\mu^-` cross section is covered; Dirac spinors and trace theorems are not (the Dirac equation is in :doc:`quantum`).
   * - 8. Electrodynamics and Chromodynamics of Quarks
     - :bdg-warning:`partly covered`
     - :mod:`particle.lattice_gauge <physicskit.particle.lattice_gauge>`, :mod:`particle.confinement <physicskit.particle.confinement>`
       
       Examples: :ref:`sphx_glr_api_gallery_particle_qcd_plot_02_wilson_lattice_gauge_area_law.py`, :ref:`sphx_glr_api_gallery_particle_resonance_discovery_plot_01_jpsi_november_revolution.py`
       
       Confinement on the lattice is covered; the running coupling and asymptotic freedom are not.
   * - 9. Weak Interactions
     - :bdg-success:`covered`
     - :mod:`particle.decays <physicskit.particle.decays>`, :mod:`particle.electroweak <physicskit.particle.electroweak>`
       
       Examples: :ref:`sphx_glr_api_gallery_particle_weak_interaction_plot_06_fermi_beta_decay_theory.py`, :ref:`sphx_glr_api_gallery_particle_weak_interaction_plot_03_parity_violation.py`, :ref:`sphx_glr_api_gallery_particle_flavor_physics_plot_01_ckm_matrix.py`, :ref:`sphx_glr_api_gallery_particle_electroweak_plot_04_gargamelle_neutral_currents.py`
   * - 10. Gauge Theories
     - :bdg-success:`covered`
     - :mod:`particle.electroweak <physicskit.particle.electroweak>`
       
       Examples: :ref:`sphx_glr_api_gallery_particle_electroweak_plot_02_higgs_mechanism.py`, :ref:`sphx_glr_api_gallery_particle_electroweak_plot_03_unification.py`
   * - 11. Neutrino Oscillations
     - :bdg-success:`covered`
     - :mod:`particle.neutrinos <physicskit.particle.neutrinos>`
       
       Examples: :ref:`sphx_glr_api_gallery_particle_weak_interaction_plot_04_neutrino_oscillations.py`
   * - 12. Afterword: What's Next?
     - :bdg-success:`covered`
     - Examples: :ref:`sphx_glr_api_gallery_particle_resonance_discovery_plot_04_higgs_diphoton_discovery.py`
       
       No computations of its own.
