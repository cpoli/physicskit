physicskit.classical: textbook coverage
=======================================

.. include:: /_generated/nav/classical.rst

The chapters of the standard graduate classical mechanics text, mapped to :mod:`physicskit.classical`.

**Textbook:** H. Goldstein, C. Poole and J. Safko, *Classical Mechanics*, 3rd ed. (Addison-Wesley, 2002).

**Table of contents checked against:** `publisher catalogue <https://www.pearson.com/en-us/subject-catalog/p/classical-mechanics/P200000006871/9780201657029>`__ (chapters only).

**Summary:** 13 chapters -- 12 covered, 1 partly covered.

.. list-table::
   :header-rows: 1
   :widths: 30 14 56
   :class: coverage-table

   * - Chapter
     - Status
     - physicskit
   * - 1. Survey of the Elementary Principles
     - :bdg-success:`covered`
     - :mod:`classical.systems.newtonian <physicskit.classical.systems.newtonian>`, :mod:`classical.utils.conservation <physicskit.classical.utils.conservation>`
       
       Examples: :ref:`sphx_glr_api_gallery_classical_newtonian_plot_01_cannonball.py`, :ref:`sphx_glr_api_gallery_classical_newtonian_plot_04_conservation_diagnostics.py`
   * - 2. Variational Principles and Lagrange's Equations
     - :bdg-success:`covered`
     - :mod:`classical.systems.lagrangian <physicskit.classical.systems.lagrangian>`, :mod:`classical.systems.variational <physicskit.classical.systems.variational>`, :mod:`classical.utils.symbolic <physicskit.classical.utils.symbolic>`
       
       Examples: :ref:`sphx_glr_api_gallery_classical_lagrangian_plot_06_maupertuis_euler_least_action.py`, :ref:`sphx_glr_api_gallery_classical_lagrangian_plot_07_bernoulli_brachistochrone.py`, :ref:`sphx_glr_api_gallery_classical_lagrangian_plot_02_bead_on_rotating_hoop.py`
   * - 3. The Central Force Problem
     - :bdg-success:`covered`
     - :mod:`classical.systems.newtonian <physicskit.classical.systems.newtonian>`
       
       Examples: :ref:`sphx_glr_api_gallery_classical_newtonian_plot_02_kepler_precession.py`, :ref:`sphx_glr_api_gallery_classical_newtonian_plot_03_kepler_perturbations.py`, :ref:`sphx_glr_api_gallery_classical_newtonian_plot_05_noether_hidden_symmetry.py`
   * - 4. The Kinematics of Rigid Body Motion
     - :bdg-success:`covered`
     - :mod:`classical.systems.rotations <physicskit.classical.systems.rotations>`
       
       Examples: :ref:`sphx_glr_api_gallery_classical_newtonian_plot_03_foucault_pendulum.py`, :ref:`sphx_glr_api_gallery_classical_rotations_plot_03_rigid_body_3d.py`
   * - 5. The Rigid Body Equations of Motion
     - :bdg-success:`covered`
     - :mod:`classical.systems.rotations <physicskit.classical.systems.rotations>`
       
       Examples: :ref:`sphx_glr_api_gallery_classical_rotations_plot_01_dzhanibekov.py`, :ref:`sphx_glr_api_gallery_classical_rotations_plot_02_heavy_symmetric_top.py`, :ref:`sphx_glr_api_gallery_classical_rotations_plot_04_eulers_disk.py`, :ref:`sphx_glr_api_gallery_classical_rotations_plot_05_rattleback.py`
   * - 6. Oscillations
     - :bdg-success:`covered`
     - :mod:`classical.systems.lagrangian <physicskit.classical.systems.lagrangian>`, :mod:`classical.systems.chains <physicskit.classical.systems.chains>`, :mod:`classical.systems.newtonian <physicskit.classical.systems.newtonian>`
       
       Examples: :ref:`sphx_glr_api_gallery_classical_lagrangian_plot_03_coupled_oscillators.py`, :ref:`sphx_glr_api_gallery_classical_chains_plot_01_harmonic_chain.py`, :ref:`sphx_glr_api_gallery_classical_newtonian_plot_06_driven_damped_resonance.py`
   * - 7. The Classical Mechanics of the Special Theory of Relativity
     - :bdg-success:`covered`
     - :mod:`relativity.chapters.special <physicskit.relativity.chapters.special>`
       
       Relativistic kinematics lives in :doc:`relativity` and :doc:`particle`.
   * - 8. The Hamiltonian Equations of Motion
     - :bdg-success:`covered`
     - :mod:`classical.systems.hamiltonian <physicskit.classical.systems.hamiltonian>`, :mod:`classical.core.integrators <physicskit.classical.core.integrators>`
       
       Examples: :ref:`sphx_glr_api_gallery_classical_hamiltonian_plot_04_canonical_phase_space.py`, :ref:`sphx_glr_api_gallery_classical_integrators_plot_01_symplectic_vs_rk4.py`
   * - 9. Canonical Transformations
     - :bdg-success:`covered`
     - :mod:`classical.systems.hamiltonian <physicskit.classical.systems.hamiltonian>`
       
       Examples: :ref:`sphx_glr_api_gallery_classical_hamiltonian_plot_02_liouville_swarm.py`, :ref:`sphx_glr_api_gallery_classical_hamiltonian_plot_04_canonical_phase_space.py`
   * - 10. Hamilton-Jacobi Theory and Action-Angle Variables
     - :bdg-success:`covered`
     - :mod:`classical.systems.hamiltonian <physicskit.classical.systems.hamiltonian>`
       
       Examples: :ref:`sphx_glr_api_gallery_classical_hamiltonian_plot_03_action_angle.py`
   * - 11. Classical Chaos
     - :bdg-success:`covered`
     - :mod:`classical.systems.hamiltonian <physicskit.classical.systems.hamiltonian>`
       
       Examples: :ref:`sphx_glr_api_gallery_classical_hamiltonian_plot_01_henon_heiles.py`, :ref:`sphx_glr_api_gallery_classical_hamiltonian_plot_05_poincare_three_body.py`, :ref:`sphx_glr_api_gallery_classical_lagrangian_plot_01_double_pendulum.py`
       
       See also :doc:`chaos`.
   * - 12. Canonical Perturbation Theory
     - :bdg-warning:`partly covered`
     - :mod:`classical.systems.hamiltonian <physicskit.classical.systems.hamiltonian>`
       
       Examples: :ref:`sphx_glr_api_gallery_classical_hamiltonian_plot_06_kam_tori_standard_map.py`, :ref:`sphx_glr_api_gallery_classical_newtonian_plot_03_kepler_perturbations.py`
       
       KAM tori and perturbed Kepler orbits are covered; time-dependent canonical perturbation theory and adiabatic invariants are not (the guiding-centre invariants are in :doc:`plasma`).
   * - 13. Lagrangian and Hamiltonian Formulations for Continuous Systems and Fields
     - :bdg-success:`covered`
     - :mod:`classical.systems.chains <physicskit.classical.systems.chains>`
       
       Examples: :ref:`sphx_glr_api_gallery_classical_chains_plot_02_fput_recurrence.py`, :ref:`sphx_glr_api_gallery_classical_chains_plot_03_sine_gordon.py`
       
       See also :doc:`fields` (solitons).
