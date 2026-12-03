physicskit.quantum: textbook coverage
=====================================

.. include:: /_generated/nav/quantum.rst

The chapters of the standard undergraduate quantum mechanics text, mapped to :mod:`physicskit.quantum` (with semiclassical and condensed-matter material where the book reaches into it).

**Textbook:** D. J. Griffiths and D. F. Schroeter, *Introduction to Quantum Mechanics*, 3rd ed. (Cambridge University Press, 2018).

**Table of contents checked against:** `publisher front matter <https://assets.cambridge.org/97811071/89638/frontmatter/9781107189638_frontmatter.pdf>`__ (chapters and sections).

**Summary:** 12 chapters -- 9 covered, 2 partly covered, 1 covered by a sibling kit.

.. list-table::
   :header-rows: 1
   :widths: 30 14 56
   :class: coverage-table

   * - Chapter
     - Status
     - physicskit
   * - 1. The Wave Function
     - :bdg-success:`covered`
     - :mod:`quantum.chapters.wave_packets <physicskit.quantum.chapters.wave_packets>`, :mod:`quantum.utils.measure <physicskit.quantum.utils.measure>`
       
       Examples: :ref:`sphx_glr_api_gallery_quantum_measurement_plot_born_rule_measurement.py`, :ref:`sphx_glr_api_gallery_quantum_measurement_plot_heisenberg_uncertainty.py`, :ref:`sphx_glr_api_gallery_quantum_wave_packets_plot_de_broglie_wavepacket.py`
   * - 2. Time-Independent Schrödinger Equation
     - :bdg-success:`covered`
     - :mod:`quantum.chapters.potentials <physicskit.quantum.chapters.potentials>`, :mod:`quantum.chapters.harmonic_spin <physicskit.quantum.chapters.harmonic_spin>`, :mod:`quantum.core.eigensolvers <physicskit.quantum.core.eigensolvers>`
       
       Examples: :ref:`sphx_glr_api_gallery_quantum_potentials_plot_bound_states_numerov.py`, :ref:`sphx_glr_api_gallery_quantum_potentials_plot_barrier_tunneling.py`, :ref:`sphx_glr_api_gallery_quantum_harmonic_oscillator_plot_harmonic_oscillator_suite.py`, :ref:`sphx_glr_api_gallery_quantum_harmonic_oscillator_plot_ladder_operators.py`
   * - 3. Formalism
     - :bdg-success:`covered`
     - :mod:`quantum.core.operators <physicskit.quantum.core.operators>`, :mod:`quantum.utils.measure <physicskit.quantum.utils.measure>`
       
       Examples: :ref:`sphx_glr_api_gallery_quantum_measurement_plot_stern_gerlach.py`, :ref:`sphx_glr_api_gallery_quantum_harmonic_oscillator_plot_wigner_phase_space.py`
   * - 4. Quantum Mechanics in Three Dimensions
     - :bdg-success:`covered`
     - :mod:`quantum.chapters.hydrogen_am <physicskit.quantum.chapters.hydrogen_am>`, :mod:`quantum.chapters.angular_momentum <physicskit.quantum.chapters.angular_momentum>`, :mod:`quantum.chapters.spin <physicskit.quantum.chapters.spin>`
       
       Examples: :ref:`sphx_glr_api_gallery_quantum_hydrogen_plot_hydrogen_orbitals.py`, :ref:`sphx_glr_api_gallery_quantum_hydrogen_plot_pauli_exclusion_and_spin.py`, :ref:`sphx_glr_api_gallery_quantum_entanglement_plot_bloch_sphere_spin_dynamics.py`, :ref:`sphx_glr_api_gallery_quantum_entanglement_plot_aharonov_bohm_ring.py`
   * - 5. Identical Particles
     - :bdg-warning:`partly covered`
     - :mod:`quantum.chapters.hartree_fock <physicskit.quantum.chapters.hartree_fock>`
       
       Examples: :ref:`sphx_glr_api_gallery_quantum_atoms_molecules_plot_hartree_fock_self_consistent_field.py`, :ref:`sphx_glr_api_gallery_quantum_hydrogen_plot_pauli_exclusion_and_spin.py`
       
       Two-particle systems and atoms are covered; the free-electron and band-structure treatment of solids (5.3) lives in :doc:`condensed`.
   * - 6. Symmetries & Conservation Laws
     - :bdg-warning:`partly covered`
     - :mod:`quantum.chapters.angular_momentum <physicskit.quantum.chapters.angular_momentum>`
       
       Examples: :ref:`sphx_glr_api_gallery_quantum_angular_momentum_plot_wigner_clebsch_gordan.py`
       
       Rotational symmetry and selection rules are covered. Translation and parity operators appear only implicitly, through Bloch's theorem in :mod:`physicskit.condensed.tight_binding` and the parity of bound states.
   * - 7. Time-Independent Perturbation Theory
     - :bdg-success:`covered`
     - :mod:`quantum.chapters.perturbation <physicskit.quantum.chapters.perturbation>`, :mod:`quantum.chapters.relativistic <physicskit.quantum.chapters.relativistic>`, :mod:`quantum.chapters.angular_momentum <physicskit.quantum.chapters.angular_momentum>`
       
       Examples: :ref:`sphx_glr_api_gallery_quantum_perturbation_plot_perturbation_and_floquet.py`, :ref:`sphx_glr_api_gallery_quantum_relativistic_plot_dirac_hydrogen_fine_structure.py`, :ref:`sphx_glr_api_gallery_quantum_angular_momentum_plot_hydrogen_21cm_line.py`
   * - 8. The Variational Principle
     - :bdg-info:`sibling kit`
     - :mod:`quantum.chapters.hartree_fock <physicskit.quantum.chapters.hartree_fock>`
       
       The helium ground state and the hydrogen molecule ion are in `chemistrykit <https://cpoli.github.io/chemistrykit/>`__ ``chemistrykit.quantum`` (``helium``, ``huckel``).
   * - 9. The WKB Approximation
     - :bdg-success:`covered`
     - :mod:`semiclassical.core.wkb <physicskit.semiclassical.core.wkb>`
       
       Examples: :ref:`sphx_glr_api_gallery_quantum_potentials_plot_wkb_quantum_bouncer.py`, :ref:`sphx_glr_api_gallery_quantum_potentials_plot_double_well_tunneling.py`
       
       See also :doc:`semiclassical`.
   * - 10. Scattering
     - :bdg-success:`covered`
     - :mod:`quantum.chapters.scattering <physicskit.quantum.chapters.scattering>`
       
       Examples: :ref:`sphx_glr_api_gallery_quantum_scattering_plot_partial_wave_phase_shifts.py`, :ref:`sphx_glr_api_gallery_quantum_scattering_plot_born_approximation_rutherford.py`, :ref:`sphx_glr_api_gallery_quantum_potentials_plot_ramsauer_townsend_resonance.py`
   * - 11. Quantum Dynamics
     - :bdg-success:`covered`
     - :mod:`quantum.chapters.adiabatic <physicskit.quantum.chapters.adiabatic>`, :mod:`quantum.chapters.open_systems <physicskit.quantum.chapters.open_systems>`, :mod:`quantum.chapters.perturbation <physicskit.quantum.chapters.perturbation>`
       
       Examples: :ref:`sphx_glr_api_gallery_quantum_adiabatic_plot_landau_zener_transition.py`, :ref:`sphx_glr_api_gallery_quantum_adiabatic_plot_berry_phase_spin.py`, :ref:`sphx_glr_api_gallery_quantum_open_systems_plot_lindblad_master_equation.py`, :ref:`sphx_glr_api_gallery_quantum_perturbation_plot_floquet_driven_box.py`
       
       Fermi's golden rule appears through the Lindblad decay rate rather than as a stand-alone function.
   * - 12. Afterword
     - :bdg-success:`covered`
     - :mod:`quantum.chapters.entanglement <physicskit.quantum.chapters.entanglement>`
       
       Examples: :ref:`sphx_glr_api_gallery_quantum_entanglement_plot_schrodinger_entanglement_and_cat.py`, :ref:`sphx_glr_api_gallery_quantum_entanglement_plot_no_cloning_theorem.py`, :ref:`sphx_glr_api_gallery_quantum_open_systems_plot_quantum_trajectories.py`
