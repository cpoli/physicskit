physicskit.fields: textbook coverage
====================================

.. include:: /_generated/nav/fields.rst

The chapters of the standard undergraduate electrodynamics text, mapped to :mod:`physicskit.fields`.

**Textbook:** D. J. Griffiths, *Introduction to Electrodynamics*, 5th ed. (Cambridge University Press, 2023).

**Table of contents checked against:** `publisher table of contents <https://assets.cambridge.org/97810093/97759/toc/9781009397759_toc.pdf>`__ (chapters and sections).

**Summary:** 12 chapters -- 9 covered, 2 partly covered, 1 covered by a sibling kit.

.. list-table::
   :header-rows: 1
   :widths: 30 14 56
   :class: coverage-table

   * - Chapter
     - Status
     - physicskit
   * - 1. Vector Analysis
     - :bdg-info:`sibling kit`
     - Vector calculus is in `mathematicskit <https://cpoli.github.io/mathematicskit/>`__ ``mathematicskit.calculus``.
   * - 2. Electrostatics
     - :bdg-success:`covered`
     - :mod:`fields.electrostatics <physicskit.fields.electrostatics>`
       
       Examples: :ref:`sphx_glr_api_gallery_fields_statics_plot_coulomb_inverse_square_law.py`, :ref:`sphx_glr_api_gallery_fields_statics_plot_poisson_equation_relaxation.py`
   * - 3. Potentials
     - :bdg-success:`covered`
     - :mod:`fields.electrostatics <physicskit.fields.electrostatics>`
       
       Examples: :ref:`sphx_glr_api_gallery_fields_statics_plot_green_method_of_images.py`, :ref:`sphx_glr_api_gallery_fields_statics_plot_laplace_legendre_multipole_expansion.py`
   * - 4. Electric Fields in Matter
     - :bdg-success:`covered`
     - :mod:`fields.matter <physicskit.fields.matter>`
       
       Examples: :ref:`sphx_glr_api_gallery_fields_matter_plot_faraday_dielectric_capacitor.py`, :ref:`sphx_glr_api_gallery_fields_matter_plot_dielectric_and_magnetized_spheres.py`
   * - 5. Magnetostatics
     - :bdg-success:`covered`
     - :mod:`fields.magnetostatics <physicskit.fields.magnetostatics>`
       
       Examples: :ref:`sphx_glr_api_gallery_fields_statics_plot_biot_savart_loop_and_solenoid.py`
   * - 6. Magnetic Fields in Matter
     - :bdg-success:`covered`
     - :mod:`fields.matter <physicskit.fields.matter>`
       
       Examples: :ref:`sphx_glr_api_gallery_fields_matter_plot_dielectric_and_magnetized_spheres.py`
   * - 7. Electrodynamics
     - :bdg-success:`covered`
     - :mod:`fields.induction <physicskit.fields.induction>`, :mod:`fields.electrodynamics <physicskit.fields.electrodynamics>`
       
       Examples: :ref:`sphx_glr_api_gallery_fields_induction_plot_faraday_induction_mutual_inductance.py`, :ref:`sphx_glr_api_gallery_fields_electrodynamics_plot_maxwell_speed_of_light.py`
   * - 8. Conservation Laws
     - :bdg-warning:`partly covered`
     - :mod:`fields.electrodynamics <physicskit.fields.electrodynamics>`
       
       Examples: :ref:`sphx_glr_api_gallery_fields_electrodynamics_plot_pml_absorbing_boundary.py`
       
       Energy flow (Poynting vector) is computed in the FDTD solver; the Maxwell stress tensor and field momentum (8.2) are not implemented.
   * - 9. Electromagnetic Waves
     - :bdg-warning:`partly covered`
     - :mod:`fields.electrodynamics <physicskit.fields.electrodynamics>`
       
       Examples: :ref:`sphx_glr_api_gallery_fields_electrodynamics_plot_dielectric_slab_propagation.py`, :ref:`sphx_glr_api_gallery_fields_electrodynamics_plot_em_cavity_modes.py`
       
       Waves in vacuum and matter and reflection at interfaces are covered; guided waves (9.5) are not. See also :doc:`optics`.
   * - 10. Potentials and Fields
     - :bdg-success:`covered`
     - :mod:`fields.radiation <physicskit.fields.radiation>`
       
       Examples: :ref:`sphx_glr_api_gallery_fields_radiation_plot_lienard_wiechert_fields.py`
   * - 11. Radiation
     - :bdg-success:`covered`
     - :mod:`fields.radiation <physicskit.fields.radiation>`, :mod:`fields.electrodynamics <physicskit.fields.electrodynamics>`
       
       Examples: :ref:`sphx_glr_api_gallery_fields_radiation_plot_larmor_radiation.py`, :ref:`sphx_glr_api_gallery_fields_electrodynamics_plot_dipole_radiation.py`
       
       Radiation reaction (11.3) is not implemented.
   * - 12. Electrodynamics and Relativity
     - :bdg-success:`covered`
     - :mod:`relativity.chapters.special <physicskit.relativity.chapters.special>`
       
       Lorentz transformations and the field tensor are in :doc:`relativity`.
