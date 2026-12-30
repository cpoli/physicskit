physicskit.optics: textbook coverage
====================================

.. include:: /_generated/nav/optics.rst

The chapters of the standard undergraduate optics text, mapped to :mod:`physicskit.optics`.

**Textbook:** E. Hecht, *Optics*, 5th ed. (Pearson, 2017).

**Table of contents checked against:** `publisher catalogue <https://pearson.com/en-us/subject-catalog/p/optics/P200000006793/9780137526420>`__ (chapter titles only; no 5th-edition section list was found online).

**Summary:** 13 chapters -- 9 covered, 4 partly covered.

.. list-table::
   :header-rows: 1
   :widths: 30 14 56
   :class: coverage-table

   * - Chapter
     - Status
     - physicskit
   * - 1. A Brief History
     - :bdg-success:`covered`
     - The :doc:`history page </history/optics_breakthroughs>` covers the same ground, from Huygens to orbital angular momentum.
   * - 2. Wave Motion
     - :bdg-success:`covered`
     - :mod:`optics.wave <physicskit.optics.wave>`
       
       Examples: :ref:`sphx_glr_api_gallery_optics_diffraction_plot_huygens_wavelets.py`
   * - 3. Electromagnetic Theory, Photons, and Light
     - :bdg-success:`covered`
     - :mod:`optics.wave <physicskit.optics.wave>`, :mod:`optics.quantum_optics <physicskit.optics.quantum_optics>`
       
       Examples: :ref:`sphx_glr_api_gallery_optics_diffraction_plot_maxwell_electromagnetic_light.py`, :ref:`sphx_glr_api_gallery_optics_quantum_optics_plot_einstein_photoelectric_effect.py`
   * - 4. The Propagation of Light
     - :bdg-success:`covered`
     - :mod:`optics.ray <physicskit.optics.ray>`, :mod:`optics.thin_films <physicskit.optics.thin_films>`, :mod:`optics.polarization <physicskit.optics.polarization>`
       
       Examples: :ref:`sphx_glr_api_gallery_optics_ray_optics_plot_grin_fiber_guiding.py`, :ref:`sphx_glr_api_gallery_optics_polarization_plot_brewster_fresnel_equations.py`
   * - 5. Geometrical Optics
     - :bdg-success:`covered`
     - :mod:`optics.ray <physicskit.optics.ray>`
       
       Examples: :ref:`sphx_glr_api_gallery_optics_ray_optics_plot_abcd_system_matrix.py`, :ref:`sphx_glr_api_gallery_optics_ray_optics_plot_grin_fiber_guiding.py`
   * - 6. More on Geometrical Optics
     - :bdg-warning:`partly covered`
     - :mod:`optics.ray <physicskit.optics.ray>`
       
       Examples: :ref:`sphx_glr_api_gallery_optics_ray_optics_plot_laser_cavity_stability.py`
       
       Thick lenses and system matrices are covered; aberrations are not implemented.
   * - 7. The Superposition of Waves
     - :bdg-warning:`partly covered`
     - :mod:`optics.wave <physicskit.optics.wave>`
       
       Examples: :ref:`sphx_glr_api_gallery_optics_diffraction_plot_young_double_slit.py`
       
       Superposition and interference of monochromatic waves are covered; group velocity and Fourier analysis of pulses are not (wave-packet dispersion is in :doc:`quantum` and :doc:`fields`).
   * - 8. Polarization
     - :bdg-success:`covered`
     - :mod:`optics.polarization <physicskit.optics.polarization>`
       
       Examples: :ref:`sphx_glr_api_gallery_optics_polarization_plot_malus_law.py`, :ref:`sphx_glr_api_gallery_optics_polarization_plot_jones_calculus.py`, :ref:`sphx_glr_api_gallery_optics_polarization_plot_stokes_parameters.py`
       
       Wave plates and rotators model birefringence and optical activity as Jones matrices; the dispersion of birefringent crystals is not modelled.
   * - 9. Interference
     - :bdg-success:`covered`
     - :mod:`optics.wave <physicskit.optics.wave>`, :mod:`optics.thin_films <physicskit.optics.thin_films>`
       
       Examples: :ref:`sphx_glr_api_gallery_optics_interference_plot_fabry_perot_interferometer.py`, :ref:`sphx_glr_api_gallery_optics_interference_plot_thin_film_antireflection.py`, :ref:`sphx_glr_api_gallery_optics_interference_plot_photonic_crystal_band_gap.py`
   * - 10. Diffraction
     - :bdg-success:`covered`
     - :mod:`optics.wave <physicskit.optics.wave>`
       
       Examples: :ref:`sphx_glr_api_gallery_optics_diffraction_plot_airy_diffraction_limit.py`, :ref:`sphx_glr_api_gallery_optics_diffraction_plot_fresnel_poisson_spot.py`
   * - 11. Fourier Optics
     - :bdg-warning:`partly covered`
     - :mod:`optics.wave <physicskit.optics.wave>`
       
       Examples: :ref:`sphx_glr_api_gallery_optics_diffraction_plot_airy_diffraction_limit.py`
       
       Fraunhofer diffraction as a Fourier transform is covered; spatial filtering and transfer functions are not.
   * - 12. Basics of Coherence Theory
     - :bdg-warning:`partly covered`
     - :mod:`optics.quantum_optics <physicskit.optics.quantum_optics>`
       
       Examples: :ref:`sphx_glr_api_gallery_optics_quantum_optics_plot_hanbury_brown_twiss.py`
       
       Intensity correlations are covered; classical temporal and spatial coherence (van Cittert-Zernike) are not.
   * - 13. Modern Optics: Lasers and Other Topics
     - :bdg-success:`covered`
     - :mod:`optics.lasers <physicskit.optics.lasers>`, :mod:`optics.gaussian <physicskit.optics.gaussian>`, :mod:`optics.nonlinear <physicskit.optics.nonlinear>`, :mod:`optics.quantum_optics <physicskit.optics.quantum_optics>`
       
       Examples: :ref:`sphx_glr_api_gallery_optics_lasers_plot_laser_threshold_rate_equations.py`, :ref:`sphx_glr_api_gallery_optics_gaussian_beams_plot_gaussian_beam_through_lens.py`, :ref:`sphx_glr_api_gallery_optics_nonlinear_optics_plot_second_harmonic_phase_matching.py`, :ref:`sphx_glr_api_gallery_optics_quantum_optics_plot_squeezed_light.py`
