physicskit.semiclassical: textbook coverage
===========================================

.. include:: /_generated/nav/semiclassical.rst

The chapters of the standard monograph on semiclassical physics, mapped to :mod:`physicskit.semiclassical`.

**Textbook:** M. Brack and R. K. Bhaduri, *Semiclassical Physics*, Frontiers in Physics 96 (Addison-Wesley, 1997; Westview, 2003).

**Table of contents checked against:** `Google Books <https://books.google.co.uk/books/about/Semiclassical_Physics.html?id=KGhQDwAAQBAJ>`__ and `Routledge <https://www.routledge.com/Semiclassical-Physics/Brack-Bhaduri/p/book/9780813340845>`__ (chapter titles only; no section list was found online).

**Summary:** 9 chapters -- 6 covered, 1 partly covered, 2 missing.

Time-domain methods (Van Vleck, Herman-Kluk and Heller's Gaussian wavepackets) and Miller's classical S-matrix go beyond the book and are in :mod:`physicskit.semiclassical.core`.

.. list-table::
   :header-rows: 1
   :widths: 30 14 56
   :class: coverage-table

   * - Chapter
     - Status
     - physicskit
   * - 1. Introduction
     - :bdg-success:`covered`
     - :mod:`semiclassical.core.path_integral <physicskit.semiclassical.core.path_integral>`
       
       Examples: :ref:`sphx_glr_api_gallery_semiclassical_path_integral_plot_feynman_paths_classical_limit.py`, :ref:`sphx_glr_api_gallery_semiclassical_ehrenfest_plot_ehrenfest_time_kicked_rotor.py`
   * - 2. Quantization of integrable systems
     - :bdg-success:`covered`
     - :mod:`semiclassical.core.wkb <physicskit.semiclassical.core.wkb>`
       
       Examples: :ref:`sphx_glr_api_gallery_semiclassical_wkb_plot_wkb_bohr_sommerfeld.py`, :ref:`sphx_glr_api_gallery_semiclassical_wkb_plot_langer_correction_hydrogen.py`, :ref:`sphx_glr_api_gallery_semiclassical_wkb_plot_einstein_torus_quantization.py`, :ref:`sphx_glr_api_gallery_semiclassical_propagators_plot_maslov_index_caustics.py`
   * - 3. The single-particle level density
     - :bdg-success:`covered`
     - :mod:`semiclassical.core.gutzwiller <physicskit.semiclassical.core.gutzwiller>`
       
       Examples: :ref:`sphx_glr_api_gallery_semiclassical_wkb_plot_weyl_law_phase_space_volume.py`, :ref:`sphx_glr_api_gallery_semiclassical_gutzwiller_plot_balian_bloch_billiard_level_density.py`
   * - 4. The extended Thomas-Fermi model
     - :bdg-danger:`missing`
     - ROADMAP item 26 (Wigner-Kirkwood expansion and the Thomas-Fermi density).
   * - 5. Gutzwiller's trace formula for isolated orbits
     - :bdg-success:`covered`
     - :mod:`semiclassical.core.gutzwiller <physicskit.semiclassical.core.gutzwiller>`
       
       Examples: :ref:`sphx_glr_api_gallery_semiclassical_gutzwiller_plot_gutzwiller_trace_formula.py`, :ref:`sphx_glr_api_gallery_semiclassical_gutzwiller_plot_gutzwiller_quartic_oscillator.py`
   * - 6. Extensions of the Gutzwiller theory
     - :bdg-warning:`partly covered`
     - :mod:`semiclassical.core.gutzwiller <physicskit.semiclassical.core.gutzwiller>`
       
       Examples: :ref:`sphx_glr_api_gallery_semiclassical_gutzwiller_plot_berry_tabor_rectangle.py`
       
       The Berry-Tabor formula for integrable systems is covered; uniform approximations and diffractive orbits are not.
   * - 7. Quantization of nonintegrable systems
     - :bdg-success:`covered`
     - :mod:`semiclassical.core.bogomolny <physicskit.semiclassical.core.bogomolny>`, :mod:`semiclassical.systems.scarring <physicskit.semiclassical.systems.scarring>`
       
       Examples: :ref:`sphx_glr_api_gallery_semiclassical_gutzwiller_plot_bogomolny_transfer_operator.py`, :ref:`sphx_glr_api_gallery_semiclassical_scarring_plot_quantum_scars.py`, :ref:`sphx_glr_api_gallery_semiclassical_scarring_plot_heller_wavepacket_spectroscopy.py`
   * - 8. Shells and periodic orbits in finite fermion systems
     - :bdg-danger:`missing`
     - ROADMAP item 26 (Strutinsky's shell correction and supershells in metal clusters).
   * - 9. Concluding remarks
     - :bdg-success:`covered`
     - No computations of its own.
