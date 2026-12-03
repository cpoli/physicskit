physicskit.rmt: textbook coverage
=================================

.. include:: /_generated/nav/rmt.rst

The chapters of the standard short introduction to random matrix theory, mapped to :mod:`physicskit.rmt`. The book derives its results analytically; a chapter counts as covered when physicskit samples the ensemble and checks the result it derives.

**Textbook:** G. Livan, M. Novaes and P. Vivo, *Introduction to Random Matrices: Theory and Practice*, SpringerBriefs in Mathematical Physics 26 (Springer, 2018).

**Table of contents checked against:** `arXiv:1712.07903 <https://arxiv.org/abs/1712.07903>`__ (chapters and sections, from the PDF bookmarks).

**Summary:** 17 chapters -- 10 covered, 7 partly covered.

.. list-table::
   :header-rows: 1
   :widths: 30 14 56
   :class: coverage-table

   * - Chapter
     - Status
     - physicskit
   * - 1. Getting Started
     - :bdg-success:`covered`
     - :mod:`rmt <physicskit.rmt>`
       
       Examples: :ref:`sphx_glr_api_gallery_rmt_gaussian_ensembles_plot_wigner_semicircle_law.py`
   * - 2. Value the eigenvalue
     - :bdg-success:`covered`
     - :mod:`rmt <physicskit.rmt>`
       
       Examples: :ref:`sphx_glr_api_gallery_rmt_spacings_plot_wigner_surmise.py`, :ref:`sphx_glr_api_gallery_rmt_spacings_plot_berry_tabor_poisson_statistics.py`
   * - 3. Classified Material
     - :bdg-success:`covered`
     - :mod:`rmt <physicskit.rmt>`
       
       Examples: :ref:`sphx_glr_api_gallery_rmt_spacings_plot_dyson_circular_ensembles.py`, :ref:`sphx_glr_api_gallery_rmt_gaussian_ensembles_plot_altland_zirnbauer_bdg_classes.py`
   * - 4. The fluid semicircle
     - :bdg-success:`covered`
     - :mod:`rmt <physicskit.rmt>`
       
       Examples: :ref:`sphx_glr_api_gallery_rmt_gaussian_ensembles_plot_wigner_semicircle_law.py`
       
       The semicircle is checked against sampled spectra; the Coulomb-gas energy functional is not coded.
   * - 5. Saddle-point-of-view
     - :bdg-warning:`partly covered`
     - :mod:`rmt <physicskit.rmt>`
       
       Examples: :ref:`sphx_glr_api_gallery_rmt_gaussian_ensembles_plot_wigner_semicircle_law.py`
       
       The saddle-point equation is solved analytically in the book; physicskit checks only its result.
   * - 6. Time for a change
     - :bdg-success:`covered`
     - :mod:`rmt <physicskit.rmt>`
       
       Examples: :ref:`sphx_glr_api_gallery_rmt_gaussian_ensembles_plot_dumitriu_edelman_tridiagonal.py`
       
       The joint eigenvalue density for any :math:`\beta` is sampled from the Dumitriu-Edelman tridiagonal model.
   * - 7. Meet Vandermonde
     - :bdg-warning:`partly covered`
     - :mod:`rmt <physicskit.rmt>`
       
       Examples: :ref:`sphx_glr_api_gallery_rmt_spacings_plot_wigner_surmise.py`
       
       Level repulsion from the Vandermonde factor is shown; the determinant identities are analytic.
   * - 8. Resolve(nt) the semicircle
     - :bdg-success:`covered`
     - :mod:`rmt <physicskit.rmt>`
       
       Examples: :ref:`sphx_glr_api_gallery_rmt_gaussian_ensembles_plot_wigner_semicircle_law.py`
       
       The empirical Stieltjes transform and its inversion are in ``physicskit.rmt.stats.free_probability``.
   * - 9. One pager on eigenvectors
     - :bdg-success:`covered`
     - :mod:`rmt <physicskit.rmt>`
       
       Examples: :ref:`sphx_glr_api_gallery_rmt_gaussian_ensembles_plot_power_law_banded_localization.py`
       
       Haar eigenvectors and inverse participation ratios are in ``physicskit.rmt.stats.localization``.
   * - 10. Finite N
     - :bdg-success:`covered`
     - :mod:`rmt <physicskit.rmt>`
       
       Examples: :ref:`sphx_glr_api_gallery_rmt_spacings_plot_bohigas_giannoni_schmit_rigidity.py`, :ref:`sphx_glr_api_gallery_rmt_spacings_plot_pandey_mehta_goe_gue_crossover.py`
       
       The sine kernel and two-point functions are in ``physicskit.rmt.stats.correlations``.
   * - 11. Meet Andréief
     - :bdg-warning:`partly covered`
     - :mod:`rmt <physicskit.rmt>`
       
       Andréief's identity is an analytic tool; physicskit has no symbolic version.
   * - 12. Finite N is not finished
     - :bdg-warning:`partly covered`
     - :mod:`rmt <physicskit.rmt>`
       
       Examples: :ref:`sphx_glr_api_gallery_rmt_spacings_plot_wigner_surmise.py`
       
       GOE and GSE spacing statistics are sampled; the Pfaffian finite-:math:`N` kernels are not implemented.
   * - 13. Classical Ensembles: Wishart-Laguerre
     - :bdg-success:`covered`
     - :mod:`rmt <physicskit.rmt>`
       
       Examples: :ref:`sphx_glr_api_gallery_rmt_wishart_plot_wishart_sample_covariance.py`, :ref:`sphx_glr_api_gallery_rmt_wishart_plot_wachter_law.py`
   * - 14. Meet Marčenko and Pastur
     - :bdg-success:`covered`
     - :mod:`rmt <physicskit.rmt>`
       
       Examples: :ref:`sphx_glr_api_gallery_rmt_wishart_plot_marchenko_pastur_law.py`, :ref:`sphx_glr_api_gallery_rmt_wishart_plot_page_entanglement_entropy.py`
   * - 15. Replicas...
     - :bdg-warning:`partly covered`
     - :mod:`statphys.chapters.spin_glass <physicskit.statphys.chapters.spin_glass>`
       
       The replica trick appears in the spin-glass models of :doc:`statphys`, not for random-matrix densities.
   * - 16. Replicas for GOE
     - :bdg-warning:`partly covered`
     - :mod:`statphys.chapters.spin_glass <physicskit.statphys.chapters.spin_glass>`
       
       As chapter 15: the annealed and quenched GOE calculations are analytic and not coded.
   * - 17. Born to be free
     - :bdg-warning:`partly covered`
     - :mod:`rmt <physicskit.rmt>`
       
       Stieltjes and R-transforms (semicircle, Marčenko-Pastur and numerical) are in ``physicskit.rmt.stats.free_probability``; no gallery example shows free addition yet.
