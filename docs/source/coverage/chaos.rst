physicskit.chaos: textbook coverage
===================================

.. include:: /_generated/nav/chaos.rst

The chapters of the standard introduction to nonlinear dynamics, mapped to :mod:`physicskit.chaos`. The one- and two-dimensional flows of Parts I-II are mostly in :mod:`mathematicskit.ode_dynamics`.

**Textbook:** S. H. Strogatz, *Nonlinear Dynamics and Chaos*, 3rd ed. (CRC Press, 2024).

**Table of contents checked against:** `publisher page <https://www.routledge.com/Nonlinear-Dynamics-and-Chaos/Strogatz/p/book/9780367026509>`__ (chapters and sections).

**Summary:** 13 chapters -- 8 covered, 2 partly covered, 3 covered by a sibling kit.

.. list-table::
   :header-rows: 1
   :widths: 30 14 56
   :class: coverage-table

   * - Chapter
     - Status
     - physicskit
   * - 1. Overview
     - :bdg-success:`covered`
     - The :doc:`history page </history/chaos_breakthroughs>` covers the same history.
   * - 2. Flows on the Line
     - :bdg-info:`sibling kit`
     - In `mathematicskit <https://cpoli.github.io/mathematicskit/>`__ ``mathematicskit.ode_dynamics`` (``phase_portrait``, ``stability``, ``population``).
   * - 3. Bifurcations
     - :bdg-info:`sibling kit`
     - Examples: :ref:`sphx_glr_api_gallery_chaos_chaos_metrics_plot_bifurcation_diagram.py`
       
       Saddle-node, transcritical and pitchfork normal forms are in `mathematicskit <https://cpoli.github.io/mathematicskit/>`__ ``mathematicskit.ode_dynamics`` (``bifurcations``).
   * - 4. Flows on the Circle
     - :bdg-warning:`partly covered`
     - :mod:`chaos.systems.synchronization <physicskit.chaos.systems.synchronization>`, :mod:`condensed.josephson <physicskit.condensed.josephson>`
       
       Examples: :ref:`sphx_glr_api_gallery_chaos_synchronization_plot_kuramoto_synchronization.py`
       
       Josephson junctions are in :doc:`condensed`; the uniform and nonuniform oscillator are in `mathematicskit <https://cpoli.github.io/mathematicskit/>`__ ``mathematicskit.ode_dynamics``.
   * - 5. Linear Systems
     - :bdg-info:`sibling kit`
     - In `mathematicskit <https://cpoli.github.io/mathematicskit/>`__ ``mathematicskit.ode_dynamics`` (``phase_portrait``, ``stability``).
   * - 6. Phase Plane
     - :bdg-warning:`partly covered`
     - :mod:`chaos.systems.continuous <physicskit.chaos.systems.continuous>`
       
       Examples: :ref:`sphx_glr_api_gallery_chaos_continuous_systems_plot_driven_pendulum.py`
       
       The pendulum and conservative systems are covered; index theory and the general phase-plane tools are in `mathematicskit <https://cpoli.github.io/mathematicskit/>`__ ``mathematicskit.ode_dynamics``.
   * - 7. Limit Cycles
     - :bdg-success:`covered`
     - :mod:`chaos.systems.continuous <physicskit.chaos.systems.continuous>`, :mod:`chaos.systems.bifurcations <physicskit.chaos.systems.bifurcations>`
       
       Examples: :ref:`sphx_glr_api_gallery_chaos_continuous_systems_plot_cartwright_littlewood_forced_van_der_pol.py`
       
       Relaxation oscillators also in `mathematicskit <https://cpoli.github.io/mathematicskit/>`__ ``mathematicskit.ode_dynamics`` (``limit_cycles``).
   * - 8. Bifurcations Revisited
     - :bdg-success:`covered`
     - :mod:`chaos.systems.bifurcations <physicskit.chaos.systems.bifurcations>`, :mod:`chaos.systems.maps <physicskit.chaos.systems.maps>`
       
       Examples: :ref:`sphx_glr_api_gallery_chaos_bifurcations_plot_hopf_bifurcation.py`, :ref:`sphx_glr_api_gallery_chaos_maps_plot_circle_map_arnold_tongues.py`, :ref:`sphx_glr_api_gallery_chaos_billiards_plot_poincare_comparison.py`
       
       Oscillating chemical reactions (the Brusselator) are in :mod:`physicskit.chaos.systems.bifurcations` and `mathematicskit <https://cpoli.github.io/mathematicskit/>`__ ``mathematicskit.ode_dynamics`` (``chemical_oscillators``).
   * - 9. Lorenz Equations
     - :bdg-success:`covered`
     - :mod:`chaos.systems.continuous <physicskit.chaos.systems.continuous>`, :mod:`chaos.systems.synchronization <physicskit.chaos.systems.synchronization>`
       
       Examples: :ref:`sphx_glr_api_gallery_chaos_continuous_systems_plot_lorenz_attractor.py`, :ref:`sphx_glr_api_gallery_chaos_synchronization_plot_pecora_carroll_synchronization.py`
   * - 10. One-Dimensional Maps
     - :bdg-success:`covered`
     - :mod:`chaos.systems.maps <physicskit.chaos.systems.maps>`, :mod:`chaos.utils.metrics <physicskit.chaos.utils.metrics>`
       
       Examples: :ref:`sphx_glr_api_gallery_chaos_maps_plot_logistic_map.py`, :ref:`sphx_glr_api_gallery_chaos_chaos_metrics_plot_bifurcation_diagram.py`, :ref:`sphx_glr_api_gallery_chaos_chaos_metrics_plot_lyapunov_divergence.py`, :ref:`sphx_glr_api_gallery_chaos_chaos_metrics_plot_intermittency.py`
   * - 11. Fractals
     - :bdg-success:`covered`
     - :mod:`chaos.utils.dimension <physicskit.chaos.utils.dimension>`
       
       Examples: :ref:`sphx_glr_api_gallery_chaos_chaos_metrics_plot_fractal_dimension.py`
   * - 12. Strange Attractors
     - :bdg-success:`covered`
     - :mod:`chaos.systems.maps <physicskit.chaos.systems.maps>`, :mod:`chaos.systems.continuous <physicskit.chaos.systems.continuous>`, :mod:`chaos.utils.timeseries <physicskit.chaos.utils.timeseries>`
       
       Examples: :ref:`sphx_glr_api_gallery_chaos_maps_plot_henon_map.py`, :ref:`sphx_glr_api_gallery_chaos_continuous_systems_plot_rossler_attractor.py`, :ref:`sphx_glr_api_gallery_chaos_continuous_systems_plot_duffing_oscillator.py`, :ref:`sphx_glr_api_gallery_chaos_chaos_metrics_plot_timeseries_analysis.py`
   * - 13. Kuramoto Model
     - :bdg-success:`covered`
     - :mod:`chaos.systems.synchronization <physicskit.chaos.systems.synchronization>`
       
       Examples: :ref:`sphx_glr_api_gallery_chaos_synchronization_plot_kuramoto_synchronization.py`
