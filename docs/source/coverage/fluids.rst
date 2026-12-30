physicskit.fluids: textbook coverage
====================================

.. include:: /_generated/nav/fluids.rst

The chapters of the standard undergraduate fluid dynamics text, mapped to :mod:`physicskit.fluids`.

**Textbook:** D. J. Acheson, *Elementary Fluid Dynamics* (Oxford University Press, 1990).

**Table of contents checked against:** `a retailer's listing <https://www.schweitzer-online.de/en/buch/Acheson/Elementary-Fluid-Dynamics/9780198596790/A1044163/>`__ (chapter titles only; no section list was found online).

**Summary:** 9 chapters -- 8 covered, 1 partly covered.

.. list-table::
   :header-rows: 1
   :widths: 30 14 56
   :class: coverage-table

   * - Chapter
     - Status
     - physicskit
   * - 1. Introduction
     - :bdg-success:`covered`
     - :mod:`fluids.systems.potential_flow <physicskit.fluids.systems.potential_flow>`
       
       Examples: :ref:`sphx_glr_api_gallery_fluids_potential_flow_plot_bernoulli_principle.py`, :ref:`sphx_glr_api_gallery_fluids_potential_flow_plot_dalembert_paradox.py`
   * - 2. Elementary Viscous Flow
     - :bdg-success:`covered`
     - :mod:`fluids.systems.viscous_flow <physicskit.fluids.systems.viscous_flow>`
       
       Examples: :ref:`sphx_glr_api_gallery_fluids_viscous_flow_plot_couette_poiseuille.py`, :ref:`sphx_glr_api_gallery_fluids_viscous_flow_plot_reynolds_number_scaling.py`
   * - 3. Waves
     - :bdg-success:`covered`
     - :mod:`fluids.systems.water_waves <physicskit.fluids.systems.water_waves>`, :mod:`fluids.systems.shallow_water <physicskit.fluids.systems.shallow_water>`
       
       Examples: :ref:`sphx_glr_api_gallery_fluids_water_waves_plot_airy_water_wave_dispersion.py`, :ref:`sphx_glr_api_gallery_fluids_water_waves_plot_kelvin_ship_wake.py`, :ref:`sphx_glr_api_gallery_fluids_shallow_water_plot_saint_venant_dam_break.py`
   * - 4. Classical Aerofoil Theory
     - :bdg-success:`covered`
     - :mod:`fluids.systems.potential_flow <physicskit.fluids.systems.potential_flow>`
       
       Examples: :ref:`sphx_glr_api_gallery_fluids_potential_flow_plot_cylinder_with_lift.py`, :ref:`sphx_glr_api_gallery_fluids_potential_flow_plot_source_sink_doublet.py`
       
       The Kutta-Joukowski lift is here; the Joukowski map is in `mathematicskit <https://cpoli.github.io/mathematicskit/>`__ ``mathematicskit.complex_analysis`` and thin-aerofoil theory in `engineeringkit <https://cpoli.github.io/engineeringkit/>`__ ``engineeringkit.aerodynamics``.
   * - 5. Vortex Motion
     - :bdg-success:`covered`
     - :mod:`fluids.systems.vortex_dynamics <physicskit.fluids.systems.vortex_dynamics>`
       
       Examples: :ref:`sphx_glr_api_gallery_fluids_vortex_dynamics_plot_vortex_pair.py`, :ref:`sphx_glr_api_gallery_fluids_vortex_dynamics_plot_von_karman_street.py`, :ref:`sphx_glr_api_gallery_fluids_navier_stokes_plot_decaying_vortex_patch.py`
   * - 6. The Navier-Stokes Equations
     - :bdg-success:`covered`
     - :mod:`fluids.systems.navier_stokes <physicskit.fluids.systems.navier_stokes>`, :mod:`fluids.systems.lattice_boltzmann <physicskit.fluids.systems.lattice_boltzmann>`
       
       Examples: :ref:`sphx_glr_api_gallery_fluids_navier_stokes_plot_decaying_vortex_patch.py`, :ref:`sphx_glr_api_gallery_fluids_lattice_boltzmann_plot_lattice_boltzmann_bgk.py`
   * - 7. Very Viscous Flow
     - :bdg-warning:`partly covered`
     - :mod:`fluids.systems.viscous_flow <physicskit.fluids.systems.viscous_flow>`
       
       Examples: :ref:`sphx_glr_api_gallery_fluids_viscous_flow_plot_stokes_drag.py`
       
       Stokes drag is covered; lubrication theory and Hele-Shaw flow are not.
   * - 8. Boundary Layers
     - :bdg-success:`covered`
     - :mod:`fluids.systems.viscous_flow <physicskit.fluids.systems.viscous_flow>`
       
       Examples: :ref:`sphx_glr_api_gallery_fluids_viscous_flow_plot_blasius_boundary_layer.py`
   * - 9. Instability
     - :bdg-success:`covered`
     - :mod:`fluids.systems.instabilities <physicskit.fluids.systems.instabilities>`, :mod:`fluids.systems.convection <physicskit.fluids.systems.convection>`
       
       Examples: :ref:`sphx_glr_api_gallery_fluids_instabilities_plot_kelvin_helmholtz.py`, :ref:`sphx_glr_api_gallery_fluids_instabilities_plot_rayleigh_taylor.py`, :ref:`sphx_glr_api_gallery_fluids_instabilities_plot_taylor_couette_onset.py`, :ref:`sphx_glr_api_gallery_fluids_convection_plot_rayleigh_benard_onset.py`
