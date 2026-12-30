physicskit.plasma: textbook coverage
====================================

.. include:: /_generated/nav/plasma.rst

The chapters of the standard introductory plasma physics text, mapped to :mod:`physicskit.plasma`.

**Textbook:** F. F. Chen, *Introduction to Plasma Physics and Controlled Fusion*, 3rd ed. (Springer, 2016).

**Table of contents checked against:** the contents pages of a scanned copy on the `Internet Archive <https://archive.org/details/introduction-to-plasma-physics-and-controlled-fusion-francis-chen>`__ (chapters and sections).

**Summary:** 10 chapters -- 6 covered, 4 partly covered.

.. list-table::
   :header-rows: 1
   :widths: 30 14 56
   :class: coverage-table

   * - Chapter
     - Status
     - physicskit
   * - 1. Introduction
     - :bdg-success:`covered`
     - :mod:`plasma.waves <physicskit.plasma.waves>`
       
       Examples: :ref:`sphx_glr_api_gallery_plasma_waves_plot_04_debye_screening.py`, :ref:`sphx_glr_api_gallery_plasma_waves_plot_01_plasma_frequency.py`
   * - 2. Single-Particle Motions
     - :bdg-success:`covered`
     - :mod:`plasma.single_particle <physicskit.plasma.single_particle>`
       
       Examples: :ref:`sphx_glr_api_gallery_plasma_single_particle_plot_01_guiding_center_drifts_and_mirror.py`, :ref:`sphx_glr_api_gallery_plasma_single_particle_plot_02_boris_pusher.py`, :ref:`sphx_glr_api_gallery_plasma_single_particle_plot_03_exb_drift_gyroaverage.py`
   * - 3. Plasmas as Fluids
     - :bdg-warning:`partly covered`
     - :mod:`plasma.mhd <physicskit.plasma.mhd>`
       
       Examples: :ref:`sphx_glr_api_gallery_plasma_mhd_plot_01_alfven_and_magnetosonic_waves.py`
       
       The fluid equations are used for MHD waves; the diamagnetic drift and other fluid drifts are not computed.
   * - 4. Waves in Plasmas
     - :bdg-success:`covered`
     - :mod:`plasma.waves <physicskit.plasma.waves>`, :mod:`plasma.mhd <physicskit.plasma.mhd>`
       
       Examples: :ref:`sphx_glr_api_gallery_plasma_waves_plot_02_cma_diagram.py`, :ref:`sphx_glr_api_gallery_plasma_mhd_plot_01_alfven_and_magnetosonic_waves.py`, :ref:`sphx_glr_api_gallery_plasma_kinetic_plot_04_langmuir_wave.py`
   * - 5. Diffusion and Resistivity
     - :bdg-success:`covered`
     - :mod:`plasma.collisions <physicskit.plasma.collisions>`
       
       Examples: :ref:`sphx_glr_api_gallery_plasma_collisions_plot_01_spitzer_resistivity.py`, :ref:`sphx_glr_api_gallery_plasma_collisions_plot_02_bohm_diffusion.py`, :ref:`sphx_glr_api_gallery_plasma_collisions_plot_03_ambipolar_slab_decay.py`
   * - 6. Equilibrium and Stability
     - :bdg-success:`covered`
     - :mod:`plasma.mhd <physicskit.plasma.mhd>`, :mod:`plasma.instabilities <physicskit.plasma.instabilities>`, :mod:`plasma.turbulence <physicskit.plasma.turbulence>`
       
       Examples: :ref:`sphx_glr_api_gallery_plasma_mhd_plot_03_grad_shafranov_equilibrium.py`, :ref:`sphx_glr_api_gallery_plasma_kinetic_plot_02_two_stream_instability.py`, :ref:`sphx_glr_api_gallery_plasma_kinetic_plot_03_weibel_filamentation.py`, :ref:`sphx_glr_api_gallery_plasma_turbulence_plot_01_drift_wave_turbulence.py`
       
       The Rayleigh-Taylor instability is in :doc:`fluids`.
   * - 7. Kinetic Theory
     - :bdg-success:`covered`
     - :mod:`plasma.kinetic <physicskit.plasma.kinetic>`
       
       Examples: :ref:`sphx_glr_api_gallery_plasma_kinetic_plot_01_landau_damping.py`, :ref:`sphx_glr_api_gallery_plasma_kinetic_plot_05_vlasov_reversibility.py`
       
       Cyclotron damping and Bernstein waves are not covered.
   * - 8. Nonlinear Effects
     - :bdg-warning:`partly covered`
     - :mod:`plasma.waves <physicskit.plasma.waves>`, :mod:`plasma.mhd <physicskit.plasma.mhd>`, :mod:`plasma.turbulence <physicskit.plasma.turbulence>`
       
       Examples: :ref:`sphx_glr_api_gallery_plasma_waves_plot_03_ion_acoustic_soliton.py`, :ref:`sphx_glr_api_gallery_plasma_mhd_plot_02_sweet_parker_reconnection.py`, :ref:`sphx_glr_api_gallery_plasma_mhd_plot_04_petschek_reconnection.py`
       
       Solitons, reconnection and turbulence are covered; sheaths and probes (8.2) are ROADMAP item 16. The ponderomotive force and parametric instabilities are not planned.
   * - 9. Special Plasmas
     - :bdg-warning:`partly covered`
     - :mod:`plasma.mhd <physicskit.plasma.mhd>`
       
       Examples: :ref:`sphx_glr_api_gallery_plasma_mhd_plot_02_sweet_parker_reconnection.py`
       
       Space plasmas appear through reconnection and whistlers; non-neutral, dusty and helicon plasmas are not covered.
   * - 10. Plasma Applications
     - :bdg-warning:`partly covered`
     - :mod:`plasma.acceleration <physicskit.plasma.acceleration>`, :mod:`plasma.mhd <physicskit.plasma.mhd>`
       
       Examples: :ref:`sphx_glr_api_gallery_plasma_acceleration_plot_01_wakefield_acceleration.py`, :ref:`sphx_glr_api_gallery_plasma_mhd_plot_03_grad_shafranov_equilibrium.py`
       
       Plasma accelerators and tokamak equilibria are covered; the Lawson criterion for fusion energy is ROADMAP item 16.
