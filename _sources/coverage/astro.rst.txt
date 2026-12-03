physicskit.astro: textbook coverage
===================================

.. include:: /_generated/nav/astro.rst

The chapters of the standard undergraduate astrophysics text, mapped to :mod:`physicskit.astro`. Relativity, cosmology and radiation have their own domains, so several rows point there.

**Textbook:** B. W. Carroll and D. A. Ostlie, *An Introduction to Modern Astrophysics*, 2nd ed. (Pearson, 2007; Cambridge University Press, 2017).

**Table of contents checked against:** `Cambridge front matter <https://assets.cambridge.org/97811084/22161/frontmatter/9781108422161_frontmatter.pdf>`__ (chapters and sections).

**Summary:** 30 chapters -- 10 covered, 10 partly covered, 8 missing, 2 covered by a sibling kit.

.. list-table::
   :header-rows: 1
   :widths: 30 14 56
   :class: coverage-table

   * - Chapter
     - Status
     - physicskit
   * - 1. The Celestial Sphere
     - :bdg-warning:`partly covered`
     - :mod:`astro.orbital_mechanics <physicskit.astro.orbital_mechanics>`
       
       Examples: :ref:`sphx_glr_api_gallery_astro_orbital_mechanics_plot_01_kepler_laws.py`
       
       The Copernican and Keplerian models are covered; positions on the celestial sphere (coordinates, precession) are not computed.
   * - 2. Celestial Mechanics
     - :bdg-success:`covered`
     - :mod:`astro.orbital_mechanics <physicskit.astro.orbital_mechanics>`, :mod:`astro.nbody <physicskit.astro.nbody>`
       
       Examples: :ref:`sphx_glr_api_gallery_astro_orbital_mechanics_plot_01_kepler_laws.py`, :ref:`sphx_glr_api_gallery_astro_orbital_mechanics_plot_02_newton_universal_gravitation.py`, :ref:`sphx_glr_api_gallery_astro_nbody_plot_03_virial_theorem.py`
   * - 3. The Continuous Spectrum of Light
     - :bdg-warning:`partly covered`
     - :mod:`astro.radiative_transfer <physicskit.astro.radiative_transfer>`
       
       Black-body radiation is in :doc:`quantum`; parallax, magnitudes and colour indices are not computed.
   * - 4. The Theory of Special Relativity
     - :bdg-success:`covered`
     - :mod:`relativity.chapters.special <physicskit.relativity.chapters.special>`
       
       See :doc:`relativity`.
   * - 5. The Interaction of Light and Matter
     - :bdg-success:`covered`
     - :mod:`quantum.chapters.hydrogen_am <physicskit.quantum.chapters.hydrogen_am>`
       
       The Bohr atom and hydrogen spectrum are in :doc:`quantum`.
   * - 6. Telescopes
     - :bdg-success:`covered`
     - :mod:`optics.wave <physicskit.optics.wave>`, :mod:`optics.ray <physicskit.optics.ray>`
       
       The diffraction limit and lens systems are in :doc:`optics`.
   * - 7. Binary Systems and Stellar Parameters
     - :bdg-danger:`missing`
     - ROADMAP item 18 (radial-velocity curves, the mass function, exoplanet transits).
   * - 8. The Classification of Stellar Spectra
     - :bdg-danger:`missing`
     - ROADMAP item 18 (the Boltzmann and Saha equations and the Balmer-line strength).
   * - 9. Stellar Atmospheres
     - :bdg-success:`covered`
     - :mod:`astro.radiative_transfer <physicskit.astro.radiative_transfer>`
       
       Examples: :ref:`sphx_glr_api_gallery_astro_stellar_atmospheres_plot_01_grey_atmosphere_limb_darkening.py`
       
       Line profiles are not modelled.
   * - 10. The Interiors of Stars
     - :bdg-success:`covered`
     - :mod:`astro.stellar_structure <physicskit.astro.stellar_structure>`
       
       Examples: :ref:`sphx_glr_api_gallery_astro_stellar_structure_plot_01_lane_emden_polytropes.py`, :ref:`sphx_glr_api_gallery_astro_stellar_structure_plot_03_eddington_mass_luminosity.py`, :ref:`sphx_glr_api_gallery_astro_stellar_structure_plot_04_bethe_nucleosynthesis.py`
   * - 11. The Sun
     - :bdg-warning:`partly covered`
     - :mod:`astro.stellar_dynamo <physicskit.astro.stellar_dynamo>`
       
       Examples: :ref:`sphx_glr_api_gallery_astro_stellar_dynamo_plot_convection_and_dynamo_wave.py`
       
       Solar convection and the dynamo wave behind the solar cycle are covered; a standard solar model is not.
   * - 12. The Interstellar Medium and Star Formation
     - :bdg-danger:`missing`
     - ROADMAP item 11 (the collapsing polytrope and the free-fall time).
   * - 13. Main Sequence and Post-Main-Sequence Stellar Evolution
     - :bdg-warning:`partly covered`
     - :mod:`astro.stellar_structure <physicskit.astro.stellar_structure>`
       
       Examples: :ref:`sphx_glr_api_gallery_astro_stellar_structure_plot_05_schonberg_chandrasekhar_limit.py`
       
       Main-sequence lifetimes and the Schönberg-Chandrasekhar limit are covered; evolutionary tracks on the H-R diagram are not computed.
   * - 14. Stellar Pulsation
     - :bdg-danger:`missing`
     - ROADMAP item 18 (radial pulsation modes and the Leavitt law).
   * - 15. The Fate of Massive Stars
     - :bdg-danger:`missing`
     - ROADMAP item 28 (supernova light curves powered by nickel-56 decay).
   * - 16. The Degenerate Remnants of Stars
     - :bdg-success:`covered`
     - :mod:`astro.stellar_structure <physicskit.astro.stellar_structure>`, :mod:`relativity.chapters.neutron_star <physicskit.relativity.chapters.neutron_star>`
       
       Examples: :ref:`sphx_glr_api_gallery_astro_stellar_structure_plot_02_chandrasekhar_mass.py`
       
       Neutron-star structure is in :doc:`relativity`.
   * - 17. General Relativity and Black Holes
     - :bdg-success:`covered`
     - :mod:`relativity.chapters.schwarzschild <physicskit.relativity.chapters.schwarzschild>`
       
       See :doc:`relativity`.
   * - 18. Close Binary Star Systems
     - :bdg-danger:`missing`
     - ROADMAP item 28 (the Roche potential and accretion-disk luminosity).
   * - 19. Physical Processes in the Solar System
     - :bdg-info:`sibling kit`
     - Atmospheric scale heights are in `earthsciencekit <https://cpoli.github.io/earthsciencekit/>`__ ``earthsciencekit.atmosphere``; tidal forces are in :doc:`relativity` and :doc:`classical`.
   * - 20. The Terrestrial Planets
     - :bdg-info:`sibling kit`
     - Planetary interiors, atmospheres and climate of the Earth are in `earthsciencekit <https://cpoli.github.io/earthsciencekit/>`__.
   * - 21. The Realms of the Giant Planets
     - :bdg-danger:`missing`
     - ROADMAP item 28 (the Roche limit and planetary rings).
   * - 22. Minor Bodies of the Solar System
     - :bdg-warning:`partly covered`
     - :mod:`astro.orbital_mechanics <physicskit.astro.orbital_mechanics>`
       
       Examples: :ref:`sphx_glr_api_gallery_astro_orbital_mechanics_plot_03_orbit_determination.py`
       
       Orbits of comets and asteroids follow from the Kepler problem; their physical properties are not modelled.
   * - 23. Formation of Planetary Systems
     - :bdg-warning:`partly covered`
     - :mod:`astro.nbody <physicskit.astro.nbody>`
       
       Examples: :ref:`sphx_glr_api_gallery_astro_nbody_plot_04_symplectic_long_term_stability.py`
       
       Long-term orbital stability is covered; exoplanet statistics are ROADMAP item 18 and disk formation is not planned.
   * - 24. The Milky Way Galaxy
     - :bdg-success:`covered`
     - :mod:`astro.galactic_dynamics <physicskit.astro.galactic_dynamics>`
       
       Examples: :ref:`sphx_glr_api_gallery_astro_galactic_dynamics_plot_01_oort_constants.py`, :ref:`sphx_glr_api_gallery_astro_galactic_dynamics_plot_04_rubin_flat_rotation_curves.py`
   * - 25. The Nature of Galaxies
     - :bdg-warning:`partly covered`
     - :mod:`astro.galactic_dynamics <physicskit.astro.galactic_dynamics>`
       
       Examples: :ref:`sphx_glr_api_gallery_astro_galactic_dynamics_plot_05_nfw_universal_halo_profile.py`
       
       Rotation curves and dark-matter halos are covered; spiral density waves are not.
   * - 26. Galactic Evolution
     - :bdg-warning:`partly covered`
     - :mod:`astro.galactic_dynamics <physicskit.astro.galactic_dynamics>`, :mod:`astro.nbody <physicskit.astro.nbody>`
       
       Examples: :ref:`sphx_glr_api_gallery_astro_galactic_dynamics_plot_03_dynamical_friction.py`
       
       Dynamical friction is covered; galaxy mergers and formation are not.
   * - 27. The Structure of the Universe
     - :bdg-success:`covered`
     - :mod:`astro.galactic_dynamics <physicskit.astro.galactic_dynamics>`, :mod:`relativity.chapters.cosmology <physicskit.relativity.chapters.cosmology>`
       
       Examples: :ref:`sphx_glr_api_gallery_astro_galactic_dynamics_plot_02_oort_zwicky_missing_mass.py`
       
       The expansion of the universe is in :doc:`relativity`.
   * - 28. Active Galaxies
     - :bdg-danger:`missing`
     - ROADMAP item 28 (the Eddington luminosity and superluminal motion).
   * - 29. Cosmology
     - :bdg-warning:`partly covered`
     - :mod:`relativity.chapters.cosmology <physicskit.relativity.chapters.cosmology>`
       
       Friedmann models are in :doc:`relativity`; the microwave background is ROADMAP item 19.
   * - 30. The Early Universe
     - :bdg-warning:`partly covered`
     - :mod:`astro.cosmic_web <physicskit.astro.cosmic_web>`
       
       Examples: :ref:`sphx_glr_api_gallery_astro_cosmic_web_plot_zeldovich_pancakes.py`
       
       Structure formation by the Zel'dovich approximation is covered; inflation belongs to the unscheduled ``cosmology`` candidate domain in ROADMAP.md.
