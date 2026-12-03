Collisions and diffusion
------------------------

Coulomb collisions, which every other section leaves out (Chen, chapter
5). The Coulomb logarithm and electron-ion collision frequency
(:func:`~physicskit.plasma.collisions.coulomb_logarithm`,
:func:`~physicskit.plasma.collisions.electron_ion_collision_frequency`)
set the Spitzer resistivity of a fully ionized gas
(:func:`~physicskit.plasma.collisions.spitzer_resistivity`). Without a
magnetic field, electrons and ions diffuse out together at the ambipolar
rate (:func:`~physicskit.plasma.collisions.ambipolar_diffusion_coefficient`,
:func:`~physicskit.plasma.collisions.simulate_ambipolar_slab_decay`);
across a field, classical diffusion falls as :math:`1/B^2`
(:func:`~physicskit.plasma.collisions.classical_cross_field_diffusion`)
while the observed Bohm rate falls only as :math:`1/B`
(:func:`~physicskit.plasma.collisions.bohm_diffusion`).
