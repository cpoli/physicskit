Examples
========

Runnable scripts demonstrating the conceptual breakthroughs behind
``physicskit.condensed``, from Bloch's band theory through topological
superconductors -- see :doc:`/history/condensed_breakthroughs` for the full
chronology each script illustrates.

See also the narrative tutorials:

- :doc:`/tutorials/graphene_and_haldane`
- :doc:`/tutorials/ssh_topological_edge_states`

Each script in this gallery is self-contained and can be run directly with
``python examples/condensed/<section>/<script>.py``. Every script also
carries an RST module docstring as its title/description and uses ``# %%``
markers to split narrative text from code, which is exactly what
Sphinx-Gallery renders into the pages below -- the script *is* the source
of truth for what you see, not a copy of it.

Sections
--------

- **tight_binding** -- the generic Bloch-Hamiltonian machinery: recovering
  the exact tight-binding dispersion from a real-space chain, a
  Hofstadter-like spectrum from Peierls-substituted Landau levels, and a
  two-orbital Slater-Koster LCAO band structure.
- **correlated** -- interacting-electron models: the BCS/Bogoliubov-de
  Gennes quasiparticle gap, Mott suppression of itinerant motion in the 1D
  Hubbard model, and the short-range antiferromagnetic spin correlations
  that model develops at half filling and strong coupling -- the arena any
  theory of cuprate superconductivity has to live in.
- **phonons** -- lattice vibrations: Born-von Karman phonon dispersion of
  1D chains and the square lattice, and Debye's :math:`T^3` heat capacity.
- **transport** -- electronic transport: the Drude model's conductivity
  and Hall effect, and Sommerfeld-Boltzmann transport with the
  Wiedemann-Franz law and the Mott thermopower.
- **semiconductors** -- Wilson's band theory of semiconductors (intrinsic
  and doped carrier densities, the law of mass action) and Shockley's p-n
  junction: the depletion layer, the Poisson-Boltzmann band bending, and
  the diode law.
- **magnetism** -- Langevin and Curie's dia- and paramagnetism with
  Brillouin, Pauli and Landau's quantum versions, Weiss's molecular-field
  ferromagnet, and Bloch's spin waves with the :math:`T^{3/2}` law.
- **periodic_potentials** -- the exactly solvable Kronig-Penney delta comb
  and its nearly-free-electron limit from the central equation.
- **josephson** -- the Josephson effect: the RCSJ junction's I-V curve and
  hysteresis, the dc SQUID, and Shapiro steps under microwave drive.
- **spin_chains** -- exact diagonalization of spin-1/2 chains in their
  symmetry sectors: Bethe's ansatz for the Heisenberg antiferromagnet, the
  free-fermion transverse-field Ising chain and its quantum critical
  point, and logarithmic (Calabrese-Cardy) versus area-law entanglement.
- **laughlin** -- the fractional quantum Hall effect: Metropolis-sampling
  Laughlin's trial wavefunction directly via its plasma analogy, and the
  correlation hole and incompressible-droplet density profile that result.
- **topology** -- topological band theory: SSH edge states and the Zak
  phase, exactly quantized Chern numbers (TKNN) on both the Haldane model
  and the lattice (Harper-Hofstadter) route to the integer quantum Hall
  effect, the Haldane model's zero-net-flux Chern insulator and its chiral
  edge states, unpaired Majorana zero modes in the Kitaev chain, graphene's
  massless Dirac cone, the Kane-Mele/BHZ :math:`\mathbb{Z}_2` topological
  insulators, Weyl semimetal Fermi arcs, and the tenfold-way classification
  tying the Chern, :math:`\mathbb{Z}_2`, and Majorana invariants together.
